import os
import torch
import numpy as np
import imageio
from tqdm import tqdm
from torch.utils.data import DataLoader
from train import MVSSystem 
import torch.nn.functional as F
from skimage.metrics import structural_similarity as compute_ssim
import lpips
from opt import config_parser
from data import dataset_dict
from models import *
from renderer import *
from utils import *
from data.ray_utils import ray_marcher, ray_marcher_fine
import warnings, os, sys
warnings.filterwarnings("ignore", category=UserWarning, module="pkg_resources")
warnings.filterwarnings("ignore", category=UserWarning, module="torchvision")
os.environ['PYTHONWARNINGS'] = 'ignore'   

def compute_metrics(pred_rgb, gt_rgb, lpips_model, device):
    """
    pred_rgb, gt_rgb: [H, W, 3] numpy arrays, range [0, 1]
    """
    # PSNR
    mse = np.mean((pred_rgb - gt_rgb) ** 2)
    psnr = -10. * np.log10(mse) if mse > 0 else 100

    # SSIM
    ssim = compute_ssim(pred_rgb, gt_rgb, channel_axis=-1, data_range=1.0)

    # LPIPS
    # 需要格式: (1, 3, H, W), 范围: [-1, 1]
    t_pred = torch.from_numpy(pred_rgb).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
    t_gt = torch.from_numpy(gt_rgb).permute(2, 0, 1).unsqueeze(0).to(device) * 2.0 - 1.0
    lpips_val = lpips_model(t_pred, t_gt).item()

    return psnr, ssim, lpips_val

# 定义 PSNR 计算 (如果你 utils 里没有)
def img2psnr(img, gt):
    mse = np.mean((img - gt)**2)
    if mse == 0:
        return 100
    return -10. * np.log10(mse)

@torch.no_grad()
def infer():
    # 1. 加载参数
    args = config_parser()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ================= 新增：初始化 LPIPS 模型和记录列表 =================
    lpips_model = lpips.LPIPS(net='alex').to(device)
    all_psnr, all_ssim, all_lpips = [], [], []
    
    # 2. 初始化系统
    # 这一步会执行 init_volume，内部会加载 args.ckpt 里的体积或重新生成
    system = MVSSystem(args)
    
    # 加载微调后的权重 (手动加载以覆盖 init_volume 里的初始状态)
    if args.ckpt is not None and os.path.exists(args.ckpt):
        print(f"Loading fine-tuned weights from {args.ckpt}")
        ckpt = torch.load(args.ckpt, map_location=device)
        if 'state_dict' in ckpt:
            system.load_state_dict(ckpt['state_dict'])
        else:
            if 'network_fn_state_dict' in ckpt:
                system.render_kwargs_train['network_fn'].load_state_dict(ckpt['network_fn_state_dict'])
            if 'volume' in ckpt:
                system.volume.load_state_dict(ckpt['volume'])
            if 'network_mvs_state_dict' in ckpt:
                system.MVSNet.load_state_dict(ckpt['network_mvs_state_dict'])
            if 'network_fine_state_dict' in ckpt and system.render_kwargs_train['network_fine'] is not None:
                system.render_kwargs_train['network_fine'].load_state_dict(ckpt['network_fine_state_dict'])
    
    system.to(device)
    system.eval()
    system.MVSNet.train() # 保持和 validation_step 里的设置一致

    # 3. 准备测试数据集
    dataset = dataset_dict[args.dataset_name]
    test_dataset = dataset(args, split='test')
    save_dir = os.path.join(f'results/{args.expname}_combined')
    os.makedirs(save_dir, exist_ok=True)

    print(f"Starting inference, total images: {len(test_dataset)}")

    # 4. 开始渲染
    for i in tqdm(range(len(test_dataset))):
        batch = test_dataset[i]
        rays = batch['rays'].to(device)
        img_gt = batch['rgbs'] # (H*W, 3) 
        
        # 获取图像尺寸 (Blender 默认 800x800 或根据 scale 变动)
        if args.dataset_name == 'blender':
            H = W = int(np.sqrt(rays.shape[0]))
        else:
            H, W = test_dataset.img_wh[1], test_dataset.img_wh[0]

        img_gt = img_gt.reshape(H, W, 3)

        N_rays_all = rays.shape[0]
        rgbs_list = []
        depth_list = []

        # 分块处理 (与 validation_step 逻辑一致)
        chunk = args.chunk 
        for chunk_idx in range(0, N_rays_all, chunk):
            rays_chunk = rays[chunk_idx:chunk_idx+chunk]

            xyz_coarse_sampled, rays_o, rays_d, z_vals = ray_marcher(
                rays_chunk, 
                N_samples=args.N_samples, 
                lindisp=args.use_disp, 
                perturb=False
            )

            inv_scale = torch.tensor([W - 1, H - 1]).to(device)
            w2c_ref, intrinsic_ref = system.pose_source['w2cs'][0], system.pose_source['intrinsics'][0].clone()
            intrinsic_ref[:2] *= args.imgScale_test / args.imgScale_train
            
            xyz_NDC = get_ndc_coordinate(
                w2c_ref, intrinsic_ref, xyz_coarse_sampled, inv_scale,
                near=system.near_far_source[0], far=system.near_far_source[1], 
                pad=args.pad * args.imgScale_test, lindisp=args.use_disp
            )

            # 重要性采样逻辑 (如果训练开启了)
            if system.density_volume is not None and args.N_importance > 0:
                 xyz_coarse_sampled, rays_o, rays_d, z_vals = ray_marcher_fine(
                     rays_chunk, system.density_volume, z_vals, xyz_NDC, N_importance=args.N_importance)
                 xyz_NDC = get_ndc_coordinate(
                     w2c_ref, intrinsic_ref, xyz_coarse_sampled, inv_scale,
                     near=system.near_far_source[0], far=system.near_far_source[1], 
                     pad=args.pad, lindisp=args.use_disp)

            rgb, disp, acc, depth_pred, alpha, extras = rendering(
                args, system.pose_source, xyz_coarse_sampled,
                xyz_NDC, z_vals, rays_o, rays_d,
                system.volume, system.imgs,
                **system.render_kwargs_train
            )

            rgbs_list.append(rgb.cpu())
            depth_list.append(depth_pred.cpu())

        # --- 核心：完全复刻训练代码的拼接逻辑 ---
        
        # 1. 预测的 RGB
        rgbs_res = torch.clamp(torch.cat(rgbs_list).reshape(H, W, 3), 0, 1)
        
        # ================= 新增调用位置：计算当前帧指标 =================
        curr_psnr, curr_ssim, curr_lpips = compute_metrics(
            rgbs_res.numpy(), img_gt.cpu().numpy(), lpips_model, device
        )
        all_psnr.append(curr_psnr)
        all_ssim.append(curr_ssim)
        all_lpips.append(curr_lpips)
        
        # 2. 误差图 (Abs Error * 10)
        img_err_abs = (rgbs_res - img_gt).abs() * 10
        
        # 3. 深度图可视化
        depth_r = torch.cat(depth_list).reshape(H, W)
        depth_vis, _ = visualize_depth(depth_r, system.near_far_source)
        depth_vis = depth_vis.permute(1, 2, 0) # (H, W, 3)

        # 4. 水平拼接: GT | Pred | Error*10 | Depth
        # 确保所有 tensor 都在 CPU 且为 float32
        img_vis = torch.cat((img_gt, rgbs_res, img_err_abs, depth_vis), dim=1).numpy()
        
        # 转换为 uint8 保存
        save_path = os.path.join(save_dir, f'test_{i:03d}.png')
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_img_gt.png'), (img_gt * 255).numpy().astype('uint8'))
        
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_rgbs_res.png'), (rgbs_res * 255).numpy().astype('uint8'))
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_img_err_abs.png'), (img_err_abs * 255).numpy().astype('uint8'))
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_depth_vis.png'), (depth_vis * 255).numpy().astype('uint8'))
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_gt_rgbs.png'), (torch.cat((img_gt, rgbs_res,), dim=1).numpy() * 255).astype('uint8'))
        imageio.imwrite(os.path.join(save_dir, f'test_{i:03d}_rgbs_depth.png'), (torch.cat((rgbs_res, depth_vis), dim=1).numpy() * 255).astype('uint8'))
        imageio.imwrite(save_path, (img_vis * 255).astype('uint8'))
    # ================= 新增调用位置：打印最终汇总结果 =================
    print("\n" + "="*30)
    print(f"场景 {args.expname} 最终评价结果:")
    print(f"平均 PSNR:  {np.mean(all_psnr):.4f}")
    print(f"平均 SSIM:  {np.mean(all_ssim):.4f}")
    print(f"平均 LPIPS: {np.mean(all_lpips):.4f}")
    print("="*30)
    
    print(f"Done! Combined results saved to {save_dir}")

if __name__ == '__main__':
    infer()