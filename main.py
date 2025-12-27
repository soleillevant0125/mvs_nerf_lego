import os

cuda = 0
N_samples = 128
N_importance = 0
batch_size = 1024
epoches = 8
 
def train():
    for data_name in ['lego']:#'ship','mic','chair','lego','drums','ficus','materials','hotdog'
        cmd = f'python train.py ' \
              f'--dataset_name blender ' \
              f'--datadir "C:/Users/25785/OneDrive/Desktop/fewshot_3d_recon/data/nerf_synthetic/{data_name}" '\
              f'--expname {data_name}_1h  --with_rgb_loss  --batch_size {batch_size} ' \
              f'--num_epochs {100} --imgScale_test {1.0} --white_bkgd --N_samples {N_samples} --pad 0  ' \
              f'--ckpt ./ckpts/latest.tar --N_vis 1 '
        
        print(cmd)
        os.system(cmd)
        
def test():
    for data_name in ['lego']:#'ship','mic','chair','lego','drums','ficus','materials','hotdog'
        cmd = f'python inference.py ' \
            f'--dataset_name blender ' \
            f'--datadir "C:/Users/25785/OneDrive/Desktop/fewshot_3d_recon/data/nerf_synthetic/{data_name}" '\
            f'--expname results/infer_or ' \
            f'--num_epochs {1} --imgScale_test {1.0} --white_bkgd --N_samples {N_samples} --pad 0  ' \
            f'--ckpt ./ckpts/latest.tar --N_vis 1 '
        
        print(cmd)
        os.system(cmd)
if __name__ == '__main__':
    train()
    # test()