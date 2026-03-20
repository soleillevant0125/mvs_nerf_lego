
# mvs_nerf lego Reconstruction


## Start

    ```
    git clone https://github.com/soleillevant0125/mvs_nerf_lego.git
    cd mvs_nerf_lego
    ```



## Dataset
    download [NeRF Synthetic Dataset](https://github.com/bmild/nerf.git) ( Lego )。
    Unzip and place it in: `data/nerf_synthetic/lego`

## Training
    Open 'main.py' and ensure that the configuration points to your data path，：
    ```python main.py
    --ckpt ./ckpts/latest.tar #your checkpoint
    --datadir $your dataset path
    The weights will be automatically saved during the translation training process.
    ```

## Infer
    ```
    python main.py
    ```
    It is basically the same as the training steps.

## Results
You will get four pictures:
```
ground truth,rendered RGB,absolute error map,depth visualization.
```
and verification indicators:
```
PSNR,SSIM,LPIPS
```


## References
[1] Anpei Chen, Zexiang Xu, Fuqiang Zhao, Xiaoshuai Zhang, Fanbo Xiang, Jingyi Yu,and Hao Su. MVSNeRF: Fast generalizable radiance field reconstruction from multi view stereo. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pages 14124–14133, 2021.  

[2] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik, Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. NeRF: Representing scenes as neural radiance fields for view synthesis. In Proceedings of the European Conference on Computer Vision (ECCV), pages 405–421, 2020.  

[3] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4):600–612, 2004.  

[4] Yao Yao, Zixin Luo, Shiwei Li, Tian Fang, and Long Quan. MVSNet: Depth infer ence for unstructured multi-view stereo. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 7673–7682, 2018.  

[5] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pages 586–595, 2018.  


