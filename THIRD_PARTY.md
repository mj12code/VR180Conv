# Third-party components

Nothing below is included in this repository. `setup.ps1` / `setup.sh` install or download them, and each keeps its own license. Check the license of each one before you use VR180Conv for anything beyond personal use.

| Component | Used for | License |
|---|---|---|
| [MoGe-3](https://github.com/microsoft/MoGe) (`Ruicheng/moge-3-vitl`) | metric 3D points and camera field of view | MIT |
| [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) | sparse kernels MoGe-3 needs | MIT |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | cutting out the person | MIT |
| [SAM 2.1](https://github.com/facebookresearch/sam2) (`facebook/sam2.1-hiera-base-plus`) | following the person through a video | Apache-2.0 |
| [ViTMatte](https://huggingface.co/hustvl/vitmatte-small-composition-1k) | soft edges of the near layer | Apache-2.0 |
| [LaMa](https://github.com/advimman/lama) (TorchScript `big-lama.pt`, from the [IOPaint models](https://github.com/Sanster/models)) | continuing the far layer's color | Apache-2.0 |
| [YuNet](https://github.com/opencv/opencv_zoo) (`face_detection_yunet_2023mar.onnx`) | face landmarks | MIT |
| PyTorch, Gradio, OpenCV, ModernGL, PyAV, PyNvVideoCodec, ... | see `requirements.txt` | see each project |

## Sample image

`sample/sample.png` was generated with an AI image generator by the author, who allows free use of it. `sample/sample_LR_180.jpg` is its conversion by this project.
