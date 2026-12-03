# VR180Conv

**English** | [日本語](README_ja.md)

![AI-assisted development](https://img.shields.io/badge/%E2%9C%A6%20AI--assisted-development-6f42c1)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

Turns a person in an ordinary photo or video into a life-size 3D figure with AI, and renders what the left and right eyes see.
The result is a side-by-side **VR180** file for the Meta Quest 3 (`*_LR_180.jpg` for photos, `*_LR_180.mp4` for videos).
The background is removed, so only the person floats in front of a plain color.

| Input photo | Output: VR180 side by side (left eye &#124; right eye) |
|---|---|
| <img src="sample/sample.png" height="300" alt="Input photo"> | <img src="sample/sample_LR_180.jpg" height="300" alt="VR180 output"> |

*The sample photo is AI-generated and free to use.*

## Quick start

Needs an NVIDIA GPU with its driver, Python 3.12+ and Git. One command installs everything, including the models (about 3 GB).

**Windows**

```powershell
git clone https://github.com/mj12code/VR180Conv.git
cd VR180Conv
powershell -ExecutionPolicy Bypass -File setup.ps1
.\run.bat
```

**Linux (Ubuntu)**

```bash
sudo apt install python3-venv git libgl1 libegl1 libglib2.0-0
git clone https://github.com/mj12code/VR180Conv.git
cd VR180Conv
bash setup.sh
bash run.sh
```

The GUI opens in your browser. Drop in a photo or a video and press **Convert** (photo) or **Export video**.
The GUI is shown in Japanese if your browser's language is Japanese, and in English otherwise.

<details>
<summary>Setup details</summary>

- The script creates `.venv`, installs the CUDA build of torch and `requirements.txt`, installs MoGe-3, FlexGEMM and SAM 2 from pinned source commits, downloads the models into `models/`, and checks the GPU and OpenGL. It is safe to run again. After the models are downloaded, converting works offline.
- Options: Windows `-Python py`, `-TorchIndex https://download.pytorch.org/whl/cu126`, `-SkipModels`; Linux `PYTHON=python3.12`, `TORCH_INDEX=...`, `--skip-models`.
- torch defaults to CUDA 12.8 (`cu128`). RTX 50 series cards need cu128 or later.
- While MoGe-3 and FlexGEMM are installed you may see `ERROR: pip's dependency resolver ... moge 3.0.0 requires flex-gemm / matplotlib / opencv-python-headless / pipeline / requests, which is not installed`, and `BuildBackendWarning` messages (for example "`project.license` as a TOML table is deprecated"). You can ignore all of them. MoGe is installed without its dependencies so that it does not replace the CUDA torch, and the packages it lists are only used by MoGe's own app and training. What conversion needs is installed in the next steps. The build warnings come from the upstream projects. If the script ends with "Setup finished", it worked.
- To fetch the models again: `.\.venv\Scripts\python.exe -m tools.download_models` (Linux: `.venv/bin/python -m tools.download_models`).
</details>

## How it works

1. **MoGe-3** estimates a metric 3D point cloud and the field of view of the camera that took the photo.
2. **BiRefNet** cuts out the person. For videos, **SAM 2** follows the same person through the shot.
3. If a face is found, the whole 3D scene is scaled around the camera so that the eye-to-mouth length matches an adult's (66 mm), because MoGe tends to make faces too large. The photo itself looks the same.
4. Every point of the person is moved toward the camera along its ray, so that the nearest point sits at the chosen distance. Depth differences stay in meters.
5. The angles of the photo are widened by a single factor so that the head looks life-size. A single factor means the aspect ratio of the input does not change.
6. Each eye gets a horizontal disparity that depends on depth, so the nose looks closer than the eyes.
7. OpenGL renders both eyes as 180°x180° equirectangular images. At depth steps (face and hair, collar and neck, ...) the person is split into a near layer and a far layer. LaMa continues the far layer's color under the near edge, and ViTMatte gives the near layer a soft edge. Eyes, nose and lips are never split.

Each step is shown with figures and the real numbers of the sample photo in [docs/en/VR180_capture_and_pipeline.md](docs/en/VR180_capture_and_pipeline.md), and the meaning of every parameter, with the checks on a sphere, in [docs/en/VR180_parameters.md](docs/en/VR180_parameters.md). Both documents also say how to remake the figures with `tools/make_pipeline_figures.py` and `tools/sample_report.py`.

## Using the GUI

`run.bat` / `run.sh` (or `python app.py`) starts it. Drop in an image or a video. A video shows its first frame; press **Export video** for the whole clip. Results go to `outputs/` and can also be downloaded from the page.

| Setting | Meaning |
|---|---|
| Distance | Where the nearest point of the photo is placed (m). Closer means bigger and a stronger left-right shift. Default 0.60 |
| Vertical angle | Height at which the throat appears. 0 is eye level, negative is below. Default: automatic |
| Horizontal angle | Where the head appears left or right. Default: automatic |
| Size | 1 is life-size at the chosen distance |
| Output resolution | 1440x720, 2160x1080 or 4320x2160 (default). The angle seen in the headset does not depend on it |
| Background | Blue-gray (default), black, green (for chroma key), or any color |
| Depth strength | 1 is the estimated real depth, 0 is flat. Lower it if the estimate looks wrong |
| Eye distance | Set it to the IPD of your Quest 3 (60-65 mm). If it differs, the person looks too big or too small |

Everything starts from the automatic placement; **Reset to the automatic placement** brings it back. To open the GUI from another computer, start it with `GRADIO_SERVER_NAME=0.0.0.0` and open `http://<address>:7860`.

## Using the command line

```powershell
.\.venv\Scripts\python.exe cli.py photos\ -o outputs --output 4320x2160
.\.venv\Scripts\python.exe cli.py clip.mp4 --stabilize off
```

Pass any number of files or folders. Inputs whose name ends in `_LR_180` are skipped.

| Option | Default | Meaning |
|---|---|---|
| `--distance M` | 0.60 | Distance to the nearest point (m) |
| `--lat DEG` / `--lon DEG` | automatic | Vertical (throat) and horizontal angle |
| `--scale X` | 1.0 | Size (life-size = 1) |
| `--no-match` | | Use fixed values (0.60 m, 0°) instead of the automatic placement |
| `--reference IMAGE` | | Match the face size and height of a reference VR180 image |
| `-o`, `--output-dir` | `outputs` | Output folder |
| `--output` | 4320x2160 | 1440x720 / 2160x1080 / 4320x2160 |
| `--relief` | 1.0 | Depth strength (0 is flat) |
| `--ipd` | 63 | Eye distance (mm, 60-65) |
| `--background` | `slate` | `slate` / `black` / `green` / `R,G,B` |
| `--quality` | 95 | JPEG quality (photos only) |
| `--lock-placement` | off | Videos: use the placement of the first shot for all shots |
| `--stabilize` | `shake` | Videos: `shake` (remove shake only) / `off` / `full` (lock the direction) |
| `--matte` | `steady` | Videos: `steady` (SAM 2 follows the person) / `frame` (cut out each frame alone) |
| `--qp` | 20 | Videos: HEVC quantizer (lower is sharper) |

## Videos

Every frame goes through the same conversion as a photo, and the result is written as a side-by-side HEVC MP4. Audio is copied as it is.

- The placement is decided **per shot** (scene), not per frame.
- Shots are found automatically from scene changes.
- SAM 2 follows the person through the shot, so passers-by do not leak into the cut-out and the edge does not flicker.
- Size and distance follow the person's real movement. Nodding, walking toward the camera or raising an arm shows up as it is.
- Camera shake is removed, but slow pans and follow shots are kept (**Camera shake** setting).
- Reading and writing use the NVIDIA GPU (NVDEC / NVENC). H.264, HEVC and AV1 can be read.

## Watching on a Quest 3

Copy the `*_LR_180.jpg` or `*_LR_180.mp4` to the headset. It plays in the Quest 3's built-in media player, and also in any player that supports side-by-side VR180, such as Skybox VR Player or DeoVR. If the player does not detect it from the file name, choose "180°" (or "180 3D") and "side by side (LR)".

To see only the person in your room (passthrough), export with the **green** background and enable the player's chroma key, with `#00B140` as the color to make transparent. This is a player feature (DeoVR, SKYBOX 2.0 preview, Finally VR Video Player), not a Quest feature. Raising the falloff a little hides the green fringe on hair.

## Limitations

- Parts that are not in the photo (the person's back, or what is hidden behind an object) are not made up. Gaps at depth steps are filled with color continued from the far side, which is an estimate and not the true color.
- Where the person is cut by the edge of the photo (for example at the bottom of the body), the image fades out.
- Depth is an estimate by MoGe-3, so fine details of hair and clothes can be wrong.
- Videos need an NVIDIA GPU.

## AI disclosure

Most of the code of this project was written with AI coding tools. The requirements and the checks of the results (on a Quest 3) were made by a human. The sample photo is AI-generated.

## License

This code is not "slop-wa...", it is under the [MIT License](LICENSE). The models and libraries it uses have their own licenses; see [THIRD_PARTY.md](THIRD_PARTY.md). The models are downloaded by the setup script and are not part of this repository.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

```bash
.venv/bin/python -m pytest
```
