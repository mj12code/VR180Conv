# VR180Conv

[English](README.md) | **日本語**

![AI-assisted development](https://img.shields.io/badge/%E2%9C%A6%20AI--assisted-development-6f42c1)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

普通の写真や動画に写った人物を、AI で実寸の 3D にして、左右の目から見た画像を作ります。
Meta Quest 3 で見られるサイドバイサイド形式の **VR180**（写真は `*_LR_180.jpg`、動画は `*_LR_180.mp4`）を出力します。
背景は消えて、人物だけが単色の背景の前に浮かびます。

| 入力の写真 | 出力: VR180 サイドバイサイド（左目 &#124; 右目） |
|---|---|
| <img src="sample/sample.png" height="300" alt="入力の写真"> | <img src="sample/sample_LR_180.jpg" height="300" alt="VR180 の出力"> |

*サンプルの写真は AI で生成したもので、自由に使えます。*

## クイックスタート

NVIDIA GPU（とドライバ）、Python 3.12 以上、Git が必要です。次のコマンドで、モデル（約 3 GB）を含めてすべて入ります。

**Windows**

```powershell
git clone https://github.com/mj12code/VR180Conv.git
cd VR180Conv
powershell -ExecutionPolicy Bypass -File setup.ps1
.\run.bat
```

**Linux（Ubuntu）**

```bash
sudo apt install python3-venv git libgl1 libegl1 libglib2.0-0
git clone https://github.com/mj12code/VR180Conv.git
cd VR180Conv
bash setup.sh
bash run.sh
```

ブラウザで GUI が開きます。写真か動画を入れて、写真は「変換」、動画は「動画を書き出す」を押します。
GUI は、ブラウザの言語が日本語のときは日本語、それ以外は英語で表示されます。

<details>
<summary>セットアップの詳細</summary>

- スクリプトは、`.venv` を作り、CUDA 版の torch と `requirements.txt` を入れ、MoGe-3・FlexGEMM・SAM 2 を固定したコミットからソースで入れ、モデルを `models/` に取得し、GPU と OpenGL を確認します。何度実行しても問題ありません。モデルの取得後は、インターネットに接続していなくても変換できます。
- オプション: Windows は `-Python py`、`-TorchIndex https://download.pytorch.org/whl/cu126`、`-SkipModels`。Linux は `PYTHON=python3.12`、`TORCH_INDEX=...`、`--skip-models`。
- torch は既定で CUDA 12.8（`cu128`）です。RTX 50 シリーズには cu128 以降が必要です。
- MoGe-3 と FlexGEMM を入れる途中で、`ERROR: pip's dependency resolver ... moge 3.0.0 requires flex-gemm / matplotlib / opencv-python-headless / pipeline / requests, which is not installed` や、`BuildBackendWarning`（「`project.license` as a TOML table is deprecated」など）が出ることがありますが、すべて無視して問題ありません。MoGe は CUDA 版の torch を入れ替えないように依存なしで入れていて、挙がるパッケージは MoGe 自身のアプリや学習でしか使いません。変換に必要なものは、次のステップで入れます。ビルドの警告は、上流のプロジェクト側のものです。最後に「Setup finished」と出れば成功です。
- モデルだけを取り直すとき: `.\.venv\Scripts\python.exe -m tools.download_models`（Linux は `.venv/bin/python -m tools.download_models`）。
</details>

## 仕組み

1. **MoGe-3** が、写真から実寸の 3D 点群と、撮影したカメラの画角を推定します。
2. **BiRefNet** が人物を切り抜きます。動画では **SAM 2** が同じ人物を追いかけます。
3. 顔が見つかったときは、目の中央から口の中央までの長さが大人の寸法（66 mm）になるように、3D 全体をカメラを中心に一つの倍率で拡大・縮小します。MoGe は顔を大きめに推定するためです。写真の見え方は変わりません。
4. 人物の各点を、写真の光線に沿って同じ距離だけ手前に動かします。いちばん近い点が「距離」の位置に来ます。奥行きの差はメートルのまま残ります。
5. 頭が実物と同じ大きさに見えるように、写真の角度を一つの倍率で広げます。一つの倍率なので、入力の縦横の比率は変わりません。
6. 左右の目には、奥行きに応じた横方向の視差が付きます。鼻は目より近く見えます。
7. OpenGL で左右の目を 180°x180° の正距円筒に描画します。奥行きが急に変わる境目（顔と髪、襟と首など）は、手前の面と奥の面の 2 枚に分けます。奥の面は LaMa が手前の縁の下まで色を延ばし、手前の面は ViTMatte で縁をぼかして重ねます。目・鼻・口は分けません。

各手順は、サンプル写真の実際の数値と図で [docs/ja/VR180_capture_and_pipeline.md](docs/ja/VR180_capture_and_pipeline.md) に、各パラメータの意味と球に貼っての確認は [docs/ja/VR180_parameters.md](docs/ja/VR180_parameters.md) にまとめています。どちらにも、`tools/make_pipeline_figures.py` と `tools/sample_report.py` で図を作り直す方法があります。

## GUI の使い方

`run.bat` / `run.sh`（または `python app.py`）で起動します。画像か動画を入れてください。動画は最初のフレームをプレビューし、「動画を書き出す」で全体を変換します。出力は `outputs/` に保存され、画面からもダウンロードできます。

| 設定 | 意味 |
|---|---|
| 距離 | 写真のいちばん手前の点を置く距離（m）。近いほど大きく、左右のずれも強くなります。既定 0.60 |
| 上下の角度 | 喉が見える高さ。0 が目の高さ、マイナスで目線より下。既定は自動 |
| 左右の角度 | 頭が見える左右の位置。既定は自動 |
| 大きさ | 1 が、選んだ距離で見た実物大 |
| 出力解像度 | 1440x720 / 2160x1080 / 4320x2160（既定）。ヘッドセットで見える角度は変わりません |
| 背景の色 | 青灰色（既定）/ 黒 / 緑（クロマキー用）/ 好きな色 |
| 立体感 | 1 が推定した実寸の奥行き、0 が平ら。奥行きの推定が誤っているときに下げます |
| 目の間隔 | Quest 3 の IPD 設定（60〜65 mm）と同じ値にします。違うと人物が大きく、または小さく見えます |

すべて自動の配置から始まります。「自動の配置に戻す」で戻せます。別のパソコンのブラウザから開くときは、`GRADIO_SERVER_NAME=0.0.0.0` を付けて起動し、`http://<そのマシンのアドレス>:7860` を開きます。

## CLI の使い方

```powershell
.\.venv\Scripts\python.exe cli.py photos\ -o outputs --output 4320x2160
.\.venv\Scripts\python.exe cli.py clip.mp4 --stabilize off
```

ファイルやフォルダをいくつでも渡せます。名前が `_LR_180` で終わる入力は、変換済みとみなして飛ばします。

| オプション | 既定 | 内容 |
|---|---|---|
| `--distance M` | 0.60 | いちばん近い点までの距離（m） |
| `--lat 度` / `--lon 度` | 自動 | 上下（喉の高さ）と左右の角度 |
| `--scale 倍` | 1.0 | 大きさ（等身大 = 1） |
| `--no-match` | | 自動で配置せず、固定値（0.60 m、0°）を使う |
| `--reference 画像` | | 参照の VR180 画像の顔の大きさと高さに合わせる |
| `-o`、`--output-dir` | `outputs` | 出力先のフォルダ |
| `--output` | 4320x2160 | 1440x720 / 2160x1080 / 4320x2160 |
| `--relief` | 1.0 | 立体感（0 で平ら） |
| `--ipd` | 63 | 目の間隔（mm、60〜65） |
| `--background` | `slate` | `slate` / `black` / `green` / `R,G,B` |
| `--quality` | 95 | JPEG 品質（静止画のみ） |
| `--lock-placement` | 付けない | 動画: 最初のショットの配置をすべてのショットに使う |
| `--stabilize` | `shake` | 動画: `shake`（揺れだけ取る）/ `off` / `full`（向きを固定する） |
| `--matte` | `steady` | 動画: `steady`（SAM 2 で人物を追いかける）/ `frame`（各フレームを単独で切り抜く） |
| `--qp` | 20 | 動画: HEVC の量子化（小さいほどくっきり） |

## 動画

各フレームを写真と同じ変換に通して、HEVC のサイドバイサイド MP4 として書き出します。音声はそのままコピーします。

- 配置は、フレームごとではなく**ショット（場面）ごと**に決めます。
- ショットは、場面転換から自動で見つけます。
- 人物は SAM 2 で最後まで追いかけるので、横を通る人が混ざらず、縁もちらつきません。
- 大きさと距離は、本人の動きに合わせます。うなずく・歩いて近づく・腕を上げるといった動きが、そのまま見えます。
- カメラの揺れは取りますが、ゆっくりしたパンや追い撮りは残します（「カメラの揺れ」の設定）。
- 読み込みと書き出しは NVIDIA GPU（NVDEC / NVENC）で行います。H.264、HEVC、AV1 を読めます。

## Quest 3 での見方

`*_LR_180.jpg` または `*_LR_180.mp4` を Quest 3 にコピーします。Quest 3 標準のメディアプレーヤーでそのまま見られます。Skybox VR Player や DeoVR など、VR180 のサイドバイサイドに対応したプレーヤーでも開けます。ファイル名から自動で判別されないときは、プレーヤーで「180°」（または「180 3D」）「左右（SBS / LR）」を選んでください。

部屋に人物だけを重ねる（パススルー）には、背景を**緑**にして出力し、プレーヤーのクロマキーで背景の緑（`#00B140`）を透明にします。これは Quest 本体ではなく、DeoVR・SKYBOX（2.0 Preview 版）・Finally VR Video Player などのプレーヤーの機能です。髪の縁の緑は、ぼかし（Falloff）を少し上げると目立たなくなります。

## 制限

- 写っていない部分（人物の背中側や、手前の物に隠れた部分）は作りません。境目の隙間は、奥側から延ばした色で埋めます（推定なので、本当の色とは限りません）。
- 写真の縁で切れている所（体の下端など）は、ぼかして消します。
- 奥行きは MoGe-3 の推定なので、髪や服の細部で誤ることがあります。
- 動画の変換には NVIDIA GPU が必要です。

## AI について

このプロジェクトのコードの大半は、AI コーディングツールで書きました。要件と、結果の確認（Quest 3 での見え方）は人間が行いました。サンプルの写真は AI で生成したものです。

## ライセンス

このコードは「スロップライ…」ではなく、[MIT ライセンス](LICENSE)です。使っているモデルとライブラリには、それぞれのライセンスがあります。[THIRD_PARTY.md](THIRD_PARTY.md) を見てください。モデルはセットアップで取得するもので、このリポジトリには含まれません。

## テスト

```powershell
.\.venv\Scripts\python.exe -m pytest
```

```bash
.venv/bin/python -m pytest
```
