"""Download every model the app needs once, into models/ (the Hugging Face cache is
models/hf). After this, conversions do not fetch anything from the network.

    python -m tools.download_models
"""

from __future__ import annotations

import sys
import urllib.request

# Import the package first: it points HF_HOME at models/hf before huggingface_hub loads.
from vr180conv import edgematte, geometry, matting, measure, video_matting


def main(argv: list[str] | None = None) -> int:
    from huggingface_hub import snapshot_download

    for repo, revision in [(geometry.MODEL_REPO, geometry.MODEL_REVISION),
                           (matting.MODEL_REPO, matting.MODEL_REVISION)]:
        print(f"downloading {repo} @ {revision[:8]} ...")
        path = snapshot_download(repo_id=repo, revision=revision)
        print(f"  -> {path}")

    from huggingface_hub import hf_hub_download

    print(f"downloading {video_matting.MODEL_REPO} @ {video_matting.MODEL_REVISION[:8]} ...")
    path = hf_hub_download(video_matting.MODEL_REPO, video_matting.MODEL_FILE, revision=video_matting.MODEL_REVISION)
    print(f"  -> {path}")

    print(f"downloading {edgematte.MATTE_REPO} @ {edgematte.MATTE_REVISION[:8]} ...")
    path = snapshot_download(repo_id=edgematte.MATTE_REPO, revision=edgematte.MATTE_REVISION)
    print(f"  -> {path}")
    if edgematte.INPAINT_PATH.exists():
        print(f"LaMa already present: {edgematte.INPAINT_PATH}")
    else:
        print(f"downloading LaMa (TorchScript, Apache-2.0) -> {edgematte.INPAINT_PATH}")
        edgematte.INPAINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        partial = edgematte.INPAINT_PATH.with_suffix(".part")
        urllib.request.urlretrieve(edgematte.INPAINT_URL, partial)
        partial.replace(edgematte.INPAINT_PATH)

    yunet = measure.YUNET_PATH
    if yunet.exists():
        print(f"face detector already present: {yunet}")
    else:
        print(f"downloading face detector -> {yunet}")
        yunet.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(measure.YUNET_URL, yunet)
    print("all models are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
