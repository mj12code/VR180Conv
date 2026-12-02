"""Image or video from the file's leading bytes. No models required."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vr180conv.media import extension_kind, magic_kind, media_kind


@pytest.mark.parametrize(
    ("head", "kind"),
    [
        (b"\xff\xd8\xff\xe0" + bytes(16), "image"),
        (b"\x89PNG\r\n\x1a\n" + bytes(16), "image"),
        (b"GIF89a" + bytes(16), "image"),
        (b"BM" + bytes(20), "image"),
        (b"II*\x00" + bytes(16), "image"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image"),
        (b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00", "image"),
        (b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00", "image"),
        (b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00", "video"),
        (b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00", "video"),
        (b"\x00\x00\x00\x08wide\x00\x00\x00\x00", "video"),
        (b"\x1a\x45\xdf\xa3" + bytes(16), "video"),
        (b"RIFF\x00\x00\x00\x00AVI LIST", "video"),
        (b"\x47" + bytes(187) + b"\x47" + bytes(10), "video"),
        (b"hello, this is text", None),
    ],
)
def test_magic_numbers(head, kind):
    assert magic_kind(head) == kind


def test_extension_is_only_a_fallback(tmp_path: Path):
    png_named_mp4 = tmp_path / "clip.mp4"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(png_named_mp4, format="PNG")
    assert extension_kind(png_named_mp4) == "video"
    assert media_kind(png_named_mp4) == "image"

    mp4_named_jpg = tmp_path / "photo.jpg"
    mp4_named_jpg.write_bytes(b"\x00\x00\x00\x20ftypisom" + bytes(24))
    assert media_kind(mp4_named_jpg) == "video"

    unknown_bytes = tmp_path / "raw.mov"
    unknown_bytes.write_bytes(b"\x00\x01\x02\x03" * 8)
    assert media_kind(unknown_bytes) == "video"

    neither = tmp_path / "notes.txt"
    neither.write_text("not media")
    assert media_kind(neither) is None
    assert media_kind(tmp_path / "missing.png") is None
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    assert media_kind(empty) is None
