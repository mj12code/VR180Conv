"""Tell a still image from a video by its first bytes, then by its extension.

The extension alone is not trusted: a file saved as `.mp4` may hold a PNG, and
a phone may name a JPEG `.jpeg`, `.JPG` or nothing at all. The leading bytes
(the magic number) decide. The extension only decides when the bytes match no
format listed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

Kind = Literal["image", "video"]

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")
VIDEO_EXTS = (".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi")

HEAD_BYTES = 512
"""Enough for every signature below, including the second MPEG-TS sync byte."""

IMAGE_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"mif1", b"avif"}
"""ISO base media `ftyp` major brands that are still images (HEIF / AVIF).
Every other `ftyp` brand (isom, mp41, mp42, avc1, qt, M4V, 3gp*, ...) is a movie."""

QUICKTIME_BOXES = {b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}
"""Top-level boxes an old QuickTime file may start with instead of `ftyp`."""


def magic_kind(head: bytes) -> Kind | None:
    """Image or video from the leading bytes, or None when no signature matches."""
    if head.startswith(b"\xff\xd8\xff"):
        return "image"  # JPEG
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image"
    if head.startswith(b"BM") and len(head) >= 14:
        return "image"  # BMP
    if head.startswith((b"II*\x00", b"MM\x00*")):
        return "image"  # TIFF
    if head.startswith(b"RIFF") and len(head) >= 12:
        if head[8:12] == b"WEBP":
            return "image"
        if head[8:12] == b"AVI ":
            return "video"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "image" if head[8:12] in IMAGE_BRANDS else "video"
    if len(head) >= 8 and head[4:8] in QUICKTIME_BOXES:
        return "video"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video"  # Matroska / WebM
    if head.startswith(b"\x00\x00\x01\xba"):
        return "video"  # MPEG program stream
    if len(head) > 188 and head[0] == 0x47 and head[188] == 0x47:
        return "video"  # MPEG transport stream
    if head.startswith(b"FLV\x01"):
        return "video"
    if head.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11"):
        return "video"  # ASF / WMV
    return None


def extension_kind(path: str | Path) -> Kind | None:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTS:
        return "image"
    if suffix in VIDEO_EXTS:
        return "video"
    return None


def media_kind(path: str | Path) -> Kind | None:
    """"image", "video", or None when the file is neither or cannot be read."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(HEAD_BYTES)
    except OSError:
        return None
    if not head:
        return None
    return magic_kind(head) or extension_kind(path)
