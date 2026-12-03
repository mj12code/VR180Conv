"""The language of the figures in docs/: docs/images/ja for Japanese, docs/images/en for English."""

from __future__ import annotations

from pathlib import Path

LANGS = ("ja", "en")

_JP_FONTS = (
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
)


def images_dir(root: Path, lang: str) -> Path:
    return root / "docs" / "images" / lang


def use_font(plt, lang: str) -> None:
    """Pick the font of `lang`. English keeps matplotlib's own font, which has the
    circled digits, the arrows and the minus sign the figures use."""
    from matplotlib import font_manager

    if lang == "ja":
        for path in _JP_FONTS:
            if Path(path).exists():
                font_manager.fontManager.addfont(path)
                plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
                break
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


def languages(choice: str) -> tuple[str, ...]:
    return LANGS if choice == "all" else (choice,)
