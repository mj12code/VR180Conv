import string
from types import SimpleNamespace

from vr180conv import i18n


def _fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_both_languages_have_the_same_keys_and_placeholders():
    en, ja = i18n.STRINGS["en"], i18n.STRINGS["ja"]
    assert set(en) == set(ja)
    for key in en:
        if isinstance(en[key], dict):
            assert set(en[key]) == set(ja[key]), key
        else:
            assert _fields(en[key]) == _fields(ja[key]), key


def test_the_browser_language_picks_japanese_only_for_japanese():
    assert i18n.pick_lang("ja,en-US;q=0.9") == "ja"
    assert i18n.pick_lang("ja-JP") == "ja"
    assert i18n.pick_lang("en-US,ja;q=0.5") == "en"
    assert i18n.pick_lang("de") == "en"
    assert i18n.pick_lang("") == "en"
    assert i18n.lang_of(None) == "en"
    assert i18n.lang_of(SimpleNamespace(headers={"accept-language": "ja"})) == "ja"
    assert i18n.lang_of(SimpleNamespace(headers={})) == "en"


def test_text_falls_back_to_english_and_choices_keep_their_values():
    assert i18n.t("run", "ja") != i18n.t("run", "en")
    assert i18n.t("run", "fr") == i18n.t("run", "en")
    assert i18n.t("frames", "en", done=3, total=9) == "3 / 9 frames"
    for key in ("background_choices", "shake_choices"):
        assert [value for _, value in i18n.choices(key, "en")] == [value for _, value in i18n.choices(key, "ja")]
