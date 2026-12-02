"""Texts of the GUI in English and Japanese.

The GUI is built in English. When the browser asks for Japanese (`Accept-Language: ja...`)
the page replaces its texts with the Japanese ones on load, and the messages the
handlers write afterwards use the same language. Any other language gets English.
"""

from __future__ import annotations

DEFAULT_LANG = "en"
LANGS = ("en", "ja")

# A value that is a dict is a list of choices: internal key -> shown label.
STRINGS: dict[str, dict[str, object]] = {
    "en": {
        "title": (
            "# VR180Conv\n"
            "Turns the person in a photo into a life-size 3D figure with AI (MoGe-3), renders what each eye sees, "
            "and writes a side-by-side VR180 JPEG (`*{suffix}.jpg`) for the Quest 3. "
            "The depth estimated for the face is kept. The background is removed. Device: {device}"
        ),
        "source": "Input (image or video; any size and aspect ratio)",
        "preview": "Input preview (first frame for a video)",
        "acc_place": "Placement (distance, angles, size)",
        "distance": "Distance (m, to the nearest point)",
        "distance_info": (
            "Puts the nearest point of the photo at this distance along its ray. "
            "Closer means bigger and a stronger left-right shift."
        ),
        "lat": "Vertical angle (deg, throat height; negative is below eye level)",
        "lat_info": (
            "Defaults to the throat. 0 is eye level. If the feet run off the bottom of the photo, "
            "it rises automatically until the subject fits."
        ),
        "lon": "Horizontal angle (deg)",
        "scale": "Size (life-size = 1)",
        "scale_info": "1 is the real size seen from the chosen distance.",
        "rematch": "Reset to the automatic placement",
        "acc_output": "Output (resolution, background, quality)",
        "output": "Output resolution",
        "output_info": (
            "At 4320x2160 the subject has about as many pixels as the input image. "
            "The angle you see in the headset does not depend on the resolution."
        ),
        "background": "Background color",
        "background_info": (
            "With green, the passthrough (chroma key) of DeoVR, SKYBOX and Finally can overlay only the person on your room."
        ),
        "background_choices": {
            "slate": "Calm blue-gray (easy to tell black hair and clothes apart)",
            "black": "Black",
            "green": "Green (for chroma key; make it transparent in the player's passthrough)",
            "custom": "Custom color",
        },
        "bg_color": 'Background color for "Custom color"',
        "quality": "JPEG quality (photos only)",
        "acc_depth": "Depth and eye distance",
        "relief": "Depth strength (1 = estimated real depth, 0 = flat)",
        "relief_info": "Lower it when the depth estimate is wrong and the front-to-back differences are too large.",
        "ipd": "Eye distance (mm)",
        "ipd_info": (
            "Set it to the IPD of your Quest 3. If it differs, the whole person looks too big or too small."
        ),
        "acc_video": "Video settings",
        "per_shot": "Measure the placement for each shot",
        "per_shot_info": (
            "When off, the placement of the first shot is used for every shot. "
            "The distance, angle and size sliders are applied to the video only when you moved them."
        ),
        "shake": "Camera shake",
        "shake_info": (
            "Removing only the shake keeps the direction changes of pans and follow shots. "
            "It is measured from the background, so it does not work on a video that hardly shows any background."
        ),
        "shake_choices": {
            "shake": "Remove the shake only",
            "off": "Keep it",
            "full": "Lock the direction",
        },
        "run": "Convert",
        "video": "Export video",
        "sbs": "VR180 side by side (left eye | right eye)",
        "download": "Download VR180",
        "anaglyph": "Anaglyph (preview for red-cyan glasses)",
        "depth": "Depth (brighter is closer)",
        "shade": "Depth (smooth shading)",
        # Messages written while converting.
        "sizing_none": "no face was found, so the estimated dimensions are kept",
        "sizing_scaled": "scaled the estimated dimensions by {factor:.2f} to match the size of an adult face",
        "sizing_doubtful": " (the eye distance and the eye-to-mouth length disagree, so check the output)",
        "info_input": "- Input (after shrinking for analysis): {w}x{h} / output: {ow}x{oh}",
        "info_fov": "- Field of view of the camera that took the photo: {hfov:.0f}° wide x {vfov:.0f}° high",
        "info_size": "- Dimensions: {sizing}",
        "info_distance": (
            "- Estimated shooting distance: about {distance:.1f} m to the head "
            "(subject range {near:.1f}-{far:.1f} m) / height of the body in the photo: about {height:.2f} m"
        ),
        "info_view": "- As seen: {head:.2f} m to the head, the head spans about {size:.0f}°",
        "info_status": "- Distance and angle: {status}",
        "info_file": "- VR180: `{path}`",
        "status_none": "The extent of the body could not be found, so the defaults are used.",
        "status_blob": "There is no face, so the middle of the foreground is put at eye level.",
        "status_manual": "Adjusted by hand. \"Reset to the automatic placement\" returns to the calculated values.",
        "status_auto": (
            "The nearest point is at the chosen distance, opened until it is life-size at that distance. "
            "The default vertical angle is the throat."
        ),
        "need_input": "Drop in an image or a video.",
        "blank": "There is no foreground, so the frame is only the background color.\n\n- VR180: `{path}`",
        "not_media": "This file is neither an image nor a video. Supported: {exts}",
        "video_unreadable": "Could not read the video. {error}",
        "pick_video": "Choose a video.",
        "frames": "{done} / {total} frames",
        "video_failed": "Could not export the video. {error}",
        "video_done": "Exported the video.\n\n- VR180: `{path}`",
        "list_sep": ", ",
    },
    "ja": {
        "title": (
            "# VR180Conv\n"
            "写真の人物を AI（MoGe-3）で実寸の 3D にして、左右の目から見た画像を作り、Quest 3 で見られる"
            " サイドバイサイドの VR180 JPEG（`*{suffix}.jpg`）を出力します。"
            " 顔の推定した奥行きも残して描きます。背景は消えます。"
            " 実行デバイス: {device}"
        ),
        "source": "入力（画像または動画。サイズ・縦横比は自由）",
        "preview": "入力のプレビュー（動画は最初のフレーム）",
        "acc_place": "配置（距離・角度・大きさ）",
        "distance": "距離（m、最も近い点まで）",
        "distance_info": "写真でいちばん手前の点を、その光線上でこの距離に置きます。近いほど大きくなり、左右のずれも強くなります。",
        "lat": "上下の角度（度、喉の高さ。マイナスで目線より下）",
        "lat_info": "既定は喉の位置です。0 で目の高さ。足が下にはみ出す写真では、収まるところまで自動で上がります。",
        "lon": "左右の角度（度）",
        "scale": "大きさ（等身大 = 1）",
        "scale_info": "1 が、選んだ距離で見た実寸です。",
        "rematch": "自動の配置に戻す",
        "acc_output": "出力（解像度・背景・画質）",
        "output": "出力解像度",
        "output_info": "4320x2160 だと、人物のピクセル数が入力画像に近くなります。ヘッドセットで見える角度は解像度では変わりません。",
        "background": "背景の色",
        "background_info": "緑にすると、DeoVR・SKYBOX・Finally のパススルー（クロマキー）で人物だけを部屋に重ねられます。",
        "background_choices": {
            "slate": "落ち着いた青灰色（黒い髪や服が見分けやすい）",
            "black": "黒",
            "green": "緑（クロマキー用。プレーヤーのパススルーで透明にする）",
            "custom": "好きな色",
        },
        "bg_color": "「好きな色」のときの背景色",
        "quality": "JPEG 品質（静止画のみ）",
        "acc_depth": "立体感と目の間隔",
        "relief": "立体感（1 = 推定した実寸の奥行き、0 = 平ら）",
        "relief_info": "奥行きの推定が誤って前後の差が大きすぎるときに下げます。",
        "ipd": "目の間隔（mm）",
        "ipd_info": "Quest 3 の IPD 設定と同じ値にします。違うと、人物全体が大きく・小さくずれて見えます。",
        "acc_video": "動画の設定",
        "per_shot": "ショットごとに配置を測る",
        "per_shot_info": (
            "外すと、最初のショットの配置をすべてのショットに使います。"
            "距離・角度・大きさのスライダは、動かしたときだけ動画にも使います。"
        ),
        "shake": "カメラの揺れ",
        "shake_info": (
            "揺れだけ取ると、パンや追い撮りの向きの変化は残ります。"
            "背景から測るので、背景がほとんど見えない動画では効きません。"
        ),
        "shake_choices": {
            "shake": "揺れだけ取る",
            "off": "取らない",
            "full": "向きを固定する",
        },
        "run": "変換",
        "video": "動画を書き出す",
        "sbs": "VR180 サイドバイサイド（左目 | 右目）",
        "download": "VR180 をダウンロード",
        "anaglyph": "アナグリフ（赤青メガネ用プレビュー）",
        "depth": "奥行き（明るいほど近い）",
        "shade": "奥行き（スムーズシェード）",
        "sizing_none": "顔が見つからないので、推定した寸法のまま",
        "sizing_scaled": "顔の大きさを大人の寸法に合わせて、推定した寸法を {factor:.2f} 倍",
        "sizing_doubtful": "（目の間隔と目–口の長さが食い違うので、出力を確認してください）",
        "info_input": "- 入力（解析用に縮小後）: {w}x{h} / 出力: {ow}x{oh}",
        "info_fov": "- 写真を撮ったカメラの画角: 横 {hfov:.0f}° x 縦 {vfov:.0f}°",
        "info_size": "- 寸法: {sizing}",
        "info_distance": (
            "- 推定した撮影距離: 頭まで約 {distance:.1f} m"
            "（被写体の範囲 {near:.1f}〜{far:.1f} m）/ 写っている体の高さ 約 {height:.2f} m"
        ),
        "info_view": "- 見え方: 頭まで {head:.2f} m、頭の大きさ 約 {size:.0f}°",
        "info_status": "- 距離と角度: {status}",
        "info_file": "- VR180: `{path}`",
        "status_none": "体の範囲が取れなかったため、既定値を使っています。",
        "status_blob": "顔が無いので、前景の中央を目の高さに置いています。",
        "status_manual": "手動で調整中です。「自動の配置に戻す」で計算し直した値に戻せます。",
        "status_auto": "いちばん近い点を選んだ距離に置き、その距離で等身大になるまで開いています。上下の角度の既定は喉の位置です。",
        "need_input": "画像か動画を入れてください。",
        "blank": "前景が無いので、背景色だけにしました。\n\n- VR180: `{path}`",
        "not_media": "画像でも動画でもないファイルです。対応: {exts}",
        "video_unreadable": "動画を読めませんでした。{error}",
        "pick_video": "動画を選んでください。",
        "frames": "{done} / {total} フレーム",
        "video_failed": "動画を書き出せませんでした。{error}",
        "video_done": "動画を書き出しました。\n\n- VR180: `{path}`",
        "list_sep": "、",
    },
}


def lang_of(request) -> str:
    """The language for a request: Japanese if the browser prefers it, English otherwise.

    `request` is a `gradio.Request` (or anything with `headers`); `None` gives English."""
    header = ""
    headers = getattr(request, "headers", None)
    if headers is not None:
        try:
            header = headers.get("accept-language", "") or ""
        except AttributeError:
            header = ""
    return pick_lang(header)


def pick_lang(accept_language: str) -> str:
    """`ja` when the first language in an `Accept-Language` value is Japanese, else `en`."""
    first = accept_language.split(",")[0].split(";")[0].strip().lower()
    return "ja" if first == "ja" or first.startswith("ja-") else DEFAULT_LANG


def t(key: str, lang: str = DEFAULT_LANG, **fmt):
    """The text of `key` in `lang` (English if the language or key is missing), formatted with `fmt`.

    A choices entry comes back as the dict itself."""
    table = STRINGS.get(lang) or STRINGS[DEFAULT_LANG]
    text = table.get(key, STRINGS[DEFAULT_LANG][key])
    if isinstance(text, str) and fmt:
        return text.format(**fmt)
    return text


def choices(key: str, lang: str = DEFAULT_LANG) -> list[tuple[str, str]]:
    """`(label, value)` pairs for a Radio or Dropdown; the value is the same in every language."""
    return [(label, value) for value, label in t(key, lang).items()]
