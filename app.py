"""Gradio UI: flat photo -> side-by-side VR180 image of its subject for Meta Quest."""

from __future__ import annotations

import re
from pathlib import Path

# Must come before gradio: importing it loads huggingface_hub, which fixes the cache folder from HF_HOME
# at import time. vr180conv points HF_HOME at models/hf, so import it first.
import vr180conv  # noqa: F401  isort: skip

import gradio as gr
from PIL import Image

from vr180conv import export, geometry, media, render
from vr180conv.i18n import DEFAULT_LANG, choices, lang_of, t
from vr180conv.framing import Placement, blank_sbs, place_subject
from vr180conv.pipeline import (
    BACKGROUNDS,
    DEFAULT_OUTPUT,
    IPD_M,
    IPD_RANGE_MM,
    OUTPUT_SIZES,
    ConvertParams,
    convert,
    load_image,
    prepare,
)
from vr180conv.scene import build_subject
from vr180conv.media import media_kind
from vr180conv.video import convert_video, first_frame

OUTPUT_DIR = Path(__file__).parent / "outputs"
DISTANCE_RANGE = (0.2, 1.0)
DISTANCE_STEP = 0.001
LAT_RANGE = (-40.0, 40.0)
LAT_STEP = 0.1
TOLERANCE = 1e-4
"""Slider values closer than this to the automatic ones count as unchanged."""


def _info_markdown(info: dict, out_path: Path, status: str, lang: str = DEFAULT_LANG) -> str:
    w, h = info["input_size"]
    ow, oh = info["output_size"]
    hfov, vfov = info["photo_fov"]
    near, far = info["depth_range_m"]
    factor = info.get("face_scale")
    if factor is None:
        sizing = t("sizing_none", lang)
    else:
        sizing = t("sizing_scaled", lang, factor=factor)
        if info.get("face_scale_doubtful"):
            sizing += t("sizing_doubtful", lang)
    return "\n".join([
        t("info_input", lang, w=w, h=h, ow=ow, oh=oh),
        t("info_fov", lang, hfov=hfov, vfov=vfov),
        t("info_size", lang, sizing=sizing),
        t("info_distance", lang, distance=info["subject_distance_m"], near=near, far=far,
          height=info["subject_height_m"]),
        t("info_view", lang, head=info["head_distance_m"], size=info["head_size_deg"]),
        t("info_status", lang, status=status),
        t("info_file", lang, path=out_path),
    ])


def _background(key: str, custom: str | None) -> tuple[int, int, int]:
    """The background color for a dropdown key ("slate", "black", "green" or "custom")."""
    if key != "custom":
        return BACKGROUNDS[key]
    if custom and custom.startswith("#") and len(custom) >= 7:
        return tuple(int(custom[i:i + 2], 16) for i in (1, 3, 5))
    nums = re.findall(r"[\d.]+", custom or "")
    return tuple(min(255, round(float(n))) for n in nums[:3]) if len(nums) >= 3 else BACKGROUNDS["slate"]


def _snap(value: float, step: float, lo: float, hi: float) -> float:
    """Round to the slider grid and keep it inside the slider range."""
    return min(hi, max(lo, round(round(value / step) * step, 6)))


SCALE_RANGE = (0.05, 2.0)
SCALE_STEP = 0.01
LON_RANGE = (-45.0, 45.0)
LON_STEP = 0.1


def _auto_values(analysis) -> dict | None:
    """Nearest point at 60 cm. A face aims the throat; anything else aims its centre."""
    if analysis is None:
        return None
    if analysis.subject is None:
        analysis.subject = build_subject(analysis.image, analysis.alpha, analysis.geometry)
    placed = place_subject(analysis.subject)
    lat = render.throat_latitude(analysis.subject, placed.gain, placed.origin) if placed.kind == "face" else 0.0
    return {
        "distance": _snap(render.NEAR_BODY_M, DISTANCE_STEP, *DISTANCE_RANGE),
        "lat": _snap(lat, LAT_STEP, *LAT_RANGE),
        "lon": _snap(placed.lon, LON_STEP, *LON_RANGE),
        "scale": _snap(placed.scale, SCALE_STEP, *SCALE_RANGE),
        "gain": placed.gain,
        "origin": placed.origin,
        "approach": placed.approach,
        "photo_near": placed.photo_near,
        "head_distance": placed.distance,
        "head_lat": placed.lat,
        "kind": placed.kind,
    }


def _placement(subject, near: float, throat: float):
    """Head or blob pose when the nearest point is at `near` and the aim point is at `throat`."""
    placed = place_subject(subject, near_m=near, aim_deg=throat)
    return (
        placed.distance, placed.lat, placed.lon, placed.scale,
        placed.gain, placed.origin, placed.approach, placed.photo_near,
    )


def _follow(value: float, driven: float | None, posed: float, step: float, bounds: tuple[float, float]) -> tuple[float, float]:
    """Use the posed value until the slider leaves the last value this set."""
    posed = _snap(posed, step, *bounds)
    if driven is None or abs(float(value) - driven) <= TOLERANCE:
        return posed, posed
    return float(value), driven


def _differs(distance: float, lat: float, lon: float, scale: float, auto: dict | None) -> bool:
    if auto is None:
        return False
    return any(
        abs(value - auto[key]) > TOLERANCE
        for value, key in ((distance, "distance"), (lat, "lat"), (lon, "lon"), (scale, "scale"))
    )


def _status(distance: float, lat: float, lon: float, scale: float, auto: dict | None, lang: str = DEFAULT_LANG) -> str:
    if auto is None:
        return t("status_none", lang)
    if not _differs(distance, lat, lon, scale, auto) and auto.get("kind") == "blob":
        return t("status_blob", lang)
    if _differs(distance, lat, lon, scale, auto):
        return t("status_manual", lang)
    return t("status_auto", lang)


def _controls(output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality):
    """The slider values that decide whether a new conversion is needed."""
    return (
        str(output),
        float(distance),
        float(lat),
        float(lon),
        float(scale),
        float(relief),
        float(ipd),
        str(background),
        "" if bg_color is None else str(bg_color),
        int(round(float(quality))),
    )


def _same_controls(saved, current) -> bool:
    if not isinstance(saved, tuple) or len(saved) != len(current):
        return False
    for old, new in zip(saved, current):
        if isinstance(old, float) or isinstance(new, float):
            if abs(float(old) - float(new)) > TOLERANCE:
                return False
        elif old != new:
            return False
    return True


def _hold(cache):
    """Leave every output as it is. A click that did not change a value uses this."""
    held = gr.update()
    return (
        held, held, held, held, held, held, cache,
        held, held, held, held, held,
    )


def run(path, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang=DEFAULT_LANG,
        force=False):
    """Convert the photo. A new photo (or `force`) is matched to the reference first and
    the distance and lat sliders are set to the matched values. `lang` is the language of the messages."""
    if not path:
        return (
            None, None, None, None, None, t("need_input", lang), cache,
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(interactive=False),
        )

    new_photo = not cache or cache.get("path") != path
    if (
        not new_photo
        and not force
        and _same_controls(
            cache.get("controls"),
            _controls(output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality),
        )
    ):
        return _hold(cache)
    if new_photo:
        cache = {"path": path, "analysis": prepare(load_image(path))}
    if cache.get("analysis") is None:
        return _blank_photo(path, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang)
    if new_photo or force:
        auto = _auto_values(cache["analysis"])
        cache = {**cache, "auto": auto}
        if auto:
            distance, lat, lon, scale = auto["distance"], auto["lat"], auto["lon"], auto["scale"]
        else:
            distance, lat = render.NEAR_BODY_M, 0.0
        slider_updates = (
            gr.update(value=distance), gr.update(value=lat), gr.update(value=lon), gr.update(value=scale),
        )
    else:
        slider_updates = gr.update(), gr.update(), gr.update(), gr.update()
    auto = cache.get("auto")
    subject = cache["analysis"].subject
    photo_near = 0.0
    head_distance, head_lat = float(distance), float(lat)
    gain = (auto or {}).get("gain", 1.0)
    origin = (auto or {}).get("origin", 0.0)
    approach = (auto or {}).get("approach", 0.0)
    if new_photo or force:
        cache["driven_lon"] = lon
        cache["driven_scale"] = scale
    if subject is not None:
        head_distance, head_lat, posed_lon, posed_scale, gain, origin, approach, photo_near = _placement(
            subject, distance, lat,
        )
        lon, cache["driven_lon"] = _follow(lon, cache.get("driven_lon"), posed_lon, LON_STEP, LON_RANGE)
        scale, cache["driven_scale"] = _follow(scale, cache.get("driven_scale"), posed_scale, SCALE_STEP, SCALE_RANGE)
        slider_updates = (
            slider_updates[0], slider_updates[1], gr.update(value=lon), gr.update(value=scale),
        )
    cache = {
        **cache,
        "controls": _controls(output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality),
        "placed": Placement(
            head_distance, head_lat, float(lon), float(scale), gain, origin, approach, photo_near,
            float(distance), (auto or {}).get("kind", "face"),
        ),
    }

    params = ConvertParams(
        output=output, distance=head_distance, lat=head_lat, lon=lon, scale=scale, relief=relief, ipd_mm=float(ipd),
        gain=gain, origin=origin, approach=approach, near=float(distance), photo_near=photo_near,
        background=_background(background, bg_color), jpeg_quality=int(quality),
    )
    result = convert(cache["analysis"], params)
    out_path = export.save_jpeg(result.sbs, export.output_path(path, OUTPUT_DIR), params.jpeg_quality)
    subject = cache["analysis"].subject
    info = _info_markdown(result.info, out_path, _status(distance, lat, lon, scale, auto, lang), lang)
    rematch = gr.update(interactive=_differs(distance, lat, lon, scale, auto))
    depth = result.depth_preview()
    shade = render.depth_shade(subject, params.background)
    return (
        depth, shade, result.sbs, result.anaglyph(params.background), str(out_path), info, cache,
        *slider_updates, rematch,
    )


def _blank_photo(path, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache,
                 lang=DEFAULT_LANG):
    """A frame with no foreground is the chosen background and nothing else."""
    color = _background(background, bg_color)
    eye = OUTPUT_SIZES[output]
    image = blank_sbs(eye, color)
    out_path = export.save_jpeg(image, export.output_path(path, OUTPUT_DIR), int(round(float(quality))))
    cache = {
        **(cache or {}),
        "path": path,
        "analysis": None,
        "auto": None,
        "placed": None,
        "controls": _controls(output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality),
    }
    info = t("blank", lang, path=out_path)
    return (
        image, image, image, image, str(out_path), info, cache,
        gr.update(), gr.update(), gr.update(), gr.update(), gr.update(interactive=False),
    )


def _still_of(path, lang=DEFAULT_LANG) -> tuple[str | None, str | None]:
    """The still to preview for a dropped file and an error, if any.

    An image is its own still. A video gives its first frame, saved next to the
    outputs so the still conversion can read it like a photo."""
    kind = media_kind(path)
    if kind == "image":
        return str(path), None
    if kind != "video":
        exts = t("list_sep", lang).join(media.IMAGE_EXTS + media.VIDEO_EXTS)
        return None, t("not_media", lang, exts=exts)
    try:
        rgb = first_frame(path)
    except Exception as exc:
        return None, t("video_unreadable", lang, error=exc)
    folder = OUTPUT_DIR / ".preview"
    folder.mkdir(parents=True, exist_ok=True)
    frame_path = folder / f"{Path(path).stem}.png"
    Image.fromarray(rgb).save(frame_path)
    return str(frame_path), None


def open_input(path, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache,
               lang=DEFAULT_LANG):
    """Sort the dropped file into image or video and run the still preview on it.

    Returns the usual outputs, then the still path, the input preview, and the video
    settings section, opened for a video that could be read and closed otherwise."""
    args = (output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang)
    if not path:
        return (*run(None, *args), None, gr.update(value=None, visible=False), gr.update(open=False))
    still, error = _still_of(path, lang)
    result = run(still, *args)
    if error:
        result = (*result[:5], error, *result[6:])
    video = _button_states(still, path)[1]
    return (*result, still, gr.update(value=still, visible=still is not None), gr.update(open=video))


SHAKE_KEYS = ("shake", "off", "full")
"""The values of the camera-shake radio (`stabilize.MODES`); their labels are `shake_choices` in `i18n`."""


def export_video(
    video_path, per_shot, shake, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache,
    lang=DEFAULT_LANG, progress=gr.Progress(),
):
    """Write the whole clip, placing each shot on its own.

    The distance slider is always the nearest point. The angle and size
    sliders are passed on only when they were moved away from the automatic
    values of the preview; otherwise every shot finds its own."""
    if not video_path or media_kind(video_path) != "video":
        failed = run(None, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang)
        return (*failed[:5], t("pick_video", lang), *failed[6:])
    out = OUTPUT_DIR / f"{Path(video_path).stem}{export.VR180_SUFFIX}.mp4"
    auto = cache.get("auto") if isinstance(cache, dict) else None

    def edited(value, key):
        if not auto:
            return None
        return float(value) if abs(float(value) - auto[key]) > TOLERANCE else None

    params = ConvertParams(
        output=output, relief=float(relief), ipd_mm=float(ipd), background=_background(background, bg_color),
        near=float(distance),
    )
    try:
        convert_video(
            video_path, out, params, near=float(distance), aim=edited(lat, "lat"), lon=edited(lon, "lon"),
            scale=edited(scale, "scale"), lock_placement=not per_shot, stabilize=shake if shake in SHAKE_KEYS else "shake",
            progress=lambda done, total: progress(done / max(total, 1), desc=t("frames", lang, done=done, total=total)),
        )
    except Exception as exc:
        return (
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
            t("video_failed", lang, error=exc), cache,
            gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
        )
    info = t("video_done", lang, path=out)
    return (
        gr.update(), gr.update(), gr.update(), gr.update(), str(out), info, cache,
        gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
    )


def rematch(*args):
    """Set distance and lat back to the automatically matched values and convert again."""
    return run(*args, force=True)  # the last of `args` is the language


# Output size, the five placement sliders, relief, IPD, background, custom color,
# JPEG quality, convert, the input file, the per-shot checkbox, the shake choice, the video
# button, and rematch. The last one is the rematch button.
CONTROL_COUNT = 16


def lock_inputs():
    """Disable every control that would start or change a conversion."""
    return tuple(gr.update(interactive=False) for _ in range(CONTROL_COUNT))


def _rematch_on(distance, lat, lon, scale, cache) -> bool:
    auto = cache.get("auto") if isinstance(cache, dict) else None
    try:
        return _differs(float(distance), float(lat), float(lon), float(scale), auto)
    except (TypeError, ValueError):
        return False


def _button_states(still, source) -> tuple[bool, bool]:
    """Convert needs a still to convert; Export video needs that still to come from a video."""
    has_still = bool(still)
    return has_still, has_still and bool(source) and media_kind(source) == "video"


def unlock_inputs(distance, lat, lon, scale, cache, still=None, source=None):
    """Enable the controls again, in the order of `busy`. The two convert buttons stay
    off until there is an input they can use, and rematch stays off unless the
    placement was edited."""
    on = gr.update(interactive=True)
    convert_on, video_on = _button_states(still, source)
    return (
        # output size, distance, lat, lon, scale, relief, IPD, background, custom color, JPEG quality
        *(on,) * 10,
        gr.update(interactive=convert_on),  # Convert
        on, on, on,  # the input file, the per-shot checkbox, the shake choice
        gr.update(interactive=video_on),  # Export video
        gr.update(interactive=_rematch_on(distance, lat, lon, scale, cache)),
    )


def clear_input():
    """The input box was emptied: drop the still and its preview, close the video
    settings, and turn both buttons off."""
    off = gr.update(interactive=False)
    return None, gr.update(value=None, visible=False), gr.update(open=False), off, off


def build_ui() -> gr.Blocks:
    """The page is built in English. On load, a browser that prefers Japanese gets the Japanese texts
    (`localize`), and every handler writes its messages in that language (the `lang` state)."""
    translated: list[tuple[object, dict[str, str], dict]] = []

    def make(widget, *args, i18n: dict[str, str] | None = None, fmt: dict | None = None, **kwargs):
        """Create `widget` with English texts and remember which keys give its texts in other languages.

        `i18n` maps a property (label, info, value, choices) to a key of `vr180conv.i18n.STRINGS`."""
        spec = i18n or {}
        for prop, key in spec.items():
            kwargs[prop] = choices(key) if prop == "choices" else t(key, DEFAULT_LANG, **(fmt or {}))
        component = widget(*args, **kwargs)
        translated.append((component, spec, fmt or {}))
        return component

    with gr.Blocks(title="VR180Conv") as demo:
        make(
            gr.Markdown, i18n={"value": "title"},
            fmt={"suffix": export.VR180_SUFFIX, "device": geometry.device_name()},
        )
        cache = gr.State(None)
        still = gr.State(None)  # The photo, or the video's first frame, that the still conversion reads.
        lang = gr.State(DEFAULT_LANG)
        with gr.Row():
            with gr.Column(scale=1):
                source = make(
                    gr.File,
                    file_types=list(media.IMAGE_EXTS + media.VIDEO_EXTS),
                    type="filepath",
                    elem_id="input-file",
                    i18n={"label": "source"},
                )
                preview = make(
                    gr.Image, type="filepath", interactive=False, visible=False, i18n={"label": "preview"},
                )
                # Sections in the order they are used: where the subject stands, what is written,
                # the rarely changed depth settings, then the video-only settings next to the buttons.
                with make(gr.Accordion, open=True, i18n={"label": "acc_place"}):
                    distance = make(
                        gr.Slider,
                        *DISTANCE_RANGE, value=render.NEAR_BODY_M, step=DISTANCE_STEP,
                        i18n={"label": "distance", "info": "distance_info"},
                    )
                    lat = make(
                        gr.Slider, *LAT_RANGE, value=0.0, step=LAT_STEP,
                        i18n={"label": "lat", "info": "lat_info"},
                    )
                    lon = make(gr.Slider, *LON_RANGE, value=0.0, step=LON_STEP, i18n={"label": "lon"})
                    scale = make(
                        gr.Slider, *SCALE_RANGE, value=1.0, step=SCALE_STEP,
                        i18n={"label": "scale", "info": "scale_info"},
                    )
                    rematch_btn = make(
                        gr.Button, variant="secondary", interactive=False, i18n={"value": "rematch"},
                    )
                with make(gr.Accordion, open=True, i18n={"label": "acc_output"}):
                    output = make(
                        gr.Radio, list(OUTPUT_SIZES), value=DEFAULT_OUTPUT,
                        i18n={"label": "output", "info": "output_info"},
                    )
                    with gr.Group(elem_classes=["bg-block"]):
                        background = make(
                            gr.Dropdown, value="slate",
                            i18n={"label": "background", "info": "background_info", "choices": "background_choices"},
                        )
                        bg_color = make(gr.ColorPicker, value="#5A6B7D", i18n={"label": "bg_color"})
                    quality = make(gr.Slider, 70, 100, value=100, step=1, i18n={"label": "quality"})
                with make(gr.Accordion, open=False, i18n={"label": "acc_depth"}):
                    relief = make(
                        gr.Slider, 0.0, 1.5, value=1.0, step=0.05,
                        i18n={"label": "relief", "info": "relief_info"},
                    )
                    ipd = make(
                        gr.Slider, *IPD_RANGE_MM, value=IPD_M * 1000.0, step=0.5,
                        i18n={"label": "ipd", "info": "ipd_info"},
                    )
                # Closed like the depth section; a video opens it and a photo closes it again.
                with make(gr.Accordion, open=False, i18n={"label": "acc_video"}) as video_settings:
                    per_shot = make(gr.Checkbox, value=True, i18n={"label": "per_shot", "info": "per_shot_info"})
                    shake = make(
                        gr.Radio, value=SHAKE_KEYS[0],
                        i18n={"label": "shake", "info": "shake_info", "choices": "shake_choices"},
                    )
                with gr.Row(elem_id="action-row"):
                    run_btn = make(
                        gr.Button, variant="primary", interactive=False, scale=1, min_width=0, i18n={"value": "run"},
                    )
                    video_btn = make(
                        gr.Button, variant="primary", interactive=False, scale=1, min_width=0, i18n={"value": "video"},
                    )
            with gr.Column(scale=2):
                info = gr.Markdown()
                sbs = make(gr.Image, type="numpy", format="jpeg", i18n={"label": "sbs"})
                file_out = make(gr.File, i18n={"label": "download"})
                anaglyph = make(gr.Image, type="numpy", i18n={"label": "anaglyph"})
                with gr.Row():
                    depth_view = make(gr.Image, type="numpy", i18n={"label": "depth"})
                    depth_shade = make(gr.Image, type="numpy", i18n={"label": "shade"})

        def localize(request: gr.Request):
            """Switch the texts to the browser's language. English is already on the page."""
            code = lang_of(request)
            if code == DEFAULT_LANG:
                return (code, *(gr.update() for _ in translated))
            updates = []
            for _component, spec, fmt in translated:
                update = {}
                for prop, key in spec.items():
                    update[prop] = choices(key, code) if prop == "choices" else t(key, code, **fmt)
                updates.append(gr.update(**update) if update else gr.update())
            return (code, *updates)

        demo.load(
            localize, None, [lang, *(component for component, _spec, _fmt in translated)], show_progress="hidden",
        )

        inputs = [still, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang]
        outputs = [
            depth_view, depth_shade, sbs, anaglyph, file_out, info, cache,
            distance, lat, lon, scale, rematch_btn,
        ]
        busy = [
            output, distance, lat, lon, scale, relief, ipd,
            background, bg_color, quality, run_btn, source, per_shot, shake, video_btn, rematch_btn,
        ]

        # The pictures show the hourglass and the elapsed time. The sliders only gray out,
        # the same way the depth section does; a slider that is also an output would otherwise grow a timer.
        progress_on = [depth_view, depth_shade, sbs, anaglyph, file_out, info]

        def while_converting(register, fn):
            """Disable the controls, convert, then enable them whether it worked or not."""
            started = register(
                lock_inputs, None, busy, trigger_mode="always_last", show_progress="hidden",
            )
            finished = started.then(
                fn, inputs, outputs, trigger_mode="always_last", show_progress_on=progress_on,
            )
            again = dict(
                fn=unlock_inputs,
                inputs=[distance, lat, lon, scale, cache, still, source],
                outputs=busy,
                show_progress="hidden",
            )
            finished.then(**again)
            finished.failure(**again)

        while_converting(run_btn.click, run)

        def chain(register, fn, fn_inputs, shown=None, extra=()):
            started = register(
                lock_inputs, None, busy, trigger_mode="always_last", show_progress="hidden",
            )
            finished = started.then(
                fn, fn_inputs, outputs + list(extra), trigger_mode="always_last",
                show_progress_on=progress_on if shown is None else shown,
            )
            again = dict(
                fn=unlock_inputs,
                inputs=[distance, lat, lon, scale, cache, still, source],
                outputs=busy,
                show_progress="hidden",
            )
            finished.then(**again)
            finished.failure(**again)

        # One drop box for both. The file's leading bytes decide whether it is a photo or a video.
        chain(
            source.upload, open_input,
            [source, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang],
            extra=[still, preview, video_settings],
        )
        source.clear(
            clear_input, None, [still, preview, video_settings, run_btn, video_btn], show_progress="hidden",
        )
        chain(
            video_btn.click, export_video,
            [source, per_shot, shake, output, distance, lat, lon, scale, relief, ipd, background, bg_color, quality, cache, lang],
            shown=[sbs],
        )
        # Output size and the sliders only change the values. Conversion waits for the Convert button.
        for control in (background, bg_color):
            while_converting(control.change, run)
        while_converting(rematch_btn.click, rematch)
    return demo


# Number arrows, right-click, and Enter only edit the field. Releasing a slider does not
# convert; that waits for the Convert button. Enter must not blur, or Gradio treats it as a commit.
SLIDER_CLICK_HEAD = """
<style>
.gr-group.bg-block {
  background: var(--block-background-fill) !important;
  border: var(--block-border-width) solid var(--border-color-primary) !important;
  border-radius: var(--block-radius) !important;
  padding: 10px 12px !important;
}
/* Gradio nests a second group with the same class. Only the outer one is a card. */
.gr-group.bg-block .gr-group,
.bg-block .styler,
.bg-block .form,
.bg-block .block {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
  border-radius: 0 !important;
}
/* The group sets --layout-gap to 1px. Use the same spacing as the column. */
.bg-block .styler { gap: var(--spacing-xxl) !important; }
/* Convert and Export video stay at the bottom of the window while the settings scroll.
   Gradio's container hides overflow, which makes it the sticky box's scroller and stops
   the bar from following the page. Clip clips the same way without being a scroller. */
.gradio-container { overflow: clip !important; }
#action-row {
  position: sticky;
  bottom: 0;
  z-index: 1000;
  background: var(--body-background-fill);
  padding: var(--spacing-lg) 0;
  border-top: 1px solid var(--border-color-primary);
}
</style>
<script>
(function () {
  // Once the input box holds a file, Gradio shows the file's name instead of the drop
  // area and ignores drops, so the browser would open the dropped file instead. Clear
  // the box, wait for the drop area to come back, and hand it the dropped file.
  function inputBox(event) {
    var node = event.target;
    return node && node.closest ? node.closest("#input-file") : null;
  }
  function holdsFile(box) {
    return !box.querySelector('input[data-testid="file-upload"]');
  }
  document.addEventListener("dragover", function (event) {
    var box = inputBox(event);
    if (box && holdsFile(box)) event.preventDefault();
  }, true);
  document.addEventListener("drop", function (event) {
    var box = inputBox(event);
    if (!box || !holdsFile(box)) return;
    event.preventDefault();
    event.stopPropagation();
    var files = event.dataTransfer && event.dataTransfer.files;
    var clear = box.querySelector("button.icon-button");
    if (!files || !files.length || !clear || clear.disabled) return;
    var data = new DataTransfer();
    data.items.add(files[0]);
    clear.click();
    var waited = 0;
    (function load() {
      var input = box.querySelector('input[data-testid="file-upload"]');
      if (input) {
        input.files = data.files;
        input.dispatchEvent(new Event("change", { bubbles: true }));
      } else if ((waited += 50) < 3000) {
        setTimeout(load, 50);
      }
    })();
  }, true);
  var starts = new Map();
  var arrowEdited = new WeakMap();
  function inputOf(event) {
    var path = event.composedPath ? event.composedPath() : [];
    for (var i = 0; i < path.length; i++) {
      var node = path[i];
      if (node instanceof HTMLInputElement && (node.type === "number" || node.type === "range")) return node;
    }
    return null;
  }
  function unchanged(a, b) {
    var x = Number(a), y = Number(b);
    return Number.isFinite(x) && Number.isFinite(y) && Math.abs(x - y) <= 1e-4;
  }
  function blockSecondary(event) {
    var el = inputOf(event);
    if (!el || event.button === 0) return false;
    event.preventDefault();
    event.stopImmediatePropagation();
    return true;
  }
  window.addEventListener("pointerdown", function (event) {
    if (blockSecondary(event)) return;
    var el = inputOf(event);
    if (!el) return;
    if (el.type === "range" || el.type === "number") {
      starts.set(event.pointerId, { x: event.clientX, y: event.clientY, value: el.value });
    }
  }, true);
  window.addEventListener("pointerup", function (event) {
    if (blockSecondary(event)) return;
    var el = inputOf(event);
    if (!el) return;
    var start = starts.get(event.pointerId);
    starts.delete(event.pointerId);
    if (el.type === "number") {
      if (start && !unchanged(el.value, start.value)) arrowEdited.set(el, true);
      event.stopImmediatePropagation();
      return;
    }
    if (!start) return;
    var moved = Math.hypot(event.clientX - start.x, event.clientY - start.y);
    if (moved < 4 && unchanged(el.value, start.value)) event.stopImmediatePropagation();
  }, true);
  window.addEventListener("contextmenu", function (event) {
    if (inputOf(event)) event.stopImmediatePropagation();
  }, true);
  window.addEventListener("focusin", function (event) {
    var el = inputOf(event);
    if (el && el.type === "number") el.dataset.vr180convValue = el.value;
  }, true);
  window.addEventListener("blur", function (event) {
    var el = inputOf(event);
    if (!el || el.type !== "number") return;
    if (arrowEdited.get(el)) {
      arrowEdited.delete(el);
      el.dataset.vr180convValue = el.value;
      event.stopImmediatePropagation();
      return;
    }
    if (el.dataset.vr180convValue !== undefined && unchanged(el.value, el.dataset.vr180convValue)) {
      event.stopImmediatePropagation();
    }
  }, true);
  window.addEventListener("keydown", function (event) {
    var el = inputOf(event);
    if (!el || el.type !== "number") return;
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      arrowEdited.set(el, true);
      return;
    }
    if (event.key !== "Enter") return;
    event.preventDefault();
  }, true);
})();
</script>
"""


if __name__ == "__main__":
    build_ui().queue(default_concurrency_limit=1).launch(inbrowser=True, head=SLIDER_CLICK_HEAD)
