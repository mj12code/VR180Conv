"""Read a plain MP4 and write a HEVC MP4 with the media data before the index.

The reader understands AVC, HEVC and AV1 in a non-fragmented file, and copies
every audio track's samples unchanged. A file it cannot read is opened again
with PyAV. The writer puts `mdat` first and the `moov` index at the end, which
is filled in once every sample size is known.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

VIDEO_CODECS = {
    b"avc1": "h264",
    b"avc3": "h264",
    b"hvc1": "hevc",
    b"hev1": "hevc",
    b"av01": "av1",
}
AUDIO_HANDLERS = {b"soun"}
VIDEO_HANDLERS = {b"vide"}


class Mp4Error(Exception):
    """The file is not a plain MP4 this reader can take apart."""


class FragmentedMp4(Mp4Error):
    """`moof` boxes need the PyAV fallback."""


@dataclass
class Sample:
    offset: int
    size: int
    dts: int
    pts: int
    duration: int
    sync: bool
    data: bytes | None = None


@dataclass
class VideoTrack:
    codec: str
    width: int
    height: int
    timescale: int
    nal_length: int
    parameter_sets: list[bytes]
    config_obus: bytes
    samples: list[Sample]
    language: int = 0x55C4


@dataclass
class AudioTrack:
    timescale: int
    sample_entry: bytes
    samples: list[Sample]
    language: int = 0x55C4


@dataclass
class Movie:
    path: Path
    video: VideoTrack
    audios: list[AudioTrack] = field(default_factory=list)

    def sample_bytes(self, sample: Sample) -> bytes:
        if sample.data is not None:
            return sample.data
        with self.path.open("rb") as handle:
            handle.seek(sample.offset)
            return handle.read(sample.size)


def open_movie(path: str | Path) -> Movie:
    """Read `path` with the built-in parser, then with PyAV if that fails."""
    path = Path(path)
    try:
        return parse_mp4(path)
    except Mp4Error as first:
        try:
            return parse_with_pyav(path)
        except Mp4Error:
            raise
        except Exception as second:
            raise Mp4Error(f"{first}; PyAV fallback failed: {second}") from second


def parse_mp4(path: str | Path) -> Movie:
    path = Path(path)
    with path.open("rb") as handle:
        handle.seek(0, 2)
        end = handle.tell()
        handle.seek(0)
        moov = None
        while handle.tell() + 8 <= end:
            start = handle.tell()
            head = handle.read(8)
            if len(head) < 8:
                break
            size = int.from_bytes(head[:4], "big")
            kind = head[4:8]
            header = 8
            if size == 1:
                size = int.from_bytes(handle.read(8), "big")
                header = 16
            elif size == 0:
                size = end - start
            if size < header or start + size > end:
                raise Mp4Error(f"broken box {kind!r} at {start}")
            if kind == b"moof":
                raise FragmentedMp4("fragmented MP4 is not read by the built-in parser")
            if kind == b"moov":
                moov = handle.read(size - header)
            else:
                handle.seek(start + size)
    if moov is None:
        raise Mp4Error("no moov box")
    return _movie_from_moov(path, memoryview(moov))


def presentation_durations(samples: list[Sample]) -> list[int]:
    """Sample durations in presentation order."""
    ordered = sorted(samples, key=lambda sample: (sample.pts, sample.dts))
    return [sample.duration for sample in ordered]


def annexb_nals(data: bytes) -> list[bytes]:
    """Split an Annex-B bitstream into NAL or OBU payloads, start codes removed."""
    starts = []
    i = 0
    while i + 3 <= len(data):
        if data[i:i + 4] == b"\x00\x00\x00\x01":
            starts.append(i + 4)
            i += 4
        elif data[i:i + 3] == b"\x00\x00\x01":
            starts.append(i + 3)
            i += 3
        else:
            i += 1
    nals = []
    for index, begin in enumerate(starts):
        end = starts[index + 1] - 3 if index + 1 < len(starts) else len(data)
        if index + 1 < len(starts) and data[end - 1:end] == b"\x00":
            end -= 1
        nal = data[begin:end]
        if nal:
            nals.append(nal)
    return nals


def length_prefixed(nals: list[bytes], size: int = 4) -> bytes:
    out = bytearray()
    for nal in nals:
        out += len(nal).to_bytes(size, "big")
        out += nal
    return bytes(out)


def split_length_prefixed(data: bytes, size: int) -> list[bytes]:
    nals = []
    pos = 0
    while pos + size <= len(data):
        length = int.from_bytes(data[pos:pos + size], "big")
        pos += size
        if length < 0 or pos + length > len(data):
            raise Mp4Error("sample NAL length runs past the sample")
        nals.append(data[pos:pos + length])
        pos += length
    return nals


def sample_to_annexb(movie: Movie, sample: Sample) -> bytes:
    """One decoder packet: start codes, with parameter sets in front of a keyframe."""
    payload = movie.sample_bytes(sample)
    video = movie.video
    if video.codec == "av1":
        packet = bytearray(b"\x10")
        if sample.sync and video.config_obus:
            packet += video.config_obus
        packet += payload
        return bytes(packet)
    nals = split_length_prefixed(payload, video.nal_length)
    parts = []
    if sample.sync:
        parts.extend(video.parameter_sets)
    parts.extend(nals)
    return b"".join(b"\x00\x00\x00\x01" + nal for nal in parts)


def annexb_to_sample(data: bytes) -> tuple[bytes, bool]:
    """Length-prefixed HEVC access unit, and whether it is an IRAP."""
    nals = annexb_nals(data)
    sync = any(16 <= ((nal[0] >> 1) & 0x3F) <= 21 for nal in nals if nal)
    return length_prefixed(nals), sync


def hevc_hvcc(nals: list[bytes]) -> bytes:
    """HEVCDecoderConfigurationRecord from VPS, SPS and PPS NAL units."""
    groups: dict[int, list[bytes]] = {32: [], 33: [], 34: []}
    for nal in nals:
        if not nal:
            continue
        kind = (nal[0] >> 1) & 0x3F
        if kind in groups and nal not in groups[kind]:
            groups[kind].append(nal)
    profile = _profile_tier(groups[33][0] if groups[33] else b"")
    header = bytearray()
    header.append(1)
    header += profile
    header += (0xF000).to_bytes(2, "big")
    header.append(0xFC)
    header.append(0xFD)
    header.append(0xF8)
    header.append(0xF8)
    header += b"\x00\x00"
    header.append((1 << 3) | (1 << 2) | 3)
    present = [kind for kind in (32, 33, 34) if groups[kind]]
    header.append(len(present))
    body = bytes(header)
    for kind in present:
        body += bytes([(1 << 7) | kind]) + len(groups[kind]).to_bytes(2, "big")
        for nal in groups[kind]:
            body += len(nal).to_bytes(2, "big") + nal
    return body


class HevcMp4Writer:
    """Stream HEVC samples into `mdat`, then write `moov` when `finish` is called."""

    def __init__(self, path: str | Path, width: int, height: int, timescale: int):
        self.path = Path(path)
        self.width = width
        self.height = height
        self.timescale = timescale
        self._handle = None
        self._mdat_at = 0
        self._video: list[tuple[int, int, int, bool]] = []
        self._audios: list[tuple[bytes, int, int, list[tuple[int, int, int]]]] = []
        self._hvcc = hevc_hvcc([])

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("wb")
        self._handle.write(_box(b"ftyp", b"isom" + (0x200).to_bytes(4, "big") + b"isomiso2mp41"))
        self._mdat_at = self._handle.tell()
        self._handle.write(b"\x00\x00\x00\x01mdat" + b"\x00" * 8)

    def set_hvcc(self, record: bytes) -> None:
        if record:
            self._hvcc = record

    def add_video(self, payload: bytes, duration: int, sync: bool) -> None:
        handle = self._require()
        offset = handle.tell()
        handle.write(payload)
        self._video.append((offset, len(payload), duration, sync))

    def add_audio(self, sample_entry: bytes, timescale: int, language: int, samples: list[tuple[bytes, int]]) -> None:
        handle = self._require()
        stored = []
        for payload, duration in samples:
            offset = handle.tell()
            handle.write(payload)
            stored.append((offset, len(payload), duration))
        self._audios.append((sample_entry, timescale, language, stored))

    def finish(self) -> None:
        handle = self._require()
        end = handle.tell()
        size = end - self._mdat_at
        handle.seek(self._mdat_at + 8)
        handle.write(size.to_bytes(8, "big"))
        handle.seek(end)
        handle.write(self._moov())
        handle.close()
        self._handle = None

    def abort(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self.path.exists():
            self.path.unlink()

    def _require(self):
        if self._handle is None:
            raise Mp4Error("the writer is not open")
        return self._handle

    def _moov(self) -> bytes:
        video_duration = sum(item[2] for item in self._video)
        movie_duration = video_duration
        for _entry, timescale, _language, samples in self._audios:
            audio_duration = sum(item[2] for item in samples)
            movie_duration = max(movie_duration, _scale(audio_duration, timescale, self.timescale))
        tracks = [_video_trak(1, self._video, self.timescale, self.width, self.height, self._hvcc)]
        for index, (entry, timescale, language, samples) in enumerate(self._audios, start=2):
            tracks.append(_audio_trak(index, entry, timescale, language, samples))
        body = _fullbox(b"mvhd", 1, 0, _mvhd_body(self.timescale, movie_duration, len(tracks) + 1))
        return _box(b"moov", body + b"".join(tracks))


def parse_with_pyav(path: str | Path) -> Movie:
    """Demux with PyAV when the built-in parser cannot walk the boxes."""
    path = Path(path)
    try:
        import av
    except ImportError as exc:
        raise Mp4Error("PyAV is not installed") from exc
    try:
        container = av.open(str(path))
    except av.FFmpegError as exc:
        raise Mp4Error(str(exc)) from exc
    video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
    if video_stream is None:
        raise Mp4Error("no video track")
    codec = video_stream.codec_context.name
    if codec not in {"h264", "hevc", "av1"}:
        raise Mp4Error(f"unsupported video codec {codec}")
    extradata = bytes(video_stream.codec_context.extradata or b"")
    nal_length, parameter_sets, config_obus = _config_from_extradata(codec, extradata)
    timescale = _timescale_of(video_stream)
    audio_streams = [stream for stream in container.streams if stream.type == "audio"]
    audio_packets: dict[int, list] = {stream.index: [] for stream in audio_streams}
    video_samples = []
    for packet in container.demux():
        if packet.size <= 0:
            continue
        if packet.stream is video_stream:
            video_samples.append(Sample(
                0, packet.size, _ticks(video_stream, packet.dts if packet.dts is not None else packet.pts),
                _ticks(video_stream, packet.pts if packet.pts is not None else packet.dts),
                max(1, _ticks(video_stream, packet.duration) or 1), bool(packet.is_keyframe), bytes(packet),
            ))
        elif packet.stream.index in audio_packets:
            audio_packets[packet.stream.index].append(packet)
    if not video_samples:
        container.close()
        raise Mp4Error("video track has no samples")
    audios = []
    for stream in audio_streams:
        entry = _pyav_audio_entry(stream)
        samples = [
            Sample(
                0, packet.size, _ticks(stream, packet.dts if packet.dts is not None else packet.pts),
                _ticks(stream, packet.pts if packet.pts is not None else packet.dts),
                max(1, _ticks(stream, packet.duration) or 1), True, bytes(packet),
            )
            for packet in audio_packets[stream.index]
        ]
        if samples:
            audios.append(AudioTrack(_timescale_of(stream), entry, samples))
    container.close()
    return Movie(path, VideoTrack(
        codec, video_stream.codec_context.width, video_stream.codec_context.height, timescale,
        nal_length, parameter_sets, config_obus, video_samples,
    ), audios)


def _timescale_of(stream) -> int:
    rate = stream.time_base
    if rate is None or rate.numerator == 0:
        return 1
    return int(rate.denominator)


def _ticks(stream, value) -> int:
    if value is None:
        return 0
    rate = stream.time_base
    if rate is None:
        return int(value)
    return int(value) * int(rate.numerator)


def _config_from_extradata(codec: str, extradata: bytes) -> tuple[int, list[bytes], bytes]:
    if codec == "h264":
        nal_length, sets = _parse_avcc(extradata)
        return nal_length, sets, b""
    if codec == "hevc":
        nal_length, sets = _parse_hvcc(extradata)
        return nal_length, sets, b""
    if len(extradata) >= 4:
        return 0, [], extradata[4:]
    return 0, [], b""


def _pyav_audio_entry(stream) -> bytes:
    name = stream.codec_context.name
    if name not in {"aac"}:
        raise Mp4Error(f"PyAV fallback cannot copy audio codec {name}")
    context = stream.codec_context
    rate = context.sample_rate or 48000
    channels = getattr(context, "channels", None)
    if not channels and context.layout is not None:
        channels = getattr(context.layout, "nb_channels", None)
    channels = channels or 2
    asc = bytes(stream.codec_context.extradata or b"")
    return _mp4a_entry(channels, rate, asc)


def _movie_from_moov(path: Path, moov: memoryview) -> Movie:
    video = None
    audios: list[AudioTrack] = []
    for kind, start, end in _children(moov, 0, len(moov)):
        if kind != b"trak":
            continue
        track = _parse_trak(moov[start:end])
        if track is None:
            continue
        if isinstance(track, VideoTrack) and video is None:
            video = track
        elif isinstance(track, AudioTrack):
            audios.append(track)
    if video is None:
        raise Mp4Error("no AVC, HEVC or AV1 video track")
    return Movie(path, video, audios)


def _parse_trak(data: memoryview) -> VideoTrack | AudioTrack | None:
    boxes = {kind: data[start:end] for kind, start, end in _children(data, 0, len(data))}
    mdia = boxes.get(b"mdia")
    if mdia is None:
        return None
    media = {kind: mdia[start:end] for kind, start, end in _children(mdia, 0, len(mdia))}
    handler = _handler(media.get(b"hdlr", b""))
    mdhd = media.get(b"mdhd")
    if mdhd is None:
        return None
    timescale, language = _mdhd(mdhd)
    minf = media.get(b"minf")
    if minf is None or handler not in VIDEO_HANDLERS | AUDIO_HANDLERS:
        return None
    stbl = None
    for kind, start, end in _children(minf, 0, len(minf)):
        if kind == b"stbl":
            stbl = minf[start:end]
    if stbl is None:
        return None
    tables = {kind: stbl[start:end] for kind, start, end in _children(stbl, 0, len(stbl))}
    samples = _samples(tables)
    if handler in AUDIO_HANDLERS:
        entry = _first_sample_entry(tables.get(b"stsd", b""))
        if entry is None:
            return None
        return AudioTrack(timescale, entry, samples, language)
    entry = _first_sample_entry(tables.get(b"stsd", b""))
    if entry is None:
        return None
    kind = entry[4:8]
    if kind in {b"encv", b"enca"}:
        raise Mp4Error("encrypted video is not supported")
    codec = VIDEO_CODECS.get(kind)
    if codec is None:
        raise Mp4Error(f"unsupported video codec {kind!r}")
    width, height, children = _visual_entry(entry)
    nal_length, parameter_sets, config_obus = _codec_config(codec, children)
    return VideoTrack(codec, width, height, timescale, nal_length, parameter_sets, config_obus, samples, language)


def _children(data: memoryview, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        size = int.from_bytes(data[pos:pos + 4], "big")
        kind = bytes(data[pos + 4:pos + 8])
        header = 8
        if size == 1:
            if pos + 16 > end:
                break
            size = int.from_bytes(data[pos + 8:pos + 16], "big")
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            raise Mp4Error(f"broken box {kind!r}")
        yield kind, pos + header, pos + size
        pos += size


def _handler(data: memoryview) -> bytes:
    """Handler type sits after the version, flags and the pre_defined word."""
    if len(data) < 12:
        return b""
    return bytes(data[8:12])


def _mdhd(data: memoryview) -> tuple[int, int]:
    version = data[0]
    if version == 1:
        return int.from_bytes(data[20:24], "big"), int.from_bytes(data[32:34], "big")
    return int.from_bytes(data[12:16], "big"), int.from_bytes(data[20:22], "big")


def _first_sample_entry(stsd: memoryview) -> bytes | None:
    if len(stsd) < 8:
        return None
    for _kind, start, end in _children(stsd, 8, len(stsd)):
        return bytes(stsd[start - 8:end])
    return None


def _visual_entry(entry: bytes) -> tuple[int, int, memoryview]:
    if len(entry) < 8 + 78:
        raise Mp4Error("visual sample entry is too short")
    payload = memoryview(entry)[8:]
    width = int.from_bytes(payload[24:26], "big")
    height = int.from_bytes(payload[26:28], "big")
    return width, height, payload[78:]


def _codec_config(codec: str, children: memoryview) -> tuple[int, list[bytes], bytes]:
    boxes = {kind: children[start:end] for kind, start, end in _children(children, 0, len(children))}
    if codec == "h264":
        nal_length, sets = _parse_avcc(bytes(boxes.get(b"avcC", b"")))
        return nal_length, sets, b""
    if codec == "hevc":
        nal_length, sets = _parse_hvcc(bytes(boxes.get(b"hvcC", b"")))
        return nal_length, sets, b""
    record = bytes(boxes.get(b"av1C", b""))
    return 0, [], record[4:] if len(record) >= 4 else b""


def _parse_avcc(data: bytes) -> tuple[int, list[bytes]]:
    if len(data) < 7:
        raise Mp4Error("avcC is too short")
    nal_length = (data[4] & 3) + 1
    count = data[5] & 31
    pos = 6
    sets = []
    for _ in range(count):
        pos, nal = _take_nal(data, pos)
        sets.append(nal)
    if pos >= len(data):
        return nal_length, sets
    count = data[pos]
    pos += 1
    for _ in range(count):
        pos, nal = _take_nal(data, pos)
        sets.append(nal)
    return nal_length, sets


def _parse_hvcc(data: bytes) -> tuple[int, list[bytes]]:
    if len(data) < 23:
        raise Mp4Error("hvcC is too short")
    nal_length = (data[21] & 3) + 1
    arrays = data[22]
    pos = 23
    sets = []
    for _ in range(arrays):
        if pos + 3 > len(data):
            break
        pos += 1
        count = int.from_bytes(data[pos:pos + 2], "big")
        pos += 2
        for _ in range(count):
            pos, nal = _take_nal(data, pos)
            sets.append(nal)
    return nal_length, sets


def _take_nal(data: bytes, pos: int) -> tuple[int, bytes]:
    if pos + 2 > len(data):
        raise Mp4Error("codec config ended inside a NAL")
    length = int.from_bytes(data[pos:pos + 2], "big")
    pos += 2
    if pos + length > len(data):
        raise Mp4Error("codec config NAL runs past the box")
    return pos + length, data[pos:pos + length]


def _entries(box: memoryview, width: int) -> list[tuple[int, ...]]:
    if len(box) < 8:
        return []
    count = int.from_bytes(box[4:8], "big")
    pos = 8
    rows = []
    for _ in range(count):
        row = []
        for _ in range(width):
            row.append(int.from_bytes(box[pos:pos + 4], "big"))
            pos += 4
        rows.append(tuple(row))
    return rows


def _expand_runs(rows: list[tuple[int, ...]]) -> list[int]:
    values = []
    for count, value in rows:
        values.extend([value] * count)
    return values


def _chunk_offsets(tables: dict[bytes, memoryview]) -> list[int]:
    box = tables.get(b"stco")
    width = 4
    if box is None:
        box = tables.get(b"co64")
        width = 8
    if box is None or len(box) < 8:
        return []
    count = int.from_bytes(box[4:8], "big")
    pos = 8
    offsets = []
    for _ in range(count):
        offsets.append(int.from_bytes(box[pos:pos + width], "big"))
        pos += width
    return offsets


def _sample_sizes(box: memoryview, count_hint: int) -> list[int]:
    if len(box) < 12:
        return []
    default = int.from_bytes(box[4:8], "big")
    count = int.from_bytes(box[8:12], "big")
    if default:
        return [default] * count
    pos = 12
    return [int.from_bytes(box[pos + 4 * i:pos + 4 * i + 4], "big") for i in range(count)]


def _locate(rows: list[tuple[int, int, int]], chunk_count: int) -> list[tuple[int, int]]:
    """Return (chunk_index, description) for every sample. Byte offsets come later."""
    pairs = []
    for index, (first, per, desc) in enumerate(rows):
        last = rows[index + 1][0] if index + 1 < len(rows) else chunk_count + 1
        for chunk in range(first, last):
            pairs.extend([(chunk - 1, desc)] * per)
    return pairs


def _samples(tables: dict[bytes, memoryview]) -> list[Sample]:
    durations = _expand_runs(_entries(tables.get(b"stts", b""), 2))
    offsets = _chunk_offsets(tables)
    sizes = _sample_sizes(tables.get(b"stsz", b""), len(durations))
    pairs = _locate(_stsc_rows(tables.get(b"stsc", b"")), len(offsets))
    ctts = _expand_runs(_entries(tables.get(b"ctts", b""), 2)) if b"ctts" in tables else []
    sync = _sync_samples(tables.get(b"stss"))
    if not durations or len(sizes) != len(durations) or len(pairs) != len(durations):
        raise Mp4Error("sample tables disagree on the sample count")
    chunk_cursor = [0] * len(offsets)
    samples = []
    clock = 0
    for index, (duration, size, (chunk, _desc)) in enumerate(zip(durations, sizes, pairs)):
        if chunk < 0 or chunk >= len(offsets):
            raise Mp4Error("sample points at a missing chunk")
        offset = offsets[chunk] + chunk_cursor[chunk]
        chunk_cursor[chunk] += size
        shift = ctts[index] if index < len(ctts) else 0
        samples.append(Sample(
            offset, size, clock, clock + shift, duration,
            True if sync is None else index in sync,
        ))
        clock += duration
    return samples


def _stsc_rows(box: memoryview) -> list[tuple[int, int, int]]:
    if len(box) < 8:
        return []
    count = int.from_bytes(box[4:8], "big")
    pos = 8
    rows = []
    for _ in range(count):
        rows.append((
            int.from_bytes(box[pos:pos + 4], "big"),
            int.from_bytes(box[pos + 4:pos + 8], "big"),
            int.from_bytes(box[pos + 8:pos + 12], "big"),
        ))
        pos += 12
    return rows


def _sync_samples(box: memoryview | None) -> set[int] | None:
    if box is None:
        return None
    if len(box) < 8:
        return set()
    count = int.from_bytes(box[4:8], "big")
    pos = 8
    return {int.from_bytes(box[pos + 4 * i:pos + 4 * i + 4], "big") - 1 for i in range(count)}


def _chunk_samples(box: memoryview, chunk_count: int) -> list[tuple[int, int]]:
    return _locate(_stsc_rows(box), chunk_count)


def _profile_tier(sps: bytes) -> bytes:
    try:
        return _parse_profile_tier(sps)
    except Exception:
        return bytes([1, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 180])


def _parse_profile_tier(sps: bytes) -> bytes:
    """Twelve bytes of profile_tier_level from an HEVC SPS NAL."""
    rbsp = _rbsp(sps[2:])
    reader = _Bits(rbsp)
    reader.u(4)
    max_sub = reader.u(3)
    reader.u(1)
    start = reader.bit
    profile = reader.bytes(12)
    if reader.bit != start + 96:
        raise Mp4Error("profile_tier_level is not aligned")
    if max_sub:
        reader.u(max_sub * 2)
        for _ in range(max_sub):
            if reader.u(1):
                reader.u(88)
    return profile


def _rbsp(data: bytes) -> bytes:
    out = bytearray()
    index = 0
    while index < len(data):
        if index + 2 < len(data) and data[index:index + 3] == b"\x00\x00\x03":
            out += b"\x00\x00"
            index += 3
        else:
            out.append(data[index])
            index += 1
    return bytes(out)


class _Bits:
    def __init__(self, data: bytes):
        self.data = data
        self.bit = 0

    def u(self, count: int) -> int:
        value = 0
        for _ in range(count):
            byte = self.data[self.bit // 8]
            value = (value << 1) | ((byte >> (7 - self.bit % 8)) & 1)
            self.bit += 1
        return value

    def bytes(self, count: int) -> bytes:
        return bytes(self.u(8) for _ in range(count))


def _box(kind: bytes, payload: bytes) -> bytes:
    return (8 + len(payload)).to_bytes(4, "big") + kind + payload


def _fullbox(kind: bytes, version: int, flags: int, payload: bytes) -> bytes:
    head = bytes([version]) + flags.to_bytes(3, "big")
    return _box(kind, head + payload)


def _scale(duration: int, source: int, dest: int) -> int:
    if source == dest or source == 0:
        return duration
    return (duration * dest + source // 2) // source


def _mvhd_body(timescale: int, duration: int, next_track: int) -> bytes:
    matrix = b"".join((
        (0x00010000).to_bytes(4, "big"), b"\x00" * 4, b"\x00" * 4,
        b"\x00" * 4, (0x00010000).to_bytes(4, "big"), b"\x00" * 4,
        b"\x00" * 4, b"\x00" * 4, (0x40000000).to_bytes(4, "big"),
    ))
    return (
        b"\x00" * 16
        + timescale.to_bytes(4, "big")
        + duration.to_bytes(8, "big")
        + (0x00010000).to_bytes(4, "big")
        + (0x0100).to_bytes(2, "big")
        + b"\x00" * 10
        + matrix
        + b"\x00" * 24
        + next_track.to_bytes(4, "big")
    )


def _video_trak(track_id: int, samples: list[tuple[int, int, int, bool]], timescale: int, width: int, height: int, hvcc: bytes) -> bytes:
    duration = sum(item[2] for item in samples)
    entry = _hev1_entry(width, height, hvcc)
    return _trak(track_id, duration, timescale, b"vide", b"VideoHandler\x00", 0, width, height, entry, samples, True)


def _audio_trak(track_id: int, entry: bytes, timescale: int, language: int, samples: list[tuple[int, int, int]]) -> bytes:
    duration = sum(item[2] for item in samples)
    stored = [(offset, size, duration, True) for offset, size, duration in samples]
    return _trak(track_id, duration, timescale, b"soun", b"SoundHandler\x00", language, 0, 0, entry, stored, False)


def _trak(track_id, duration, timescale, handler, name, language, width, height, entry, samples, video: bool) -> bytes:
    tkhd = _fullbox(b"tkhd", 1, 7, _tkhd_body(track_id, duration, width, height, video))
    mdhd = _fullbox(b"mdhd", 1, 0, _mdhd_body(timescale, duration, language if language else 0x55C4))
    hdlr = _fullbox(b"hdlr", 0, 0, b"\x00" * 4 + handler + b"\x00" * 12 + name)
    media_header = _vmhd() if video else _smhd()
    dinf = _dinf()
    stbl = _stbl(entry, samples, video)
    mdia = _box(b"mdia", mdhd + hdlr + _box(b"minf", media_header + dinf + stbl))
    return _box(b"trak", tkhd + mdia)


def _tkhd_body(track_id: int, duration: int, width: int, height: int, video: bool) -> bytes:
    matrix = (
        (0x00010000).to_bytes(4, "big") + b"\x00" * 8
        + b"\x00" * 4 + (0x00010000).to_bytes(4, "big") + b"\x00" * 4
        + b"\x00" * 8 + (0x40000000).to_bytes(4, "big")
    )
    volume = b"\x00\x00" if video else b"\x01\x00"
    return (
        b"\x00" * 16
        + track_id.to_bytes(4, "big")
        + b"\x00" * 4
        + duration.to_bytes(8, "big")
        + b"\x00" * 8
        + b"\x00" * 4
        + volume
        + b"\x00" * 2
        + matrix
        + (width << 16).to_bytes(4, "big")
        + (height << 16).to_bytes(4, "big")
    )


def _mdhd_body(timescale: int, duration: int, language: int) -> bytes:
    return b"\x00" * 16 + timescale.to_bytes(4, "big") + duration.to_bytes(8, "big") + language.to_bytes(2, "big") + b"\x00\x00"


def _vmhd() -> bytes:
    return _fullbox(b"vmhd", 0, 1, b"\x00" * 8)


def _smhd() -> bytes:
    return _fullbox(b"smhd", 0, 0, b"\x00" * 4)


def _dinf() -> bytes:
    url = _fullbox(b"url ", 0, 1, b"")
    dref = _fullbox(b"dref", 0, 0, (1).to_bytes(4, "big") + url)
    return _box(b"dinf", dref)


def _stbl(entry: bytes, samples: list[tuple[int, int, int, bool]], video: bool) -> bytes:
    stsd = _fullbox(b"stsd", 0, 0, (1).to_bytes(4, "big") + entry)
    durations = [item[2] for item in samples]
    stts = _fullbox(b"stts", 0, 0, _run_table(durations))
    stsc = _fullbox(
        b"stsc", 0, 0,
        (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + (1).to_bytes(4, "big"),
    )
    sizes = b"".join(item[1].to_bytes(4, "big") for item in samples)
    stsz = _fullbox(b"stsz", 0, 0, b"\x00" * 4 + len(samples).to_bytes(4, "big") + sizes)
    offsets = [item[0] for item in samples]
    use_64 = any(offset >= 2**32 for offset in offsets)
    if use_64:
        packed = b"".join(offset.to_bytes(8, "big") for offset in offsets)
        chunk = _fullbox(b"co64", 0, 0, len(offsets).to_bytes(4, "big") + packed)
    else:
        packed = b"".join(offset.to_bytes(4, "big") for offset in offsets)
        chunk = _fullbox(b"stco", 0, 0, len(offsets).to_bytes(4, "big") + packed)
    body = stsd + stts + stsc + stsz + chunk
    if video:
        sync = [index + 1 for index, item in enumerate(samples) if item[3]]
        stss = _fullbox(b"stss", 0, 0, len(sync).to_bytes(4, "big") + b"".join(number.to_bytes(4, "big") for number in sync))
        body += stss
    return _box(b"stbl", body)


def _run_table(values: list[int]) -> bytes:
    runs: list[list[int]] = []
    for value in values:
        if runs and runs[-1][1] == value:
            runs[-1][0] += 1
        else:
            runs.append([1, value])
    body = len(runs).to_bytes(4, "big")
    for count, value in runs:
        body += count.to_bytes(4, "big") + value.to_bytes(4, "big")
    return body


def _hev1_entry(width: int, height: int, hvcc: bytes) -> bytes:
    reserved = b"\x00" * 6 + (1).to_bytes(2, "big")
    visual = (
        b"\x00" * 16
        + width.to_bytes(2, "big")
        + height.to_bytes(2, "big")
        + (0x00480000).to_bytes(4, "big")
        + (0x00480000).to_bytes(4, "big")
        + b"\x00" * 4
        + (1).to_bytes(2, "big")
        + b"\x00" * 32
        + (0x0018).to_bytes(2, "big")
        + (0xFFFF).to_bytes(2, "big")
    )
    colr = _box(b"colr", b"nclx" + (1).to_bytes(2, "big") * 3 + b"\x00")
    return _box(b"hev1", reserved + visual + _box(b"hvcC", hvcc) + colr)


def _mp4a_entry(channels: int, rate: int, asc: bytes) -> bytes:
    reserved = b"\x00" * 6 + (1).to_bytes(2, "big")
    audio = (
        b"\x00" * 8
        + channels.to_bytes(2, "big")
        + (16).to_bytes(2, "big")
        + b"\x00" * 4
        + (rate << 16).to_bytes(4, "big")
    )
    return _box(b"mp4a", reserved + audio + _esds(asc))


def _descriptor(tag: int, body: bytes) -> bytes:
    return bytes([tag, 0x80, 0x80, 0x80, len(body)]) + body


def _esds(asc: bytes) -> bytes:
    specific = _descriptor(0x05, asc)
    sl = _descriptor(0x06, b"\x02")
    decoder = _descriptor(0x04, bytes([0x40, 0x15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) + specific)
    es = _descriptor(0x03, b"\x00\x01\x00" + decoder + sl)
    return _fullbox(b"esds", 0, 0, es)
