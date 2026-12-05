"""Image, PDF page and video support for chat attachments."""

import io
import json
import math
import re
import subprocess
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.parse import unquote, urlsplit

from lopaca_platforms import MissingDependencyError, SystemDependency

IMAGE_SIZE_LIMIT = 16 * 1024 * 1024
MODEL_IMAGE_MAX_EDGE = 1024
VIDEO_SIZE_LIMIT = 512 * 1024 * 1024
# Keep base64 requests and the model's video decoding budget bounded.
VIDEO_REQUEST_LIMIT = 16 * 1024 * 1024
VIDEO_DURATION_LIMIT = 30
MODEL_VIDEO_FPS = 1
VIDEO_INPUT_EDGE = 512
VIDEO_RETRY_EDGES = (256, 160)
VIDEO_SAMPLE_DURATION = 12
_VIDEO_LONG_EDGE = 4096
_VIDEO_SHORT_EDGE = 2160
_VIDEO_TYPES = {".mp4": ("video/mp4", "mov"), ".webm": ("video/webm", "matroska")}
_PDFIUM_LOCK = Lock()
_PDF_PAGE_REFERENCE = re.compile(r"(.+\.pdf)#page=([1-9][0-9]{0,8})\Z", re.IGNORECASE)
_NATIVE_IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
}
NATIVE_IMAGE_MIMES = frozenset(_NATIVE_IMAGE_TYPES.values())
_NATIVE_SIGNATURES = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/bmp": (b"BM",),
    "image/gif": (b"GIF87a", b"GIF89a"),
}


@cache
def _pixbuf_libraries():
    import gi

    gi.require_version("GdkPixbuf", "2.0")
    from gi.repository import GdkPixbuf, GLib

    return GdkPixbuf, GLib


@cache
def _image_formats():
    extensions = dict(_NATIVE_IMAGE_TYPES)
    mime_types = {mime: mime for mime in NATIVE_IMAGE_MIMES}
    try:
        pixbuf, _ = _pixbuf_libraries()
    except (ImportError, ValueError):
        return extensions, mime_types
    for image_format in pixbuf.Pixbuf.get_formats():
        if image_format.is_disabled() or not (types := image_format.get_mime_types()):
            continue
        mime_types.update((mime.lower(), mime) for mime in types)
        for extension in image_format.get_extensions():
            mime = f"image/{extension}"
            extensions.setdefault(f".{extension.lower()}", mime if mime in types else types[0])
    return extensions, mime_types


def image_mime_type(path):
    name = str(path).lower()
    if name.endswith("/"):
        return None
    extensions, _ = _image_formats()
    if name.endswith(".svg.gz"):
        return extensions.get(".svg.gz")
    return extensions.get(Path(name).suffix)


def video_mime_type(path):
    return _VIDEO_TYPES.get(Path(path).suffix.lower(), (None, None))[0]


def validate_video_container(mime, data):
    if (mime == "video/mp4" and data[4:8] == b"ftyp") or (
        mime == "video/webm" and data.startswith(b"\x1a\x45\xdf\xa3")
    ):
        return data
    raise ValueError("Video data does not match its MP4 or WebM file type.")


class VideoLimitError(ValueError):
    """A short media-limit notice suitable for the status area."""


@dataclass(frozen=True)
class VideoSample:
    data: bytes
    start_seconds: float
    end_seconds: float
    duration: float
    compact: bool


def check_video_size(size):
    if size > VIDEO_SIZE_LIMIT:
        raise VideoLimitError("File size too large")


def check_video_resolution(width, height):
    if max(width, height) > _VIDEO_LONG_EDGE or min(width, height) > _VIDEO_SHORT_EDGE:
        raise VideoLimitError("Video resolution too high")


def _missing_video_tools():
    return MissingDependencyError(
        "Video attachments need FFmpeg and ffprobe.",
        system_dependency=SystemDependency.FFMPEG,
    )


def _sample_video(
    stream, demuxer, ffmpeg, start, duration, target, size_limit, frame_size, *, audio,
):
    with TemporaryDirectory(prefix="lopaca-video-") as staging:
        # MP4 records the frame count. The server can use the supplied frames instead
        # of estimating the count and resampling a low-frame-rate WebM.
        path = Path(staging) / "sample.mp4"
        audio_args = ("-map", "0:a:0", "-c:a", "aac", "-b:a", "64k") if audio else ("-an",)
        try:
            subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "2",
                    "-ss", f"{start:.9f}", *_video_input(demuxer),
                    "-map", "0:V:0", *audio_args, "-sn", "-dn", "-vf",
                    f"trim=duration={duration},setpts=(PTS-STARTPTS)*{target / duration:.10f},"
                    f"fps={MODEL_VIDEO_FPS}:round=up,"
                    f"scale='min({frame_size},iw)':'min({frame_size},ih)':"
                    "force_original_aspect_ratio=decrease:"
                    "force_divisible_by=2",
                    "-threads", "2", "-c:v", "mpeg4", "-q:v", "4", "-pix_fmt", "yuv420p",
                    "-t", f"{target:.9f}", "-fs", str(size_limit), "-movflags", "+faststart",
                    str(path),
                ],
                stdin=stream, capture_output=True, check=True, timeout=120,
            )
            with path.open("rb") as output:
                sample = output.read(size_limit + 1)
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError("Could not prepare a shorter video sample.") from exc
    if len(sample) >= size_limit:
        raise VideoLimitError("File size too large")
    return validate_video_container("video/mp4", sample)


def _video_input(demuxer):
    return ("-protocol_whitelist", "fd", "-f", demuxer, "-i", "fd:")


def video_thumbnail(stream, name, size):
    """Decode one small frame for the attachment preview."""
    ffmpeg = which("ffmpeg")
    if not ffmpeg:
        raise _missing_video_tools()
    _, demuxer = _VIDEO_TYPES[Path(name).suffix.lower()]
    try:
        result = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "2",
                *_video_input(demuxer), "-map", "0:V:0", "-frames:v", "1", "-vf",
                f"scale={size}:{size}:force_original_aspect_ratio=decrease",
                "-threads", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1",
            ],
            stdin=stream, capture_output=True, check=True, timeout=8,
        )
    except subprocess.SubprocessError as exc:
        raise ValueError("Could not read a video thumbnail.") from exc
    return "image/png", result.stdout


def _probe_video(stream, demuxer, probe):
    try:
        result = subprocess.run(
            [
                probe, "-v", "error", *_video_input(demuxer),
                "-show_entries", "format=duration:stream=codec_type,width,height:"
                "stream_disposition=attached_pic", "-of", "json",
            ],
            stdin=stream, capture_output=True, check=True, timeout=8,
        )
        info = json.loads(result.stdout)
        streams = info["streams"]
        video = next(
            track for track in streams
            if track["codec_type"] == "video"
            and not track.get("disposition", {}).get("attached_pic")
        )
        width, height = video["width"], video["height"]
    except (subprocess.SubprocessError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise ValueError("Could not read the video track or determine its duration.") from exc
    check_video_resolution(width, height)
    try:
        duration = float(info.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = 0
    duration = duration if math.isfinite(duration) and duration > 0 else 0
    return duration, any(track["codec_type"] == "audio" for track in streams), width, height


def playback_metadata(stream, name):
    """Read playback details without opening a GTK decoder."""
    if probe := which("ffprobe"):
        try:
            return _probe_video(stream, _VIDEO_TYPES[Path(name).suffix.lower()][1], probe)
        except VideoLimitError:
            raise
        except ValueError:
            pass
    return 0, False, 0, 0


def check_video_attachment(path):
    check_video_size(path.stat().st_size)
    if probe := which("ffprobe"):
        _, demuxer = _VIDEO_TYPES[path.suffix.lower()]
        with path.open("rb") as stream:
            _probe_video(stream, demuxer, probe)


def read_video(
    stream, name, size, *, size_limit, duration_limit, sample_edge=None,
    start_seconds=0, end_seconds=None,
):
    check_video_size(size)
    if size_limit <= 0:
        raise VideoLimitError("File size too large")
    if duration_limit <= 0:
        raise VideoLimitError("Video too long")
    _, demuxer = _VIDEO_TYPES[Path(name).suffix.lower()]
    probe, ffmpeg = which("ffprobe"), which("ffmpeg")
    if not probe or not ffmpeg:
        raise _missing_video_tools()
    duration, has_audio, _, _ = _probe_video(stream, demuxer, probe)
    if not duration:
        raise ValueError("Could not determine the video duration.")
    if type(start_seconds) not in (int, float) or not 0 <= start_seconds < duration:
        raise ValueError(f"Start time must be between 0 and {duration:.3f} seconds.")
    if end_seconds is not None and (
        type(end_seconds) not in (int, float)
        or not start_seconds < end_seconds < math.inf
    ):
        raise ValueError("End time must be greater than start time and finite.")
    end = duration if end_seconds is None else min(end_seconds, duration)
    span = end - start_seconds
    stream.seek(0)
    compact = sample_edge is not None or size > size_limit or span > duration_limit
    target = min(span, duration_limit, VIDEO_SAMPLE_DURATION) if compact else span
    if span > duration_limit and target < 0.5:
        raise VideoLimitError("Video too long")
    edge = sample_edge or (VIDEO_RETRY_EDGES[0] if compact else VIDEO_INPUT_EDGE)
    sample = _sample_video(
        stream, demuxer, ffmpeg, start_seconds, span, target, size_limit, edge,
        audio=has_audio and not compact,
    )
    return VideoSample(sample, start_seconds, end, target, compact)


def web_image_filename(url, extensions=()):
    name = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    name = re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]', "_", name).strip(" .")
    suffix = next(
        (ext for ext in sorted(extensions, key=len, reverse=True) if name.lower().endswith(ext)),
        None,
    )
    stem = name[:-len(suffix)] if suffix else Path(name).stem
    return f"{stem[:48] or 'image'}{suffix or (extensions[0] if extensions else '')}"


def supported_image_mimes():
    return _image_formats()[1]


def image_file_extensions(path):
    """Read the actual image format even when the URL has no usable extension."""
    pixbuf, _ = _pixbuf_libraries()
    image_format, _, _ = pixbuf.Pixbuf.get_file_info(str(path))
    extensions = image_format.get_extensions() if image_format is not None else ()
    if not extensions:
        raise ValueError("The download is not a supported image.")
    return tuple(f".{extension.lower()}" for extension in extensions)


def read_image(stream, mime):
    data = stream.read(IMAGE_SIZE_LIMIT + 1)
    if len(data) > IMAGE_SIZE_LIMIT:
        raise ValueError(f"Image exceeds the {IMAGE_SIZE_LIMIT // (1024 * 1024)} MiB limit.")
    if mime in _NATIVE_SIGNATURES and not data.startswith(_NATIVE_SIGNATURES[mime]):
        raise ValueError("Image data does not match its extension.")
    return data


def decode_image(mime, data, bounds=None, *, upscale=False, animate_gif=False):
    image, _ = _decode_image(mime, data, bounds, upscale=upscale, animate_gif=animate_gif)
    return image


def _decode_image(mime, data, bounds, *, upscale=False, animate_gif=False):
    pixbuf, glib = _pixbuf_libraries()
    original_size = None

    def size_prepared(decoder, width, height):
        nonlocal original_size
        original_size = width, height
        if bounds is not None:
            decoder.set_size(*fit_image_size(width, height, bounds, upscale=upscale))

    try:
        loader = pixbuf.PixbufLoader.new_with_mime_type(mime) if mime else pixbuf.PixbufLoader.new()
        loader.connect("size-prepared", size_prepared)
        try:
            loader.write(data)
        finally:
            loader.close()
        if animate_gif and data.startswith((b"GIF87a", b"GIF89a")):
            animation = loader.get_animation()
            if animation is not None and not animation.is_static_image():
                return animation, original_size
        if result := loader.get_pixbuf():
            return result, original_size
        raise ValueError("Image has no decodable frame.")
    except glib.Error as exc:
        raise ValueError(f"Could not decode image: {exc}") from exc


def fit_image_size(width, height, bounds, *, upscale=False):
    scale = min(bounds[0] / width, bounds[1] / height)
    if not upscale:
        scale = min(1, scale)
    return max(1, round(width * scale)), max(1, round(height * scale))


def image_to_png(mime, data):
    return _encode_png(decode_image(mime, data))


def image_for_model(mime, data):
    bounds = (MODEL_IMAGE_MAX_EDGE, MODEL_IMAGE_MAX_EDGE)
    image, original_size = _decode_image(mime, data, bounds)
    size = image.get_width(), image.get_height()
    if mime in NATIVE_IMAGE_MIMES and original_size == size and max(size) <= MODEL_IMAGE_MAX_EDGE:
        return mime, data
    if max(size) > MODEL_IMAGE_MAX_EDGE:
        pixbuf, _ = _pixbuf_libraries()
        image = image.scale_simple(*fit_image_size(*size, bounds), pixbuf.InterpType.BILINEAR)
    return "image/png", _encode_png(image)


def _encode_png(image):
    _, glib = _pixbuf_libraries()
    try:
        _, encoded = image.save_to_bufferv("png", ["compression"], ["1"])
    except glib.Error as exc:
        raise ValueError(f"Could not encode PNG: {exc}") from exc
    if len(encoded) > IMAGE_SIZE_LIMIT:
        raise ValueError(
            f"Converted PNG exceeds the {IMAGE_SIZE_LIMIT // (1024 * 1024)} MiB limit."
        )
    return encoded


def pdf_renderer_available():
    return find_spec("pypdfium2") is not None and find_spec("PIL") is not None


def pdf_page_reference(path):
    match = _PDF_PAGE_REFERENCE.fullmatch(path)
    return (match[1], int(match[2])) if match else None


class MissingPdfRendererError(MissingDependencyError):
    def __init__(self, package="pypdfium2"):
        super().__init__(f"Viewing PDF pages requires {package}.", python_package=package)


def pdf_page_image(source, number):
    """Render one PDF page to PNG using the installed PDFium."""
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise MissingPdfRendererError() from exc
    # PDFium cannot safely run concurrently in one process.
    with _PDFIUM_LOCK:
        try:
            with pdfium.PdfDocument(source) as document:
                count = len(document)
                if type(number) is not int or not 1 <= number <= count:
                    raise ValueError(f"Choose a PDF page between 1 and {count}.")
                with closing(document[number - 1]) as page:
                    width, height = page.get_size()
                    if width <= 0 or height <= 0:
                        raise ValueError("The PDF page has an invalid size.")
                    scale = min(2.5, MODEL_IMAGE_MAX_EDGE / max(width, height))
                    with (
                        closing(page.render(
                            scale=scale, rev_byteorder=True,
                            force_bitmap_format=pdfium.raw.FPDFBitmap_BGR,
                        )) as bitmap,
                        bitmap.to_pil() as image,
                        io.BytesIO() as output,
                    ):
                        image.save(output, format="PNG", compress_level=1)
                        return "image/png", output.getvalue()
        except ImportError as exc:
            raise MissingPdfRendererError("Pillow") from exc
        except pdfium.PdfiumError as exc:
            raise ValueError(f"Could not open PDF: {exc}") from exc
