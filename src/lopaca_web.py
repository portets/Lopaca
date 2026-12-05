"""Web search, page reading, and Internet downloads."""

import atexit
import errno
import hashlib
import http.client
import json
import logging
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, suppress
from datetime import date
from email.utils import parsedate_to_datetime
from functools import cache, partial
from html import unescape
from importlib.util import find_spec
from ipaddress import ip_address
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Lock
from time import monotonic, sleep, time
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen
from warnings import catch_warnings, filterwarnings

from lopaca_media import (
    IMAGE_SIZE_LIMIT,
    VIDEO_SIZE_LIMIT,
    VideoLimitError,
    supported_image_mimes,
    validate_video_container,
    video_mime_type,
)
from lopaca_settings import APP_DIR

KNOWLEDGE_PACK_URL_PREFIX = "https://huggingface.co/datasets/"
KNOWLEDGE_CATALOG_URL = (
    KNOWLEDGE_PACK_URL_PREFIX + "portets/lopaca-wikicat/resolve/main/packs/catalog.json"
)
_CATALOG_SIZE_LIMIT = 4 * 1024**2
_DOWNLOAD_DISK_RESERVE = 64 * 1024**2
_RANGE_SIZE = 4 * 1024**2
_RANGE_WORKER_COUNTS = (4, 8, 16, 32)
_RANGE_SAMPLE_SIZE = _RANGE_WORKER_COUNTS[-1] * _RANGE_SIZE
_RANGE_MINIMUM_SIZE = 32 * 1024**2
_RANGE_SAMPLES_BETWEEN_PROBES = 16
_HUB_RANGE_REQUEST_LIMIT = 768
_DOWNLOAD_RETRY_ATTEMPTS = 3
_DOWNLOAD_MAX_RETRY_WAIT = 305  # Hugging Face uses five-minute quota windows.
_DOWNLOAD_RATE_LIMIT_ERROR = "The download server is rate limiting requests. Retry later to resume."
_DOWNLOAD_COOLDOWNS = {}
_DOWNLOAD_COOLDOWN_LOCK = Lock()
_REDIRECTS = {301, 302, 303, 307, 308}
_SOCKET_TIMEOUT = 5
_DOWNLOAD_TIMEOUT = 15
_PAGE_SIZE_LIMIT = 2 * 1024**2
_PAGE_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
_PAGE_ACCEPT = "text/html, application/xhtml+xml, text/plain"
_PAGE_CHECK_TIMEOUT = 1.25
_PAGE_CHECKS = ThreadPoolExecutor(max_workers=5, thread_name_prefix="web-page-check")
_PAGE_IMPORT_LOCK = Lock()
_SEARCH_READ_TIMEOUT = 3
_SEARCH_PAGE_LIMIT = 3
_SEARCH_BACKENDS = "duckduckgo,brave,yahoo"
_NEWS_BACKENDS = "duckduckgo,bing,yahoo"
_SEARCH_FALLBACK = "yahoo"
_FOCUSED_CHUNK_CHARS = 360
_SITE_FILTER = re.compile(r"(?:^|\s)site:([a-zA-Z0-9.-]+)(?=\s|$)", re.IGNORECASE)
_LINK_ALIAS = re.compile(r"(.+?)\s*\(([a-z]+\d+[a-z\d]*)\)", re.IGNORECASE)
_LINK_IDENTIFIER = re.compile(r"\b[a-z]+\d+[a-z\d]*\b", re.IGNORECASE)
_PASSAGE_LINK = re.compile(r"\[([^\]\n]+)\]\(<?(https?://[^\s<>()]+)>?\)")
_BIBLIOGRAPHY_BACKLINK = re.compile(r"(?m)^\s*\d+\.\s+\[\s*[↑^]\s*\]\(")
_TABLE_RULE = re.compile(r"\|(?:\s*:?-{3,}:?\s*\|)+\s*")
_PAGE_DATE_FIELDS = {
    "article:published_time": "published_date",
    "datepublished": "published_date",
    "dc.date.issued": "published_date",
    "article:modified_time": "updated_date",
    "datemodified": "updated_date",
    "dc.date.modified": "updated_date",
}
_WEB_CALLS_PER_REPLY = 8
_WEB_FINISH = "Web limit reached. Answer now. Flag gaps. Skip speculative local reads."
_WEB_EVIDENCE_NOTE = "If the passages answer the question, cite them and stop using tools."
_FRESH_WEB_QUERY = re.compile(
    r"\b(?:current(?:ly)?|latest|today|yesterday|tomorrow|recent|updated|newer|"
    r"this (?:week|month|year))\b", re.IGNORECASE,
)
_PYPI_JSON_PATH = re.compile(r"/pypi/[\w.-]+(?:/[\w.!+-]+)?/json/?")
_GITHUB_RELEASE_PATH = re.compile(r"/[^/]+/[^/]+/releases/tag/.+")
_HEADERS = {
    "Accept": "image/*",
    "User-Agent": "Lopaca (https://github.com/portets/Lopaca)",
}
_XET_WORKER = """
import os
import sys
from importlib.metadata import version

# Xet 1.7+ sizes high-performance buffers to available memory.
if tuple(map(int, version("hf_xet").split(".")[:2])) >= (1, 7):
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
from huggingface_hub import constants, get_hf_file_metadata, hf_hub_download
from tqdm.auto import tqdm

url, repo_type, repo, revision, filename, folder, size = sys.argv[1:]
size = int(size)
if constants.HF_HUB_DISABLE_XET:
    sys.exit(1)
metadata = get_hf_file_metadata(url, token=False)
if not metadata.xet_file_data or metadata.size != size:
    sys.exit(1)

class DownloadProgress(tqdm):
    def display(self, *args, **kwargs):
        if self.total == size:
            print(int(self.n), flush=True)

hf_hub_download(
    repo, filename, repo_type=repo_type, revision=metadata.commit_hash or revision,
    local_dir=folder, token=False, tqdm_class=DownloadProgress,
)
"""


def fetch_knowledge_catalog():
    with urlopen(KNOWLEDGE_CATALOG_URL, timeout=10) as response:
        raw = response.read(_CATALOG_SIZE_LIMIT + 1)
    if len(raw) > _CATALOG_SIZE_LIMIT:
        raise ValueError("Knowledge catalog is too large.")
    return raw


def _hash_file(path, stopped):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024**2):
            if stopped():
                raise InterruptedError("Download cancelled.")
            digest.update(block)
    return digest


def matches_download(path, *, size, sha256, stopped):
    return path.stat().st_size == size and _hash_file(path, stopped).hexdigest() == sha256


def model_repository_files(repository):
    """Get revision and verified-download metadata for public Hub files."""
    url = "https://huggingface.co/api/models/" + quote(repository, safe="/") + "?blobs=true"
    with urlopen(url, timeout=8) as response:
        data = response.read(2 * 1024**2 + 1)
    if len(data) > 2 * 1024**2:
        raise ValueError("Model repository metadata is too large.")
    info = json.loads(data)
    revision = info["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Model repository did not provide a pinned revision.")
    files = {}
    for item in info["siblings"]:
        if lfs := item.get("lfs"):
            size, digest = lfs.get("size"), lfs.get("sha256")
            if type(size) is int and size > 0 and re.fullmatch(r"[0-9a-f]{64}", digest or ""):
                files[item["rfilename"]] = (revision, size, digest)
    return files


class DownloadChecksumError(ValueError):
    pass


class _RangeUnavailableError(Exception):
    pass


def _rate_limit_delay(headers, fallback):
    retry_after = headers.get("Retry-After", "").strip()
    if re.fullmatch(r"[0-9]{1,9}", retry_after):
        return int(retry_after)
    if retry_after:
        try:
            return max(0, parsedate_to_datetime(retry_after).timestamp() - time())
        except (OverflowError, OSError, TypeError, ValueError):
            pass
    # Hugging Face sends the remaining window in its RateLimit header.
    if reset := re.search(r"(?:^|;)\s*t=([0-9]{1,9})(?=\s*(?:[;,]|$))",
                          headers.get("RateLimit", "")):
        return int(reset[1])
    return fallback


def _note_download_throttle(url, error, fallback):
    host = urlsplit(url).netloc
    until = monotonic() + max(1, _rate_limit_delay(error.headers or {}, fallback))
    with _DOWNLOAD_COOLDOWN_LOCK:
        _DOWNLOAD_COOLDOWNS[host] = max(until, _DOWNLOAD_COOLDOWNS.get(host, 0))


def _download_cooldown(url):
    host = urlsplit(url).netloc
    with _DOWNLOAD_COOLDOWN_LOCK:
        return max(0, _DOWNLOAD_COOLDOWNS.get(host, 0) - monotonic())


def _open_download(url, headers, stopped):
    deadline = monotonic() + _DOWNLOAD_MAX_RETRY_WAIT
    for attempt in range(_DOWNLOAD_RETRY_ATTEMPTS + 1):
        while True:
            if stopped():
                raise InterruptedError("Download cancelled.")
            delay = _download_cooldown(url)
            if not delay:
                break
            if monotonic() + delay > deadline:
                raise OSError(_DOWNLOAD_RATE_LIMIT_ERROR)
            sleep(min(delay, 0.2))
        try:
            return urlopen(Request(url, headers=headers), timeout=60)
        except HTTPError as error:
            if error.code != 429:
                raise
            _note_download_throttle(url, error, 2 ** (attempt + 1))
            error.close()
    raise OSError(_DOWNLOAD_RATE_LIMIT_ERROR)


def _read_range(url, start, end, size, stopped):
    if stopped():
        raise InterruptedError("Download cancelled.")
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=15) as response:
        if (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
        ):
            raise _RangeUnavailableError
        length = end - start + 1
        data = bytearray()
        while len(data) < length:
            if stopped():
                raise InterruptedError("Download cancelled.")
            block = response.read(min(1024**2, length - len(data)))
            if not block:
                raise OSError("Download range ended early.")
            data.extend(block)
        return data


def _range_concurrency(worker_counts=_RANGE_WORKER_COUNTS):
    """Compare equal-size samples and recheck periodically or after a slowdown."""
    preferred = worker_counts[0]
    while True:
        speeds = {preferred: (yield preferred)}
        for workers in worker_counts:
            if workers not in speeds:
                speeds[workers] = yield workers

        # A small speed difference does not justify extra connections and buffers.
        cutoff = max(speeds.values()) * 0.85
        preferred = next(workers for workers in worker_counts if speeds[workers] >= cutoff)
        for _ in range(_RANGE_SAMPLES_BETWEEN_PROBES):
            speed = yield preferred
            if speed < speeds[preferred] * 0.6:
                break


def _download_ranges(url, path, size, offset, digest, stopped, on_progress):
    """Append completed ranges in order so the staged file always remains resumable."""
    cancelled = Event()
    hub_file = _huggingface_file(url)
    range_size = _RANGE_SIZE
    if hub_file and size >= 4 * 1024**3:
        range_size *= 4
    counts = tuple(
        count for count in _RANGE_WORKER_COUNTS if count * range_size <= _RANGE_SAMPLE_SIZE
    )
    # Each Hub range can cost a resolver request. Stream the remainder after a bounded prefix.
    end = min(size, offset + _HUB_RANGE_REQUEST_LIMIT * range_size) if hub_file else size

    def fetch(start, end):
        if _download_cooldown(url):
            raise _RangeUnavailableError
        try:
            return _read_range(url, start, end, size, lambda: stopped() or cancelled.is_set())
        except HTTPError as error:
            try:
                if error.code == 429:
                    _note_download_throttle(url, error, 2)
                    cancelled.set()
            finally:
                error.close()
            raise

    concurrency = _range_concurrency(counts)
    workers = next(concurrency)
    with (
        ThreadPoolExecutor(max_workers=counts[-1]) as pool,
        path.open("ab") as stream,
    ):
        try:
            while offset < end:
                sample_start = offset
                sample_end = min(offset + _RANGE_SAMPLE_SIZE, end)
                ranges = (
                    (start, min(start + range_size, sample_end) - 1)
                    for start in range(offset, sample_end, range_size)
                )
                started_at = monotonic()
                pending = deque(pool.submit(fetch, *span) for span in islice(ranges, workers))
                while pending:
                    try:
                        block = pending.popleft().result()
                    except (OSError, http.client.HTTPException, _RangeUnavailableError):
                        if stopped():
                            raise InterruptedError("Download cancelled.") from None
                        # The sequential downloader can resume from this prefix.
                        return offset
                    if stopped():
                        raise InterruptedError("Download cancelled.")
                    if (span := next(ranges, None)) is not None:
                        pending.append(pool.submit(fetch, *span))
                    stream.write(block)
                    digest.update(block)
                    offset += len(block)
                    if on_progress:
                        on_progress(offset, size)
                elapsed = monotonic() - started_at
                workers = concurrency.send((offset - sample_start) / max(elapsed, 0.001))
        finally:
            cancelled.set()
    return offset


def _huggingface_file(url):
    parsed = urlsplit(url)
    if (parsed.scheme, parsed.netloc) != ("https", "huggingface.co"):
        return None
    parts = parsed.path.strip("/").split("/")
    repo_type = parts.pop(0).removesuffix("s") if parts[0] in {"datasets", "spaces"} else "model"
    if len(parts) < 5 or parts[2] != "resolve":
        return None
    filename = unquote("/".join(parts[4:]))
    if PurePosixPath(filename).is_absolute() or ".." in PurePosixPath(filename).parts:
        return None
    return repo_type, "/".join(parts[:2]), unquote(parts[3]), filename


def _download_xet(url, path, size, sha256, stopped, on_progress):
    if not (file := _huggingface_file(url)):
        return False
    # The optional installer can finish in this session before the app itself is restarted.
    from lopaca_optional_features import optional_python

    if not (python := optional_python(APP_DIR)):
        if not all(find_spec(name) for name in ("hf_xet", "huggingface_hub")):
            return False
        python = sys.executable
    # Preserve the existing startup signal for restarting interrupted model downloads.
    path.touch()
    # Isolate the native transfer so Stop can terminate it. local_dir keeps the file on
    # the destination filesystem and lets us publish it with a rename, without a cache copy.
    with TemporaryDirectory(prefix=".xet-", dir=path.parent) as staging:
        progress_path = Path(staging) / "progress"
        local_dir = Path(staging) / "download"
        with (
            progress_path.open("w") as output,
            progress_path.open() as updates,
            subprocess.Popen(
                [str(python), "-c", _XET_WORKER, url, *file, str(local_dir), str(size)],
                stdout=output,
                stderr=subprocess.DEVNULL,
            ) as process,
        ):
            received = 0
            atexit.register(process.kill)
            try:
                while process.poll() is None:
                    if stopped():
                        raise InterruptedError("Download cancelled.")
                    for update in updates:
                        if update.strip().isdigit():
                            current = min(int(update), size - 1)
                            if on_progress and current > received:
                                on_progress(current, size)
                            received = max(received, current)
                    with suppress(subprocess.TimeoutExpired):
                        process.wait(timeout=0.2)
            finally:
                if process.poll() is None:
                    process.kill()
                atexit.unregister(process.kill)
        if stopped():
            raise InterruptedError("Download cancelled.")
        if process.returncode:
            if on_progress and received:
                on_progress(0, size)
            return False
        downloaded = local_dir / file[-1]
        if not matches_download(downloaded, size=size, sha256=sha256, stopped=stopped):
            raise DownloadChecksumError("Xet download failed size or checksum verification.")
        downloaded.replace(path)
        if on_progress:
            on_progress(size, size)
        return True


class DownloadDiskSpaceError(OSError):
    """The destination has too little free space for a download."""


def is_disk_space_error(error):
    return isinstance(error, DownloadDiskSpaceError) or (
        isinstance(error, OSError) and error.errno == errno.ENOSPC
    )


def check_download_space(path, remaining):
    if shutil.disk_usage(path.parent).free < remaining + _DOWNLOAD_DISK_RESERVE:
        name = path.name.removesuffix(".download")
        raise DownloadDiskSpaceError(f"Not enough free space to download {name}.")


def download_verified_file(url, path, *, size, sha256, on_progress=None, stopped=lambda: False):
    """Resume a staged download and check its advertised size and checksum."""
    offset = path.stat().st_size if path.exists() else 0
    if offset > size:
        path.unlink()
        offset = 0
    check_download_space(path, size - offset)

    digest = _hash_file(path, stopped) if offset else hashlib.sha256()
    if stopped():
        raise InterruptedError("Download cancelled.")
    # Keep existing HTTP partials resumable and leave small transfers on the lightweight path.
    if not offset and size >= _RANGE_MINIMUM_SIZE and not _download_cooldown(url) and _download_xet(
        url, path, size, sha256, stopped, on_progress
    ):
        return
    if size - offset >= _RANGE_MINIMUM_SIZE and not _download_cooldown(url):
        offset = _download_ranges(url, path, size, offset, digest, stopped, on_progress)
    if offset < size:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with _open_download(url, headers, stopped) as response:
            if response.status == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError("Server returned an unexpected download range.")
            elif response.status == 200:
                # A server may ignore Range. Reuse the disk space of the partial file.
                if shutil.disk_usage(path.parent).free + offset < size + _DOWNLOAD_DISK_RESERVE:
                    raise DownloadDiskSpaceError("Not enough free space to restart this download.")
                offset = 0
                digest = hashlib.sha256()
            else:
                raise ValueError("Unexpected download response.")
            with path.open("ab" if offset else "wb") as stream:
                while block := response.read(1024**2):
                    if stopped():
                        raise InterruptedError("Download cancelled.")
                    offset += len(block)
                    if offset > size:
                        path.unlink(missing_ok=True)
                        raise ValueError("Download exceeds the advertised size.")
                    stream.write(block)
                    digest.update(block)
                    if on_progress:
                        on_progress(offset, size)
    if offset != size:
        raise OSError("Download interrupted; retry to resume.")
    if digest.hexdigest() != sha256:
        path.unlink(missing_ok=True)
        raise DownloadChecksumError(
            "Download checksum does not match the expected file; download discarded."
        )


def is_web_image_url(source):
    return source.lower().startswith(("http://", "https://"))


def _public_address(address):
    ip = ip_address(address)
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_global and not ip.is_multicast


class _PublicConnection(http.client.HTTPConnection):
    def __init__(self, host, port, tls, deadline):
        self.default_port = 443 if tls else 80
        super().__init__(host, port, timeout=_SOCKET_TIMEOUT)
        self.tls = tls
        self.deadline = deadline

    def connect(self):
        # Connect to a vetted IP directly. Keep the original hostname for Host and TLS.
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        for family, kind, protocol, _, address in addresses:
            if not _public_address(address[0]):
                continue
            remaining = self.deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Web download timed out.")
            sock = socket.socket(family, kind, protocol)
            try:
                sock.settimeout(min(self.timeout, remaining))
                sock.connect(address)
                if self.tls:
                    sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host)
            except OSError:
                sock.close()
                continue
            self.sock = sock
            return
        raise OSError("Could not connect to a public web host.")


def fetch_web_image(url):
    """Return the MIME type and bounded image bytes, rechecking each redirect."""
    mimes = supported_image_mimes()
    _, headers, data = _download_public(
        url, _HEADERS["Accept"], mimes.keys() | {"application/octet-stream"}, IMAGE_SIZE_LIMIT
    )
    return mimes.get(headers.get_content_type()), data


def fetch_web_video(url):
    mime = video_mime_type(unquote(urlsplit(url).path))
    if not mime:
        raise ValueError("Use a direct MP4 or WebM link.")
    with TemporaryFile(dir=APP_DIR if APP_DIR.is_dir() else None) as file:
        _download_public(
            url, mime, {mime, "application/octet-stream"}, VIDEO_SIZE_LIMIT,
            standard_ports=True, timeout=300, output=file,
        )
        file.seek(0)
        validate_video_container(mime, os.pread(file.fileno(), 8, 0))
        return os.fdopen(os.dup(file.fileno()), "rb")


def _probe_image(url, stopped):
    with suppress(OSError, ValueError):
        _, _, sample = _download_public(
            url, _HEADERS["Accept"], supported_image_mimes(), IMAGE_SIZE_LIMIT,
            standard_ports=True, sample=True, stopped=stopped,
        )
        return bool(sample)
    return False


def _download_public(
    url, accept, formats, size_limit, *, standard_ports=False, sample=False,
    timeout=_DOWNLOAD_TIMEOUT, stopped=lambda: False, sites=(), output=None,
):
    deadline = monotonic() + (_PAGE_CHECK_TIMEOUT if sample else timeout)
    too_large = (
        ValueError("The web response is too large.") if output is None
        else VideoLimitError("File size too large")
    )
    for _ in range(5):
        if stopped():
            raise InterruptedError("Web request interrupted.")
        parts = urlsplit(url)
        if not is_web_image_url(url) or not parts.hostname or parts.username is not None:
            raise ValueError("Use a public HTTP(S) URL.")
        if not _matches_sites(parts.hostname, sites):
            raise ValueError("The URL redirects outside the requested search sites.")
        tls = parts.scheme == "https"
        port = parts.port if parts.port is not None else (443 if tls else 80)
        if standard_ports and (len(url) > 4096 or port != (443 if tls else 80)):
            raise ValueError("Web pages require a standard HTTP or HTTPS port.")
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=")
        if parts.query:
            path += "?" + quote(parts.query, safe="/%?:@!$&'()*+,;=")

        try:
            with closing(_PublicConnection(parts.hostname, port, tls, deadline)) as connection:
                connection.request("GET", path, headers={**_HEADERS, "Accept": accept})
                with connection.getresponse() as response:
                    if response.status in _REDIRECTS and (
                        location := response.getheader("Location")
                    ):
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        raise OSError(f"The web host returned HTTP {response.status}.")
                    content_type = response.headers.get_content_type()
                    if content_type not in formats:
                        raise ValueError(
                            f"The URL returned an unsupported content type: {content_type}."
                        )
                    if response.length is not None and response.length > size_limit:
                        raise too_large
                    if sample:
                        return url, response.headers, response.read1(1024)
                    data = bytearray() if output is None else None
                    received = 0
                    while chunk := response.read1(min(65536, size_limit + 1 - received)):
                        received += len(chunk)
                        if received > size_limit:
                            raise too_large
                        if output is None:
                            data.extend(chunk)
                        else:
                            output.write(chunk)
                        if stopped():
                            raise InterruptedError("Web request interrupted.")
                        if monotonic() >= deadline:
                            raise TimeoutError("Web download timed out.")
                    return url, response.headers, bytes(data) if data is not None else None
        except http.client.HTTPException as exc:
            raise OSError("Invalid response from the web host.") from exc
    raise ValueError("Too many web redirects.")


def web_search_available():
    return all(find_spec(name) is not None for name in ("ddgs", "trafilatura"))


@cache
def _page_extractor():
    # Lopaca downloads pages itself and only uses Trafilatura for extraction.
    with _PAGE_IMPORT_LOCK, catch_warnings():
        filterwarnings(
            "ignore", message=r"SOCKS support in urllib3 requires .*PySocks",
            module=r"urllib3\.contrib\.socks$",
        )
        from trafilatura import extract, load_html
    return extract, load_html


def _check_page(url, stopped, sites=()):
    try:
        _, _, sample = _download_public(
            url, _PAGE_ACCEPT, _PAGE_TYPES, _PAGE_SIZE_LIMIT,
            standard_ports=True, sample=True, stopped=stopped, sites=sites,
        )
    except TimeoutError:
        return "slow"
    except (OSError, ValueError):
        return "unavailable"
    return "reachable" if sample else "unavailable"


def _result_size(result):
    return len(json.dumps(result, ensure_ascii=False).encode())


_WEB_DATE_BYTES = _result_size({"current_local_date": "0000-00-00"})


class WebSearch:
    """Keep source metadata and cleaned pages for the current reply."""

    def __init__(
        self, stopped, *, vector_rank=None, context_capacity=None, user_question="",
        previous_sources=(), on_evidence=None, on_import_error=None,
    ):
        self.stopped = stopped
        self.vector_rank = partial(vector_rank, cache={}) if vector_rank else None
        self.user_question = user_question[:450]
        self.previous_sources = previous_sources[:1]
        self.on_evidence = on_evidence
        self.on_import_error = on_import_error
        self.titles = {}
        self.news_metadata = {}
        self.pages = {}
        self.cited_sections = {}
        self.section_chunks = {}
        self.read_excerpts = {}
        self.page_access = {}
        self.avoid_pages = set()
        self.missed_scope = None
        self.passage_aliases = {}
        self.calls_left = _WEB_CALLS_PER_REPLY
        self.byte_budget = min(8000, max(1800, (context_capacity or 16384) // 2))
        self.bytes_left = self.byte_budget

    @property
    def remaining(self):
        return self.calls_left > 0 and self.bytes_left >= 650

    def _result_budget(self):
        return min(3200, self.byte_budget * 3 // 4, self.bytes_left) - 96 - _WEB_DATE_BYTES

    def __call__(self, query="", url="", focus="", links_only=False, kind="web"):
        if not all(isinstance(value, str) for value in (query, url, focus)):
            raise ValueError("Supply a search query, URL, or page focus as text.")
        if kind not in ("web", "images", "news"):
            raise ValueError("Choose web, images, or news for the search kind.")
        if not isinstance(links_only, bool):
            raise ValueError("Set links_only to true or false.")
        query, url, focus = query.strip(), url.strip(), focus.strip()
        if not (query or url):
            raise ValueError("Supply a search query or one URL.")
        if kind != "web" and (not query or url):
            raise ValueError("Use query for image and news searches. Use web to open a URL.")
        if kind == "images" and links_only:
            raise ValueError("Image searches already return image and source links.")
        if len(query) > 300:
            raise ValueError("Use a search query of at most 300 characters.")
        if links_only and not query:
            raise ValueError("Use links_only with a search query.")
        if url and not links_only and not focus:
            focus = query
        if len(focus) > 300:
            raise ValueError("Use a page focus of at most 300 characters.")
        if self.stopped():
            raise InterruptedError("Web request interrupted.")
        if not self.remaining:
            raise ValueError(
                "Web lookup limit reached for this reply. Use the evidence already found."
            )
        self.calls_left -= 1
        try:
            if kind == "images":
                result = self._search_images(query)
            elif kind == "news":
                result = self._search(query, focus, links_only, news=True)
            elif url and not links_only:
                try:
                    result = self._cached_evidence(query, focus, url=url) or self._read(url, focus)
                except (OSError, ValueError):
                    if not query:
                        raise
                    result = {}
                if query and not result.get("passages") and result.get("status") != "same_passages":
                    result = self._search(query, focus, False)
            else:
                result = (
                    (self._cached_evidence(query, focus) or self._previous_evidence(query, focus))
                    if not links_only else None
                ) or self._search(query, focus, links_only)
        except ImportError as exc:
            logging.getLogger(__name__).exception("Could not import optional web search libraries")
            if self.on_import_error:
                self.on_import_error(exc)
            raise OSError(
                "Web search libraries could not load. Reinstall Optional Features."
            ) from exc
        except (OSError, ValueError) as exc:
            result = {"error": _snippet(str(exc), 300)}
        if self.stopped():
            raise InterruptedError("Web request interrupted.")

        size = _result_size(result)
        if size > self._result_budget():
            result = {"error": "This source could not fit in the remaining web context."}
        if result.get("status") != "preview":
            first_url = None
            for passage in result.get("passages", ()):
                if passage.get("excerpt") and isinstance(passage.get("url"), str):
                    citation = passage["url"]
                    first_url = first_url or citation
                    if urlsplit(citation).fragment and citation in self.pages:
                        self.cited_sections.pop(citation, None)
                        self.cited_sections[citation] = passage["excerpt"]
            if self.on_evidence and first_url:
                self.on_evidence(first_url)
        result["current_local_date"] = date.today().isoformat()
        self.bytes_left -= _result_size(result)
        if not self.remaining:
            result["research_status"] = _WEB_FINISH
        return result

    def _cached_evidence(self, query, focus, *, url=""):
        """Reuse a cited section only when it contains the requested focus."""
        if not self.cited_sections or not focus or _SITE_FILTER.search(query):
            return None
        if _FRESH_WEB_QUERY.search(f"{query} {focus}"):
            return None
        from lopaca_rag import _literal_terms, _query_literals

        wanted = _query_literals(focus)
        scope = _query_literals(query) - wanted
        if not wanted or (not url and not scope):
            return None
        for citation in islice(reversed(self.cited_sections), 4):
            if self.stopped():
                raise InterruptedError("Web request interrupted.")
            if url and (
                urldefrag(citation)[0] != urldefrag(url)[0]
                or (urlsplit(url).fragment and url != citation)
            ):
                continue
            meta, text, anchors, _ = self.pages[citation]
            base = urldefrag(citation)[0]
            if base not in self.section_chunks or self.section_chunks[base][0] != text:
                self.section_chunks[base] = text, _web_chunks(text, "", _FOCUSED_CHUNK_CHARS)
            chunks = self.section_chunks[base][1]
            section_chunks = _linked_section(chunks, citation, anchors)
            if section_chunks is chunks:
                continue
            for section, first, last, body in section_chunks:
                prose = re.sub(r"(?m)^ {0,3}#{1,6}\s+.*$", "", _PASSAGE_LINK.sub("", body))
                literals = _literal_terms(prose)
                if not wanted <= literals or (
                    not url and not scope <= literals | _literal_terms(f"{meta['title']} {section}")
                ):
                    continue
                excerpt = _format_web_passage(text.splitlines(), section, first, last, body)
                if " ".join(excerpt.split()) in " ".join(self.cited_sections[citation].split()):
                    return {
                        "url": citation, "status": "same_passages",
                        "note": "Passages already returned. Use them or follow a relevant link.",
                    }
                result = {
                    "note": _WEB_EVIDENCE_NOTE,
                    "passages": [{**meta, "url": citation, "excerpt": excerpt}],
                }
                if _result_size(result) <= self._result_budget():
                    return result
        return None

    def _previous_evidence(self, query, focus):
        """Try one earlier verified page and at most one of its links."""
        if not self.previous_sources:
            return None
        urls, self.previous_sources = self.previous_sources, ()
        if _SITE_FILTER.search(query) or _FRESH_WEB_QUERY.search(
            f"{self.user_question} {query} {focus}"
        ):
            return None
        from lopaca_rag import _literal_terms, _query_literals, source_followup_terms

        terms = source_followup_terms(self.user_question)
        if not terms:
            return None
        original = " ".join(terms)
        wanted = _query_literals(original)
        url = urls[0]
        if not isinstance(url, str):
            return None

        def verified(pages):
            result = self._rank_pages(pages, original)
            if not result:
                return None
            passages = []
            for passage in result["passages"]:
                body = re.sub(r"(?m)^(?:Section: |#{1,6}\s+).*\n?", "", passage["excerpt"])
                if wanted <= _literal_terms(_PASSAGE_LINK.sub("", body)):
                    passages.append(passage)
            return {**result, "passages": passages} if passages else None

        try:
            host = urlsplit(url).hostname
            if not host:
                return None
            sites = (host,)
            page = self._load_page(url, "", original, timeout=1, sites=sites)
            if not page[1]:
                return None
            self._cache_page(url, page)
            if result := verified({url: page}):
                return result
            targets = _unvisited_links(
                {url: page}, f"{query} {focus} {original}", {urldefrag(url)[0]}, 1, targeted=True,
            ) or [
                link for link, (label, _) in page[3]
                if urlsplit(link).hostname == host and wanted <= _literal_terms(label)
                and urldefrag(link)[0] != urldefrag(url)[0]
            ][:1]
            if targets:
                linked = self._fetch_pages(targets, original, sites, timeout=1)
                return verified(linked)
        except InterruptedError:
            raise
        except (OSError, ValueError):
            # A stale or unreachable pointer should fall through to ordinary discovery.
            return None
        return None

    def _remember_passage_aliases(self, passages, query):
        from lopaca_rag import _query_literals

        requested = _query_literals(query)
        identifiers = set(_LINK_IDENTIFIER.findall(query.casefold())) & requested
        if not identifiers:
            return
        question = _query_literals(self.user_question)
        for passage in passages:
            title = _query_literals(passage.get("title", ""))
            if len(title & question) < 2:
                continue
            excerpt = passage["excerpt"].casefold()
            # Carry an identifier the model searched for only when the evidence
            # corroborates it in both the topic title and the passage.
            for identifier in identifiers & title:
                if re.search(rf"\b{identifier}\b", excerpt):
                    self.passage_aliases.setdefault(identifier, set()).update(requested)

    def _search(self, query, focus, links_only, *, news=False):
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        engine = DDGS(timeout=4)
        search = engine.news if news else engine.text
        backends = _NEWS_BACKENDS if news else _SEARCH_BACKENDS
        sites = tuple(site.lower().removeprefix("www.") for site in _SITE_FILTER.findall(query))
        scope = _SITE_FILTER.sub(" ", query).strip()
        variants = iter(_search_queries(query, scope, focus))
        attempts = [(next(variants), backends), (query, _SEARCH_FALLBACK)]
        attempts.extend((variant, backends) for variant in variants)
        relaxed = "" if news or links_only else _relaxed_search_query(
            scope, sites, self.user_question,
        )
        if relaxed and relaxed not in {variant.casefold() for variant, _ in attempts}:
            attempts.append((relaxed, backends))
        results, seen, failed = [], set(), set()
        for index, (variant, backend) in enumerate(attempts):
            if self.stopped():
                raise InterruptedError("Web request interrupted.")
            if index > 1 and results:
                break
            if variant == relaxed and failed == {"provider_unavailable"}:
                break
            try:
                found = search(variant, backend=backend, max_results=8)
            except (RatelimitException, TimeoutException):
                failed.add("provider_unavailable")
                continue
            except DDGSException:
                # DDGS also uses this exception when every backend returns nothing.
                failed.add("no_usable_results")
                continue
            if news:
                found = [
                    {**item, "href": item.get("url") or item.get("href", "")} for item in found
                ]
            candidates = _search_candidates(found, sites, scope, focus, news=news)
            if not candidates:
                failed.add("no_results_in_scope" if found and sites else "no_usable_results")
                continue
            fresh = [candidate for candidate in candidates if candidate["url"] not in seen]
            for result in fresh:
                url = result["url"]
                self.titles[url] = result["title"]
                if news:
                    self.news_metadata[url] = {
                        key: result[key] for key in ("listed_date", "publisher") if key in result
                    }
                seen.add(url)
            results.extend(fresh)
            if links_only:
                break
            if fresh and (evidence := self._search_evidence(
                fresh, scope, focus, sites, recover_scope=not news,
            )):
                return evidence
        if not results:
            if sites and not links_only and not news:
                self.missed_scope = (sites, scope)
            if "no_results_in_scope" in failed:
                return {
                    "status": "no_results_in_scope",
                    "error": "Search returned no usable results from the requested sites.",
                }
            if failed == {"provider_unavailable"}:
                return {
                    "status": "provider_unavailable",
                    "error": "The search providers timed out or rate-limited the request.",
                }
            return {"status": "no_usable_results", "error": "Search returned no usable results."}
        self._check_results(results, sites)
        result = self._with_links({}, results, limit=4)
        if not result:
            return {"error": "Search results could not fit in the remaining web context."}
        return result

    def _search_images(self, query):
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

        sites = tuple(site.lower().removeprefix("www.") for site in _SITE_FILTER.findall(query))
        try:
            found = DDGS(timeout=4).images(
                query, safesearch="moderate", backend="duckduckgo,bing", max_results=8,
            )
        except (RatelimitException, TimeoutException):
            return {"error": "The image search providers timed out or rate-limited the request."}
        except DDGSException:
            found = []
        candidates = {}
        for item in found:
            image, source = item.get("image"), item.get("url")
            if not (_search_image_link(image) and _search_image_link(source, sites)):
                continue
            candidates.setdefault(image, {
                "title": _snippet(item.get("title") or "", 160) or "Image",
                "image_url": image,
                "source_url": source,
            })
        pending = {
            _PAGE_CHECKS.submit(_probe_image, url, self.stopped): item
            for url, item in islice(candidates.items(), 5)
        }
        done, unfinished = wait(pending, timeout=_PAGE_CHECK_TIMEOUT + 0.25)
        for future in unfinished:
            future.cancel()
        available = (
            item for future, item in pending.items() if future in done and future.result()
        )
        result = self._with_links(
            {"note": "Embed selected image_url values as Markdown images. Cite each source_url."},
            available, limit=3, field="images",
        )
        if "images" not in result:
            return {"error": "No reachable image results fit this search."}
        return result

    def _with_links(self, result, leads, *, limit, field="links"):
        links = []
        for lead in leads:
            if _result_size({**result, field: [*links, lead]}) <= self._result_budget():
                links.append(lead)
            if len(links) == limit:
                break
        return {**result, field: links} if links else result

    def _search_evidence(self, results, query, focus, sites, *, recover_scope=True):
        from lopaca_rag import _query_literals

        missed_sites, prior_topic = (), ""
        if recover_scope and not sites and self.missed_scope:
            prior_sites, prior_query = self.missed_scope
            before, after = _query_literals(prior_query), _query_literals(query)
            if len(before & after) >= max(2, min(len(before), len(after)) // 2):
                missed_sites = prior_sites
                prior_topic = prior_query
                # A broader retry may find the requested source lower in the results.
                results = sorted(
                    results,
                    key=lambda item: _matches_sites(urlsplit(item["url"]).hostname, missed_sites),
                    reverse=True,
                )
        candidates = [
            result["url"] for result in results
            if not urlsplit(result["url"]).path.lower().endswith(".pdf")
        ][:_SEARCH_PAGE_LIMIT]
        pages = self._fetch_pages(candidates, focus, sites)
        # Keep the original question local. Discovery providers receive only
        # the model's explicit search query.
        link_query = " ".join(
            part for part in (query, focus, self.user_question, prior_topic) if part
        )
        if sites or missed_sites:
            topic = _query_literals(query)
            aliases = sorted(
                name for name, terms in self.passage_aliases.items() if len(topic & terms) >= 2
            )
            if aliases:
                link_query = " ".join([*aliases[:3], link_query])
        lookup = focus or link_query
        visited = {urldefrag(url)[0] for url in (*candidates, *pages)}
        scoped = {
            url: page for url, page in pages.items()
            if missed_sites and _matches_sites(urlsplit(url).hostname, missed_sites)
        }
        if missed_sites and not scoped:
            targets = _unvisited_links(pages, link_query, visited, 2, external_sites=missed_sites)
            if targets:
                scoped = self._fetch_pages(targets, focus, missed_sites)
                visited.update(urldefrag(url)[0] for url in scoped)
        if scoped:
            self.missed_scope = None
        frontier = scoped or pages
        for limit in (2, 1):
            targets = _unvisited_links(frontier, link_query, visited, limit)
            if not targets:
                break
            linked = self._fetch_pages(targets, focus, missed_sites if scoped else sites)
            (scoped or pages).update(linked)
            # Continue once through document landing pages, not through each
            # section fetched by an anchored link.
            frontier = {url: page for url, page in linked.items() if not urlsplit(url).fragment}
        if scoped and frontier:
            # A recovered site may end at a table of contents. Read its best
            # section link while still inside this search call.
            targets = _unvisited_links(frontier, link_query, visited, 1)
            if targets and urlsplit(targets[0]).fragment:
                scoped.update(self._fetch_pages(targets, focus, missed_sites))
        result = (self._rank_pages(scoped, lookup) if scoped else None) or self._rank_pages(
            pages, lookup,
        )
        if result:
            self._remember_passage_aliases(result["passages"], query)
            links = _unvisited_links({**pages, **scoped}, link_query, visited, 2)
            leads = [{"url": url} for url in links]
            leads.extend(_alternate_links(result["passages"], links, results, lookup, sites))
            result = self._with_links(result, leads, limit=4)
        return result

    def _fetch_pages(self, urls, focus, sites=(), *, timeout=_SEARCH_READ_TIMEOUT):
        pending = {
            url: _PAGE_CHECKS.submit(
                self._load_page, url, self.titles.get(url, ""),
                focus, timeout=timeout, sites=sites,
            )
            for url in urls if url not in self.pages
        }
        done, unfinished = wait(pending.values(), timeout=timeout + 0.25)
        for future in unfinished:
            future.cancel()
        for url, future in pending.items():
            if future not in done:
                self.page_access[url] = "slow"
                continue
            try:
                page = future.result()
            except (OSError, ValueError):
                self.page_access[url] = "unavailable"
                continue
            if page[1]:
                self._cache_page(url, page)
            else:
                self.page_access[url] = "slow" if page[0].get("status") == "timed_out" else (
                    "unavailable"
                )
        pages = {}
        for url in urls:
            if url in self.pages:
                page = self.pages[url]
                resolved_url = page[0]["url"]
                if _matches_sites(urlsplit(resolved_url).hostname, sites):
                    if news := self.news_metadata.get(url):
                        page = ({**page[0], **news}, *page[1:])
                    pages[resolved_url] = page
        return pages

    def _cache_page(self, requested_url, page):
        url = page[0]["url"]
        self.pages[requested_url] = self.pages[url] = page
        self.page_access[requested_url] = self.page_access[url] = "reachable"

    def _rank_pages(self, pages, query):
        from lopaca_rag import rank_page_passages

        if not pages:
            return []
        chunks = {url: _linked_section(_web_chunks(page[1], query), url, page[2])
                  for url, page in pages.items()}
        rows = rank_page_passages(
            query, chunks, vector_rank=self.vector_rank, stopped=self.stopped,
        )
        lines = {url: page[1].splitlines() for url, page in pages.items()}
        result = {"note": _WEB_EVIDENCE_NOTE, "passages": []}
        passages, seen, spans = result["passages"], set(), {}
        for url, section, first, last, body in rows:
            meta, _, anchors, _ = pages[url]
            if body.strip() in seen or any(
                start <= first <= end for start, end in spans.get(url, ())
            ):
                continue
            # Include an adjacent passage from the same section when it fits.
            # The matched paragraph may identify a topic and the next give the actual advice.
            following = next(
                (end for name, start, end, _ in chunks[url]
                 if name == section and first < start <= last + 1 and end > last),
                last,
            )
            excerpt = "\n".join(lines[url][first - 1:following])
            if following > last and len(excerpt.encode()) <= 850:
                body, last = excerpt, following
            citation = _section_url(url, section, anchors)
            entry = {
                **meta, "url": citation,
                "excerpt": _format_web_passage(lines[url], section, first, last, body),
            }
            if _result_size({**result, "passages": [*passages, entry]}) <= self._result_budget():
                passages.append(entry)
                seen.add(body.strip())
                spans.setdefault(url, []).append((first, last))
                self.pages[citation] = pages[url]
        return result if passages else None

    def _check_results(self, results, sites=()):
        pending = {
            _PAGE_CHECKS.submit(_check_page, url, self.stopped, sites): url
            for result in results
            if (url := result["url"]) not in self.page_access
        }
        done, unfinished = wait(pending, timeout=_PAGE_CHECK_TIMEOUT)
        for future in done:
            self.page_access[pending[future]] = future.result()
        for future in unfinished:
            # A queued check may have run out of time before reaching the network.
            if not future.cancel():
                self.page_access[pending[future]] = "slow"
        if self.stopped():
            raise InterruptedError("Web request interrupted.")
        has_alternative = any(
            self.page_access.get(result["url"]) == "reachable" for result in results
        )
        for result in results:
            url = result["url"]
            access = self.page_access.get(url, "unchecked")
            result["page_access"] = access
            if has_alternative and access in {"slow", "unavailable"}:
                self.avoid_pages.add(url)
            else:
                self.avoid_pages.discard(url)

    def _read(self, url, focus):
        if url in self.pages:
            page = self.pages[url]
        else:
            if url in self.avoid_pages and self.page_access[url] == "unavailable":
                return {
                    "url": url, "status": self.page_access[url],
                    "error": "The page failed the quick check. Read a reachable result instead.",
                }
            page = self._load_page(url, self.titles.get(url, ""), focus, timeout=8)
            if not page[1]:
                return page[0]
            self._cache_page(url, page)
        meta, text, anchors, _ = page
        passage = {**meta, "excerpt": ""}
        if fragment := urlsplit(url).fragment:
            passage["url"] = f"{urldefrag(meta['url'])[0]}#{fragment}"
        result = {"passages": [passage], "status": "preview"}
        budget = self._result_budget() - _result_size(result)
        excerpt, matched, section_url = _page_excerpt(
            passage["url"], text, anchors, focus, budget=min(budget, 2000),
            vector_rank=self.vector_rank, stopped=self.stopped,
        )
        passage.update(excerpt=excerpt, url=section_url)
        if matched:
            del result["status"]
            self.pages[section_url] = page
        if focus and excerpt:
            previous = self.read_excerpts.get(section_url)
            self.read_excerpts[section_url] = excerpt
            if excerpt == previous:
                result = {
                    "url": section_url, "status": "same_passages",
                    "note": "Passages already returned. Use them or follow a relevant link.",
                }
        if focus and (not matched or not urlsplit(section_url).fragment):
            link_query = f"{focus} {self.user_question}"
            if not fragment:
                linked = self._read_linked_section(page, link_query, focus)
                if linked:
                    return self._rank_pages({**linked, meta["url"]: page}, focus) or result
            links = ({"url": link} for link in _related_pages({meta["url"]: page}, link_query))
            result = self._with_links(result, links, limit=2)
        return result

    def _read_linked_section(self, page, query, focus):
        url = page[0]["url"]
        sites = (urlsplit(url).hostname,)
        pages = {url: page}
        visited = {urldefrag(url)[0]}
        deadline = monotonic() + 5
        # A document's landing page can lead to a separate table of contents.
        for _ in range(3):
            targets = _unvisited_links(pages, query, visited, 1, targeted=True)
            timeout = min(_SEARCH_READ_TIMEOUT, deadline - monotonic())
            if not targets or timeout <= 0:
                break
            pages = self._fetch_pages(targets, focus, sites, timeout=timeout)
            if any(urlsplit(url).fragment for url in pages):
                return pages
        return {}

    def _load_page(self, url, title, focus, *, timeout, sites=()):
        parts = urlsplit(url)
        pypi = (
            parts.scheme == "https" and parts.hostname == "pypi.org"
            and _PYPI_JSON_PATH.fullmatch(parts.path)
        )
        try:
            url, headers, data = _download_public(
                url, "application/json" if pypi else _PAGE_ACCEPT,
                {"application/json"} if pypi else _PAGE_TYPES, _PAGE_SIZE_LIMIT,
                standard_ports=True, timeout=timeout, stopped=self.stopped, sites=sites,
            )
        except TimeoutError:
            return {
                "url": url, "status": "timed_out",
                "error": "The page timed out. Try another source.",
            }, "", {}, ()
        result = {"title": title or urlsplit(url).hostname, "url": url}
        anchors, links = {}, ()
        if pypi:
            metadata = json.loads(data)
            try:
                info = metadata["info"]
                result["title"] = f"{info['name']} {info['version']} on PyPI"
                wheels = [
                    item["filename"] for item in metadata["urls"]
                    if item["filename"].endswith(".whl")
                ]
                if isinstance(info.get("release_url"), str) and info["release_url"]:
                    result["release_url"] = info["release_url"]
                dependencies = [
                    spec for spec in info.get("requires_dist") or []
                    if not re.fullmatch(r""".*;\s*extra == ['"][^'"]+['"]""", spec)
                ]
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError("The PyPI metadata could not be read.") from exc
            _rank_wheels(wheels, f"{focus} {self.user_question}")
            lines = [
                f"Requires-Python: {info.get('requires_python') or 'Not declared'}",
                f"Wheels ({len(wheels)} total):", *wheels[:1],
                "Requires-Dist (base install):", *(dependencies or ["None declared"]),
            ]
            if len(wheels) > 1:
                lines.extend(("More wheel filenames:", *wheels[1:10]))
            result.update(
                excerpt="", truncated=True, wheel_count=len(wheels),
                universal_wheel=any(
                    name.endswith(("-py3-none-any.whl", "-py2.py3-none-any.whl")) for name in wheels
                ),
                note="Wheel filenames may be omitted. Use listed files as positive evidence only.",
            )
            selected = []
            for line in lines:
                excerpt = "\n".join([*selected, line])
                if _result_size({"passages": [{**result, "excerpt": excerpt}]}) > (
                    self._result_budget()
                ):
                    break
                result["excerpt"] = excerpt
                selected.append(line)
            else:
                if len(wheels) <= 10:
                    del result["truncated"]
                    del result["note"]
            # The public JSON endpoint already supplies only the fields needed here.
            return {"passages": [result]}, "", anchors, links
        if headers.get_content_type() == "text/plain":
            charset = headers.get_content_charset() or "utf-8"
            try:
                text = data.decode(charset, errors="replace")
            except LookupError:
                text = data.decode("utf-8", errors="replace")
        else:
            extract, load_html = _page_extractor()
            tree = load_html(data)
            text = None
            if tree is not None:
                if page_title := _snippet(tree.findtext(".//title", ""), 200):
                    result["title"] = page_title
                result.update(_page_dates(tree, url))
                anchors, links = _page_links(tree, url)
                text = extract(
                    tree, url=url, output_format="markdown",
                    include_comments=False, include_links=True, deduplicate=True,
                )
        if not text or not text.strip():
            return {
                **result, "status": "unreadable",
                "error": "No main page text was extracted. Try another source.",
            }, "", anchors, links
        return result, text, anchors, links


def _rank_wheels(wheels, focus):
    words = set(re.findall(r"[a-z0-9]+", focus.casefold()))
    if words & {"arm64", "aarch64"}:
        words.update(("arm64", "aarch64"))
    if version := re.search(r"\b(?:cpython|python)\s+3\.(\d+)\b", focus, re.IGNORECASE):
        words.add(f"cp3{version[1]}")
    def relevance(filename):
        name = filename.casefold()
        platform = name.removesuffix(".whl").rsplit("-", 1)[-1]
        tags = set(re.findall(r"[a-z0-9]+", platform))
        return (
            len(words & tags) + ("linux" in words and "linux" in platform),
            len(words.intersection(re.findall(r"[a-z0-9]+", name))),
        )

    wheels.sort(key=relevance, reverse=True)


def _page_dates(tree, url):
    dates = {}
    # Publish only explicit metadata. General date detection can mistake examples,
    # copyright notices, or unrelated article links for the page's own date.
    for element in tree.xpath("//head/meta[@content] | //time[@itemprop][@datetime]"):
        key = element.get("property") or element.get("name") or element.get("itemprop") or ""
        value = element.get("content") or element.get("datetime") or ""
        if (field := _PAGE_DATE_FIELDS.get(key.lower())) and field not in dates:
            with suppress(ValueError):
                dates[field] = date.fromisoformat(value.strip()[:10]).isoformat()
    parts = urlsplit(url)
    if (
        "published_date" not in dates and parts.hostname == "github.com"
        and _GITHUB_RELEASE_PATH.fullmatch(parts.path)
    ):
        # The release header uses a different time element from signed commits.
        times = tree.xpath("//relative-time[@prefix='']/@datetime")
        if len(times) == 1:
            with suppress(ValueError):
                dates["published_date"] = date.fromisoformat(times[0][:10]).isoformat()
    return dates


def _heading_key(title):
    return " ".join(re.findall(r"\w+", re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", title).casefold()))


def _page_links(tree, url):
    anchors = {}
    for heading in tree.xpath("//h1 | //h2 | //h3 | //h4 | //h5 | //h6"):
        parent = heading.getparent()
        target = heading.get("id")
        if not target:
            target = next(iter(heading.xpath("./a[starts-with(@href, '#')]/@href")), "")[1:]
        if not target and parent.tag == "section":
            target = parent.get("id")
        if target:
            title = _heading_key("".join(heading.itertext()))
            if title:
                # Documentation generators can use a separate target right
                # before a heading for links from other chapters.
                aliases = [target]
                previous = heading.getprevious()
                if (
                    parent.tag == "section" and previous is not None and previous.tag == "span"
                    and (alternate := previous.get("id"))
                ):
                    aliases.append(alternate)
                anchors.setdefault(title, []).append(aliases)
    links = {}
    nodes = tree.xpath("//main//a[@href] | //article//a[@href]") or tree.xpath("//body//a[@href]")
    for node in nodes:
        with suppress(ValueError):
            dest = urljoin(url, node.get("href"))
            parts = urlsplit(dest)
            if (
                len(dest) <= 600 and parts.scheme in {"http", "https"}
                and parts.hostname and parts.username is None
                and urldefrag(dest)[0] != urldefrag(url)[0]
                and Path(parts.path).suffix.lower() not in {
                    ".pdf", ".zip", ".gz", ".svg", ".jpg", ".png",
                }
            ):
                label = " ".join("".join(node.itertext()).split())[:160]
                if label:
                    parent = node.getparent()
                    context = (
                        " ".join("".join(parent.itertext()).split())[:500]
                        if parent is not None and parent.tag in {"p", "li", "td"} else ""
                    )
                    links.setdefault(dest, (label, context))
    return anchors, tuple(links.items())


def _related_pages(pages, query, *, external_sites=(), targeted=False):
    from lopaca_rag import _query_literals

    terms = _query_literals(query)
    phrase = " " + " ".join(re.findall(r"\w+", query.casefold())) + " "
    identifiers = {term for term in terms if any(c.isalpha() for c in term)
                   and any(c.isdigit() for c in term)}
    # Documentation links can spell out a technical term and give its short
    # identifier in parentheses. Use that identifier to rank links in this batch.
    for _, _, _, links in pages.values():
        for _, (label, _) in links:
            if (alias := _LINK_ALIAS.fullmatch(label)) and (
                identifiers & _query_literals(alias[1])
            ):
                identifiers.add(alias[2].casefold())
    terms.update(identifiers)
    scores = {}
    for source, (_, _, _, links) in pages.items():
        source_host = urlsplit(source).hostname
        for url, (label, context) in links:
            parts = urlsplit(url)
            if external_sites:
                if not _matches_sites(parts.hostname, external_sites):
                    continue
            elif parts.hostname != source_host:
                continue
            clue = " ".join((label, parts.path.rsplit("/", 1)[-1], parts.fragment))
            direct = len(terms & _query_literals(clue))
            nearby = len(terms & _query_literals(context)) if parts.fragment else 0
            anchor_terms = _query_literals(re.sub(r"[-_]", " ", parts.fragment))
            # A section with a matching title/anchor is more promising than
            # a generic navigation page mentioning the same product.
            section_hits = terms & (anchor_terms | _query_literals(label)) if parts.fragment else ()
            specificity = len(identifiers.intersection(section_hits))
            label_terms = re.findall(r"\w+", label.casefold())
            named = len(label_terms) > 1 and (" " + " ".join(label_terms) + " ") in phrase
            if targeted and not (specificity or named):
                continue
            score = 2 * direct + min(nearby, 3) + min(len(section_hits) * 2, 4)
            if score >= 3:
                priority = (specificity, named, score)
                scores[url] = max(priority, scores.get(url, priority))
    return sorted(scores, key=scores.get, reverse=True)


def _unvisited_links(pages, query, visited, limit, *, external_sites=(), targeted=False):
    targets = []
    for url in _related_pages(pages, query, external_sites=external_sites, targeted=targeted):
        base = urldefrag(url)[0]
        if base in visited:
            continue
        visited.add(base)
        targets.append(url)
        if len(targets) == limit:
            break
    return targets


def _section_url(url, section, anchors):
    name = _heading_key(section.rsplit(" > ", 1)[-1])
    headings = anchors.get(name, [])
    return (
        f"{urldefrag(url)[0]}#{quote(headings[0][0], safe='-._~:')}"
        if len(headings) == 1 else url
    )


def _linked_section(chunks, url, anchors):
    fragment = unquote(urlsplit(url).fragment)
    if not fragment:
        return chunks
    titles = {
        title for title, headings in anchors.items()
        if len(headings) == 1 and fragment in headings[0]
    }
    return [
        chunk for chunk in chunks
        if _heading_key(chunk[0].rsplit(" > ", 1)[-1]) in titles
    ] or chunks


def _web_chunks(text, query, budget=2000):
    from lopaca_rag import _chunks, _terms

    chunks = list(_chunks(text, "page.md", min(_FOCUSED_CHUNK_CHARS if query else 600, budget), 80))
    if not query or set(_terms(query)) & {"bibliography", "citations", "footnotes", "references"}:
        return chunks
    # Numbered back-links are bibliography rows, not the article they cite.
    # Keep them available for reference lookups and as a fallback on list-only pages.
    body = [chunk for chunk in chunks if not _BIBLIOGRAPHY_BACKLINK.match(chunk[3])]
    return body or chunks


def _format_web_passage(lines, section, first, last, body):
    # Very long extracted paragraphs are indexed as multiple chunks with the
    # same line number. Restore the whole paragraph when it fits the result.
    if first == last or len(lines[first - 1]) > _FOCUSED_CHUNK_CHARS:
        original = "\n".join(lines[first - 1:last])
        if len(original.encode()) <= 850:
            body = original
    # Trafilatura emits Markdown tables. Include the original column headings
    # when the selected passage starts later in the table.
    if lines[first - 1].lstrip().startswith("|"):
        for j in range(first - 1, 0, -1):
            line = lines[j].strip()
            if not line.startswith("|"):
                break
            if _TABLE_RULE.fullmatch(line) and lines[j - 1].lstrip().startswith("|"):
                header = lines[j - 1] + "\n"
                if j != first - 1:
                    header += line + "\n"
                if len(header) <= 400:
                    body = header + body
                break
    if section and not body.lstrip().startswith("#"):
        body = f"Section: {section.rsplit(' > ', 1)[-1][:160]}\n\n" + body
    return body.strip()


def _page_excerpt(url, text, anchors, query, *, budget, vector_rank, stopped):
    from lopaca_rag import _query_literals, rank_page_passages

    terms = _query_literals(query)
    chunks = _web_chunks(text, query, budget)
    section_chunks = _linked_section(chunks, url, anchors)
    lines = text.splitlines()
    if section_chunks is not chunks:
        section, first, _, _ = section_chunks[0]
        last = section_chunks[-1][2]
        excerpt = "\n".join(lines[first - 1:last]).strip()
        citation = _section_url(url, section, anchors)
        size = _result_size(excerpt) - 2 + _result_size(citation) - _result_size(url)
        if size <= budget:
            return excerpt, True, citation
    chunks = section_chunks
    ranked = (
        rank_page_passages(query, {url: chunks}, vector_rank=vector_rank, stopped=stopped)
        if terms else []
    )
    if stopped():
        raise InterruptedError("Web request interrupted.")
    excerpts, seen, citation = [], set(), url
    fallback = ((url, section, first, last, body) for section, first, last, body in chunks[:2])
    for _, section, first, last, body in ranked or fallback:
        body = _format_web_passage(lines, section, first, last, body)
        if body in seen:
            continue
        cost = len(json.dumps(body, ensure_ascii=False).encode()) - 2 + (4 if excerpts else 0)
        if not excerpts:
            section_url = _section_url(url, section, anchors)
            cost += len(section_url.encode()) - len(url.encode())
        if cost <= budget:
            if not excerpts:
                citation = section_url
            excerpts.append((first, body))
            seen.add(body)
            budget -= cost
    excerpt = "\n\n".join(body for _, body in sorted(excerpts, key=lambda entry: entry[0]))
    return excerpt, bool(excerpt and (ranked or not terms)), citation


def _snippet(text, limit):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", text)).split())[:limit]


def _search_queries(query, scope, focus):
    from lopaca_rag import _terms

    yield query
    terms = _terms(scope)
    focus_terms = set(_terms(focus))
    concise = " ".join(terms) if '"' in scope else scope
    if len(terms) > 8:
        # Keep the subject and prioritize versions, platforms, and focus terms.
        ranked = sorted(
            terms[3:],
            key=lambda term: (any(char.isdigit() for char in term), term in focus_terms),
            reverse=True,
        )
        selected = set(terms[:3] + ranked[:5])
        concise = " ".join(term for term in terms if term in selected)
    seen = {query.casefold()}
    if concise and concise.casefold() not in seen:
        yield concise
        seen.add(concise.casefold())
    if len(terms) > 6:
        detail = next(
            (term for term in reversed(terms[2:]) if any(ch.isdigit() for ch in term)), "",
        )
        tail = [term for term in terms[2:] if not any(ch.isdigit() for ch in term)]
        description = sorted(tail, key=lambda term: term in focus_terms, reverse=True)[:2]
        compact = " ".join(terms[:2] + description + ([detail] if detail else []))
        if compact.casefold() not in seen:
            yield compact


def _relaxed_search_query(scope, sites, question):
    from lopaca_rag import _terms

    terms = _terms(scope)
    supplied = set(_terms(question))
    guessed = {
        term for term in terms if len(term) >= 3 and term.isalnum() and not term.isalpha()
        and not term.isdigit()
    } - supplied
    shared = [term for term in terms if term in supplied]
    if not guessed or len(shared) < 2:
        return ""
    # Try a broader discovery query only after a miss. Keep original identifiers,
    # versions and site restrictions, and leave the evidence query unchanged.
    essential = set(shared[:5])
    essential.update(term for term in shared if any(char.isdigit() for char in term))
    remaining = [term for term in terms if term not in guessed and term not in essential]
    if remaining:
        essential.add(remaining[-1])
    return " ".join([*(term for term in terms if term in essential),
                     *(f"site:{site}" for site in sites)])


def _search_image_link(url, sites=()):
    if not isinstance(url, str) or len(url) > 600 or re.search(r"[\s<>]", url):
        return False
    with suppress(ValueError):
        parts = urlsplit(url)
        if (
            parts.scheme in {"http", "https"} and parts.hostname and parts.username is None
            and _matches_sites(parts.hostname, sites)
            and parts.port in (None, 443 if parts.scheme == "https" else 80)
        ):
            with suppress(ValueError):
                return _public_address(parts.hostname)
            return "." in parts.hostname
    return False


def _search_candidates(found, sites, query="", focus="", *, news=False):
    from lopaca_rag import _query_literals

    results, seen = [], set()
    for item in found:
        raw_url = item.get("href", "")
        with suppress(ValueError):
            parts = urlsplit(raw_url)
            if (
                parts.scheme not in {"http", "https"}
                or not parts.hostname or parts.username is not None
                or not _matches_sites(parts.hostname, sites)
            ):
                continue
            # Keep functional URL parameters while dropping common tracking identifiers.
            params = "&".join(
                part for part in parts.query.split("&")
                if not (key := unquote(part.partition("=")[0]).lower()).startswith("utm_")
                and key not in {"fbclid", "gclid"}
            )
            url = parts._replace(query=params, fragment="").geturl()
            title = _snippet(item.get("title", ""), 200)
            snippet = _snippet(item.get("body", ""), 280)
            if url in seen or not title or len(url) > 600:
                continue
            seen.add(url)
            result = {"title": title, "url": url, "snippet": snippet}
            if news:
                if publisher := _snippet(item.get("source") or "", 120):
                    result["publisher"] = publisher
                if isinstance(published := item.get("date"), str):
                    with suppress(ValueError):
                        result["listed_date"] = date.fromisoformat(published[:10]).isoformat()
            results.append(result)
    topic = _query_literals(query)
    details = _query_literals(focus) - topic
    identifiers = {term for term in topic | details if any(char.isdigit() for char in term)}

    def relevance(result):
        title = _query_literals(result["title"])
        words = title | _query_literals(result["snippet"])
        return (
            len(words & topic) + len(title & topic)
            + len(words & details) + 2 * len(words & identifiers)
        )

    # Leave one slot for the provider's top hit. Snippet matches can favor
    # lookalike pages over the official source when the latter has a short snippet.
    results[1:] = sorted(results[1:], key=relevance, reverse=True)
    return _diverse_results(results)[:4]


def _matches_sites(host, sites):
    return not sites or bool(
        host and any(host == site or host.endswith("." + site) for site in sites)
    )


def _alternate_links(passages, related_links, candidates, query, sites):
    """Offer alternate leads without claiming they support the answer."""
    from lopaca_rag import _query_literals

    terms = _query_literals(query)
    used = {
        urldefrag(url)[0]
        for url in (*related_links, *(r["url"] for r in passages))
    }
    ranked = {}
    for evidence in passages:
        host = urlsplit(evidence["url"]).hostname
        for title, url in _PASSAGE_LINK.findall(evidence["excerpt"]):
            with suppress(ValueError):
                # Same-site navigation already has its own related-links list.
                if urlsplit(url).hostname == host:
                    continue
                score = len(terms & _query_literals(title + " " + unquote(url.rsplit("/", 1)[-1])))
                if score:
                    ranked.setdefault(url, ((1, score), title))
    for candidate in candidates:
        url, title = candidate["url"], candidate["title"]
        score = len(terms & _query_literals(title + " " + candidate["snippet"]))
        ranked.setdefault(url, ((0, score), title))
    ordered = sorted(ranked.items(), key=lambda item: item[1][0], reverse=True)
    for url, (_, title) in ordered:
        base = urldefrag(url)[0]
        with suppress(ValueError):
            parts = urlsplit(url)
            if (
                base not in used and len(url) <= 600 and parts.scheme in {"http", "https"}
                and parts.hostname and parts.username is None
                and _matches_sites(parts.hostname, sites)
            ):
                used.add(base)
                yield {"title": _snippet(title, 100), "url": url}


def _diverse_results(results):
    """Preserve provider order and give alternative sources room on the shortlist."""
    ranked, fingerprints = [], []
    for rank, result in enumerate(results):
        host = urlsplit(result["url"]).hostname.removeprefix("www.")
        title, snippet = (
            set(re.findall(r"\w+(?:[.-]\w+)*", result[field].casefold()))
            for field in ("title", "snippet")
        )
        identifiers = {word for word in title | snippet if any(char.isdigit() for char in word)}
        penalty = 0
        for old_host, old_title, old_snippet, old_ids in fingerprints:
            if identifiers != old_ids or len(snippet & old_snippet) < 6:
                continue
            if (
                len(title & old_title) < 0.85 * len(title | old_title)
                or len(snippet & old_snippet) < 0.85 * len(snippet | old_snippet)
            ):
                continue
            if host == old_host:
                penalty = len(results)
                break
            penalty = 2
        fingerprints.append((host, title, snippet, identifiers))
        ranked.append((rank + penalty, penalty, rank))
    return [results[rank] for _, _, rank in sorted(ranked)[:5]]
