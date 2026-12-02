"""Web search, page reading, and Internet downloads."""

import atexit
import errno
import hashlib
import http.client
import json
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
from functools import cache, partial
from html import unescape
from importlib.util import find_spec
from ipaddress import ip_address
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit
from urllib.request import Request, urlopen
from warnings import catch_warnings, filterwarnings

from images import IMAGE_SIZE_LIMIT, supported_image_mimes
from settings import APP_DIR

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
_FOCUSED_CHUNK_CHARS = 360
_SITE_FILTER = re.compile(r"(?:^|\s)site:([a-zA-Z0-9.-]+)(?=\s|$)", re.IGNORECASE)
_LINK_ALIAS = re.compile(r"(.+?)\s*\(([a-z]+\d+[a-z\d]*)\)", re.IGNORECASE)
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
_WEB_FINISH = "Stop looking. Answer what you can. Say what you couldn't verify."
_WEB_EVIDENCE_NOTE = (
    "These excerpts were read from the linked pages. If they contain the requested wording "
    "and link, quote and cite them now. Open a page only for evidence missing here."
)
_PYPI_JSON_PATH = re.compile(r"/pypi/[\w.-]+(?:/[\w.!+-]+)?/json/?")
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


class DownloadChecksumError(ValueError):
    pass


class _RangeUnavailableError(Exception):
    pass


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


def _range_concurrency():
    """Compare equal-size samples and recheck periodically or after a slowdown."""
    preferred = _RANGE_WORKER_COUNTS[0]
    while True:
        speeds = {preferred: (yield preferred)}
        for workers in _RANGE_WORKER_COUNTS:
            if workers not in speeds:
                speeds[workers] = yield workers

        # A small speed difference does not justify extra connections and buffers.
        cutoff = max(speeds.values()) * 0.85
        preferred = next(workers for workers in _RANGE_WORKER_COUNTS if speeds[workers] >= cutoff)
        for _ in range(_RANGE_SAMPLES_BETWEEN_PROBES):
            speed = yield preferred
            if speed < speeds[preferred] * 0.6:
                break


def _download_ranges(url, path, size, offset, digest, stopped, on_progress):
    """Append completed ranges in order so the staged file always remains resumable."""
    cancelled = Event()

    def fetch(start, end):
        return _read_range(url, start, end, size, lambda: stopped() or cancelled.is_set())

    concurrency = _range_concurrency()
    workers = next(concurrency)
    with (
        ThreadPoolExecutor(max_workers=_RANGE_WORKER_COUNTS[-1]) as pool,
        path.open("ab") as stream,
    ):
        try:
            while offset < size:
                sample_start = offset
                sample_end = min(offset + _RANGE_SAMPLE_SIZE, size)
                ranges = (
                    (start, min(start + _RANGE_SIZE, sample_end) - 1)
                    for start in range(offset, sample_end, _RANGE_SIZE)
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
    from optional_features import optional_python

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
    if not offset and size >= _RANGE_MINIMUM_SIZE and _download_xet(
        url, path, size, sha256, stopped, on_progress
    ):
        return
    if size - offset >= _RANGE_MINIMUM_SIZE:
        offset = _download_ranges(url, path, size, offset, digest, stopped, on_progress)
    if offset < size:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with urlopen(Request(url, headers=headers), timeout=60) as response:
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


def _download_public(
    url, accept, formats, size_limit, *, standard_ports=False, sample=False,
    timeout=_DOWNLOAD_TIMEOUT, stopped=lambda: False, sites=(),
):
    deadline = monotonic() + (_PAGE_CHECK_TIMEOUT if sample else timeout)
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
                        raise ValueError("The web response is too large.")
                    if sample:
                        return url, response.headers, response.read1(1024)
                    data = bytearray()
                    while chunk := response.read1(min(65536, size_limit + 1 - len(data))):
                        data.extend(chunk)
                        if len(data) > size_limit:
                            raise ValueError("The web response is too large.")
                        if stopped():
                            raise InterruptedError("Web request interrupted.")
                        if monotonic() >= deadline:
                            raise TimeoutError("Web download timed out.")
                    return url, response.headers, bytes(data)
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


class WebSearch:
    """Keep source metadata and cleaned pages for the current reply."""

    def __init__(self, stopped, *, vector_rank=None, context_capacity=None, user_question=""):
        self.stopped = stopped
        self.vector_rank = partial(vector_rank, cache={}) if vector_rank else None
        self.user_question = user_question[:450]
        self.titles = {}
        self.pages = {}
        self.read_excerpts = {}
        self.page_access = {}
        self.avoid_pages = set()
        self.calls_left = _WEB_CALLS_PER_REPLY
        self.byte_budget = min(8000, max(1800, (context_capacity or 16384) // 2))
        self.bytes_left = self.byte_budget

    @property
    def remaining(self):
        return self.calls_left > 0 and self.bytes_left >= 650

    def _result_budget(self):
        return min(3200, self.byte_budget * 3 // 4, self.bytes_left) - 96

    def __call__(self, query="", url="", focus="", snippets_only=False):
        if not all(isinstance(value, str) for value in (query, url, focus)):
            raise ValueError("Supply a search query, URL, or page focus as text.")
        if not isinstance(snippets_only, bool):
            raise ValueError("Set snippets_only to true or false.")
        query, url, focus = query.strip(), url.strip(), focus.strip()
        if bool(query) == bool(url):
            raise ValueError("Supply either a search query or one URL.")
        if snippets_only and url:
            raise ValueError("Use snippets_only with a search query.")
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
            result = (
                self._search(query, focus, snippets_only) if query else self._read(url, focus)
            )
        except ImportError as exc:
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
            size = _result_size(result)
        self.bytes_left -= size
        if not self.remaining:
            result["research_status"] = _WEB_FINISH
        return result

    def _search(self, query, focus, snippets_only):
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        if len(query) > 300:
            raise ValueError("Use a search query of at most 300 characters.")
        engine = DDGS(timeout=4)
        options = {"backend": "duckduckgo,brave,yahoo", "max_results": 8}
        sites = tuple(site.lower().removeprefix("www.") for site in _SITE_FILTER.findall(query))
        scope = _SITE_FILTER.sub(" ", query).strip()
        results = []
        for variant in _search_queries(query, scope, focus):
            if self.stopped():
                raise InterruptedError("Web request interrupted.")
            if not variant:
                continue
            with suppress(DDGSException):
                results = _search_candidates(engine.text(variant, **options), sites)
            if results:
                break
        if not results:
            raise OSError("Web search is unavailable or returned no results. Try another query.")
        for result in results:
            self.titles[result["url"]] = result["title"]
        if not snippets_only and (evidence := self._search_evidence(results, scope, focus, sites)):
            return evidence
        self._check_results(results, sites)
        selected = []
        for result in results:
            if _result_size({"results": [*selected, result]}) <= self._result_budget():
                selected.append(result)
        if not selected:
            return {"error": "Search results could not fit in the remaining web context."}
        return {"results": selected}

    def _search_evidence(self, results, query, focus, sites):
        candidates = [
            result["url"] for result in results
            if not urlsplit(result["url"]).path.lower().endswith(".pdf")
        ][:_SEARCH_PAGE_LIMIT]
        pages = self._fetch_pages(candidates, focus, sites)
        # Keep the original question local. Discovery providers receive only
        # the model's explicit search query.
        lookup = focus or " ".join(part for part in (query, self.user_question) if part)
        link_query = f"{query} {focus}" if focus else lookup
        visited = {urldefrag(url)[0] for url in (*candidates, *pages)}
        frontier = pages
        for limit in (2, 1):
            targets = _unvisited_links(frontier, link_query, visited, limit)
            if not targets:
                break
            linked = self._fetch_pages(targets, focus, sites)
            pages.update(linked)
            # Continue once through document landing pages, not through each
            # section fetched by an anchored link.
            frontier = {url: page for url, page in linked.items() if not urlsplit(url).fragment}
        result = self._rank_pages(pages, lookup)
        if result:
            links = _unvisited_links(pages, link_query, visited, 2)
            if links and _result_size({**result, "related_links": links}) <= self._result_budget():
                result["related_links"] = links
            alternatives = []
            for source in _other_sources(result, results, lookup, sites):
                option = [*alternatives, source]
                if _result_size({**result, "other_sources": option}) <= self._result_budget():
                    alternatives.append(source)
                if len(alternatives) == 2:
                    break
            if alternatives:
                result["other_sources"] = alternatives
        return result

    def _fetch_pages(self, urls, focus, sites=()):
        pending = {
            url: _PAGE_CHECKS.submit(
                self._load_page, url, self.titles.get(url, ""),
                focus, timeout=_SEARCH_READ_TIMEOUT, sites=sites,
            )
            for url in urls if url not in self.pages
        }
        done, unfinished = wait(pending.values(), timeout=_SEARCH_READ_TIMEOUT + 0.25)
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
                    pages[resolved_url] = page
        return pages

    def _cache_page(self, requested_url, page):
        url = page[0]["url"]
        self.pages[requested_url] = self.pages[url] = page
        self.page_access[requested_url] = self.page_access[url] = "reachable"

    def _rank_pages(self, pages, query):
        from rag import rank_page_passages

        if not pages:
            return []
        chunks = {url: _linked_section(_web_chunks(page[1], query), url, page[2])
                  for url, page in pages.items()}
        rows = rank_page_passages(
            query, chunks, vector_rank=self.vector_rank, stopped=self.stopped,
        )
        lines = {url: page[1].splitlines() for url, page in pages.items()}
        result = {"origin": "fetched_page_text", "note": _WEB_EVIDENCE_NOTE, "evidence": []}
        evidence, seen, spans = result["evidence"], set(), {}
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
            if _result_size({**result, "evidence": [*evidence, entry]}) <= self._result_budget():
                evidence.append(entry)
                seen.add(body.strip())
                spans.setdefault(url, []).append((first, last))
                self.pages[citation] = pages[url]
        return result if evidence else None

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
        result = {**meta, "excerpt": "", "status": "no_query_match"}
        if fragment := urlsplit(url).fragment:
            result["url"] = f"{urldefrag(meta['url'])[0]}#{fragment}"
        budget = self._result_budget() - _result_size(result)
        excerpt, matched, section_url = _page_excerpt(
            result["url"], text, anchors, focus, budget=min(budget, 2000),
            vector_rank=self.vector_rank, stopped=self.stopped,
        )
        result.update(excerpt=excerpt, url=section_url)
        if matched:
            del result["status"]
        if focus and excerpt:
            previous = self.read_excerpts.get(section_url)
            self.read_excerpts[section_url] = excerpt
            if excerpt == previous:
                result = {
                    "url": section_url, "status": "same_passages",
                    "note": "Passages already returned. Use them or follow a relevant link.",
                }
        if focus and (not matched or not urlsplit(section_url).fragment):
            links = _related_pages({meta["url"]: page}, focus)[:2]
            if links and _result_size({**result, "related_links": links}) <= self._result_budget():
                result["related_links"] = links
        return result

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
                dependencies = [
                    spec for spec in info.get("requires_dist") or []
                    if not re.fullmatch(r""".*;\s*extra == ['"][^'"]+['"]""", spec)
                ]
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError("The PyPI metadata could not be read.") from exc
            # Ignore descriptions and old releases. Report package metadata and
            # list the artifacts most relevant to the requested platform.
            terms = set(re.findall(r"[a-z0-9]+", focus.lower()))
            wheels.sort(key=lambda name: -len(
                terms.intersection(re.findall(r"[a-z0-9]+", name.lower()))
            ))
            lines = [
                f"Requires-Python: {info.get('requires_python') or 'Not declared'}",
                f"Wheels ({len(wheels)} total):", *wheels[:10],
                "Requires-Dist (base install):", *(dependencies or ["None declared"]),
            ]
            result.update(excerpt="", truncated=True)
            selected = []
            for line in lines:
                excerpt = "\n".join([*selected, line])
                if _result_size({**result, "excerpt": excerpt}) > self._result_budget():
                    break
                result["excerpt"] = excerpt
                selected.append(line)
            else:
                if len(wheels) <= 10:
                    del result["truncated"]
            # The public JSON endpoint already supplies only the fields needed here.
            return result, "", anchors, links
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
                result.update(_page_dates(tree))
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


def _page_dates(tree):
    dates = {}
    # Publish only explicit metadata. General date detection can mistake examples,
    # copyright notices, or unrelated article links for the page's own date.
    for element in tree.xpath("//head/meta[@content] | //time[@itemprop][@datetime]"):
        key = element.get("property") or element.get("name") or element.get("itemprop") or ""
        value = element.get("content") or element.get("datetime") or ""
        if (field := _PAGE_DATE_FIELDS.get(key.lower())) and field not in dates:
            with suppress(ValueError):
                dates[field] = date.fromisoformat(value.strip()[:10]).isoformat()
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
    host = urlsplit(url).hostname
    nodes = tree.xpath("//main//a[@href] | //article//a[@href]") or tree.xpath("//body//a[@href]")
    for node in nodes:
        with suppress(ValueError):
            dest = urljoin(url, node.get("href"))
            parts = urlsplit(dest)
            if (
                len(dest) <= 600 and parts.scheme in {"http", "https"}
                and parts.hostname == host and parts.username is None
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


def _related_pages(pages, query):
    from rag import _query_literals

    terms = _query_literals(query)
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
    for _, _, _, links in pages.values():
        for url, (label, context) in links:
            parts = urlsplit(url)
            clue = " ".join((label, parts.path.rsplit("/", 1)[-1], parts.fragment))
            direct = len(terms & _query_literals(clue))
            nearby = len(terms & _query_literals(context)) if parts.fragment else 0
            anchor_terms = _query_literals(re.sub(r"[-_]", " ", parts.fragment))
            # A section with a matching title/anchor is more promising than
            # a generic navigation page mentioning the same product.
            section_hits = terms & (anchor_terms | _query_literals(label)) if parts.fragment else ()
            specificity = len(identifiers.intersection(section_hits))
            score = 2 * direct + min(nearby, 3) + min(len(section_hits) * 2, 4)
            if score >= 3:
                priority = (specificity, score)
                scores[url] = max(priority, scores.get(url, (0, 0)))
    return sorted(scores, key=scores.get, reverse=True)


def _unvisited_links(pages, query, visited, limit):
    targets = []
    for url in _related_pages(pages, query):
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
    from rag import _chunks, _terms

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
    from rag import _query_literals, rank_page_passages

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
    from rag import _terms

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


def _search_candidates(found, sites):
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
            results.append({"title": title, "url": url, "snippet": snippet})
    return _diverse_results(results)[:4]


def _matches_sites(host, sites):
    return not sites or bool(
        host and any(host == site or host.endswith("." + site) for site in sites)
    )


def _other_sources(result, candidates, query, sites):
    """Offer alternate leads without claiming they support the answer."""
    from rag import _query_literals

    terms = _query_literals(query)
    used = {
        urldefrag(url)[0]
        for url in (*result.get("related_links", ()), *(r["url"] for r in result["evidence"]))
    }
    ranked = {}
    for evidence in result["evidence"]:
        host = urlsplit(evidence["url"]).hostname
        for title, url in _PASSAGE_LINK.findall(evidence["excerpt"]):
            with suppress(ValueError):
                # Same-site navigation already has its own related-links list.
                if urlsplit(url).hostname == host:
                    continue
                score = len(terms & _query_literals(title + " " + unquote(url.rsplit("/", 1)[-1])))
                if score:
                    ranked.setdefault(url, ((1, score), title, "linked_from_excerpt"))
    for candidate in candidates:
        url, title = candidate["url"], candidate["title"]
        score = len(terms & _query_literals(title + " " + candidate["snippet"]))
        ranked.setdefault(url, ((0, score), title, "search_result"))
    ordered = sorted(ranked.items(), key=lambda item: item[1][0], reverse=True)
    for url, (_, title, origin) in ordered:
        base = urldefrag(url)[0]
        with suppress(ValueError):
            parts = urlsplit(url)
            if (
                base not in used and len(url) <= 600 and parts.scheme in {"http", "https"}
                and parts.hostname and parts.username is None
                and _matches_sites(parts.hostname, sites)
            ):
                used.add(base)
                yield {"title": _snippet(title, 100), "url": url, "origin": origin}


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
