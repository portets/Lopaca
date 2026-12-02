"""Web search, page reading, and Internet downloads."""

import atexit
import errno
import hashlib
import http.client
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
from html import unescape
from importlib.util import find_spec
from ipaddress import ip_address
from itertools import islice
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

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
    url, accept, formats, size_limit, *, standard_ports=False, sample=False, stopped=lambda: False
):
    deadline = monotonic() + (_PAGE_CHECK_TIMEOUT if sample else _DOWNLOAD_TIMEOUT)
    for _ in range(5):
        if stopped():
            raise InterruptedError("Web request interrupted.")
        parts = urlsplit(url)
        if not is_web_image_url(url) or not parts.hostname or parts.username is not None:
            raise ValueError("Use a public HTTP(S) URL.")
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


def _check_page(url, stopped):
    try:
        _, _, sample = _download_public(
            url, _PAGE_ACCEPT, _PAGE_TYPES, _PAGE_SIZE_LIMIT,
            standard_ports=True, sample=True, stopped=stopped,
        )
    except TimeoutError:
        return "slow"
    except (OSError, ValueError):
        return "unavailable"
    return "reachable" if sample else "unavailable"


class WebSearch:
    """Keep source titles and the corresponding search query for the current reply."""

    def __init__(self, stopped):
        self.stopped = stopped
        self.sources = {}
        self.page_access = {}
        self.avoid_pages = set()
        self.remaining = _WEB_CALLS_PER_REPLY

    def __call__(self, query="", url=""):
        if not isinstance(query, str) or not isinstance(url, str):
            raise ValueError("Supply a search query or a URL as text.")
        query, url = query.strip(), url.strip()
        if bool(query) == bool(url):
            raise ValueError("Supply either a search query or one URL.")
        if self.stopped():
            raise InterruptedError("Web request interrupted.")
        if not self.remaining:
            raise ValueError(
                "Web lookup limit reached for this reply. Use the evidence already found."
            )
        self.remaining -= 1
        try:
            return self._search(query) if query else self._read(url)
        except ImportError as exc:
            raise OSError(
                "Web search libraries could not load. Reinstall Optional Features."
            ) from exc

    def _search(self, query):
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException

        if len(query) > 300:
            raise ValueError("Use a search query of at most 300 characters.")
        try:
            # Limit the number of upstream engines contacted on each lookup.
            found = DDGS(timeout=4).text(query, backend="duckduckgo,brave,yahoo", max_results=8)
        except DDGSException as exc:
            raise OSError(
                "Web search is unavailable or returned no results. Try another query."
            ) from exc
        if self.stopped():
            raise InterruptedError("Web request interrupted.")
        results, seen = [], set()
        for item in found:
            raw_url = item.get("href", "")
            with suppress(ValueError):
                parts = urlsplit(raw_url)
                if (
                    parts.scheme not in {"http", "https"}
                    or not parts.hostname or parts.username is not None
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
                snippet = _snippet(item.get("body", ""), 550)
                if url in seen or not title or len(url) > 2048:
                    continue
                seen.add(url)
                results.append({"title": title, "url": url, "snippet": snippet})
        results = _diverse_results(results)
        self._check_results(results)
        for result in results:
            self.sources[result["url"]] = (result["title"], query)
        return {"query": query, "results": results}

    def _check_results(self, results):
        pending = {
            _PAGE_CHECKS.submit(_check_page, url, self.stopped): url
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

    def _read(self, url):
        from trafilatura import extract, load_html

        if url in self.avoid_pages:
            return {
                "url": url, "status": self.page_access[url],
                "error": "The page failed the quick check. Read a reachable result instead.",
            }
        title, query = self.sources.get(url, ("", ""))
        try:
            url, headers, data = _download_public(
                url, _PAGE_ACCEPT, _PAGE_TYPES, _PAGE_SIZE_LIMIT,
                standard_ports=True, stopped=self.stopped,
            )
        except TimeoutError:
            return {
                "url": url, "status": "timed_out",
                "error": "The page timed out. Try another source.",
            }
        result = {"title": title or urlsplit(url).hostname, "url": url}
        if headers.get_content_type() == "text/plain":
            charset = headers.get_content_charset() or "utf-8"
            try:
                text = data.decode(charset, errors="replace")
            except LookupError:
                text = data.decode("utf-8", errors="replace")
        else:
            tree = load_html(data)
            text = None
            if tree is not None:
                if page_title := _snippet(tree.findtext(".//title", ""), 200):
                    result["title"] = page_title
                result.update(_page_dates(tree))
                text = extract(
                    tree, url=url, output_format="markdown", favor_precision=True,
                    include_comments=False, deduplicate=True,
                )
        if not text or not text.strip():
            return {
                **result, "status": "unreadable",
                "error": "No main page text was extracted. Try another source.",
            }
        excerpt, matched = _page_excerpt(text, query)
        result["excerpt"] = excerpt
        if not matched:
            result["status"] = "no_query_match"
            result["note"] = "The cleaned text did not match the search terms. This is a preview."
        return result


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


def _page_excerpt(text, query):
    from rag import _chunks, _literal_terms, _query_literals

    terms = _query_literals(query)
    if not terms:
        return text[:3600], True
    chunks = list(_chunks(text, "page.md", 1000, 0))
    scores = [
        len(terms & _literal_terms(section + "\n" + body)) for section, _, _, body in chunks
    ]
    best = sorted(range(len(chunks)), key=scores.__getitem__, reverse=True)[:3]
    if not any(scores):
        return text[:3600], False

    # Trafilatura emits Markdown tables. Restore their column headings when the
    # highest-scoring chunk starts further down a table.
    lines = text.splitlines()
    excerpts, remaining = [], 3600
    for i in best:
        if scores[i] == 0:
            continue
        section, first, _, body = chunks[i]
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
            body = f"Section: {section[:200]}\n\n" + body
        body = body.strip()
        if len(body) <= remaining:
            excerpts.append((i, body))
            remaining -= len(body) + 2
    return "\n\n".join(body for _, body in sorted(excerpts)), True


def _snippet(text, limit):
    return " ".join(unescape(re.sub(r"<[^>]+>", " ", text)).split())[:limit]


def _diverse_results(results):
    """Preserve provider order and give alternative sources room on the shortlist."""
    selected, deferred, fingerprints = [], [], []
    for result in results:
        host = urlsplit(result["url"]).hostname.removeprefix("www.")
        words = set(re.findall(r"\w+(?:[.-]\w+)*", result["title"].casefold()))
        identifiers = {word for word in words if any(char.isdigit() for char in word)}
        snippet = result["snippet"].casefold()
        for old_host, old_words, old_ids, old_snippet in fingerprints:
            if identifiers != old_ids:
                continue
            identical_text = len(snippet) >= 80 and snippet == old_snippet and words == old_words
            shared = len(words & old_words)
            similar_title = words == old_words or (
                shared >= 4 and shared >= 0.75 * len(words | old_words)
            )
            if identical_text or (host == old_host and similar_title):
                deferred.append(result)
                break
        else:
            selected.append(result)
            fingerprints.append((host, words, identifiers, snippet))
            if len(selected) == 5:
                break
    return (selected + deferred)[:5]
