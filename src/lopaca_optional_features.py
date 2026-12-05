"""Install optional libraries in a local environment for Lopaca."""

import json
import logging
import os
import site
import subprocess
import sys
from contextlib import suppress
from http.client import HTTPException
from importlib import invalidate_caches
from pathlib import Path
from shutil import which
from tarfile import TarError
from tempfile import TemporaryDirectory

from lopaca_platforms import MissingDependencyError, SystemDependency
from lopaca_rag import _OPTIONAL_COMPRESSION_LIBRARIES, DOCUMENT_LIBRARIES
from lopaca_server_builds import _extract, _server_arch
from lopaca_web import download_verified_file

_UV_VERSION = "0.10.12"
_UV_ASSETS = {
    "x64": ("x86_64", 22848740, "ec72570c9d1f33021aa80b176d7baba390de2cfeb1abcbefca346d563bf17484"),
    "arm64": (
        "aarch64",
        21389445,
        "0ed7d20f49f6b9b60d45fdfcac28f3ac01a671a6ef08672401ed2833423fea2a",
    ),
}
_OPTIONAL_REQUIREMENTS = (
    dict(DOCUMENT_LIBRARIES.values())
    | dict(_OPTIONAL_COMPRESSION_LIBRARIES.values())
    | {
        "py7zr": "py7zr>=1.1.4",
        "hf_xet": "hf_xet>=1.7",
        "huggingface_hub": "huggingface_hub>=1.0",
        "ocrmypdf": "ocrmypdf>=17",
        "pypdfium2": "pypdfium2",
        "PIL": "Pillow",
        "numpy": "numpy",
        "conan": "conan>=2",
        "ddgs": "ddgs>=9.16.1",
        "trafilatura": "trafilatura>=2.4",
    }
)
_READY_VERSION = "5"
_PROBE = r"""
import json
import re
from importlib import import_module
from importlib.metadata import version
import sys

missing = []
for name, requirement in json.loads(sys.argv[1]).items():
    try:
        if name == "zstandard":
            try:
                from compression import zstd
            except ImportError:
                pass
            else:
                continue
        import_module(name)
        if name == "ddgs":
            # DDGS defers importing the search implementation until first use.
            from ddgs import DDGS
            from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException
            getattr(DDGS, "news")
        elif name == "trafilatura":
            from trafilatura import extract, load_html
        package, _, minimum = requirement.partition(">=")
        if minimum:
            target = tuple(map(int, minimum.split(".")))
            match = re.match(r"^\d+(?:\.\d+)*", version(package))
            actual = tuple(map(int, match[0].split("."))) if match else ()
            if (actual + (0,) * len(target))[:len(target)] < target:
                missing.append(name)
    except Exception:
        missing.append(name)
print(json.dumps(missing))
"""


def _environment_matches_python(environment, version):
    try:
        lines = (environment / "pyvenv.cfg").read_text().splitlines()
    except (OSError, UnicodeError):
        return False
    for line in lines:
        key, _, value = line.partition("=")
        if key.strip() in {"version", "version_info"}:
            return value.strip().split(".")[:2] == [str(part) for part in version]
    return False


def _environment_needs_rebuild(environment, version):
    return (
        (environment / "pyvenv.cfg").exists() or (environment / ".lopaca-ready").exists()
    ) and not _environment_matches_python(environment, version)


def optional_python(folder):
    environment = folder / ".venv"
    python = environment / "bin" / "python"
    if (
        (environment / ".lopaca-ready").is_file()
        and os.access(python, os.X_OK)
        and _environment_matches_python(environment, sys.version_info[:2])
    ):
        return python
    return None


def optional_features_ready(folder):
    if optional_python(folder):
        with suppress(OSError):
            return (folder / ".venv" / ".lopaca-ready").read_text() == _READY_VERSION
    return False


def launch_with_optional_python(folder):
    python = optional_python(folder)
    if python and Path(sys.prefix).resolve() != python.parent.parent.resolve():
        os.execv(python, [str(python), *sys.argv])


def _python_hexversion(executable):
    result = subprocess.run(
        [executable, "-I", "-S", "-c", "import sys; print(sys.hexversion)"],
        capture_output=True, text=True, check=True, timeout=5,
    )
    return int(result.stdout.strip())


def python_runtime_changed():
    """Detect a system package transaction replacing the interpreter on disk."""
    return _python_hexversion(sys.executable) != sys.hexversion


def activate_optional_packages(folder):
    """Expose packages from a venv built with the running interpreter."""
    python = optional_python(folder)
    if not python or python.resolve() != Path(sys.executable).resolve():
        return False

    # Let the venv's startup choose its actual site paths. Distributions can differ
    # in their lib/lib64 layout and in the site paths used inside an environment.
    library_paths = json.loads(_run([
        str(python), "-I", "-c",
        "import json, site, sys; print(json.dumps(site.getsitepackages([sys.prefix])))",
    ]).splitlines()[-1])
    directories = [path for path in dict.fromkeys(library_paths) if Path(path).is_dir()]
    system_sites = {*site.getsitepackages(), site.getusersitepackages()}
    for directory in reversed(directories):
        if directory in sys.path:
            continue
        position = next(
            (index for index, path in enumerate(sys.path) if path in system_sites), len(sys.path)
        )
        site.addsitedir(directory)
        sys.path.remove(directory)
        sys.path.insert(position, directory)
        system_sites.add(directory)
    invalidate_caches()
    return bool(directories)


def _install_uv(folder, stopped):
    arch = _server_arch()
    if arch not in _UV_ASSETS:
        raise ValueError("Optional feature setup requires Linux x64 or arm64.")
    architecture, size, digest = _UV_ASSETS[arch]
    root = f"uv-{architecture}-unknown-linux-gnu"
    tools = folder / "tools"
    uv = tools / "uv"
    if os.access(uv, os.X_OK):
        return uv
    tools.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=tools, prefix=".uv-") as staging:
        destination = Path(staging)
        archive = destination / f"{root}.tar.gz"
        download_verified_file(
            f"https://github.com/astral-sh/uv/releases/download/{_UV_VERSION}/{archive.name}",
            archive,
            size=size,
            sha256=digest,
            stopped=stopped,
        )
        extracted = _extract(archive, root, destination, {"uv"}.__contains__, {"uv"}) / "uv"
        extracted.chmod(0o755)
        extracted.replace(uv)
    return uv


def _run(command):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
    )
    if result.returncode:
        raise RuntimeError(result.stdout.strip()[-3000:] or f"{command[0]} failed.")
    return result.stdout


_UV_SETUP_ERRORS = (OSError, ValueError, RuntimeError, HTTPException, TarError,
                    subprocess.TimeoutExpired)


def _create_uv_environment(uv, environment, progress, system_python, rebuild):
    progress("Installing")
    _run([
        uv, "venv", "--no-python-downloads", "--clear" if rebuild else "--allow-existing",
        "--python", system_python, "--system-site-packages",
        str(environment),
    ])


def prepare_optional_uv(folder, stopped, progress):
    if stopped():
        return None
    environment = folder / ".venv"
    system_python = str(Path(sys.executable).resolve())
    rebuild = _environment_needs_rebuild(environment, sys.version_info[:2])
    if uv := which("uv"):
        try:
            _create_uv_environment(uv, environment, progress, system_python, rebuild)
            return uv
        except _UV_SETUP_ERRORS:
            logging.debug("Could not use system uv.", exc_info=True)
    if stopped():
        return None
    try:
        if not os.access(folder / "tools" / "uv", os.X_OK):
            progress("Downloading")
        uv = str(_install_uv(folder, stopped))
        if not stopped():
            _create_uv_environment(uv, environment, progress, system_python, rebuild)
            return uv
    except _UV_SETUP_ERRORS:
        logging.debug("Could not prepare Lopaca's uv binary.", exc_info=True)
    return None


def install_optional_features(folder, stopped, progress, *, uv, python_package=None):
    if stopped() or (not python_package and optional_features_ready(folder)):
        return
    environment = folder / ".venv"
    python = environment / "bin" / "python"
    system_python = str(Path(sys.executable).resolve())
    # System packages may have changed Python after prepare_optional_uv ran.
    hexversion = _python_hexversion(system_python)
    version = (hexversion >> 24, (hexversion >> 16) & 0xff)
    rebuild = _environment_needs_rebuild(environment, version)
    if (not uv or rebuild) and (available_uv := uv or which("uv")):
        try:
            _create_uv_environment(available_uv, environment, progress, system_python, rebuild)
            uv = available_uv
        except _UV_SETUP_ERRORS:
            logging.debug("Could not use system uv. Trying Python venv.", exc_info=True)
            uv = None
    if uv:
        installer = [uv, "pip", "install", "--python", str(python)]
    else:
        if stopped():
            return
        progress("Installing")
        try:
            command = [system_python, "-m", "venv", "--system-site-packages"]
            if rebuild:
                command.append("--clear")
            _run([*command, str(environment)])
        except RuntimeError as exc:
            if "ensurepip is not available" in str(exc) or "No module named venv" in str(exc):
                raise MissingDependencyError(
                    "Python virtual environment support is needed to install optional packages.",
                    system_dependency=SystemDependency.PYTHON_VENV,
                    python_package=python_package,
                ) from exc
            raise
        installer = [str(python), "-m", "pip", "install"]
    if stopped():
        return
    probe = [str(python), "-c", _PROBE, json.dumps(_OPTIONAL_REQUIREMENTS)]
    missing = json.loads(_run(probe).splitlines()[-1])
    wanted = (
        {name for name, requirement in _OPTIONAL_REQUIREMENTS.items()
         if requirement.partition(">=")[0].casefold() == python_package.casefold()}
        if python_package else set(_OPTIONAL_REQUIREMENTS)
    )
    if python_package == "pypdfium2":
        wanted.add("PIL")
    if not wanted:
        raise ValueError(f"{python_package} is unavailable through Lopaca's optional installer.")
    if wanted.intersection(missing):
        requirements = [_OPTIONAL_REQUIREMENTS[name] for name in missing if name in wanted]
        # Try wheels first, with an exception for pure-Python odfpy.
        wheel_installer = [*installer, "--only-binary=:all:", "--no-binary=odfpy"]
        try:
            _run([*wheel_installer, *requirements])
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            logging.debug("Optional package batch failed: %s", exc)
            retries = (wheel_installer, installer) if which("gcc") else (wheel_installer,)
            for name in json.loads(_run(probe).splitlines()[-1]):
                if name not in wanted:
                    continue
                requirement = _OPTIONAL_REQUIREMENTS[name]
                for command in retries:
                    if stopped():
                        return
                    try:
                        _run([*command, requirement])
                    except (RuntimeError, subprocess.TimeoutExpired) as exc:
                        logging.debug("Optional install failed for %s: %s", requirement, exc)
                    else:
                        break
        missing = json.loads(_run(probe).splitlines()[-1])
    if stopped():
        return
    _run(
        [
            str(python),
            "-c",
            "import gi; gi.require_version('Gtk', '4.0'); gi.require_version('Adw', '1'); "
            "from gi.repository import Gtk, Adw",
        ]
    )
    if stopped():
        return
    # Allow the app and the downloader to use a working partial installation.
    if len(missing) < len(_OPTIONAL_REQUIREMENTS):
        (environment / ".lopaca-ready").write_text("partial" if missing else _READY_VERSION)
    if wanted.intersection(missing):
        unavailable = ", ".join(_OPTIONAL_REQUIREMENTS[name] for name in missing if name in wanted)
        retry = "Retry in Settings later."
        dependency = None
        if not which("gcc"):
            retry = "Install GCC and retry in Settings to allow building packages from source."
            dependency = SystemDependency.PYTHON_BUILD_TOOLS
        raise MissingDependencyError(
            f"Could not install these packages for Python {sys.version_info.major}."
            f"{sys.version_info.minor}: {unavailable}. {retry}",
            system_dependency=dependency, python_package=python_package if dependency else None,
        )
