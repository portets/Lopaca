"""Platform-specific setup for Lopaca."""

import os
import platform
import shutil
import subprocess
import sys
from enum import Enum
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit


class SystemDependency(Enum):
    DESKTOP_RUNTIME = "GTK and libadwaita"
    TESSERACT = "Tesseract"
    FFMPEG = "FFmpeg"
    PYTHON_VENV = "Python virtual environment support"
    PYTHON_BUILD_TOOLS = "Python build tools"
    PYTHON_PROJECT = "Python project tools"
    JAVASCRIPT = "JavaScript tools"
    RUST_DISTRO_TOOLS = "Distro Rust tools"
    RUSTUP_FIRST_INSTALL = "Rustup and Rust tools"
    RUSTUP_EXISTING = "Rust toolchain"
    GO = "Go tools"
    PHP = "PHP tools"
    DOTNET = ".NET SDK"
    MAVEN = "Maven and JDK"
    JAVA = "Java JDK"
    GRADLE = "Gradle and JDK"
    SWIFT = "Swift tools"
    DART = "Dart SDK"
    RUBY = "Ruby tools"
    C_CPP_PROJECT = "C/C++ development tools"


class MissingDependencyError(ValueError):
    def __init__(self, message, *, system_dependency=None, python_package=None):
        super().__init__(message)
        self.system_dependency = system_dependency
        self.python_package = python_package
        self.heading = None


RECOMMENDED_SYSTEM_DEPENDENCIES = (
    SystemDependency.PYTHON_BUILD_TOOLS, SystemDependency.TESSERACT,
)

# Shared Debian and Ubuntu APT groups. Go and Conan can use Git for source downloads.
_APT_PACKAGES = {
    SystemDependency.DESKTOP_RUNTIME: ("python3-gi", "gir1.2-gtk-4.0", "gir1.2-adw-1"),
    SystemDependency.TESSERACT: ("tesseract-ocr",),
    SystemDependency.FFMPEG: ("ffmpeg",),
    SystemDependency.PYTHON_VENV: ("python3-venv",),
    SystemDependency.PYTHON_BUILD_TOOLS: ("build-essential", "python3-dev"),
    SystemDependency.PYTHON_PROJECT: ("python3-venv", "build-essential", "python3-dev"),
    SystemDependency.JAVASCRIPT: ("nodejs", "npm", "build-essential", "python3"),
    # Keep an existing distro installation with rustc and Cargo compatible with APT.
    SystemDependency.RUST_DISTRO_TOOLS: ("rustc", "cargo", "build-essential", "pkgconf"),
    # A fresh installation uses rustup. An existing rustup only needs the build dependencies.
    SystemDependency.RUSTUP_FIRST_INSTALL: ("rustup", "build-essential", "pkgconf"),
    SystemDependency.RUSTUP_EXISTING: ("build-essential", "pkgconf"),
    SystemDependency.GO: ("golang-go", "build-essential", "git"),
    SystemDependency.PHP: ("php-cli", "composer", "php-mbstring", "php-xml", "php-zip", "unzip"),
    SystemDependency.DOTNET: ("dotnet-sdk-10.0",),
    SystemDependency.MAVEN: ("maven", "default-jdk"),
    SystemDependency.JAVA: ("default-jdk",),
    SystemDependency.RUBY: ("ruby", "ruby-bundler", "ruby-dev", "build-essential", "pkgconf"),
    SystemDependency.C_CPP_PROJECT: ("build-essential", "cmake", "ninja-build", "pkgconf", "git"),
}

# Default install offers for every add_libraries language. Distros can override individual
# entries. None leaves the missing-tool warning in place.
# Rust can choose another group when an installation already exists. Gradle can offer the JDK
# separately if the user has installed Gradle themselves.
_PROJECT_SYSTEM_DEPENDENCIES = {
    "python": SystemDependency.PYTHON_PROJECT,
    "javascript": SystemDependency.JAVASCRIPT,
    "typescript": SystemDependency.JAVASCRIPT,
    "rust": SystemDependency.RUSTUP_FIRST_INSTALL,
    "go": SystemDependency.GO,
    "php": SystemDependency.PHP,
    "csharp": SystemDependency.DOTNET,
    "fsharp": SystemDependency.DOTNET,
    "visual-basic": SystemDependency.DOTNET,
    "java": SystemDependency.MAVEN,
    "kotlin": SystemDependency.MAVEN,
    "gradle": None,
    "swift": None,
    "dart": None,
    "flutter": None,
    "ruby": SystemDependency.RUBY,
    "c": SystemDependency.C_CPP_PROJECT,
    "cpp": SystemDependency.C_CPP_PROJECT,
}
_APT_PROJECT_DEPENDENCIES = {
    "ubuntu": _PROJECT_SYSTEM_DEPENDENCIES,
    "debian": _PROJECT_SYSTEM_DEPENDENCIES | dict.fromkeys(
        ("csharp", "fsharp", "visual-basic"), None,
    ),
}

_PKEXEC = "/usr/bin/pkexec"
_SUDO = "/usr/bin/sudo"
_APT_GET = "/usr/bin/apt-get"
_APT_CACHE = "/usr/bin/apt-cache"
_DPKG_QUERY = "/usr/bin/dpkg-query"
_DNF = "/usr/bin/dnf5"
_RPM = "/usr/bin/rpm"
_PACMAN = "/usr/bin/pacman"


class _SystemProfile(NamedTuple):
    manager: str
    packages: dict
    projects: dict
    bootstrap: str
    venv: str

# The uv CLI joined the Ubuntu archive in 26.10.
_APT_PYTHON_BOOTSTRAP = {
    "ubuntu": {
        **dict.fromkeys(((25, 4), (25, 10), (26, 4)), "python3-venv"),
        (26, 10): "uv",
    },
    "debian": {(13,): "python3-venv"},
}

_FEDORA_BUILD_TOOLS = ("gcc", "gcc-c++", "make")
_FEDORA_PYTHON_BUILD_TOOLS = (*_FEDORA_BUILD_TOOLS, "python3-devel")
_FEDORA_VENV = "python-pip-wheel"  # venv ships with Python. ensurepip needs the pip wheel.
_FEDORA_JDK = "java-25-openjdk-devel"
_FEDORA_PACKAGES = {
    SystemDependency.DESKTOP_RUNTIME: ("python3-gobject", "gtk4", "libadwaita"),
    SystemDependency.TESSERACT: ("tesseract", "tesseract-langpack-eng"),
    SystemDependency.FFMPEG: ("ffmpeg-free",),
    SystemDependency.PYTHON_VENV: (_FEDORA_VENV,),
    SystemDependency.PYTHON_BUILD_TOOLS: _FEDORA_PYTHON_BUILD_TOOLS,
    SystemDependency.PYTHON_PROJECT: (_FEDORA_VENV, *_FEDORA_PYTHON_BUILD_TOOLS),
    SystemDependency.JAVASCRIPT: ("nodejs", "nodejs-npm", *_FEDORA_BUILD_TOOLS, "python3"),
    SystemDependency.RUST_DISTRO_TOOLS: (
        "rust", "cargo", *_FEDORA_BUILD_TOOLS, "pkgconf-pkg-config",
    ),
    SystemDependency.RUSTUP_FIRST_INSTALL: ("rustup", *_FEDORA_BUILD_TOOLS, "pkgconf-pkg-config"),
    SystemDependency.RUSTUP_EXISTING: (*_FEDORA_BUILD_TOOLS, "pkgconf-pkg-config"),
    SystemDependency.GO: ("golang", *_FEDORA_BUILD_TOOLS, "git"),
    SystemDependency.PHP: (
        "php-cli", "composer", "php-mbstring", "php-xml", "php-pecl-zip", "unzip",
    ),
    SystemDependency.DOTNET: ("dotnet-sdk-10.0",),
    SystemDependency.MAVEN: ("maven", _FEDORA_JDK),
    SystemDependency.JAVA: (_FEDORA_JDK,),
    SystemDependency.SWIFT: ("swift-lang", "git"),
    SystemDependency.RUBY: (
        "ruby", "rubygem-bundler", "ruby-devel", *_FEDORA_BUILD_TOOLS, "pkgconf-pkg-config",
    ),
    SystemDependency.C_CPP_PROJECT: (
        *_FEDORA_BUILD_TOOLS, "cmake", "ninja-build", "pkgconf-pkg-config", "git",
    ),
}
_FEDORA_PROJECT_DEPENDENCIES = _PROJECT_SYSTEM_DEPENDENCIES | {
    "swift": SystemDependency.SWIFT,
}
_FEDORA_RELEASE_PACKAGES = {
    **dict.fromkeys(((41,), (42,), (43,), (45,)), _FEDORA_PACKAGES),
    (44,): _FEDORA_PACKAGES | {
        # These packages supply the unversioned node and npm commands on Fedora 44.
        SystemDependency.JAVASCRIPT: (
            "nodejs24-bin", "nodejs24-npm-bin", *_FEDORA_BUILD_TOOLS, "python3",
        ),
    },
}

_ARCH_BUILD_TOOLS = ("gcc", "make")
_ARCH_JDK = "jdk21-openjdk"
_ARCH_PACKAGES = {
    SystemDependency.DESKTOP_RUNTIME: ("python-gobject", "gtk4", "libadwaita"),
    SystemDependency.TESSERACT: ("tesseract", "tesseract-data-eng"),
    SystemDependency.FFMPEG: ("ffmpeg",),
    # Arch's Python package includes the headers, venv and the bundled pip wheel.
    SystemDependency.PYTHON_VENV: ("python",),
    SystemDependency.PYTHON_BUILD_TOOLS: _ARCH_BUILD_TOOLS,
    SystemDependency.PYTHON_PROJECT: ("python", *_ARCH_BUILD_TOOLS),
    SystemDependency.JAVASCRIPT: ("nodejs", "npm", *_ARCH_BUILD_TOOLS, "python"),
    SystemDependency.RUST_DISTRO_TOOLS: ("rust", *_ARCH_BUILD_TOOLS, "pkgconf"),
    SystemDependency.RUSTUP_FIRST_INSTALL: ("rustup", *_ARCH_BUILD_TOOLS, "pkgconf"),
    SystemDependency.RUSTUP_EXISTING: (*_ARCH_BUILD_TOOLS, "pkgconf"),
    SystemDependency.GO: ("go", *_ARCH_BUILD_TOOLS, "git"),
    SystemDependency.PHP: ("php", "composer", "unzip"),
    SystemDependency.DOTNET: ("dotnet-sdk-10.0",),
    SystemDependency.MAVEN: ("maven", _ARCH_JDK),
    SystemDependency.JAVA: (_ARCH_JDK,),
    SystemDependency.GRADLE: ("gradle", _ARCH_JDK),
    SystemDependency.DART: ("dart",),
    SystemDependency.RUBY: ("ruby", "ruby-bundler", *_ARCH_BUILD_TOOLS, "pkgconf"),
    SystemDependency.C_CPP_PROJECT: (*_ARCH_BUILD_TOOLS, "cmake", "ninja", "pkgconf", "git"),
}
_ARCH_PROJECT_DEPENDENCIES = _PROJECT_SYSTEM_DEPENDENCIES | {
    "gradle": SystemDependency.GRADLE,
    "dart": SystemDependency.DART,
}
_ARCH_FAMILY_IDS = {
    "arch", "archarm", "archlinux", "archlinuxarm", "artix", "cachyos", "endeavouros",
    "garuda", "manjaro", "manjaro-arm", "manjaroarm",
}
_ARCH_IMAGE_IDS = {"blendos", "steamos"}
_PACMAN_UPDATE_REQUIRED = (
    "Update your system with sudo pacman -Syu, then try installing the dependencies again."
)


def _release_profile(profiles, version):
    parts = version.split(".")
    if not all(part.isascii() and part.isdecimal() for part in parts):
        return None
    release = tuple(map(int, parts))
    latest = max(profiles)
    # New releases can try the latest known profile. Older releases need an explicit entry.
    return profiles.get(min(release, latest))


@lru_cache(maxsize=1)
def _apt_archive_releases(_lists_mtime_ns):
    try:
        result = subprocess.run(
            [_APT_CACHE, "policy"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, errors="replace", env={**os.environ, "LC_ALL": "C"}, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ()
    if result.returncode:
        return ()

    releases = set()
    for line in result.stdout.splitlines():
        line = line.lstrip()
        if not line.startswith("release "):
            continue
        fields = dict(part.split("=", 1) for part in line[8:].split(",") if "=" in part)
        distro = fields.get("o", "").lower()
        if distro not in _APT_PYTHON_BOOTSTRAP or fields.get("c") != "main":
            continue
        version = fields.get("v", "")
        codename = fields.get("n", "")
        if not version or not codename:
            continue
        for suffix in ("-security", "-updates", "-backports", "-proposed"):
            codename = codename.removesuffix(suffix)
        # Debian security and update archives can report different point releases.
        parts = version.split(".")
        version = ".".join(parts[:1] if distro == "debian" else parts[:2])
        releases.add((distro, version, codename))
    return tuple(releases)


def _apt_derivative_base(release):
    families = set(release.get("ID_LIKE", "").split()) & _APT_PYTHON_BOOTSTRAP.keys()
    if not families:
        return None
    try:
        lists_mtime = Path("/var/lib/apt/lists").stat().st_mtime_ns
    except OSError:
        return None
    bases = _apt_archive_releases(lists_mtime)
    if len(bases) != 1:
        return None
    distro, version, codename = bases[0]
    if distro not in families:
        return None
    declared_base = release.get(f"{distro.upper()}_CODENAME")
    if declared_base and declared_base != codename:
        return None
    return distro, version


def _apt_profile(release):
    if not all(os.access(path, os.X_OK) for path in (_APT_GET, _DPKG_QUERY)):
        return None
    distro = release.get("ID")
    version = release.get("VERSION_ID", "")
    if distro not in _APT_PYTHON_BOOTSTRAP:
        base = _apt_derivative_base(release)
        if base is None:
            return None
        distro, version = base
    bootstrap = _release_profile(_APT_PYTHON_BOOTSTRAP[distro], version)
    if bootstrap:
        return _SystemProfile(
            "apt", _APT_PACKAGES, _APT_PROJECT_DEPENDENCIES[distro], bootstrap, "python3-venv",
        )
    return None


def _dnf_query(*args, timeout=15):
    try:
        result = subprocess.run(
            [_DNF, *args], capture_output=True, text=True, errors="replace",
            env={**os.environ, "LC_ALL": "C"}, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return result.stdout if result.returncode == 0 else ""


def _dnf_config_values(option):
    lines = _dnf_query(option, timeout=5).splitlines()
    return {
        name.strip(): value.strip()
        for name, sep, value in (line.partition("=") for line in lines)
        if sep and name.strip()
    }


@lru_cache(maxsize=1)
def _fedora_derivative_version():
    # Query DNF's effective config so repo overrides and vendor config paths are honored.
    repo = _dnf_config_values("--dump-repo-config=fedora")
    if repo.get("enabled", "").lower() not in {"1", "true", "yes", "on"}:
        return ""
    try:
        official_source = any(
            urlsplit(url).hostname in {
                "mirrors.fedoraproject.org", "download.fedoraproject.org",
                "dl.fedoraproject.org", "archives.fedoraproject.org",
            }
            for option in ("metalink", "mirrorlist", "baseurl")
            for url in repo.get(option, "").split()
        )
    except ValueError:
        return ""
    if not official_source:
        return ""
    return _dnf_config_values("--dump-variables").get("releasever", "")


def _fedora_profile(release):
    # Atomic images need package layering, which is a different installation workflow.
    if Path("/run/ostree-booted").exists() or not all(
        os.access(path, os.X_OK) for path in (_DNF, _RPM)
    ):
        return None
    version = (
        release.get("VERSION_ID", "") if release.get("ID") == "fedora"
        else _fedora_derivative_version()
    )
    if packages := _release_profile(_FEDORA_RELEASE_PACKAGES, version):
        return _SystemProfile("dnf", packages, _FEDORA_PROJECT_DEPENDENCIES, "uv", _FEDORA_VENV)
    return None


def _system_profile():
    if sys.platform != "linux" or Path("/.flatpak-info").exists() or os.environ.get("SNAP"):
        return None
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        return None
    distro = release.get("ID")
    families = frozenset(release.get("ID_LIKE", "").split())
    if distro in _ARCH_FAMILY_IDS or distro in _ARCH_IMAGE_IDS or families & _ARCH_FAMILY_IDS:
        return _arch_profile(distro)
    if distro == "fedora" or "fedora" in families:
        return _fedora_profile(release)
    return _apt_profile(release)


def _arch_profile(distro):
    if (
        distro in _ARCH_IMAGE_IDS
        or Path("/run/ostree-booted").exists()
        or not os.access(_PACMAN, os.X_OK)
    ):
        return None
    try:
        if os.statvfs("/usr").f_flag & os.ST_RDONLY:
            return None
    except OSError:
        return None
    return _SystemProfile("pacman", _ARCH_PACKAGES, _ARCH_PROJECT_DEPENDENCIES, "uv", "python")


def system_dependencies_supported():
    return _system_profile() is not None and bool(_package_authorizations())


def project_system_dependency(language):
    if profile := _system_profile():
        return profile.projects[language]
    return None


def system_dependency_packages(dependency):
    if (profile := _system_profile()) and _package_authorizations():
        return profile.packages.get(dependency, ())
    return ()


def _apt_packages_available(packages):
    if not packages:
        return False
    try:
        result = subprocess.run(
            [_APT_CACHE, "policy", *packages],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
            env={**os.environ, "LC_ALL": "C"}, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    candidates = [
        line.partition(":")[2].strip() for line in result.stdout.splitlines()
        if line.lstrip().startswith("Candidate:")
    ]
    return not result.returncode and len(candidates) == len(packages) and "(none)" not in candidates


def system_dependency_available(dependency):
    profile = _system_profile()
    if not profile or not _package_authorizations():
        return False
    return _packages_available(profile, profile.packages.get(dependency, ()))


def _packages_available(profile, packages):
    if profile.manager == "apt":
        return _apt_packages_available(packages)
    if not packages:
        return False
    try:
        missing = _missing_packages(profile, packages)
        if not missing:
            return True
        if profile.manager == "pacman":
            return _pacman_query("-Si", "--", *missing).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
    return set(missing).issubset(_dnf_query(
        "--quiet", "repoquery", "--available", "--queryformat", "%{name}\\n", *missing,
    ).splitlines())


def rust_executable(name):
    if executable := shutil.which(name):
        return executable
    home = Path(os.environ.get("CARGO_HOME") or Path.home() / ".cargo")
    executable = home / "bin" / name
    return str(executable) if executable.is_file() and os.access(executable, os.X_OK) else None


def setup_rust_toolchain(stopped):
    if stopped():
        return
    rustup = rust_executable("rustup")
    if not rustup:
        raise RuntimeError("Rustup was installed but its executable was not found.")
    for command in (("toolchain", "install", "stable", "--profile", "minimal", "--no-self-update"),
                    ("default", "stable")):
        if stopped():
            return
        result = subprocess.run(
            [rustup, *command], cwd="/", stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
            timeout=600,
        )
        if result.returncode:
            raise RuntimeError(result.stdout.strip()[-3000:] or "Rust toolchain setup failed.")


def install_system_dependencies(
    stopped, dependencies=RECOMMENDED_SYSTEM_DEPENDENCIES, *, python_bootstrap=False,
    allow_terminal=False,
):
    """Install missing distro packages with one authorization."""
    if stopped():
        return
    profile = _system_profile()
    if profile is None:
        raise RuntimeError("Automatic system dependency installation is unavailable here.")
    packages = tuple(dict.fromkeys(
        package for dependency in dependencies for package in profile.packages[dependency]
    ))
    if python_bootstrap:
        bootstrap_package = profile.bootstrap
        if bootstrap_package == "uv" and not _packages_available(profile, ("uv",)):
            bootstrap_package = profile.venv
        if bootstrap_package not in packages:
            packages += (bootstrap_package,)
    missing = _missing_packages(profile, packages)
    if not stopped() and missing:
        if profile.manager == "pacman":
            command = _pacman_install_command(missing)
        elif profile.manager == "dnf":
            command = (_DNF, "--assumeyes", "install", "--", *missing)
        else:
            command = _apt_install_command(missing)
        _install_packages(command, allow_terminal)


def _missing_packages(profile, packages):
    if profile.manager == "apt":
        return _missing_apt_packages(packages)
    if not packages:
        return []
    installed = (
        _pacman_query("-Qq", "--", *packages) if profile.manager == "pacman"
        else subprocess.run(
            [_RPM, "-q", "--qf", "%{NAME}\\n", "--", *packages],
            capture_output=True, text=True, errors="replace", timeout=5,
        )
    )
    names = set(installed.stdout.splitlines())
    return [name for name in packages if name not in names]


def _pacman_query(*args):
    return subprocess.run(
        [_PACMAN, *args], capture_output=True, text=True, errors="replace",
        env={**os.environ, "LC_ALL": "C"}, timeout=10,
    )


def _pacman_install_command(packages):
    # Use the current sync databases. A refresh or an upgrade belongs in a separate user action.
    available = _pacman_query("-Si", "--", *packages)
    if available.returncode:
        detail = available.stderr.strip() or ", ".join(packages)
        raise RuntimeError(
            "Required packages were not found in the configured pacman databases.\n\n"
            f"{detail}\n\n{_PACMAN_UPDATE_REQUIRED}"
        )
    if _pacman_query("-Quq").stdout.strip():
        raise RuntimeError(
            f"The pacman databases show pending system upgrades.\n\n{_PACMAN_UPDATE_REQUIRED}"
        )
    return (_PACMAN, "-S", "--needed", "--noconfirm", "--", *packages)


def _missing_apt_packages(packages):
    if not packages:
        return []
    installed = subprocess.run(
        [_DPKG_QUERY, "-W", "-f=${db:Status-Status} ${Package}\\n", *packages],
        capture_output=True,
        text=True,
        errors="replace",
    )
    statuses = set(installed.stdout.splitlines())
    return [name for name in packages if f"installed {name}" not in statuses]


def _package_authorizations(allow_terminal=False):
    if os.geteuid() == 0:
        return [()]
    pkexec = os.access(_PKEXEC, os.X_OK)
    graphical = os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    commands = [(_PKEXEC, "--disable-internal-agent")] if (
        pkexec and (graphical or not allow_terminal)
    ) else []
    if allow_terminal and sys.stdin.isatty():
        if os.access(_SUDO, os.X_OK):
            commands.append((_SUDO, "--"))
        elif pkexec:
            commands.append((_PKEXEC,))
    return commands


def _apt_install_command(packages):
    # Elevate only this fixed APT transaction. Polkit or sudo handles credentials.
    return (
        "/usr/bin/sh", "-c",
        f'apt() {{ {_APT_GET} -o Acquire::Retries=1 -o Acquire::http::Timeout=30 '
        '-o Acquire::https::Timeout=30 -o DPkg::Lock::Timeout=60 "$@"; }\n'
        'apt update --error-on=any || exit 100\n'
        'DEBIAN_FRONTEND=noninteractive apt install -y --no-remove -- "$@" || exit 100',
        "lopaca-system-dependencies", *packages,
    )


def _install_packages(command, allow_terminal):
    authorizations = _package_authorizations(allow_terminal)
    if not authorizations:
        raise RuntimeError("System package installation needs Polkit or administrator access.")
    show_output = allow_terminal and sys.stderr.isatty()
    for authorization in authorizations:
        graphical = "--disable-internal-agent" in authorization
        result = subprocess.run(
            [*authorization, *command],
            stdin=subprocess.DEVNULL if graphical or not allow_terminal else None,
            stdout=None if show_output else subprocess.PIPE,
            stderr=None if show_output else subprocess.STDOUT, text=True, errors="replace",
        )
        if result.returncode == 0:
            return
        if result.returncode == 126:
            raise RuntimeError("System package installation was canceled.")
        if not graphical or result.returncode != 127:
            break
    output = (result.stdout or "").strip()
    if command[0] == _PACMAN and (not output or "failed retrieving file" in output):
        output = (output + "\n\n" if output else "") + _PACMAN_UPDATE_REQUIRED
    raise RuntimeError(output[-3000:] or "System package installation failed.")


def _check_desktop_runtime():
    try:
        import gi

        namespaces = (("Gtk", "4.0"), ("Adw", "1"), ("Graphene", "1.0"), ("Gsk", "4.0"))
        for namespace, version in namespaces:
            gi.require_version(namespace, version)
            import_module(f"gi.repository.{namespace}")
        from gi.repository import Adw, Gtk
    except (ImportError, OSError, ValueError) as exc:
        raise RuntimeError(
            "GTK not available\n\nLopaca requires PyGObject and the GTK4 and libadwaita bindings."
        ) from exc
    if Gtk.check_version(4, 10, 0) or (Adw.get_major_version(), Adw.get_minor_version()) < (1, 5):
        raise RuntimeError("Lopaca requires GTK 4.10 or newer and libadwaita 1.5 or newer.")


def _desktop_setup(command):
    if command == "check-desktop":
        _check_desktop_runtime()
        return
    if command not in ("can-install-desktop", "install-desktop"):
        raise RuntimeError("Unknown desktop setup command.")
    profile = _system_profile()
    if profile is None:
        raise RuntimeError("Lopaca has no automatic desktop dependency installer for this distro.")
    if Path(sys.executable).resolve() != Path("/usr/bin/python3").resolve():
        raise RuntimeError("The distro's GTK packages provide bindings for /usr/bin/python3.")
    if not _package_authorizations(allow_terminal=True):
        raise RuntimeError("Installing system packages requires Polkit or a terminal with sudo.")
    if not _missing_packages(profile, profile.packages[SystemDependency.DESKTOP_RUNTIME]):
        raise RuntimeError("The distro's desktop packages are already installed.")
    if command == "install-desktop":
        install_system_dependencies(
            lambda: False, (SystemDependency.DESKTOP_RUNTIME,), allow_terminal=True,
        )


if __name__ == "__main__":
    try:
        _desktop_setup(sys.argv[1] if len(sys.argv) == 2 else "")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
