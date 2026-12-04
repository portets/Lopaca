"""Platform-specific setup for Lopaca."""

import os
import platform
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path


class SystemDependency(Enum):
    TESSERACT = "Tesseract"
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

# Shared Ubuntu 25.04 through 26.10 groups. Go and Conan can use Git for source downloads.
_UBUNTU_PACKAGES = {
    SystemDependency.TESSERACT: ("tesseract-ocr",),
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

# Ubuntu install offers for every add_libraries language. Other distros can supply their own
# entries. None on Ubuntu shows the missing-tool warning there.
# Rust can choose another group when an installation already exists. Gradle can offer the JDK
# separately if the user has installed Gradle themselves.
UBUNTU_PROJECT_SYSTEM_DEPENDENCIES = {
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

_PKEXEC = "/usr/bin/pkexec"
_APT_GET = "/usr/bin/apt-get"
_DPKG_QUERY = "/usr/bin/dpkg-query"

# The uv CLI joined the Ubuntu archive in 26.10.
_APT_PYTHON_BOOTSTRAP = {
    **dict.fromkeys(((25, 4), (25, 10), (26, 4)), "python3-venv"),
    (26, 10): "uv",
}


def _release_profile(profiles, version):
    parts = version.split(".")
    if not all(part.isascii() and part.isdecimal() for part in parts):
        return None
    release = tuple(map(int, parts))
    latest = max(profiles)
    # New releases can try the latest known profile. Older releases need an explicit entry.
    return profiles.get(min(release, latest))


def _apt_python_bootstrap():
    if sys.platform != "linux" or Path("/.flatpak-info").exists() or os.environ.get("SNAP"):
        return None
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        return None
    if release.get("ID") == "ubuntu" and all(
        os.access(path, os.X_OK) for path in (_PKEXEC, _APT_GET, _DPKG_QUERY)
    ):
        return _release_profile(_APT_PYTHON_BOOTSTRAP, release.get("VERSION_ID", ""))
    return None


def system_dependencies_supported():
    return _apt_python_bootstrap() is not None


def project_system_dependency(language):
    if system_dependencies_supported():
        return UBUNTU_PROJECT_SYSTEM_DEPENDENCIES[language]
    return None


def system_dependency_packages(dependency):
    return _UBUNTU_PACKAGES[dependency] if system_dependencies_supported() else ()


def _apt_packages_available(packages):
    if not packages:
        return False
    try:
        result = subprocess.run(
            ["/usr/bin/apt-cache", "policy", *packages],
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
    return _apt_packages_available(system_dependency_packages(dependency))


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
):
    """Install missing Ubuntu packages with one graphical authorization."""
    if stopped():
        return
    bootstrap_package = _apt_python_bootstrap()
    if not bootstrap_package:
        raise RuntimeError("Automatic system dependency installation is unavailable here.")

    packages = tuple(dict.fromkeys(
        package for dependency in dependencies for package in _UBUNTU_PACKAGES[dependency]
    ))
    if python_bootstrap:
        if bootstrap_package == "uv" and not _apt_packages_available(("uv",)):
            bootstrap_package = "python3-venv"
        if bootstrap_package not in packages:
            packages += (bootstrap_package,)
    if not packages:
        return
    installed = subprocess.run(
        [_DPKG_QUERY, "-W", "-f=${db:Status-Status} ${Package}\\n", *packages],
        capture_output=True,
        text=True,
        errors="replace",
    )
    statuses = set(installed.stdout.splitlines())
    missing = [name for name in packages if f"installed {name}" not in statuses]
    if stopped() or not missing:
        return

    # Elevate only this fixed APT transaction. The desktop polkit agent handles credentials.
    result = subprocess.run(
        [
            _PKEXEC, "--disable-internal-agent", "/usr/bin/sh", "-c",
            f'apt() {{ {_APT_GET} -o Acquire::Retries=1 -o Acquire::http::Timeout=30 '
            '-o Acquire::https::Timeout=30 -o DPkg::Lock::Timeout=60 "$@"; }\n'
            'apt update --error-on=any || exit $?\n'
            'DEBIAN_FRONTEND=noninteractive apt install -y --no-remove -- "$@"',
            "lopaca-system-dependencies", *missing,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    if result.returncode == 126:
        raise RuntimeError("System package installation was canceled.")
    if result.returncode:
        raise RuntimeError(result.stdout.strip()[-3000:] or "System package installation failed.")
