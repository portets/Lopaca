"""Platform-specific setup for Lopaca."""

import os
import platform
import subprocess
import sys
from enum import Enum
from pathlib import Path


class SystemDependency(Enum):
    C_COMPILER = "C/C++ build tools"
    PYTHON_HEADERS = "Python development headers"
    TESSERACT = "Tesseract"


class MissingDependencyError(ValueError):
    def __init__(self, message, *, system_dependency=None):
        super().__init__(message)
        self.system_dependency = system_dependency


RECOMMENDED_SYSTEM_DEPENDENCIES = (
    SystemDependency.C_COMPILER, SystemDependency.PYTHON_HEADERS, SystemDependency.TESSERACT,
)

# Linux
_UBUNTU_PACKAGES = {
    SystemDependency.C_COMPILER: "build-essential",
    SystemDependency.PYTHON_HEADERS: "python3-dev",
    SystemDependency.TESSERACT: "tesseract-ocr",
}
_PKEXEC = "/usr/bin/pkexec"
_APT_GET = "/usr/bin/apt-get"
_DPKG_QUERY = "/usr/bin/dpkg-query"


def system_dependencies_supported():
    if sys.platform != "linux" or Path("/.flatpak-info").exists() or os.environ.get("SNAP"):
        return False
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        return False
    return (
        release.get("ID") == "ubuntu"
        and release.get("VERSION_ID") == "26.04"
        and all(os.access(path, os.X_OK) for path in (_PKEXEC, _APT_GET, _DPKG_QUERY))
    )


def install_system_dependencies(stopped, dependencies=RECOMMENDED_SYSTEM_DEPENDENCIES):
    """Install missing Ubuntu packages with one graphical authorization."""
    if stopped():
        return
    if not system_dependencies_supported():
        raise RuntimeError("Automatic system dependency installation is unavailable here.")

    packages = tuple(dict.fromkeys(_UBUNTU_PACKAGES[dependency] for dependency in dependencies))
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
    if not missing or stopped():
        return

    # Elevate only this fixed APT transaction. The desktop polkit agent handles credentials.
    result = subprocess.run(
        [
            _PKEXEC, "--disable-internal-agent", "/usr/bin/sh", "-c",
            f'{_APT_GET} update --error-on=any && '
            f'DEBIAN_FRONTEND=noninteractive {_APT_GET} install -y -- "$@"',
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
