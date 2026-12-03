"""Detect usable hardware and install pinned llama-server release assets."""

import ctypes as c
import io
import logging
import os
import platform
import re
import shlex
import shutil
import struct
import subprocess
import tarfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock

from lopaca_settings import (
    EMBEDDING_DOWNLOAD,
    MODEL_DOWNLOADS,
    MODEL_FREE_VRAM_DISCOUNT_GIB,
    MODEL_RECOMMENDATIONS,
    MODEL_TOTAL_RAM_DISCOUNT_GIB,
    MODEL_TOTAL_VRAM_DISCOUNT_GIB,
    VISION_DOWNLOADS,
    ModelDownload,
)
from lopaca_web import (
    DownloadChecksumError,
    DownloadDiskSpaceError,
    check_download_space,
    download_verified_file,
    is_disk_space_error,
    matches_download,
)

_RELEASE = "b12855"
_RELEASE_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{_RELEASE}/"
# Sizes and SHA-256 digests from the upstream release asset metadata.
_ASSETS = {
    ("x64", "cpu"): (23598477, "597cf9741864b0290ec966aa79787b31581f157e12b6d0bf38c39272ff1dd900"),
    ("arm64", "cpu"): (
        19139117,
        "ea176e8102943465161a3550230165873ab4b5c61cc756f754eabecd22245f20",
    ),
    ("x64", "vulkan"): (
        37410407,
        "84086c3dd5695268ab633adbdcea3c93b46b13b0b7194c9d74631f6d911a270e",
    ),
    ("arm64", "vulkan"): (
        30287141,
        "9599aa8a4c4cc0e37527899bef78a56fb41a0f3f80e5c5e4c42232e6ea75c67a",
    ),
    ("x64", "cuda-13.5"): (
        231522944,
        "caa247c0d4f20a3381321d0648b7dba094961b97cd3f6071dcf18c8cd82917e1",
    ),
    ("arm64", "cuda-13.5"): (
        226498068,
        "68b998465902a05f80a064e54340955355c014ed9e7561b0beb97c975d07f177",
    ),
    ("x64", "cuda-12.8"): (
        227432486,
        "dbfbbfd4e69eafcb15596dd0915cf63d77186fab8893bf3faa166749c08d152c",
    ),
}
_CUDA_RUNTIMES = {
    ("x64", "cuda-13.5"): (
        444080237,
        "e0221894a576193b59fe7289973443d8ccec1fa376909f54c8842fd6c5125e00",
    ),
    ("arm64", "cuda-13.5"): (
        559873939,
        "7d4a4d265b0bbedf3d3ba44989a4c75bb5b926edf9efa6e2328b22a6d8242490",
    ),
    ("x64", "cuda-12.8"): (
        594378483,
        "40e2d82b2981814f24f58d910221a6dba8cd77da0e2a92a55b210a5d1f5a8340",
    ),
}
# Debian Bookworm security packages for OpenSSL 3.0.22 (3.0.22-1~deb12u2).
# The snapshot URLs are permanent and the downloads are verified with SHA-256.
_OPENSSL_RUNTIMES = {
    "x64": (
        "x86_64", "9646c07cf15db75bb019e7aa9bdfda2961f9addf", 2039888,
        "cb4784740daa9b3b0eaea2b444bbefa686794afbbf3d678d238c1fd9875f2efd",
    ),
    "arm64": (
        "aarch64", "3ab5134060ac0cccd08cc0a28c12cf68ad0c48a7", 1829128,
        "3d04ecd8d0f57fed50d205abaeedfcc84c1960073ea085719c00add44b0ccd7f",
    ),
}
_OPENSSL_LIBRARIES = ("libcrypto.so.3", "libssl.so.3")
_OPENSSL_LOCK = Lock()
_SERVER_LIBRARY = re.compile(
    r"(?:libggml(?:-base|-cpu(?:-[\w-]+)?|-cuda|-vulkan)?"
    r"|libllama(?:-server-impl|-common)?|libmtmd)\.so(?:\.\d+)*"
)
_DEVICE_LINE = re.compile(
    r"^\s*((?:CUDA|Vulkan)\d+): (.+) \((?:(\d+) MiB, )?(\d+) MiB free\)\s*$", re.MULTILINE
)

BACKEND_LABELS = {
    "cuda-13.5": "CUDA 13",
    "cuda-12.8": "CUDA 12",
    "vulkan": "Vulkan",
    "cpu": "CPU",
}
_VISION_DOWNLOAD_LOCK = Lock()


@dataclass(frozen=True)
class GpuMemory:
    compute: int = 0
    total_mib: int | None = None
    free_mib: int | None = None

    def qualifies(self, vram_gib, compute):
        memory = self.total_mib
        discount = MODEL_TOTAL_VRAM_DISCOUNT_GIB
        if memory is None:
            memory = self.free_mib
            discount = MODEL_FREE_VRAM_DISCOUNT_GIB
        required = max(0, vram_gib - discount) * 1024
        return self.compute >= compute and memory is not None and memory >= required


def recommendation_for(backend, devices):
    kind = "cuda" if backend.startswith("cuda") else backend
    ram = total_ram_gib()
    return next(
        key
        for key, rule in MODEL_RECOMMENDATIONS.items()
        if ram >= max(0, rule.ram_gib - MODEL_TOTAL_RAM_DISCOUNT_GIB)
        and (not rule.backends or kind in rule.backends)
        and (
            not (rule.vram_gib or rule.cuda_compute)
            or any(device.qualifies(rule.vram_gib, rule.cuda_compute) for device in devices)
        )
    )


def total_ram_gib():
    with suppress(AttributeError, OSError, ValueError):
        return max(0, os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1 << 30))
    return 0


def _nvidia_board_memory(driver, device):
    """CUDA can report less than the board total because of driver reservations."""
    try:
        nvml = c.CDLL("libnvidia-ml.so.1")
        bus = c.create_string_buffer(32)
        if driver.cuDeviceGetPCIBusId(bus, len(bus), device) or nvml.nvmlInit_v2():
            return None
        try:
            handle = c.c_void_p()
            memory = (c.c_ulonglong * 3)()  # nvmlMemory_t: total, free, used in bytes
            if not nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, c.byref(handle)) and not (
                nvml.nvmlDeviceGetMemoryInfo(handle, c.byref(memory))
            ):
                return memory[0] // 1024**2 or None
        finally:
            nvml.nvmlShutdown()
    except (OSError, AttributeError):
        pass
    return None


def _cuda_devices(*, memory=True):
    """Query the installed NVIDIA driver without requiring CUDA Toolkit or nvidia-smi."""
    driver = c.CDLL("libcuda.so.1")
    version, count = c.c_int(), c.c_int()
    if driver.cuInit(0) or driver.cuDriverGetVersion(c.byref(version)):
        return 0, {}
    if driver.cuDeviceGetCount(c.byref(count)):
        return 0, {}
    devices = {}
    for index in range(count.value):
        device, major, minor = c.c_int(), c.c_int(), c.c_int()
        name = c.create_string_buffer(256)
        if (
            driver.cuDeviceGet(c.byref(device), index)
            or driver.cuDeviceGetName(name, len(name), device)
            or driver.cuDeviceGetAttribute(c.byref(major), 75, device)
            or driver.cuDeviceGetAttribute(c.byref(minor), 76, device)
        ):
            if not memory:
                return version.value, {}
            continue
        name = name.value.decode(errors="replace")
        compute = 10 * major.value + minor.value
        if not memory:
            devices[name] = GpuMemory(compute=compute)
            continue
        total = c.c_size_t()
        mib = None
        if hasattr(driver, "cuDeviceTotalMem_v2") and not driver.cuDeviceTotalMem_v2(
            c.byref(total), device
        ):
            mib = total.value // 1024**2 or None
        board_mib = _nvidia_board_memory(driver, device)
        # A large discrepancy can indicate a partition or a capped CUDA device.
        if board_mib and (mib is None or 0 <= board_mib - mib <= 512):
            mib = board_mib
        devices[name] = GpuMemory(compute=compute, total_mib=mib)
    return version.value, devices


class _VulkanInstanceInfo(c.Structure):
    _fields_ = [
        ("s_type", c.c_uint32),
        ("next", c.c_void_p),
        ("flags", c.c_uint32),
        ("application", c.c_void_p),
        ("layer_count", c.c_uint32),
        ("layers", c.c_void_p),
        ("extension_count", c.c_uint32),
        ("extensions", c.c_void_p),
    ]


class _VulkanMemoryHeap(c.Structure):
    _fields_ = [("size", c.c_uint64), ("flags", c.c_uint32)]


class _VulkanMemoryProperties(c.Structure):
    _fields_ = [
        ("type_count", c.c_uint32),
        ("types", c.c_uint32 * 64),
        ("heap_count", c.c_uint32),
        ("heaps", _VulkanMemoryHeap * 16),
    ]


def _discrete_vulkan_devices():
    """Use the system Vulkan loader so enumeration works without vulkaninfo."""
    loader = c.CDLL("libvulkan.so.1")
    info = _VulkanInstanceInfo(s_type=1)  # VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
    instance = c.c_void_p()
    if loader.vkCreateInstance(c.byref(info), None, c.byref(instance)):
        return {}
    try:
        count = c.c_uint32()
        if loader.vkEnumeratePhysicalDevices(instance, c.byref(count), None):
            return {}
        devices = (c.c_void_p * count.value)()
        if loader.vkEnumeratePhysicalDevices(instance, c.byref(count), devices):
            return {}
        discrete, other = {}, set()
        for handle in devices[: count.value]:
            # VkPhysicalDeviceProperties starts with five 32-bit fields and deviceName[256].
            # Reserve aligned space for the trailing UUID, limits and sparse properties.
            properties = (c.c_uint64 * 512)()
            loader.vkGetPhysicalDeviceProperties(c.c_void_p(handle), c.byref(properties))
            *_, kind, raw_name = struct.unpack_from("=5I256s", properties)
            name = raw_name.split(b"\0", 1)[0].decode(errors="replace")
            if kind == 2:  # VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
                memory = _VulkanMemoryProperties()
                loader.vkGetPhysicalDeviceMemoryProperties(c.c_void_p(handle), c.byref(memory))
                # Vulkan can expose multiple heaps backed by the same VRAM.
                total = max(
                    (heap.size for heap in memory.heaps[: memory.heap_count] if heap.flags & 1),
                    default=0,
                )
                discrete[name] = GpuMemory(total_mib=total // 1024**2 or None)
            else:
                other.add(name)
        return {name: memory for name, memory in discrete.items() if name not in other}
    finally:
        loader.vkDestroyInstance(instance, None)


def _candidates(arch):
    version, cuda = 0, {}
    try:
        version, cuda = _cuda_devices()
    except (OSError, AttributeError) as exc:
        logging.debug("CUDA probe unavailable: %s", exc)
    # Prefer a driver that advertises the actual toolkit version. Some release kernels
    # ship as PTX and require a driver capable of compiling that toolkit's PTX.
    for backend, minimum, low, high in (
        ("cuda-13.5", 13050, 75, 999),
        ("cuda-12.8", 12080, 50, 120),
    ):
        names = {name: memory for name, memory in cuda.items() if low <= memory.compute <= high}
        if (arch, backend) in _ASSETS and version >= minimum and names:
            yield backend, names
    try:
        if names := _discrete_vulkan_devices():
            yield "vulkan", names
    except (OSError, AttributeError) as exc:
        logging.debug("Vulkan probe unavailable: %s", exc)
    yield "cpu", {}


def detect_recommendation(backend=None):
    arch = _server_arch()
    if arch is not None:
        for candidate, devices in _candidates(arch):
            if backend is None or candidate == backend or (
                backend == "cuda" and candidate.startswith("cuda")
            ):
                return recommendation_for(candidate, devices.values())
    return recommendation_for("cpu", ())


def higher_model_tier(candidate, previous):
    tiers = tuple(MODEL_RECOMMENDATIONS)
    return (
        candidate in tiers and previous in tiers and tiers.index(candidate) < tiers.index(previous)
    )


def recommendation_for_config(config):
    if (profile := config.get("recommendation")) in MODEL_RECOMMENDATIONS:
        return profile
    backend = config.get("backend")
    if not backend and (executable := config.get("executable")):
        backend = custom_server_backend(executable) or "cpu"
    return detect_recommendation(backend)


def detect_vision_precision(config, *, fallback="FP16"):
    """Use BF16 only for backends with a known native BF16 path."""
    backend = config.get("backend")
    if not backend:
        if executable := config.get("executable"):
            backend = custom_server_backend(executable)
        elif arch := _server_arch():
            backend, _ = next(_candidates(arch))
    if not backend:
        return fallback
    if backend == "cpu":
        with suppress(OSError):
            flags = re.findall(
                r"^(?:flags|Features)\s*:\s*(.+)$",
                Path("/proc/cpuinfo").read_text(),
                re.MULTILINE,
            )
            if flags and all(
                {"avx512_bf16", "amx_bf16", "bf16"} & set(row.split()) for row in flags
            ):
                return "BF16"
    if backend and backend.startswith("cuda"):
        with suppress(OSError, AttributeError, ValueError):
            overrides = {arg.split("=", 1)[0] for arg in shlex.split(config.get("extra", ""))}
            if not overrides & {
                "--no-mmproj-offload",
                "--device",
                "-dev",
                "--mmproj-device",
                "-mmdev",
                "--rpc",
            } and not any(
                os.environ.get(key)
                for key in ("LLAMA_ARG_DEVICE", "LLAMA_ARG_MMPROJ_OFFLOAD", "MTMD_BACKEND_DEVICE")
            ):
                _, devices = _cuda_devices(memory=False)
                if devices and all(gpu.compute >= 80 for gpu in devices.values()):
                    return "BF16"
    return "FP16"


def _extract(archive_path, root, destination, allowed, required):
    with tarfile.open(archive_path, "r:gz") as archive:
        members = {}
        for member in archive:
            parent, _, name = member.name.rpartition("/")
            if parent != root or not allowed(name):
                continue
            if name in members or not (member.isfile() or member.issym()):
                raise ValueError(f"Invalid release member: {member.name}")
            members[name] = member
        if not required <= members.keys() or any(not members[name].isfile() for name in required):
            raise ValueError(f"The release archive is missing required files: {archive_path.name}")
        for member in members.values():
            if member.issym() and member.linkname not in members:
                raise ValueError(f"Invalid release library link: {member.name}")
        archive.extractall(destination, members=members.values(), filter="data")
    return destination / root


def _fetch_asset(root, asset, staging, stopped, on_progress):
    archive = staging / f"{root}.tar.gz"
    size, sha256 = asset
    download_verified_file(
        _RELEASE_URL + archive.name,
        archive,
        size=size,
        sha256=sha256,
        stopped=stopped,
        on_progress=on_progress,
    )
    return archive


def _install_server(server, arch, backend, stopped, on_progress=None):
    key = arch, backend
    executable = _server_path(server, arch, backend)
    target = executable.parent
    if executable.is_file():
        return executable
    suffix = arch if backend == "cpu" else f"{backend}-{arch}"
    archive_root = f"llama-{_RELEASE}-bin-ubuntu-{suffix}"
    server.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=server, prefix=".install-") as temporary:
        staging = Path(temporary)
        server_asset = _ASSETS[key]
        runtime_asset = _CUDA_RUNTIMES.get(key)
        total = server_asset[0] + (runtime_asset[0] if runtime_asset else 0)

        def report(current, _total):
            if on_progress:
                on_progress(current, total)

        archive = _fetch_asset(archive_root, server_asset, staging, stopped, report)
        extracted = _extract(
            archive,
            f"llama-{_RELEASE}",
            staging,
            lambda name: name == "llama-server" or _SERVER_LIBRARY.fullmatch(name),
            {"llama-server"},
        )
        archive.unlink()
        if runtime_asset:
            root = f"cudart-{archive_root}"
            archive = _fetch_asset(
                root,
                runtime_asset,
                staging,
                stopped,
                lambda current, size: report(server_asset[0] + current, size),
            )
            major = backend.removeprefix("cuda-").split(".", 1)[0]
            libraries = {f"lib{name}.so.{major}" for name in ("cudart", "cublas", "cublasLt")}
            runtime = _extract(archive, root, staging, libraries.__contains__, libraries)
            for library in libraries:
                (runtime / library).rename(extracted / library)
        extracted.rename(target)
    return executable


def _server_info(executable, option, *, timeout=20):
    result = subprocess.run(
        [str(executable), option],
        cwd=executable.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        text=True,
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stdout.strip()[-2000:] or f"llama-server {option} failed.")
    return result.stdout


def _deb_data(archive):
    # A Debian package is an ar archive. The pinned packages use xz for their payload.
    if archive.read(8) != b"!<arch>\n":
        raise ValueError("Invalid OpenSSL package.")
    while header := archive.read(60):
        if len(header) != 60 or header[58:] != b"`\n":
            break
        size = int(header[48:58])
        if header[:16].strip().rstrip(b"/") == b"data.tar.xz":
            return io.BytesIO(archive.read(size))
        archive.seek(size + size % 2, os.SEEK_CUR)
    raise ValueError("The OpenSSL package has no data.tar.xz payload.")


def _install_openssl(executable, arch, stopped):
    architecture, snapshot, size, digest = _OPENSSL_RUNTIMES[arch]
    server = executable.parent.parent
    runtime = server / f"openssl-{arch}-{digest[:12]}"
    with _OPENSSL_LOCK:
        if stopped():
            raise InterruptedError("Download cancelled.")
        if not runtime.is_dir():
            with TemporaryDirectory(dir=server, prefix=".openssl-") as temporary:
                staging = Path(temporary)
                package = staging / "openssl.deb"
                download_verified_file(
                    f"https://snapshot.debian.org/file/{snapshot}", package,
                    size=size, sha256=digest, stopped=stopped,
                )
                libraries = staging / "libraries"
                libraries.mkdir()
                with (
                    package.open("rb") as archive,
                    tarfile.open(fileobj=_deb_data(archive), mode="r:xz") as payload,
                ):
                    for name in _OPENSSL_LIBRARIES:
                        member = payload.getmember(f"./usr/lib/{architecture}-linux-gnu/{name}")
                        if not member.isfile():
                            raise ValueError(f"Invalid OpenSSL library: {name}")
                        with (
                            payload.extractfile(member) as source,
                            (libraries / name).open("wb") as output,
                        ):
                            shutil.copyfileobj(source, output)
                libraries.rename(runtime)
        # The packaged libllama-server-impl.so already searches its own directory.
        for name in _OPENSSL_LIBRARIES:
            with suppress(FileExistsError):
                (executable.parent / name).symlink_to(Path("..") / runtime.name / name)


def custom_server_backend(filename):
    try:
        executable = Path(filename).expanduser().resolve()
        output = _server_info(executable, "--list-devices", timeout=3)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    _, header, devices = output.partition("Available devices:")
    if not header:
        return None
    names = [identifier for identifier, *_ in _DEVICE_LINE.findall(devices)]
    if names and all(name.startswith("CUDA") for name in names):
        return "cuda"
    if names and all(name.startswith("Vulkan") for name in names):
        return "vulkan"
    if devices.strip() == "(none)":
        return "cpu"
    return None


def _verify_devices(executable, backend, names):
    output = _server_info(executable, "--list-devices")
    if "Available devices:" not in output:
        raise RuntimeError(output.strip()[-2000:] or "Device enumeration failed.")
    if backend == "cpu":
        return [], recommendation_for(backend, ())
    prefix = "CUDA" if backend.startswith("cuda") else "Vulkan"
    devices = {
        identifier: GpuMemory(
            compute=names[description.strip()].compute,
            total_mib=names[description.strip()].total_mib or (int(total) if total else None),
            free_mib=int(free),
        )
        for identifier, description, total, free in _DEVICE_LINE.findall(output)
        if identifier.startswith(prefix) and description.strip() in names
    }
    if not devices:
        raise RuntimeError(
            f"No compatible {BACKEND_LABELS[backend]} device reported by llama-server."
        )
    recommendation = recommendation_for(backend, devices.values())
    rule = MODEL_RECOMMENDATIONS[recommendation]
    if rule.cuda_compute:
        devices = {
            identifier: gpu
            for identifier, gpu in devices.items()
            if gpu.qualifies(rule.vram_gib, rule.cuda_compute)
        }
    return list(devices), recommendation


def _server_path(server, arch, backend):
    return server / f"{_RELEASE}-{arch}-{backend}" / "llama-server"


def _server_arch():
    if platform.system() != "Linux":
        return None
    return {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine().lower()
    )


def cached_server_config(folder):
    """Recognize a bundled server published before model setup completed."""
    arch = _server_arch()
    for backend in BACKEND_LABELS:
        if (arch, backend) in _ASSETS:
            executable = _server_path(folder / "server", arch, backend)
            if executable.is_file():
                return {"executable": str(executable), "backend": backend, "version": _RELEASE}
    # A new download pin can coexist with an older, still usable installation.
    backend_order = tuple(BACKEND_LABELS)
    builds = []
    for executable in (folder / "server").glob("b*/llama-server"):
        if (
            (build := _managed_server_build(folder, executable))
            and build[1] == arch
            and executable.is_file()
        ):
            version, _, backend = build
            builds.append((-backend_order.index(backend), int(version[1:]), executable, backend))
    if builds:
        _, version, executable, backend = max(builds)
        return {"executable": str(executable), "backend": backend, "version": f"b{version}"}
    return None


def _managed_server_build(folder, path):
    if path.name == "llama-server" and path.parent.parent == folder / "server":
        match = re.fullmatch(r"(b[0-9]+)-([^-]+)-(.+)", path.parent.name)
        if match and (match[2], match[3]) in _ASSETS:
            return match.groups()
    return None


def managed_server_file(folder, filename):
    return _managed_server_build(folder, Path(filename or ".").expanduser()) is not None


def managed_server_update(folder, filename):
    path = Path(filename or ".").expanduser()
    if (build := _managed_server_build(folder, path)) and path.is_file():
        version, arch, backend = build
        if version != _RELEASE and arch == _server_arch():
            return arch, backend
    return None


def install_server_update(folder, target, stopped, progress):
    arch, backend = target
    candidates = [entry for entry in _candidates(arch) if entry[0] == backend]
    if not candidates:
        raise ValueError(f"The current {BACKEND_LABELS[backend]} backend is unavailable.")
    updated = next(_verified_servers(folder, arch, candidates, stopped, progress), None)
    if updated is None:
        raise InterruptedError("Download cancelled.")
    return updated


def remove_replaced_server(folder, executable):
    if managed_server_update(folder, executable):
        shutil.rmtree(executable.parent)


_GGUF_SCALARS = struct.Struct("<I")
_GGUF_VALUE_SIZES = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
_GGUF_PRECISION = {
    0: "F32", 1: "FP16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S",
    22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M",
    28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0",
    37: "TQ2_0", 38: "MXFP4_MOE", 39: "NVFP4", 40: "Q1_0", 41: "Q2_0", 42: "F8_E4M3",
}


def _gguf_labels(path):
    """Read display strings from a bounded prefix without loading any tensor data."""
    labels = {}
    with path.open("rb") as source:
        data = source.read(256 * 1024)
    if data[:4] != b"GGUF" or len(data) < 24:
        raise ValueError("The selected file does not have a valid GGUF header.")
    offset = 24

    def integer(fmt):
        nonlocal offset
        value, = fmt.unpack_from(data, offset)
        offset += fmt.size
        return value

    length = struct.Struct("<Q")

    def string():
        nonlocal offset
        size = integer(length)
        if size > len(data) - offset:
            raise ValueError("String extends beyond the metadata prefix.")
        value = data[offset:offset + size].decode("utf-8", "replace")
        offset += size
        return value

    with suppress(ValueError, IndexError, struct.error):
        for _ in range(min(4096, length.unpack_from(data, 16)[0])):
            key = string()
            kind = integer(_GGUF_SCALARS)
            if kind == 8:
                value = string()
                if key in (
                    "general.name", "general.basename", "general.organization", "general.author",
                    "general.quantized_by",
                ):
                    labels[key] = value[:160]
            elif kind == 4 and key == "general.file_type":
                labels["quantization"] = _GGUF_PRECISION.get(integer(_GGUF_SCALARS), "")
            elif kind == 9:
                item_kind = integer(_GGUF_SCALARS)
                count = integer(length)
                if item_kind == 8:
                    for _ in range(min(count, len(data) // length.size)):
                        string()
                else:
                    size = _GGUF_VALUE_SIZES[item_kind]
                    if not size:
                        break
                    offset += size * count
            else:
                offset += _GGUF_VALUE_SIZES[kind]
    return labels


def custom_asset_info(kind, filename):
    path = Path(filename)
    if kind == "executable":
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError("Choose an executable llama-server file.")
        version = re.search(
            r"^version: (.+)", _server_info(path, "--version", timeout=4), re.MULTILINE
        )
        if not version:
            raise ValueError("The selected executable did not report a llama-server version.")
        backend = custom_server_backend(path)
        return {
            "name": "llama.cpp",
            "version": version[1].strip(),
            "backend": backend,
            "recommendation": detect_recommendation(backend or "cpu"),
        }
    if not path.is_file() or path.suffix.casefold() != ".gguf":
        raise ValueError("Choose a local GGUF file.")
    labels = _gguf_labels(path)
    stem = re.sub(r"-\d{5}-of-\d{5}$", "", path.stem)
    quant = re.search(r"(?i)(?:^|[-_.])(NVFP4|IQ\d[\w]*|Q\d[\w]*|BF16|FP16|F16|F32)$", stem)
    name = labels.get("general.name") or labels.get("general.basename") or path.stem
    quantization = quant[1].upper() if quant else labels.get("quantization", "")
    return {
        "name": name,
        "publisher": next((labels[key] for key in (
            "general.quantized_by", "general.organization", "general.author"
        ) if labels.get(key)), ""),
        "quantization": "FP16" if quantization == "F16" else quantization,
        "size": path.stat().st_size,
    }


def model_path(folder, key):
    return folder / "models" / MODEL_DOWNLOADS[key].filename


def model_download_path(folder, key):
    return model_path(folder, key).with_suffix(".gguf.download")


def model_vision_family(folder, filename):
    path = Path(filename or ".").expanduser()
    managed = next(
        (
            asset.vision_family
            for key, asset in MODEL_DOWNLOADS.items()
            if model_path(folder, key) == path
        ),
        "",
    )
    if managed:
        return managed
    match = re.search(
        r"(?i)(?:^|[^a-z0-9])qwen[ -]?3[._-]([58])[ _-]+(9|27)b(?=$|[^a-z0-9])", path.stem
    )
    families = {("5", "9"): "3.5", ("8", "27"): "3.8"}
    family = families.get(match.groups()) if match else None
    if family and any(
        asset.vision_family == family and model_path(folder, key).is_file()
        for key, asset in MODEL_DOWNLOADS.items()
    ) and installed_vision_path(folder, family):
        return family
    return ""


def installed_vision_path(folder, family, preferred=None):
    for precision in dict.fromkeys((preferred, *VISION_DOWNLOADS[family])):
        if precision and (path := vision_path(folder, family, precision)).is_file():
            return path
    return None


def vision_path(folder, family, precision):
    return folder / "models" / f"qwen{family}-mmproj-{precision}.gguf"


def vision_file_precision(folder, family, filename):
    if filename:
        path = Path(filename).expanduser()
        for precision in VISION_DOWNLOADS[family]:
            if path == vision_path(folder, family, precision):
                return precision
    return None


def embedding_path(folder):
    return folder / "models" / EMBEDDING_DOWNLOAD.filename


def managed_vision_file(folder, filename):
    return any(vision_file_precision(folder, family, filename) for family in VISION_DOWNLOADS)


def install_model(folder, key, stopped, on_progress, *, discard=lambda: False):
    asset = MODEL_DOWNLOADS[key]
    return _install_model_asset(folder, asset, stopped, on_progress, "model", key, discard)


def managed_weight_assets(folder):
    for key, asset in MODEL_DOWNLOADS.items():
        yield key, "model", key, model_path(folder, key), asset
    for family, variants in VISION_DOWNLOADS.items():
        for precision, asset in variants.items():
            item = family, precision
            release = ModelDownload(
                f"Qwen {family} Vision", "Unsloth", precision,
                asset.repository, asset.revision, asset.filename(precision),
                asset.size, asset.sha256,
            )
            yield vision_update_key(*item), "vision", item, vision_path(folder, *item), release


def vision_update_key(family, precision):
    return f"vision:{family}:{precision}"


def stage_model_update(path, asset, stopped, on_progress, stage, item, discard):
    staged = path.with_name(f".{path.stem}-{asset.sha256}.gguf")
    expected = {"size": asset.size, "sha256": asset.sha256, "stopped": stopped}
    if not staged.is_file() or not matches_download(staged, **expected):
        _download_gguf(staged, asset.url, expected, on_progress, stage, item, discard)
    return staged


@contextmanager
def replace_model_weights(path, staged):
    """Keep the previous weights available until the new server is healthy."""
    backup = path.with_name(f".{path.name}.{uuid.uuid4().hex}.previous")
    os.link(path, backup)
    try:
        staged.replace(path)
    except OSError:
        backup.unlink(missing_ok=True)
        raise
    committed = False

    def commit():
        nonlocal committed
        committed = True

    try:
        yield commit
    finally:
        if committed:
            with suppress(OSError):
                backup.unlink(missing_ok=True)
        else:
            try:
                backup.replace(path)
            except OSError as exc:
                raise OSError(f"The previous weights are still at {backup}. {exc}") from exc


def install_embedding(folder, stopped, on_progress, *, discard=lambda: False):
    return _install_model_asset(
        folder, EMBEDDING_DOWNLOAD, stopped, on_progress, "embedding", None, discard
    )


def _embedding_threads():
    """Size the worker pool from Linux's usable physical cores and SMT siblings."""
    try:
        available = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return max(1, min(24, (os.cpu_count() or 1) - 1))
    try:
        topology = Path("/sys/devices/system/cpu")
        siblings = [
            (topology / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for cpu in available
        ]
    except OSError:
        siblings = []
    # Linux reports the same sibling list for every logical CPU on a physical core.
    # Only count siblings that the process can actually run on.
    if siblings and all(siblings):
        if len(set(siblings)) < len(available):
            return max(2, min(24, len(available) - 2))
        return max(1, len(available) - 1)
    return max(1, min(24, len(available) - 1))


def embedding_launch_parameters():
    threads = _embedding_threads()
    return (
        "--embedding --pooling last --device none --n-gpu-layers 0 "
        f"--ctx-size 4096 --parallel 1 --threads {threads} --threads-batch {threads}"
    )


def _install_model_asset(folder, asset, stopped, on_progress, stage, item, discard):
    model = folder / "models" / asset.filename
    expected = {"size": asset.size, "sha256": asset.sha256, "stopped": stopped}
    if model.exists():
        if not matches_download(model, **expected):
            raise ValueError(f"The file at {model} differs from the default model.")
    else:
        _download_gguf(model, asset.url, expected, on_progress, stage, item, discard)
    return model


def install_vision(folder, family, precision, stopped, on_progress, *, discard=lambda: False):
    asset = VISION_DOWNLOADS[family][precision]
    path = vision_path(folder, family, precision)
    item = (family, precision)
    # Connecting and downloading another model can request the same projector.
    with _VISION_DOWNLOAD_LOCK:
        if stopped():
            raise InterruptedError("Download cancelled.")
        if not path.is_file() or path.stat().st_size != asset.size:
            expected = {"size": asset.size, "sha256": asset.sha256, "stopped": stopped}
            try:
                _download_gguf(
                    path, asset.url(precision), expected, on_progress, "vision", item, discard
                )
            finally:
                on_progress("vision", item, None)
    return path


def _download_gguf(path, url, expected, on_progress, stage, item, discard):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".gguf.download")
    resuming = partial.is_file()
    on_progress(stage, item, 0)
    report = _report_progress(on_progress, stage, item)
    try:
        try:
            download_verified_file(url, partial, on_progress=report, **expected)
        except DownloadChecksumError:
            if not resuming:
                raise
            download_verified_file(url, partial, on_progress=report, **expected)
        if expected["stopped"]():
            raise InterruptedError("Download cancelled.")
        partial.replace(path)
    except OSError as exc:
        if is_disk_space_error(exc):
            raise DownloadDiskSpaceError(f"Not enough free space to download {path.name}.") from exc
        raise
    finally:
        if discard():
            partial.unlink(missing_ok=True)


def _report_progress(callback, stage, server=None):
    last = -1

    def report(current, total):
        nonlocal last
        percent = current * 100 // total
        if last != percent:
            last = percent
            callback(stage, server, percent)

    report(0, 1)
    return report


def _verified_servers(folder, arch, candidates, stopped, on_progress):
    verified = False
    failures = []
    disk_failure = False
    for backend, names in candidates:
        if stopped():
            return
        try:
            executable = _install_server(
                folder / "server", arch, backend, stopped, _report_progress(on_progress, "server")
            )
            try:
                devices, recommendation = _verify_devices(executable, backend, names)
            except RuntimeError as exc:
                if not any(
                    f"{library}: cannot open shared object file" in str(exc)
                    for library in _OPENSSL_LIBRARIES
                ):
                    raise
                _install_openssl(executable, arch, stopped)
                devices, recommendation = _verify_devices(executable, backend, names)
            version = re.search(
                r"^version: (.+)", _server_info(executable, "--version"), re.MULTILINE
            )
        except InterruptedError:
            raise
        except (
            OSError,
            ValueError,
            RuntimeError,
            tarfile.TarError,
            subprocess.TimeoutExpired,
        ) as exc:
            disk_failure |= is_disk_space_error(exc)
            failures.append(f"{BACKEND_LABELS[backend]}: {exc}")
            logging.warning("Could not prepare %s llama-server: %s", backend, exc)
            continue
        server = {
            "executable": str(executable),
            "backend": backend,
            "devices": devices,
            "recommendation": recommendation,
            "version": version[1].strip() if version else "",
        }
        verified = True
        on_progress("server", server, None)
        yield server
    if not verified and not stopped():
        error_type = DownloadDiskSpaceError if disk_failure else RuntimeError
        raise error_type(
            "No packaged llama-server build could be prepared.\n\n" + "\n".join(failures)
        )


def default_model_configs(
    folder, stopped, on_progress, *, model_key=None, custom_model=None, installed=False,
    discard=lambda: False, on_disk_warning=lambda _message: None,
    on_model=lambda _server, _key: None, upgrade_from=None, verified_model=lambda _key: False,
):
    """Start both downloads together when the hardware identifies a model."""
    arch = _server_arch()
    if arch is None:
        raise ValueError("Automatic setup requires Linux x64 or arm64.")
    candidates = tuple(_candidates(arch))
    backend, devices = candidates[0]
    recommendation = recommendation_for(backend, devices.values())
    predicted = model_key or MODEL_RECOMMENDATIONS[recommendation].balanced
    required_compute = MODEL_DOWNLOADS[model_key].minimum_cuda_compute if model_key else 0
    servers = _verified_servers(folder, arch, candidates, stopped, on_progress)
    if upgrade_from is not None:
        servers = (
            server for server in servers
            if higher_model_tier(server["recommendation"], upgrade_from)
        )
    if custom_model:
        for server in servers:
            yield {**server, "model": custom_model}
        return
    if required_compute:
        servers = (
            server
            for server in servers
            if MODEL_RECOMMENDATIONS[server["recommendation"]].cuda_compute >= required_compute
        )
    cancel_model = Event()

    def download(key, cancelled):
        try:
            if verified_model(key):
                return model_path(folder, key)
            return install_model(folder, key, cancelled, on_progress, discard=discard)
        finally:
            on_progress("model", key, None)

    def download_recommended(key, server, pending=None):
        try:
            on_model(server, key)
            return pending.result() if pending is not None else download(key, stopped)
        except OSError as exc:
            if model_key or stopped() or not is_disk_space_error(exc):
                raise

        no_model_fits = "Not enough disk space for any model in automatic setup."
        faster = MODEL_RECOMMENDATIONS[server["recommendation"]].faster
        if faster == key:
            raise DownloadDiskSpaceError(no_model_fits)
        faster_installed = model_path(folder, faster).is_file()
        try:
            if not faster_installed:
                partial = model_download_path(folder, faster)
                size = MODEL_DOWNLOADS[faster].size
                with suppress(FileNotFoundError):
                    offset = partial.stat().st_size
                    if offset <= size:
                        size -= offset
                check_download_space(partial, size)
            on_disk_warning(
                "Not enough disk space for the Balanced model. "
                + ("Switching to the installed Faster model." if faster_installed else
                   "Downloading the Faster model instead.")
            )
            on_model(server, faster)
            return download(faster, stopped)
        except OSError as exc:
            if is_disk_space_error(exc):
                raise DownloadDiskSpaceError(no_model_fits) from exc
            raise

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-download") as downloads:
        pending = None
        # If only the server can report VRAM, wait for its probe before transferring a model.
        memory_known = all(gpu.total_mib is not None for gpu in devices.values())
        if (
            not installed
            and (model_key or memory_known)
            and (upgrade_from is None or higher_model_tier(recommendation, upgrade_from))
            and MODEL_RECOMMENDATIONS[recommendation].cuda_compute >= required_compute
        ):
            pending = downloads.submit(
                download, predicted, lambda: stopped() or cancel_model.is_set()
            )
        try:
            first = next(servers, None)
            if stopped():
                return
            if first is None:
                if upgrade_from is not None:
                    raise RuntimeError("No server build verified a higher hardware tier.")
                raise RuntimeError("This model requires a compatible Blackwell or newer CUDA GPU.")
            key = model_key or MODEL_RECOMMENDATIONS[first["recommendation"]].balanced
            if pending is not None and key == predicted:
                model = download_recommended(key, first, pending)
            else:
                cancel_model.set()
                if pending is not None:
                    with suppress(InterruptedError, OSError, ValueError):
                        pending.result()
                    on_progress("model", predicted, None)
                model = model_path(folder, key) if installed else download_recommended(
                    key, first
                )
        finally:
            cancel_model.set()

    if stopped():
        return
    yield {**first, "model": str(model)}
    for server in servers:
        if stopped():
            return
        fallback = model_key or MODEL_RECOMMENDATIONS[server["recommendation"]].balanced
        if fallback != key:
            key = fallback
            model = download_recommended(key, server)
        yield {**server, "model": str(model)}
