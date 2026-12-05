"""Launch and supervise a local llama-server without owning external servers."""

import json
import logging
import os
import re
import shlex
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from contextlib import ExitStack, suppress
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit

from lopaca_media import MODEL_VIDEO_FPS
from lopaca_settings import (
    APP_DIR,
    MODEL_DOWNLOADS,
    MODEL_NO_THINKING_SAMPLING_DEFAULTS,
    MODEL_RECOMMENDATIONS,
    MODEL_SAMPLING_DEFAULTS,
    SERVER_LAUNCH_DEFAULTS,
    SERVER_SAMPLING_DEFAULTS,
)
from lopaca_web import is_disk_space_error

DOWNLOADING_MODEL = "Downloading model"
_GPU_LAYERS = re.compile(r"\boffloaded (\d+)/\d+ layers to GPU\b")
_KV_CACHE_TYPES = (
    "f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1",
)

SERVER_FIELDS = (
    ("port", "Server port", "Local port from 1 to 65535; default 9931"),
    ("ctx-size", "Context size", "Tokens; 0 uses the model default"),
    ("n-gpu-layers", "GPU layers", "Number of layers, auto or all"),
    ("threads", "CPU threads", "Generation threads; -1 uses automatic detection"),
    ("threads-batch", "Prefill threads", "Prompt-processing threads; -1 follows CPU threads"),
    ("batch-size", "Batch size", "Logical prompt batch size"),
    ("ubatch-size", "Micro batch size", "Physical prompt batch size"),
    ("parallel", "Parallel slots", "Maximum simultaneous requests; -1 uses automatic detection"),
    ("cache-ram", "Prompt cache RAM", "MiB; 0 disables the cache and -1 removes its limit"),
    ("cache-type-k", "KV cache key type", "Precision for cached attention keys"),
    ("cache-type-v", "KV cache value type", "Quantized values require Flash Attention"),
    ("flash-attn", "Flash Attention", "on, off or auto"),
    ("fit", "Fit to device memory", "on or off"),
    ("fit-ctx", "Minimum fitted context", "Minimum context size in tokens when fitting"),
    ("fit-target", "Fit memory margin", "MiB to leave free per device; use commas for each device"),
    ("reasoning", "Reasoning", "on, off or auto"),
    ("reasoning-budget", "Reasoning budget", "Server default thinking token budget"),
    ("spec-type", "Speculative decoding", "none, draft-mtp or another supported mode"),
    ("spec-draft-n-max", "Maximum drafted tokens", "Tokens predicted per speculative step"),
)
# Choices from the bundled llama-server release. The server also accepts
# comma-separated speculative modes.
SERVER_FIELD_CHOICES = {
    "cache-type-k": _KV_CACHE_TYPES,
    "cache-type-v": _KV_CACHE_TYPES,
    "flash-attn": ("auto", "on", "off"),
    "fit": ("on", "off"),
    "reasoning": ("auto", "on", "off"),
    "spec-type": (
        "none", "draft-mtp", "draft-simple", "draft-eagle3", "draft-dflash", "draft-dspark",
        "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
    ),
}
SAMPLING_FIELDS = (
    ("temp", "Temperature", "Sampling temperature"),
    ("top-p", "Top P", "Nucleus sampling threshold"),
    ("top-k", "Top K", "Candidate token count"),
    ("min-p", "Min P", "Minimum relative token probability"),
    ("presence-penalty", "Presence penalty", "Penalty for previously used tokens"),
    ("repeat-penalty", "Repeat penalty", "Repetition penalty"),
)

_SAMPLING_FLAGS = {
    "temperature": "temp", "top_p": "top-p", "top_k": "top-k", "min_p": "min-p",
    "presence_penalty": "presence-penalty", "repetition_penalty": "repeat-penalty",
}
_FASTER_CONTEXT_MINIMUM = 16384


def server_parameters(config):
    """Resolve defaults, the hardware tier, then saved settings for UI and argv."""
    model_path = Path(config.get("model") or "").expanduser()
    model = model_path.name.casefold()
    sampling = next(
        (values for prefix, values in MODEL_SAMPLING_DEFAULTS.items() if model.startswith(prefix)),
        {},
    )
    parameters = dict(SERVER_LAUNCH_DEFAULTS)
    parameters["port"] = 9931
    sampling = SERVER_SAMPLING_DEFAULTS | sampling
    parameters.update(
        (_SAMPLING_FLAGS[name], value) for name, value in sampling.items()
    )
    if rule := MODEL_RECOMMENDATIONS.get(config.get("recommendation")):
        parameters.update(rule.launch_parameters)
        if rule.faster != rule.balanced and (
            model_path == APP_DIR / "models" / MODEL_DOWNLOADS[rule.faster].filename
        ):
            context = int(parameters["ctx-size"])
            if context > _FASTER_CONTEXT_MINIMUM:
                parameters["ctx-size"] = max(_FASTER_CONTEXT_MINIMUM, context // 2)
            elif context == _FASTER_CONTEXT_MINIMUM:
                parameters["cache-type-k"] = "q8_0"
                flash = config.get("flash-attn") or parameters["flash-attn"]
                if str(flash).strip() != "off":
                    parameters["cache-type-v"] = "q8_0"
    for key in parameters.keys() & config.keys():
        value = config[key]
        if type(value) in (str, int, float) and str(value).strip():
            parameters[key] = value
    return parameters


def model_parameter_overrides(config):
    defaults = server_parameters({key: config.get(key) for key in ("model", "recommendation")})
    overrides = dict(config)
    for key in defaults.keys() & config.keys():
        default, value = defaults[key], config[key]
        if type(value) not in (str, int, float):
            overrides.pop(key)
            continue
        value = str(value).strip()
        if isinstance(default, (int, float)) and value:
            with suppress(ValueError):
                if float(value) == default:
                    overrides.pop(key)
                    continue
        if not value or value == str(default):
            overrides.pop(key)
    return overrides


def no_thinking_sampling(config):
    """Override sampling defaults per request and inherit explicitly configured flags."""
    model = Path(config.get("model") or "").name.casefold()
    for prefix, defaults in MODEL_NO_THINKING_SAMPLING_DEFAULTS.items():
        if model.startswith(prefix):
            extra = {arg.partition("=")[0] for arg in shlex.split(config.get("extra", ""))}
            sampling = {}
            for key, value in defaults.items():
                flag = _SAMPLING_FLAGS[key]
                override = config.get(flag)
                if "--" + flag in extra or (
                    type(override) in (str, int, float) and str(override).strip()
                ):
                    continue
                sampling["repeat_penalty" if key == "repetition_penalty" else key] = value
            return sampling
    return None


def launch_command(config, server_url):
    """Build an argv list; additional arguments never run through a shell."""
    executable = Path(config.get("executable", "")).expanduser()
    model = Path(config.get("model", "")).expanduser()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError(f"Choose an executable llama-server file.\nPath: {executable}")
    if not model.is_file():
        raise ValueError(f"The model file does not exist or is not a file.\nPath: {model}")
    address = urlsplit(server_url)
    if address.hostname not in ("localhost", "127.0.0.1"):
        raise ValueError("Automatic launching requires a local server address.")
    extra = shlex.split(config.get("extra", ""))
    # The client and every auxiliary request share this endpoint and model path.
    reserved = {"--host", "--port", "--model", "-m"}
    if any(arg.split("=", 1)[0] in reserved for arg in extra):
        raise ValueError("Use the model field for --model. Host and port are managed by Lopaca.")
    args = [str(executable.resolve()), "--model", str(model.resolve())]
    family = config.get("vision_family")
    vision = config.get("mmproj")
    vision_off = config.get("load_vision") is False or config.get("vision_fallback")
    if family or vision_off:
        # Keep vision unloaded for text-only chats, including manual launch flags.
        source_flags = {"-mm", "--mmproj", "-mmu", "--mmproj-url"}
        toggle_flags = {"--mmproj-auto", "--no-mmproj", "--no-mmproj-auto"}
        remaining = []
        extra_args = iter(extra)
        for arg in extra_args:
            flag, equals, _ = arg.partition("=")
            if flag in source_flags:
                if not equals:
                    next(extra_args, None)
            elif flag not in toggle_flags:
                remaining.append(arg)
        extra = remaining
        if vision_off or family in config.get("vision_disabled", ()) or not vision:
            args.append("--no-mmproj")
            vision = None
    if vision:
        projector = Path(vision).expanduser()
        if not projector.is_file():
            raise ValueError(f"The vision file does not exist or is not a file.\nPath: {projector}")
        args.extend(("--mmproj", str(projector.resolve())))
    for key, value in server_parameters(config).items():
        if key != "port":
            args.extend(("--" + key, str(value).strip()))
    devices = config.get("devices")
    if (
        devices
        and not os.environ.get("LLAMA_ARG_DEVICE")
        and not any(arg.split("=", 1)[0] in ("-dev", "--device") for arg in extra)
    ):
        args.extend(("--device", ",".join(devices)))
    return args + extra + ["--host", "127.0.0.1", "--port", str(address.port or 80)]


def _configured_gpu_offload(config, args):
    """Use the launch options when llama-server omits offload details from its log."""
    devices = os.environ.get("LLAMA_ARG_DEVICE", "")
    layers = os.environ.get("LLAMA_ARG_N_GPU_LAYERS", "")
    options = iter(args[1:])
    for argument in options:
        flag, equals, value = argument.partition("=")
        if flag in ("--device", "-dev"):
            devices = value if equals else next(options, "")
        elif flag in ("--n-gpu-layers", "--gpu-layers", "-ngl"):
            layers = value if equals else next(options, "")
    if layers.isdecimal() and int(layers) == 0:
        return False
    if devices:
        return any(device.strip().casefold().startswith(("cuda", "vulkan"))
                   for device in devices.split(","))
    backend = config.get("backend") or ""
    return backend.startswith("cuda") or backend == "vulkan"


class ModelServer:
    """One asynchronous connection attempt, with bounded diagnostics and owned cleanup."""

    def __init__(self, server_url, on_state, on_error, *, on_disk_error=None, on_loading=None):
        self.url = server_url.rstrip("/").removesuffix("/v1")
        self.on_state, self.on_error = on_state, on_error
        self.on_disk_error = on_disk_error or on_error
        self.on_loading = on_loading
        self.process = None
        self.busy = False
        self.status = ""
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._output = deque(maxlen=60)
        self._config = None
        self._gpu_offload = None
        self._configured_gpu = False
        self._expected_exits = set()

    def _state(self, text):
        self.status = text
        self.on_state(text, self.busy)

    @property
    def running_config(self):
        process = self.process
        return self._config if process is not None and process.poll() is None else None

    @property
    def gpu_offloaded(self):
        if self.running_config is None:
            return False
        return self._configured_gpu if self._gpu_offload is None else self._gpu_offload

    def connect(
        self,
        config,
        *,
        startup=False,
        prepare=None,
        prepare_config=None,
        on_config=None,
        on_finished=None,
        restore_on_failure=False,
        replace_weights=None,
    ):
        with self._lock:
            if self.busy or self._closed.is_set():
                return False
            self.busy = True
        threading.Thread(
            target=self._connect,
            args=(dict(config), startup, prepare, prepare_config, on_config, on_finished,
                  restore_on_failure, replace_weights),
            daemon=True,
        ).start()
        return True

    def disconnect(self, finished):
        """Unload the model served by our child process."""
        with self._lock:
            if self.busy or self._closed.is_set():
                return
            self.busy = True

        def unload():
            try:
                process = self.process
                if process is not None and process.poll() is None:
                    self._state("Stopping llama-server…")
                    self._expected_exits.add(process)
                    self._stop_process(process)
                self.process = self._config = None
                self._state("Model unloaded")
            except OSError as exc:
                if not self._closed.is_set():
                    self.on_error(str(exc))
            finally:
                self.busy = False
                self.on_state(self.status, False)
            if self.process is None and not self._closed.is_set():
                finished()

        threading.Thread(target=unload, daemon=True).start()

    def _health(self):
        try:
            with urllib.request.urlopen(self.url + "/health", timeout=2) as response:
                return json.load(response).get("status") == "ok"
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                return False  # A server loading a model is already listening.
            raise

    def _port_occupied(self):
        address = urlsplit(self.url)
        with socket.socket() as probe:
            return probe.connect_ex((address.hostname, address.port or 80)) == 0

    def _connect(self, config, startup, prepare, prepare_config, on_config, on_finished,
                 restore_on_failure=False, replace_weights=None):
        args = None
        previous = self.running_config if restore_on_failure else None
        succeeded = False
        weights = ExitStack()
        commit_weights = None
        try:
            prepared = False
            replacing = prepare is not None and self.running_config is not None
            if prepare is None and self.running_config is not None:
                if prepare_config:
                    self._state("Preparing model configuration…")
                    config = prepare_config(config, self._closed.is_set)
                    prepared = True
                if self._closed.is_set():
                    return
                if config != self._config or replace_weights:
                    # Validate first: an incomplete edit must not stop a working model.
                    launch_command(config, self.url)
                    self._restart_process()
            if not replacing:
                self._state("Checking for an existing server…")
                try:
                    if self._health():
                        self._state("Connected to an existing server")
                        return
                except urllib.error.URLError:
                    pass
                if self._port_occupied():
                    self._wait_for_existing_server()
                    return
            if startup and not (config.get("executable") and config.get("model")):
                self._state("No server configured")
                return

            if prepare:
                self._state(DOWNLOADING_MODEL)
            candidates = prepare(self._closed.is_set) if prepare else (None,)
            last_error = None
            for installed in candidates:
                if self._closed.is_set():
                    return
                if not (replacing and self.running_config is not None) and self._port_occupied():
                    self._wait_for_existing_server()
                    return
                selected = {**config, **(installed or {})}
                if prepare_config and not prepared:
                    selected = prepare_config(selected, self._closed.is_set)
                if self._closed.is_set():
                    return
                args = launch_command(selected, self.url)
                if replace_weights:
                    commit_weights = weights.enter_context(replace_weights())
                if replacing and self.running_config is not None:
                    self._restart_process()
                replacing = False
                try:
                    try:
                        started = self._launch(args, selected)
                    except (OSError, RuntimeError):
                        if not (selected.get("load_vision") and selected.get("vision_inferred")):
                            raise
                        selected["vision_fallback"] = True
                        args = launch_command(selected, self.url)
                        started = self._launch(args, selected)
                        if started:
                            self.on_error(
                                "The inferred vision file could not be loaded. The model is "
                                "running without vision. You can select a different file in Vision."
                            )
                    if not started:
                        return
                except (OSError, RuntimeError) as exc:
                    if not installed or not self._backend_failed(installed["backend"], exc):
                        raise
                    last_error = exc
                    logging.warning(
                        "Trying another backend after %s failed: %s", installed["backend"], exc
                    )
                    self._state(DOWNLOADING_MODEL)
                    continue
                if on_config:
                    on_config(selected)
                if commit_weights:
                    commit_weights()
                succeeded = True
                self._state("Connected")
                return
            if last_error and not self._closed.is_set():
                raise last_error
        except Exception as exc:
            self._state("Could not connect")
            details = str(exc)
            if args:
                details += "\n\nCommand:\n" + shlex.join(args)
            output = "\n".join(self._output)
            if output:
                details += "\n\nServer output:\n" + output[-12000:]
            if not self._closed.is_set():
                report = self.on_disk_error if is_disk_space_error(exc) else self.on_error
                report(details)
        finally:
            try:
                weights.close()
            except OSError as exc:
                previous = None
                self.on_error(f"Could not restore the previous model file: {exc}")
            if (
                previous and not succeeded and self.running_config is None
                and not self._closed.is_set()
            ):
                try:
                    if self._launch(launch_command(previous, self.url), previous):
                        self._state("Connected")
                except Exception as exc:
                    self.on_error(f"Could not restore the previous model: {exc}")
            self.busy = False
            self.on_state(self.status, False)
            if on_finished:
                on_finished()

    def _restart_process(self):
        self._state("Restarting llama-server…")
        self._expected_exits.add(self.process)
        self._stop_process(self.process)
        self.process = None

    def _wait_for_existing_server(self):
        self._state("Waiting for the existing server…")
        if self._wait_for_health():
            self._state("Connected to an existing server")

    def _wait_for_health(self, process=None):
        deadline = time.monotonic() + 300
        while not self._closed.wait(0.25):
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {process.returncode}.")
            try:
                if self._health():
                    return True
            except urllib.error.URLError:
                pass
            if time.monotonic() >= deadline:
                raise TimeoutError("The server did not become ready within 5 minutes.")
        return False

    def _launch(self, args, config):
        self._output.clear()
        self._state("Starting llama-server…")
        environment = os.environ.copy()
        # Older builds can ignore the environment default without rejecting the launch.
        environment.setdefault("LLAMA_ARG_VIDEO_FPS", str(MODEL_VIDEO_FPS))
        if (
            config.get("vision_family") or config.get("load_vision") is False
            or config.get("vision_fallback")
        ):
            environment.pop("LLAMA_ARG_MMPROJ", None)
            environment.pop("LLAMA_ARG_MMPROJ_URL", None)
        with self._lock:
            if self._closed.is_set():
                return False
            process = self.process = subprocess.Popen(
                args,
                cwd=str(Path(args[0]).parent),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            self._config = config
            self._gpu_offload = None
            self._configured_gpu = _configured_gpu_offload(config, args)
        reader = threading.Thread(target=self._read_output, args=(process,), daemon=True)
        reader.start()
        loading_done = threading.Event()
        if self.on_loading:
            self.on_loading(config["model"], None)
            threading.Thread(
                target=self._track_loading, args=(config["model"], loading_done), daemon=True,
            ).start()
        try:
            if not self._wait_for_health(process):
                return False
        except (OSError, RuntimeError, HTTPException):
            if process.poll() is None:
                self._stop_process(process)
            reader.join(timeout=1)
            self.process = None
            raise
        finally:
            if self.on_loading:
                with self._lock:
                    loading_done.set()
                    self.on_loading(None, None)
        threading.Thread(target=self._watch_exit, args=(process, reader), daemon=True).start()
        return True

    def _track_loading(self, model, done):
        """Watch load events while the normal health check determines readiness."""
        percent = -1
        while not self._closed.is_set() and not done.is_set():
            try:
                with urllib.request.urlopen(self.url + "/models/sse", timeout=2) as response:
                    if response.headers.get_content_type() != "text/event-stream":
                        return
                    for line in response:
                        if done.is_set() or self._closed.is_set():
                            return
                        if not line.startswith(b"data:"):
                            continue
                        event = json.loads(line[5:])
                        if event.get("event") not in ("status_change", "model_status"):
                            continue
                        data = event["data"]
                        if data["status"] in {"loaded", "unloaded"}:
                            return
                        if data["status"] != "loading" or not (progress := data.get("progress")):
                            continue
                        stages, value = progress["stages"], progress["value"]
                        if not 0 <= value <= 1:
                            continue
                        stage = stages.index(progress["current"])
                        current = min(99, int(100 * (stage + value) / len(stages)))
                        if current > percent:
                            with self._lock:
                                if done.is_set() or self._closed.is_set():
                                    return
                                self.on_loading(model, current)
                            percent = current
                    return
            except urllib.error.HTTPError as exc:
                if exc.code != 503:
                    return
            except (OSError, HTTPException):
                pass
            except (ValueError, KeyError, TypeError, AttributeError):
                # Progress is optional, including on servers with a different event schema.
                return
            done.wait(0.15)

    def _backend_failed(self, backend, error):
        if backend == "cpu":
            return False
        # Invalid model files and unrelated launch flags should surface directly.
        output = (str(error) + "\n" + "\n".join(self._output)).casefold()
        if any(
            marker in output
            for marker in (
                "cuda error",
                "cuda failure",
                "cudacheck",
                "cublas_status",
                "cublas failed",
                "libcuda.so",
                "libcublas.so",
                "libcublaslt.so",
                "libcudart.so",
                "cuda driver version is insufficient",
                "no kernel image",
                "unsupported toolchain",
                "vk_error",
                "vk::",
                "vkerror",
                "device lost",
                "out of device memory",
                "libvulkan",
                "failed to allocate cuda",
                "failed to allocate vulkan",
                "no devices found",
            )
        ):
            return True
        prefix = "ggml_vulkan" if backend == "vulkan" else "ggml_cuda"
        return any(
            line.startswith(prefix)
            and any(word in line for word in ("fatal", "failed", "out of memory"))
            for line in output.splitlines()
        )

    def _read_output(self, process):
        with process.stdout:
            for line in iter(process.stdout.readline, b""):
                text = line.decode("utf-8", errors="replace").rstrip()[-2000:]
                self._output.append(text)
                # The first report is for the main model. A GPU-capable build can offload zero.
                if self._gpu_offload is None and (match := _GPU_LAYERS.search(text)):
                    with self._lock:
                        if process is self.process:
                            self._gpu_offload = int(match[1]) > 0

    def _watch_exit(self, process, reader):
        code = process.wait()
        reader.join(timeout=1)
        if not self._closed.is_set() and process not in self._expected_exits:
            self._state("Server stopped")
            self.on_error(
                f"llama-server exited with code {code}.\n\n" + "\n".join(self._output)[-12000:]
            )
        self._expected_exits.discard(process)

    @staticmethod
    def _stop_process(process):
        with suppress(ProcessLookupError):
            process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                process.kill()
            process.wait()

    def close(self):
        """Only stop the child we launched; never terminate an external server."""
        self._closed.set()
        with self._lock:
            process = self.process
            if process is not None and process.poll() is None:
                threading.Thread(target=self._stop_process, args=(process,), daemon=True).start()
