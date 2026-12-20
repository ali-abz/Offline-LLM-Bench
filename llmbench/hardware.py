"""Hardware inventory and conservative admission estimates."""
import ctypes
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from .compatibility import affected_build, incompatibility, version
from .image_decision import IMAGE_SCOPES

MIB = 1024 ** 2
GIB = 1024 ** 3


def command(*args):
    try:
        return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def memory():
    if sys.platform == "win32":
        class Memory(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (key, ctypes.c_ulonglong) for key in ("total", "available", "page_total", "page_available",
                                                     "virtual_total", "virtual_available", "extended")]
        report = Memory()
        report.length = ctypes.sizeof(report)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(report)):
            raise OSError("Windows memory availability unavailable")
        return {"total": report.total, "available": report.available}
    values = {}
    for row in Path("/proc/meminfo").read_text().splitlines():
        key, value = row.split(":", 1)
        values[key] = int(value.split()[0]) * 1024
    available = values["MemAvailable"]
    total = values["MemTotal"]
    limit_path = Path("/sys/fs/cgroup/memory.max")
    if limit_path.exists():
        limit = limit_path.read_text().strip()
        if limit.isdecimal():
            ceiling = int(limit)
            usage = int(limit_path.with_name("memory.current").read_text())
            total = min(total, ceiling)
            available = min(available, max(0, ceiling - usage))
    return {"total": total, "available": available, "swap_total": values["SwapTotal"],
            "swap_free": values["SwapFree"]}


def gpu_stats():
    query = "index,name,memory.total,memory.free,driver_version,utilization.gpu,temperature.gpu,power.draw,clocks.sm"
    data = command("nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits")
    rows = []
    for row in data.splitlines():
        fields = [part.strip() for part in row.split(",")]
        if len(fields) != 9 or not fields[2].isdecimal() or not fields[3].isdecimal():
            continue
        rows.append(dict(index=fields[0], name=fields[1], total=int(fields[2])*MIB,
                         available=int(fields[3])*MIB, driver=fields[4], utilization=fields[5],
                         temperature=fields[6], power=fields[7], clock=fields[8]))
    return rows


def inventory():
    info = {"os": platform.platform(), "architecture": platform.machine(), "host": platform.node(),
            "threads": os.cpu_count(), "cpu": platform.processor(), "memory": memory(), "gpus": gpu_stats()}
    if sys.platform.startswith("linux"):
        facts = dict(line.split(":", 1) for line in command("lscpu").splitlines() if ":" in line)
        facts = {key.strip(): value.strip() for key, value in facts.items()}
        info["cpu"] = facts.get("Model name", info["cpu"])
        info["cpu_max_mhz"] = facts.get("CPU max MHz")
        if facts.get("Core(s) per socket", "").isdigit() and facts.get("Socket(s)", "").isdigit():
            info["cores"] = int(facts["Core(s) per socket"]) * int(facts["Socket(s)"])
        info["display_devices"] = [row for row in command("lspci").splitlines()
                                   if any(tag in row for tag in ("VGA", "3D controller", "Display controller"))]
    elif sys.platform == "win32":
        import json
        probe = command("powershell", "-NoProfile", "-NonInteractive", "-Command",
                        "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,MaxClockSpeed | ConvertTo-Json -Compress")
        if probe:
            cpus = json.loads(probe)
            cpus = cpus if isinstance(cpus, list) else [cpus]
            info.update(cpu=cpus[0]["Name"], cores=sum(cpu["NumberOfCores"] for cpu in cpus),
                        cpu_max_mhz=max(cpu["MaxClockSpeed"] for cpu in cpus))
    return info


def find_runtime(override=None):
    if override:
        return shutil.which(override)
    system = shutil.which("llama-server")
    embedded = Path("/usr/local/lib/ollama/llama-server")
    if not embedded.is_file() or not os.access(embedded, os.X_OK):
        return system
    if not system or Path(system).resolve() == embedded.resolve():
        return str(embedded)
    if affected_build(version(system)) and "commit aa16847d7" in version(str(embedded)):
        return str(embedded)
    return system



def runtime_environment(binary, mode):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_ARG_") and key not in {"LD_PRELOAD", "GGML_BACKEND_PATH"}}
    if mode == "cpu":
        env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
    elif sys.platform.startswith("linux") and Path(binary).resolve() == Path("/usr/local/lib/ollama/llama-server"):
        root = Path(binary).parent
        for variant in ("cuda_v12", "cuda_v13"):
            backend = root / variant / "libggml-cuda.so"
            if backend.is_file():
                env["GGML_BACKEND_PATH"] = str(backend)
                env["LD_LIBRARY_PATH"] = os.pathsep.join(
                    part for part in (str(backend.parent), str(root), env.get("LD_LIBRARY_PATH")) if part)
                break
    return env


def cuda_device(binary):
    if not binary:
        return None
    try:
        result = subprocess.check_output([binary, "--list-devices"], env=runtime_environment(binary, "gpu"),
                                         stderr=subprocess.STDOUT, text=True, timeout=8)
    except (OSError, subprocess.SubprocessError):
        return None
    gpus = gpu_stats()
    for device, name, free in re.findall(r"^\s*(CUDA\d+): (.+?) \(\d+ MiB, (\d+) MiB free\)", result, re.M):
        matches = [gpu for gpu in gpus if gpu["name"] == name.strip()]
        if len(matches) == 1:
            return matches[0] | {"device": device, "available": min(int(free)*MIB, matches[0]["available"])}
    return None


def refresh_cuda(device):
    if device:
        return next((gpu | {"device": device["device"]}
                     for gpu in gpu_stats() if gpu["index"] == device["index"] and gpu["name"] == device["name"]), None)
    return None


def gpu_layers(model, settings):
    if settings["mode"] == "gpu":
        return "all"
    return min(settings["gpu_layers"], model["blocks"])


def vision_memory(model, settings):
    if settings.get("quality_scope") not in IMAGE_SCOPES or not model.get("vision_projector"):
        return 0
    return model["vision_projector"]["size_bytes"] + 512 * MIB


def hybrid_gpu_estimate(model, estimate, layers, settings=None):
    vision = vision_memory(model, settings or {})
    share = (estimate - vision) * layers * 5 // (4 * model["blocks"])
    return min(estimate, vision + share + 384*MIB)


def hybrid_layer_plan(model, settings, estimate, gpu):
    """Choose the largest estimated layer count within the current VRAM budget."""
    if settings["gpu_layers"] != "auto":
        return gpu_layers(model, settings)
    budget = gpu["available"] - settings["gpu_reserve_bytes"]
    low, high = 0, model["blocks"]
    while low < high:
        middle = (low + high + 1) // 2
        if hybrid_gpu_estimate(model, estimate, middle, settings) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def admission(model, settings, available, gpu=None):
    if model.get("error"):
        return None, model["error"]
    issue = incompatibility(model, settings.get("runtime_version"))
    if issue:
        return None, issue
    if settings.get("quality_scope") in IMAGE_SCOPES and not model.get("vision_projector"):
        return None, "image decisions require d1-2B and its Q8_0 or BF16 vision projector in the same folder"
    context = settings["context"]
    native_context = model.get("context")
    if type(native_context) is not int or context > native_context:
        return None, "requested context exceeds model metadata or native context is unknown"
    if model["task"] == "generation" and settings["tokens"] >= context:
        return None, "output token budget must be smaller than context"
    mode = settings.get("mode", "cpu")
    if mode != "cpu" and gpu is None:
        return None, "No verified CUDA device is available from the runtime"
    width, blocks, heads = (model.get(key) for key in ("width", "blocks", "heads"))
    if not all(isinstance(value, int) and value > 0 for value in (width, blocks)):
        return None, "memory estimate requires model width and layer count"
    if isinstance(heads, list):
        nonzero = [count for count in heads if isinstance(count, int) and count > 0]
        heads = min(nonzero, default=1)
    if not isinstance(heads, int) or heads < 1:
        heads = 1
    kv_heads = model.get("kv_heads")
    if isinstance(kv_heads, list):
        kv_heads = max((value for value in kv_heads if isinstance(value, int)), default=heads)
    kv_heads = kv_heads if isinstance(kv_heads, int) and kv_heads > 0 else heads
    key = model.get("key_length") or width // heads
    value = model.get("value_length") or width // heads
    if not isinstance(key, int) or not isinstance(value, int):
        return None, "unsupported attention dimensions for memory estimate"
    decoder_decision = model["task"] == "decision" and "bert" not in model.get("architecture", "").lower()
    uses_cache = model["task"] == "generation" or decoder_decision
    cache = 2 * context * blocks * kv_heads * (key + value) if uses_cache else 0
    buffers = max(512*MIB, settings["batch"] * width * 24)
    if model["task"] == "embedding" or model.get("decision_backend") == "systemone":
        buffers += 4 * heads * min(context, settings["batch"]) ** 2
    if model.get("hybrid_attention"):
        buffers += GIB
    estimate = int(1.15 * (model["weights_bytes"] + cache + buffers)) + vision_memory(model, settings)
    if estimate + settings["reserve_bytes"] > available:
        return estimate, "estimated peak plus RAM reserve exceeds live available memory"
    if mode != "cpu":
        required = estimate
        if mode == "hybrid":
            layers = hybrid_layer_plan(model, settings, estimate, gpu)
            if not layers:
                return estimate, "no GPU layers fit with the configured VRAM reserve"
            required = hybrid_gpu_estimate(model, estimate, layers, settings)
        if required + settings["gpu_reserve_bytes"] > gpu["available"]:
            return estimate, "estimated graphics memory plus VRAM reserve exceeds available VRAM"
    return estimate, None
