"""One private llama.cpp worker, with memory monitoring and streaming timings."""
import contextlib
import json
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from .compatibility import load_error
from .hardware import gpu_layers, memory, refresh_cuda, runtime_environment
from .image_decision import IMAGE_SCOPES

GENERATION_OPTIONS = {"temperature": 0, "seed": 42, "cache_prompt": False}


class WorkerError(RuntimeError):
    pass


class WorkloadUnavailable(WorkerError):
    """The selected context or batch cannot fit this fixed workload."""

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


def system_cpu():
    if not sys.platform.startswith("linux"):
        return None
    with Path("/proc/stat").open() as stream:
        values = [int(value) for value in stream.readline().split()[1:9]]
    return sum(values), sum(values[3:5])


def process_usage(pid):
    if not sys.platform.startswith("linux"):
        return {}
    root = Path("/proc") / str(pid)
    try:
        stats = (root / "stat").read_text().rsplit(")", 1)[1].split()
        status = (root / "status").read_text()
        rss = re.search(r"^VmRSS:\s+(\d+)", status, re.M)
        return {"rss_bytes": int(rss[1]) * 1024 if rss else None,
                "cpu_seconds": (int(stats[11]) + int(stats[12])) / os.sysconf("SC_CLK_TCK")}
    except (OSError, ValueError, IndexError):
        return {}


class Worker:
    def __init__(self, binary, model, settings, log, *, cancel_file=None, telemetry=None, preview=None):
        self.binary, self.model, self.settings, self.log = binary, model, settings, log
        self.cancel_file, self.telemetry, self.preview = cancel_file, telemetry, preview
        self.cancelled = False
        self.process = None
        self.thread = None
        self.samples = []
        self.end = threading.Event()
        self.abort = None
        self.deadline = None
        self.phase = "load"
        self.key = secrets.token_hex(24)
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __enter__(self):
        try:
            self.start()
            return self
        except BaseException:
            self.close()
            if self.cancelled:
                raise KeyboardInterrupt from None
            raise

    def __exit__(self, *_):
        self.close()
        if self.cancelled:
            raise KeyboardInterrupt from None

    def start(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        args = [self.binary, "--host", "127.0.0.1", "--port", str(port),
                "--model", self.model["paths"][0], "--offline", "--no-warmup",
                "--ctx-size", str(self.settings["context"]), "--parallel", "1",
                "--threads", str(self.settings["threads"]), "--threads-batch", str(self.settings["threads"]),
                "--batch-size", str(self.settings["batch"]), "--ubatch-size", str(self.settings["batch"]),
                "--fit", "off", "--cache-ram", "0", "--reasoning", "off"]
        mode = self.settings["mode"]
        if mode == "cpu":
            args += ["--device", "none", "--n-gpu-layers", "0", "--no-op-offload", "--no-kv-offload"]
        else:
            device = self.settings["gpu"]["device"]
            args += ["--device", device, "--n-gpu-layers", str(gpu_layers(self.model, self.settings)),
                     "--split-mode", "none", "--verbose"]
            if mode == "gpu":
                args += ["--no-host", "--override-tensor", f".*={device}"]
        projector = self.model.get("vision_projector") if self.settings.get("quality_scope") in IMAGE_SCOPES else None
        if projector:
            args += ["--mmproj", str(Path(self.model["paths"][0]).with_name(projector["name"])),
                     "--mmproj-device", "none" if mode == "cpu" else self.settings["gpu"]["device"]]
            if mode == "cpu":
                args.append("--no-mmproj-offload")
        else:
            args.append("--no-mmproj")
        if self.model["task"] == "embedding":
            args.append("--embedding")
        env = runtime_environment(self.binary, mode)
        env["LLAMA_API_KEY"] = self.key
        self.started = time.monotonic()
        with self.log.open("wb") as stream:
            self.process = subprocess.Popen(args, stdout=stream, stderr=subprocess.STDOUT, env=env)
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        deadline = self.started + self.settings["timeout"]
        while time.monotonic() < deadline:
            self.check()
            try:
                props = self.request("/props", timeout=1)
            except (OSError, urllib.error.URLError, ValueError):
                time.sleep(0.15)
                continue
            actual = props.get("default_generation_settings", {}).get("n_ctx")
            if actual != self.settings["context"]:
                raise WorkerError(f"context verification failed: requested {self.settings['context']}, got {actual}")
            self.load_seconds = time.monotonic() - self.started
            self.placement = self.verify_placement()
            if mode != "cpu":
                sample = {"seconds": round(time.monotonic() - self.started, 3),
                          "phase": "load", "ram_available_bytes": memory()["available"],
                          **self.video_memory_sample()}
                self.samples.append(sample)
                if self.telemetry is not None:
                    self.telemetry(sample)
            self.phase = "idle"
            return
        raise WorkerError("worker did not become ready before timeout")

    def verify_placement(self):
        startup = self.log.read_text(encoding="utf-8", errors="replace")
        counts = re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers", startup)
        buffers = re.findall(r"([\w_]+)\s+(model|KV|compute) buffer size\s*=", startup)
        device_buffers = {(name, kind) for name, kind in buffers if re.fullmatch(r"(?:CUDA|Vulkan|HIP|ROCm)\d+", name)}
        mode = self.settings["mode"]
        image = self.settings.get("quality_scope") in IMAGE_SCOPES
        vision_backends = re.findall(r"mtmd_backends:\s+using (\w+) backend", startup) if image else []
        if mode == "cpu":
            if device_buffers or any(name != "CPU" for name in vision_backends) or any(int(offloaded) for offloaded, _ in counts):
                raise WorkerError("worker put inference buffers or layers on a GPU in CPU-only mode")
            return {"placement": "cpu"}
        device = self.settings["gpu"]["device"]
        if (not counts or int(counts[-1][0]) == 0 or (device, "model") not in device_buffers
                or (device, "compute") not in device_buffers or any(name != device for name, _ in device_buffers)):
            raise WorkerError("could not verify GPU model and compute placement")
        offloaded, total = map(int, counts[-1])
        if mode == "gpu":
            if image and set(vision_backends) != {device}:
                raise WorkerError("GPU-only verification failed: could not verify the vision projector on CUDA")
            host_buffers = any(name.startswith("CPU") for name, _ in buffers)
            splits = [int(value) for value in re.findall(r"graph(?: splits\s*=|: nodes = \d+, splits =)\s*(\d+)", startup)]
            kv_verified = (self.model["task"] == "embedding" or self.model.get("decision_backend") == "systemone"
                           or (device, "KV") in device_buffers)
            if (offloaded != total or host_buffers or not kv_verified or not splits or any(split != 1 for split in splits)):
                raise WorkerError("GPU-only verification failed: every layer, model buffer, cache and compute graph must fit on CUDA")
        return {"placement": mode, "gpu_device": device, "gpu_layers": offloaded, "total_layers": total}

    def video_memory_sample(self):
        gpu = refresh_cuda(self.settings["gpu"])
        if gpu is None:
            raise WorkerError("CUDA memory sensor disappeared")
        if gpu["available"] < self.settings["gpu_reserve_bytes"]:
            raise WorkerError("available VRAM fell below the configured reserve")
        sample = {"vram_used_bytes": gpu["total"] - gpu["available"], "vram_available_bytes": gpu["available"]}
        if gpu["utilization"].isdigit():
            sample["gpu_percent"] = int(gpu["utilization"])
        return sample

    def monitor(self):
        previous_cpu, previous_sample = None, None
        gpu_at = 0.0
        while not self.end.is_set():
            if self.cancel_file is not None and self.cancel_file.exists():
                self.cancelled = True
                with contextlib.suppress(OSError):
                    self.process.kill()
                return
            try:
                available = memory()["available"]
                sample = {"seconds": round(time.monotonic() - self.started, 3),
                          "phase": self.phase, "ram_available_bytes": available,
                          **process_usage(self.process.pid)}
                cpu = system_cpu()
                if cpu and previous_cpu and cpu[0] > previous_cpu[0]:
                    sample["system_cpu_percent"] = 100 * (1 - (cpu[1] - previous_cpu[1]) / (cpu[0] - previous_cpu[0]))
                if previous_sample and "cpu_seconds" in sample and "cpu_seconds" in previous_sample:
                    elapsed = sample["seconds"] - previous_sample["seconds"]
                    if elapsed > 0:
                        sample["worker_cpu_percent"] = 100 * (sample["cpu_seconds"] - previous_sample["cpu_seconds"]) / elapsed
                if self.settings["mode"] != "cpu" and time.monotonic() >= gpu_at:
                    gpu_at = time.monotonic() + 1
                    try:
                        sample.update(self.video_memory_sample())
                    except WorkerError as exc:
                        self.abort = str(exc)
                self.samples.append(sample)
                previous_cpu, previous_sample = cpu, sample
                if self.telemetry is not None:
                    self.telemetry(sample)
                if available < self.settings["reserve_bytes"]:
                    self.abort = "RAM fell below the configured reserve"
                elif self.deadline is not None and time.monotonic() > self.deadline:
                    self.abort = "inference request exceeded the time limit"
            except (OSError, KeyError, ValueError) as exc:
                self.abort = f"could not measure memory pressure: {exc}"
            if self.abort:
                with contextlib.suppress(OSError):
                    self.process.kill()
                return
            self.end.wait(0.25)

    def check(self):
        if self.cancelled:
            raise KeyboardInterrupt
        if self.abort:
            raise WorkerError(self.abort)
        if self.process.poll() is not None:
            detail = load_error(self.log)
            if detail:
                raise WorkerError(f"Model load failed: {detail}. Check runtime compatibility and GGUF files. See {self.log.name}")
            raise WorkerError(f"worker exited with status {self.process.returncode}; see {self.log.name}")

    def close(self):
        self.phase = "unload"
        if self.process is not None and self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    self.process.kill()
                self.process.wait()
        self.end.set()
        if self.thread is not None:
            self.thread.join()
        if self.process is not None:
            with contextlib.suppress(OSError, KeyError, ValueError):
                self.samples.append({"seconds": round(time.monotonic() - self.started, 3),
                                     "phase": "unload", "ram_available_bytes": memory()["available"]})

    def open(self, endpoint, payload=None, timeout=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(self.url + endpoint, data,
                                         {"Content-Type": "application/json",
                                          "Authorization": f"Bearer {self.key}"})
        return self.client.open(request, timeout=timeout or self.settings["timeout"])

    @contextlib.contextmanager
    def inference(self, endpoint, payload):
        self.deadline = time.monotonic() + self.settings["timeout"]
        try:
            self.check()
            with self.open(endpoint, payload) as response:
                yield response
            self.check()
        finally:
            self.deadline = None

    def request(self, endpoint, payload=None, timeout=None):
        with self.open(endpoint, payload, timeout) as response:
            return json.load(response)

    def token_count(self, content):
        return len(self.request("/tokenize", {"content": content, "add_special": True})["tokens"])

    def complete(self, prompt, tokens=None, chat=False):
        tokens = tokens or self.settings["tokens"]
        if chat:
            messages = [{"role": "user", "content": prompt}]
            options = {}
            if self.settings.get("disable_thinking") and self.model.get("thinking_control"):
                options["chat_template_kwargs"] = {"enable_thinking": False}
            template = self.request("/apply-template", {"messages": messages, **options})
            if options and not hasattr(self, "thinking_probe"):
                enabled = self.request("/apply-template", {"messages": messages,
                                      "chat_template_kwargs": {"enable_thinking": True}})
                self.thinking_probe = "template changed" if enabled["prompt"] != template["prompt"] else "no template change"
            prompt = template["prompt"]
        prompt_tokens = self.token_count(prompt)
        if prompt_tokens + tokens > self.settings["context"]:
            raise WorkloadUnavailable(
                f"Needs {prompt_tokens} prompt + {tokens} answer tokens, exceeds {self.settings['context']} context",
                **({"prompt_tokens": prompt_tokens, "model_input": prompt} if chat else {}),
            )
        payload = {"prompt": prompt, "n_predict": tokens, "stream": True, "id_slot": 0, **GENERATION_OPTIONS}
        start = time.monotonic()
        first = None
        final = None
        chunks = []
        prefix = ""
        preview_at = 0.0
        with self.inference("/completion", payload) as stream:
            for line in stream:
                self.check()
                if time.monotonic() - start > self.settings["timeout"]:
                    raise WorkerError("generation exceeded the time limit")
                if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    raise WorkerError(str(event["error"]))
                content = event.get("content")
                if content:
                    first = first if first is not None else time.monotonic() - start
                    chunks.append(content)
                    if self.preview is not None and len(prefix) < 12000:
                        prefix = (prefix + content)[:12000]
                        now = time.monotonic()
                        if now >= preview_at:
                            self.preview(prefix)
                            preview_at = now + 0.25
                if event.get("stop"):
                    final = event
        elapsed = time.monotonic() - start
        if final is None or not isinstance(final.get("timings"), dict):
            raise WorkerError("generation ended without final timings")
        if final.get("truncated"):
            raise WorkerError("runtime truncated the prompt or context")
        if self.settings["mode"] == "gpu":
            self.verify_placement()
        timing = final["timings"]
        rate = timing.get("predicted_per_second")
        output = "".join(chunks)
        usage = final.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        reasoning = timing.get("reasoning_tokens", details.get("reasoning_tokens"))
        return {"latency_s": elapsed, "ttft_s": first,
                "prompt_tokens": prompt_tokens if chat else timing.get("prompt_n"),
                "prompt_eval_tokens": timing.get("prompt_n"), "prompt_eval_s": timing["prompt_ms"] / 1000
                if timing.get("prompt_ms") is not None else None,
                "decode_s": timing["predicted_ms"] / 1000 if timing.get("predicted_ms") is not None else None,
                "output_tokens": timing.get("predicted_n"),
                "prompt_tps": timing.get("prompt_per_second"), "decode_tps": rate,
                "decode_tpm": rate * 60 if rate is not None else None,
                "stop_reason": final.get("stop_type"), "output": output,
                **({"reasoning_tokens": reasoning} if type(reasoning) is int and reasoning >= 0 else {}),
                **({"model_input": prompt, "thinking_control_requested": bool(options),
                    "thinking_probe": getattr(self, "thinking_probe", "unavailable"),
                    "thinking_tags_observed": any(tag in output for tag in ("<think>", "</think>"))}
                   if chat else {})}

    def embed(self, texts, keep_vectors=False):
        counts = [self.token_count(text) for text in texts]
        if max(counts) > self.settings["context"] or max(counts) > self.settings["batch"]:
            raise WorkloadUnavailable("embedding input exceeds the context or physical batch limit")
        if keep_vectors and sum(counts) > min(self.settings["context"], self.settings["batch"]):
            # Quality requests can be split without changing timed throughput workloads.
            mid = len(texts) // 2
            return {"vectors": self.embed(texts[:mid], True)["vectors"] + self.embed(texts[mid:], True)["vectors"]}
        start = time.monotonic()
        with self.inference("/v1/embeddings", {"input": texts, "encoding_format": "float"}) as response:
            result = json.load(response)
        elapsed = time.monotonic() - start
        if sorted(item["index"] for item in result["data"]) != list(range(len(texts))):
            raise WorkerError("Embedding response indices are missing or duplicated")
        vectors = [item["embedding"] for item in sorted(result["data"], key=lambda item: item["index"])]
        if len(vectors) != len(texts) or not vectors or not vectors[0] or any(
                len(vector) != len(vectors[0]) or not all(isinstance(value, (int, float)) and math.isfinite(value)
                                                         for value in vector)
                for vector in vectors):
            raise WorkerError("embedding response contained missing or invalid vectors")
        actual = result.get("usage", {}).get("prompt_tokens")
        metrics = {"latency_s": elapsed, "texts": len(texts), "texts_per_s": len(texts)/elapsed,
                   "prompt_tokens": actual, "input_tps": actual / elapsed if actual is not None else None,
                   "dimensions": len(vectors[0]), "vector_preview": vectors[0][:8]}
        if self.settings["mode"] == "gpu":
            self.verify_placement()
        if keep_vectors:
            metrics["vectors"] = vectors
        return metrics
