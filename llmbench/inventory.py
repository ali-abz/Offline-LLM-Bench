"""Read GGUF metadata and tensor descriptors without loading model weights."""
import math
import re
import struct
from pathlib import Path

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}
SHARD = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT = re.compile(r"(?:UD-)?(?:IQ|Q)[1-8][A-Z0-9_]*(?:_[A-Z0-9]+)*|BF16|FP16|F16|F32", re.I)


def read_gguf(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        endian = "<"

        def unpack(fmt):
            layout = struct.Struct(endian + fmt)
            data = stream.read(layout.size)
            if len(data) != layout.size:
                raise ValueError("truncated GGUF header")
            return layout.unpack(data)[0]

        def skip(length):
            if length > size - stream.tell():
                raise ValueError("truncated GGUF data")
            stream.seek(length, 1)

        def string(keep):
            length = unpack("Q")
            if not keep:
                skip(length)
                return None
            if length > 1_048_576 or length > size - stream.tell():
                raise ValueError("invalid GGUF string length")
            return stream.read(length).decode("utf-8", errors="replace")

        def value(kind, keep):
            if kind in SCALARS:
                return unpack(SCALARS[kind])
            if kind == 8:
                return string(keep)
            if kind != 9:
                raise ValueError(f"unknown GGUF value type {kind}")
            element, count = unpack("I"), unpack("Q")
            if element in SCALARS:
                if keep and count <= 4096:
                    return [unpack(SCALARS[element]) for _ in range(count)]
                skip(count * struct.calcsize(SCALARS[element]))
                return None
            if element != 8 or count > 2_000_000:
                raise ValueError("unsupported GGUF array")
            for _ in range(count):
                string(False)
            return None

        if stream.read(4) != b"GGUF":
            raise ValueError("missing GGUF signature")
        version = unpack("I")
        if version == 0x03000000:
            endian, version = ">", 3
        if version not in {2, 3}:
            raise ValueError(f"unsupported GGUF version {version}")
        tensors, fields = unpack("Q"), unpack("Q")
        if not (0 < tensors <= 250_000 and fields <= 100_000):
            raise ValueError("invalid GGUF descriptor counts")
        metadata = {}
        for _ in range(fields):
            key, kind = string(True), unpack("I")
            keep = not key.startswith("tokenizer.") or key == "tokenizer.chat_template"
            result = value(kind, keep)
            if keep:
                metadata[key] = result
        parameters, last_offset = 0, 0
        for _ in range(tensors):
            string(False)
            dimensions = unpack("I")
            if not 1 <= dimensions <= 4:
                raise ValueError("invalid tensor rank")
            shape = [unpack("Q") for _ in range(dimensions)]
            if not all(shape):
                raise ValueError("invalid tensor dimensions")
            parameters += math.prod(shape)
            unpack("I")
            last_offset = max(last_offset, unpack("Q"))
        alignment = metadata.get("general.alignment", 32)
        if not isinstance(alignment, int) or not 1 <= alignment <= 65536:
            raise ValueError("invalid GGUF alignment")
        data_start = (stream.tell() + alignment - 1) // alignment * alignment
        if last_offset >= size - data_start:
            raise ValueError("tensor offset outside the GGUF file")
    return metadata, parameters, version, size - data_start


def vision_projector(model_path):
    """Match the official d1-2B sidecars, preferring the smaller quantization."""
    if not model_path.stem.lower().startswith("d1-2b-"):
        return None
    for quant in ("Q8_0", "BF16"):
        path = model_path.with_name(f"mmproj-d1-2B-{quant}.gguf")
        try:
            meta, _, _, _ = read_gguf(path)
            if (meta.get("general.architecture") == "clip" and meta.get("clip.has_vision_encoder") is True
                    and meta.get("clip.vision.projector_type") == "lfm3vl"):
                return {"name": path.name, "size_bytes": path.stat().st_size, "quantization": quant}
        except (OSError, ValueError, OverflowError):
            continue
    return None


def describe(root, paths, shard_count):
    result = {"id": paths[0].relative_to(root).as_posix(), "paths": [str(p) for p in paths],
              "size_bytes": sum(p.stat().st_size for p in paths), "shards": len(paths)}
    try:
        if len(paths) != shard_count or (shard_count > 1 and
                [int(SHARD.match(p.name)[2]) for p in paths] != list(range(1, shard_count + 1))):
            raise ValueError(f"incomplete split model ({len(paths)}/{shard_count} shards)")
        parts = [read_gguf(path) for path in paths]
        meta, _, version, _ = parts[0]
        if shard_count > 1:
            for index, (part, _, _, _) in enumerate(parts):
                if part.get("split.no", index) != index or part.get("split.count", shard_count) != shard_count:
                    raise ValueError("inconsistent GGUF shard metadata")
        elif meta.get("split.count", 1) > 1:
            raise ValueError("split GGUF requires its original shard names and all parts")
        arch = meta.get("general.architecture")
        if not arch:
            raise ValueError("missing model architecture")
        name = meta.get("general.name") or paths[0].stem
        pooling = meta.get(f"{arch}.pooling_type")
        identity = f"{name} {paths[0].stem}"
        if "mmproj" in identity.lower() or arch == "clip" or re.search(r"rerank", identity, re.I):
            raise ValueError("projector or reranker is outside the standalone model benchmarks")
        task = "embedding" if pooling or re.search(r"bert|embed|retrieval|(?:^|[-_ ])e5|labse|bge", f"{arch} {identity}", re.I) else "generation"
        from .decision import model_config
        decision = model_config(arch, meta, paths[0].stem)
        if decision:
            task = "decision"
        quant = QUANT.search(paths[0].stem)
        result.update(name=name, architecture=arch, task=task, gguf_version=version,
                      quantization=quant[0].upper() if quant else None,
                      gguf_file_type=meta.get("general.file_type"),
                      parameters=sum(part[1] for part in parts),
                      weights_bytes=sum(part[3] for part in parts),
                      context=meta.get(f"{arch}.context_length"),
                      width=meta.get(f"{arch}.embedding_length"), blocks=meta.get(f"{arch}.block_count"),
                      heads=meta.get(f"{arch}.attention.head_count"),
                      kv_heads=meta.get(f"{arch}.attention.head_count_kv"),
                      key_length=meta.get(f"{arch}.attention.key_length"),
                      value_length=meta.get(f"{arch}.attention.value_length"),
                      hybrid_attention=any(key.startswith(f"{arch}.ssm.") for key in meta),
                      pooling=pooling, thinking_control="enable_thinking" in str(meta.get("tokenizer.chat_template", "")),
                      chat_template=bool(meta.get("tokenizer.chat_template")), **decision)
        if decision.get("decision_type") == "lfm3-d1":
            projector = vision_projector(paths[0])
            if projector:
                result["vision_projector"] = projector
    except (OSError, ValueError, OverflowError) as exc:
        result["error"] = str(exc)
    return result


def scan(directory, check_cancel=None):
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("model path must be a directory")
    groups = {}
    for path in sorted(root.rglob("*"), key=lambda item: str(item).casefold()):
        if path.suffix.casefold() != ".gguf" or not path.is_file():
            continue
        shard = SHARD.match(path.name)
        key = (path.parent, shard[1], int(shard[3])) if shard else (path, "", 1)
        groups.setdefault(key, []).append(path)
    models = []
    for key, paths in groups.items():
        if check_cancel is not None:
            check_cancel()
        models.append(describe(root, sorted(paths), key[2]))
    return models
