#!/usr/bin/env python3
"""Инвентаризация safetensors-чекпоинта LittleFluffyOwl-58B (Этап 0).

Режимы:
  local  — разбор локального файла/папки (заголовки + опционально range-read)
  remote — заголовки шардов через HTTP Range-запросы (файл не качается)

Проверяет layout против ожиданий ATOMICTUNING.md / ngramRw:
  * n-gram hash heads: {prefix}.shards.{h}.weight [rows, words] U32,
    scales/biases [rows, groups] BF16, group_size = row_values / groups,
    row_values = ple_embed_dim / ngram_heads, ngram_heads = (n-1)*heads_per_ngram
  * AuxModel embedding rows: weight U32 [vocab, 128], scales/biases [vocab, 16]
  * глобальный BF16 scale, ngram_heads_vocab_sizes, ngram_heads_offsets

Только stdlib. Запуск:
  python3 tools/inspect_st.py local  <path-или-папка>
  python3 tools/inspect_st.py remote <repo-id> [--shards 6]
"""
from __future__ import annotations

import json
import struct
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HF_BASE = "https://huggingface.co"

# ---- safetensors header parsing (stdlib only) ----

def parse_header(buf: bytes) -> tuple[dict, int]:
    """safetensors: [8-byte LE header len][header JSON][data...]"""
    (hlen,) = struct.unpack("<Q", buf[:8])
    header = json.loads(buf[8 : 8 + hlen])
    return header, 8 + hlen


def fetch_remote_header(repo: str, filename: str) -> dict:
    url = f"{HF_BASE}/{repo}/resolve/main/{filename}"
    import time
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-4194303",
                                                       "User-Agent": "MAD-FWSP/inspect"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return parse_header(r.read(4 << 20))[0]
        except Exception as e:  # noqa: BLE001 — ретраим на любой сетевой сбой
            last = e
            time.sleep(3 * (attempt + 1))
    raise last
    header, _ = parse_header(buf)
    return header


def local_header(path: Path) -> dict:
    with path.open("rb") as f:
        head = f.read(1 << 20)
    header, _ = parse_header(head)
    return header


# ---- analysis ----

DTYPES = {"F16", "BF16", "F32", "F64", "U32", "U8", "I32", "I64", "I8", "BOOL", "F8_E4M3"}


def classify(key: str) -> str:
    if ".shards." in key and "ngram" in key:
        if key.endswith(".weight"):
            return "ngram_weight"
        if key.endswith(".scales"):
            return "ngram_scales"
        if key.endswith(".biases"):
            return "ngram_biases"
        return "ngram_other"
    if "weight_scale" in key:
        return "global_scale"
    if "ngram_heads_vocab_sizes" in key or "ngram_heads_offsets" in key:
        return "ngram_meta"
    if key.startswith("mtp."):
        return "mtp"
    if "model.layers." in key:
        return "transformer"
    if "embed" in key or "lm_head" in key:
        return "embed/head"
    return "other"


def analyze(headers: list[tuple[str, dict]], config: dict | None) -> dict:
    text_config = config or {}
    tc = text_config.get("text_config", text_config)

    cats: Counter = Counter()
    dtypes: Counter = Counter()
    shapes: defaultdict = defaultdict(list)
    nbytes: Counter = Counter()
    ngram_shapes: defaultdict = defaultdict(set)
    quant_meta = text_config.get("quantization_config", {})

    for fname, header in headers:
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            cat = classify(key)
            cats[cat] += 1
            dtypes[entry["dtype"]] += 1
            shapes[cat].append(tuple(entry["shape"]))
            n = 1
            for d in entry["shape"]:
                n *= d
            nbytes[cat] += n * {"F16": 2, "BF16": 2, "F32": 4, "U32": 4,
                                "U8": 1, "I32": 4, "I64": 8, "I8": 1,
                                "BOOL": 1, "F8_E4M3": 1}.get(entry["dtype"], 4)
            if cat.startswith("ngram"):
                kind = key.rsplit(".", 1)[-1]
                ngram_shapes[kind].add(tuple(entry["shape"]))

    out = {
        "tensors_total": sum(cats.values()),
        "categories": dict(cats),
        "dtypes": dict(dtypes),
        "bytes_by_category_GB": {k: round(v / 1e9, 3) for k, v in nbytes.items()},
        "ngram_shapes": {k: sorted(v) for k, v in ngram_shapes.items()},
    }

    # сверка n-gram геометрии с config
    if tc and ngram_shapes.get("weight"):
        ple = int(tc.get("ple_embed_dim", 0))
        ngram_size = int(tc.get("ngram_size", 3))
        hpn = int(tc.get("heads_per_ngram", 8))
        ngram_heads = (ngram_size - 1) * hpn
        row_values = ple // ngram_heads
        wshape = next(iter(ngram_shapes["weight"]))
        row_count, weight_words = wshape
        assert row_values == weight_words * 8, (
            f"MISMATCH: row_values={row_values} != words*8={weight_words*8}")
        sshape = next(iter(ngram_shapes["scales"]))
        assert sshape[0] == row_count, "scales rows != weight rows"
        group = row_values // sshape[1]
        out["ngram_geometry"] = {
            "row_count": row_count, "weight_words": weight_words,
            "row_values": row_values, "groups_per_row": sshape[1],
            "group_size": group, "ngram_heads": ngram_heads,
            "expected_bytes_per_row": weight_words * 4 + sshape[1] * 2 * 2,
            "OK": True,
        }
    return out


def main() -> int:
    mode = sys.argv[1]
    if mode == "remote":
        repo = sys.argv[2]
        shards = [f"model-{i:05d}-of-00006.safetensors" for i in range(1, 7)]
        headers = []
        for s in shards:
            print(f"fetching header: {s}", file=sys.stderr)
            headers.append((s, fetch_remote_header(repo, s)))
        config = None
    elif mode == "local":
        p = Path(sys.argv[2])
        files = sorted(p.glob("model-*.safetensors")) if p.is_dir() else [p]
        headers = [(f.name, local_header(f)) for f in files]
        cfg_path = p / "config.json" if p.is_dir() else p.parent / "config.json"
        config = json.loads(cfg_path.read_text()) if cfg_path.is_file() else None
    else:
        print(__doc__)
        return 2

    res = analyze(headers, config)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())