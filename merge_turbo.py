"""把 MiniMax-H3 Turbo LoRA 合并进已有的 MLX 量化(免下载 66GB 原版权重)。

做法:逐分片「反量化 → W += (B@A)·(alpha/rank) → 按原 bits/group 重新量化」。
默认 6-bit → models/MiniMax-H3-MLX-6bit-turbo/;用 --src/--out 可指定其他量化(如 8-bit)。
原量化不动。在 Apple Silicon 上运行(需要 mlx)。
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "models" / "MiniMax-H3-MLX-6bit"
LORA_DIR = ROOT / "models" / "Turbo-Lora"
OUT = ROOT / "models" / "MiniMax-H3-MLX-6bit-turbo"

A_SUFFIXES = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
B_FOR_A = {".lora_A.weight": ".lora_B.weight",
           ".lora_down.weight": ".lora_up.weight",
           ".lora_A.default.weight": ".lora_B.default.weight"}
PREFIXES = ("", "diffusion_model.", "transformer.", "model.", "net.", "module.")


def read_header_keys(path: Path) -> list[str]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    return [k for k in header if k != "__metadata__"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora", default=None, help="LoRA safetensors 文件(默认自动挑非 EMA 版)")
    parser.add_argument("--ema", action="store_true", help="改用 EMA 版(更柔和偏软)")
    parser.add_argument("--src", default=str(SRC), help="量化模型目录(默认 6-bit)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    src_dir = Path(args.src)
    out_dir = Path(args.out)
    if src_dir.resolve() == out_dir.resolve():
        print("❌ --src 和 --out 不能是同一个目录。")
        return 1

    # ---- 找 LoRA 文件 ----
    if args.lora:
        lora_path = Path(args.lora)
    else:
        cands = sorted(LORA_DIR.glob("*.safetensors"))
        if not cands:
            print(f"❌ 在 {LORA_DIR} 没找到 LoRA 文件,请先运行下载。")
            return 1
        import re as _re

        def _rank(path: Path) -> tuple[int, int]:
            """(版本, 训练步数) —— 兼容两种命名:
            v1 线 minimax_h3_turbo_4step_ema_ckpt850  → (1, 850)
            v4 线 minimax_h3_turbo_v4_step600_ema     → (4, 600)
            版本优先于步数,否则 ckpt850 会盖过更新的 v4_step600。
            """
            name = path.name.lower()
            mv = _re.search(r"_v(\d+)[_.]", name)
            version = int(mv.group(1)) if mv else 1
            ms = _re.search(r"(?:ckpt|step)_?(\d+)", name)
            step = int(ms.group(1)) if ms else 0
            return (version, step)

        ema = sorted([p for p in cands if "ema" in p.name.lower()], key=_rank, reverse=True)
        non_ema = sorted([p for p in cands if "ema" not in p.name.lower()], key=_rank, reverse=True)
        lora_path = (ema[0] if args.ema and ema else (non_ema[0] if non_ema else cands[0]))
        pool = ema if (args.ema and ema) else (non_ema or cands)
        print("候选(按 版本→步数 排序): "
              + ", ".join(f"{p.name}{_rank(p)}" for p in pool[:4]))
    print(f"LoRA: {lora_path.name}")

    # ---- 解析 LoRA 对 ----
    raw = mx.load(str(lora_path))
    pairs: dict[str, tuple[mx.array, mx.array, float]] = {}
    for key in list(raw):
        for a_suf in A_SUFFIXES:
            if key.endswith(a_suf):
                base = key[: -len(a_suf)]
                b_key = base + B_FOR_A[a_suf]
                if b_key not in raw:
                    print(f"❌ 找到 {key} 但没有对应的 B 矩阵 {b_key}")
                    return 1
                A, B = raw[key], raw[b_key]
                rank = A.shape[0]
                alpha_key = base + ".alpha"
                alpha = float(raw[alpha_key].item()) if alpha_key in raw else float(rank)
                pairs[base] = (A, B, alpha / rank)
    if not pairs:
        print(f"❌ 文件里没有识别到 LoRA 对。前 10 个 key: {list(raw)[:10]}")
        return 1
    print(f"LoRA 对数量: {len(pairs)} (rank={next(iter(pairs.values()))[0].shape[0]})")

    # ---- 收集量化模型的全部 base key,确定前缀映射 ----
    shards = sorted(src_dir.glob("model-*.safetensors"))
    if not shards:
        print(f"❌ 没找到量化分片: {src_dir}")
        return 1
    model_bases = set()
    for s in shards:
        for k in read_header_keys(s):
            if k.endswith(".weight"):
                model_bases.add(k[: -len(".weight")])

    best_prefix, best_hit = None, -1
    for pfx in PREFIXES:
        hit = sum(1 for b in pairs if b.startswith(pfx) and b[len(pfx):] in model_bases)
        if hit > best_hit:
            best_prefix, best_hit = pfx, hit
    mapping = {b[len(best_prefix):]: b for b in pairs
               if b.startswith(best_prefix) and b[len(best_prefix):] in model_bases}
    print(f"前缀 '{best_prefix}' 匹配 {len(mapping)}/{len(pairs)}")
    if len(mapping) != len(pairs):
        unmatched = [b for b in pairs if b not in {v for v in mapping.values()} and
                     (not b.startswith(best_prefix) or b[len(best_prefix):] not in model_bases)]
        print("❌ 有 LoRA 对无法对位到模型 key,先不合并。样例:")
        for u in unmatched[:10]:
            print("  ", u)
        print("把以上输出发给 Claude。")
        return 1

    with open(src_dir / "quant_config.json") as fh:
        group_size = json.load(fh)["group_size"]

    # ---- 全局索引:一个权重三件套(.weight/.scales/.biases)可能分散在不同分片 ----
    shard_keys: dict[str, list[str]] = {s.name: read_header_keys(s) for s in shards}
    key_to_shard = {k: name for name, ks in shard_keys.items() for k in ks}
    all_keys = set(key_to_shard)
    quantized_bases = {b for b in mapping if b + ".scales" in all_keys}
    shard_dicts = {s.name: mx.load(str(s)) for s in shards}  # mlx 懒加载,不会全部读入内存

    def lookup(key: str) -> mx.array:
        return shard_dicts[key_to_shard[key]][key]

    # ---- 逐分片合并(跨分片取件,三件套算好后各回各家)----
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    merged_bases: set = set()
    computed: dict[str, tuple] = {}
    remaining: dict[str, int] = {
        b: sum(1 for suf in (".weight", ".scales", ".biases") if b + suf in all_keys)
        for b in quantized_bases
    }

    def compute_quantized(base: str):
        A, B, scale = pairs[mapping[base]]
        t = lookup(base + ".weight")
        scales = lookup(base + ".scales")
        biases = lookup(base + ".biases")
        in_dim = scales.shape[-1] * group_size
        bits = t.shape[-1] * 32 // in_dim
        W = mx.dequantize(t, scales, biases, group_size=group_size, bits=bits)
        delta = mx.matmul(B.astype(mx.float32), A.astype(mx.float32)) * scale
        if delta.shape != W.shape:
            raise ValueError(f"形状不匹配 {base}: W{tuple(W.shape)} vs ΔW{tuple(delta.shape)}")
        merged = (W.astype(mx.float32) + delta).astype(mx.bfloat16)
        return mx.quantize(merged, group_size=group_size, bits=bits)

    SUFFIX_INDEX = {".weight": 0, ".scales": 1, ".biases": 2}
    for si, shard in enumerate(shards, 1):
        new: dict[str, mx.array] = {}
        merged_here = 0
        for key in shard_keys[shard.name]:
            base, suf = None, None
            for cand in SUFFIX_INDEX:
                if key.endswith(cand):
                    base, suf = key[: -len(cand)], cand
                    break
            if base in quantized_bases:
                if base not in computed:
                    computed[base] = compute_quantized(base)
                new[key] = computed[base][SUFFIX_INDEX[suf]]
                if suf == ".weight":
                    merged_here += 1
                    merged_bases.add(base)
                remaining[base] -= 1
                if remaining[base] == 0:
                    del computed[base]
            elif base in mapping and suf == ".weight":
                # 真正的非量化权重(全局都不存在 scales)
                A, B, scale = pairs[mapping[base]]
                t = shard_dicts[shard.name][key]
                delta = mx.matmul(B.astype(mx.float32), A.astype(mx.float32)) * scale
                if delta.shape != t.shape:
                    print(f"❌ 非量化权重形状不匹配 {base}: {tuple(t.shape)} vs {tuple(delta.shape)}")
                    return 1
                new[key] = (t.astype(mx.float32) + delta).astype(t.dtype)
                merged_here += 1
                merged_bases.add(base)
            else:
                new[key] = shard_dicts[shard.name][key]
        mx.eval(list(new.values()))
        mx.save_safetensors(str(out_dir / shard.name), new)
        print(f"  分片 {si}/{len(shards)}: 合并 {merged_here} 个权重 ✓")
    merged_total = len(merged_bases)

    for extra in ("config.json", "quant_config.json", "model.safetensors.index.json"):
        if (src_dir / extra).exists():
            shutil.copy(src_dir / extra, out_dir / extra)

    print(f"\n✅ 完成:{merged_total} 个张量已合并(应等于 LoRA 对数 {len(mapping)}),"
          f"耗时 {(time.time() - started) / 60:.1f} 分钟")
    print(f"输出目录: {out_dir}")
    if merged_total != len(mapping):
        print("⚠️ 合并数与 LoRA 对数不一致,把本输出发给 Claude 检查。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
