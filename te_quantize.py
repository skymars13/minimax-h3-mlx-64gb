"""One-shot 8-bit MLX quantization of the MiniMax-H3 text encoder (Qwen3-VL-32B).

Cuts the encoder from ~66 GB bf16 on disk to ~27 GB (8-bit, group 64) and roughly halves
load time, with no visible conditioning quality loss in same-seed A/B runs. Layers whose
input dim is not divisible by the group size (e.g. the 1152x4304 vision merger) stay bf16.
Note: bit-exact reproduction of seeds encoded with the bf16 encoder is not preserved.

Run from a folder that contains the minimax-h3-mlx checkout:

    python te_quantize.py --src models/MiniMax-H3/FL2VA/text_encoder \
                          --out models/MiniMax-H3/FL2VA/text_encoder_8bit

Peak RAM during conversion is ~55 GB - close large apps first. The source dir is untouched.
The loader must replay the quantization structure from the mlx_quant.json marker this
script writes, BEFORE loading the shards - see the README for the ~10-line loader sketch.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "minimax-h3-mlx"))

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from minimax_h3_mlx.text_encoder import MiniMaxH3TextEncoder

MAX_SHARD = 5_000_000_000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="bf16 text encoder dir (HF layout)")
    parser.add_argument("--out", required=True, help="output dir for the quantized encoder")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--group", type=int, default=64)
    args = parser.parse_args()
    src, out = Path(args.src), Path(args.out)
    if src.resolve() == out.resolve():
        print("error: --src and --out must differ")
        return 1

    started = time.time()
    print(f"[1/3] loading bf16 encoder (~66 GB from disk, 1-2 min)... {src}")
    te = MiniMaxH3TextEncoder(src, load_vision=True)

    print(f"[2/3] quantizing to {args.bits}-bit (layers not divisible by {args.group} stay bf16)...")

    def divisible(path, m):
        return (hasattr(m, "to_quantized") and hasattr(m, "weight")
                and m.weight.shape[-1] % args.group == 0)

    nn.quantize(te.language, group_size=args.group, bits=args.bits, class_predicate=divisible)
    nn.quantize(te.vision, group_size=args.group, bits=args.bits, class_predicate=divisible)
    mx.eval(te.language.parameters(), te.vision.parameters())

    print("[3/3] saving shards ...")
    out.mkdir(parents=True, exist_ok=True)
    tensors = {f"language.{k}": v for k, v in tree_flatten(te.language.parameters())}
    tensors.update({f"vision.{k}": v for k, v in tree_flatten(te.vision.parameters())})

    shards, sizes = [{}], [0]
    for key in sorted(tensors):
        v = tensors[key]
        if sizes[-1] and sizes[-1] + v.nbytes > MAX_SHARD:
            shards.append({})
            sizes.append(0)
        shards[-1][key] = v
        sizes[-1] += v.nbytes
    total = len(shards)
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{total:05d}.safetensors"
        mx.save_safetensors(str(out / name), shard, metadata={"format": "mlx"})
        print(f"  {name}: {sum(t.nbytes for t in shard.values()) / 1e9:.2f} GB")

    shutil.copy(src / "config.json", out / "config.json")
    (out / "mlx_quant.json").write_text(json.dumps({"bits": args.bits, "group_size": args.group}))
    print(f"done in {(time.time() - started) / 60:.1f} min -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
