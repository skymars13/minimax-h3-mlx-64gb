"""运行时 LoRA:不改权重、不再生成一份模型副本,强度可随时调。

做法:把 LoRA 命中的 Linear 层包一层,前向时算
    y = base(x) + scale * (x @ Aᵀ) @ Bᵀ
base 保持原样(6-bit 量化不动),ΔW 用全精度加上去 —— 比"焊死后重新量化"少一次量化损失。

开销:rank 64 的旁路约占主矩阵乘的 1.5%,实测每步慢个位数百分比。
显存:LoRA 文件本身(~780 MB),相对 30 GB 可忽略。
磁盘:不再需要每个 LoRA 版本存一份 28 GB 的合并模型。

多个 LoRA 叠加时会一层层包上去,各自独立强度。
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

A_SUFFIXES = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
B_FOR_A = {".lora_A.weight": ".lora_B.weight",
           ".lora_down.weight": ".lora_up.weight",
           ".lora_A.default.weight": ".lora_B.default.weight"}
PREFIXES = ("", "diffusion_model.", "transformer.", "model.", "net.", "module.")


class LoRALinear(nn.Module):
    """包住一个 Linear/QuantizedLinear,前向时加上低秩旁路。"""

    def __init__(self, base: nn.Module, lora_a: mx.array, lora_b: mx.array, scale: float):
        super().__init__()
        self.base = base
        self.lora_a = lora_a          # (rank, in_features)
        self.lora_b = lora_b          # (out_features, rank)
        self.lora_scale = float(scale)

    # dit.param_dtype() 会读 .scales / .weight 来决定激活值的 dtype;转发给被包的层。
    @property
    def scales(self):
        return getattr(self.base, "scales", None)

    @property
    def weight(self):
        return self.base.weight

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        if self.lora_scale == 0.0:
            return y
        cdtype = self.lora_a.dtype
        z = (x.astype(cdtype) @ self.lora_a.T) @ self.lora_b.T
        return y + (self.lora_scale * z).astype(y.dtype)


def linear_slots(dit) -> dict[str, tuple[nn.Module, str]]:
    """checkpoint 里的层路径 -> (父模块, 属性名),用于原地替换。

    路径命名和量化 checkpoint 的 safetensors key 一致,这样 LoRA 的 key 能直接对位。
    """
    slots: dict[str, tuple[nn.Module, str]] = {}

    def add(path: str, parent, attr: str) -> None:
        if getattr(parent, attr, None) is not None:
            slots[path] = (parent, attr)

    for name in ("video_patch_proj", "audio_patch_proj", "condition_proj"):
        add(name, dit, name)
    add("time_embedder.proj_in", dit.time_embedder, "proj_in")
    add("time_embedder.proj_out", dit.time_embedder, "proj_out")

    for i, blk in enumerate(dit.token_refiner.blocks):
        add(f"token_refiner.blocks.{i}.attn.qkv_proj", blk.attn, "qkv_proj")
        add(f"token_refiner.blocks.{i}.attn.out_proj", blk.attn, "out_proj")
        add(f"token_refiner.blocks.{i}.mlp.fc1", blk.mlp, "fc1")
        add(f"token_refiner.blocks.{i}.mlp.fc2", blk.mlp, "fc2")

    for i, blk in enumerate(dit.blocks):
        add(f"blocks.{i}.attn.qkv_proj", blk.attn, "qkv_proj")
        add(f"blocks.{i}.attn.out_proj", blk.attn, "out_proj")
        add(f"blocks.{i}.mlp.fc1", blk.mlp, "fc1")
        add(f"blocks.{i}.mlp.fc2", blk.mlp, "fc2")
        add(f"blocks.{i}.adaln_proj.linear", blk.adaln_proj, "linear")

    add("final_layer.adaln_proj.linear", dit.final_layer.adaln_proj, "linear")
    add("final_layer.video_out", dit.final_layer, "video_out")
    add("final_layer.audio_out", dit.final_layer, "audio_out")
    return slots


def load_pairs(path: Path) -> dict[str, tuple[mx.array, mx.array, float]]:
    """读 LoRA safetensors,返回 base_key -> (A, B, alpha/rank)。"""
    raw = mx.load(str(path))
    pairs: dict[str, tuple[mx.array, mx.array, float]] = {}
    for key in list(raw):
        for a_suf in A_SUFFIXES:
            if key.endswith(a_suf):
                base = key[: -len(a_suf)]
                b_key = base + B_FOR_A[a_suf]
                if b_key not in raw:
                    raise ValueError(f"{path.name}: 找到 {key} 但缺少配对的 {b_key}")
                A, B = raw[key], raw[b_key]
                rank = A.shape[0]
                alpha_key = base + ".alpha"
                alpha = float(raw[alpha_key].item()) if alpha_key in raw else float(rank)
                pairs[base] = (A, B, alpha / rank)
    if not pairs:
        raise ValueError(f"{path.name}: 没识别出 LoRA 对。前 10 个 key: {list(raw)[:10]}")
    return pairs


def apply_lora(dit, path: str | Path, scale: float = 1.0, verbose: bool = True) -> int:
    """把一个 LoRA 挂到 DiT 上。返回命中的层数。

    必须在建 adaln 调制缓存之前调用(也就是在 ``pipe(...)`` 之前)。
    """
    path = Path(path)
    pairs = load_pairs(path)
    slots = linear_slots(dit)

    best_prefix, best_hit = "", -1
    for pfx in PREFIXES:
        hit = sum(1 for k in pairs if k.startswith(pfx) and k[len(pfx):] in slots)
        if hit > best_hit:
            best_prefix, best_hit = pfx, hit

    mapping = {k[len(best_prefix):]: k for k in pairs
               if k.startswith(best_prefix) and k[len(best_prefix):] in slots}
    if len(mapping) != len(pairs):
        unmatched = [k for k in pairs
                     if not k.startswith(best_prefix) or k[len(best_prefix):] not in slots]
        raise ValueError(
            f"{path.name}: {len(pairs) - len(mapping)}/{len(pairs)} 个 LoRA 层对不上模型结构,"
            f"未挂载以免出错。样例: {unmatched[:5]}"
        )

    rank = None
    for slot_path, lora_key in mapping.items():
        A, B, alpha_over_rank = pairs[lora_key]
        rank = A.shape[0]
        parent, attr = slots[slot_path]
        base = getattr(parent, attr)
        out_features = B.shape[0]
        in_features = A.shape[-1]
        # 形状自检:ΔW 必须和被包层的权重形状一致
        ref = getattr(base, "weight", None)
        if ref is not None and hasattr(ref, "shape") and ref.ndim == 2 and getattr(base, "scales", None) is None:
            if (out_features, in_features) != tuple(ref.shape):
                raise ValueError(f"{slot_path}: ΔW{(out_features, in_features)} 与权重 {tuple(ref.shape)} 不符")
        setattr(parent, attr, LoRALinear(base, A, B, scale * alpha_over_rank))

    if verbose:
        print(f"[lora] {path.name}: 挂载 {len(mapping)} 层 (rank {rank}, 强度 {scale:g}"
              + (f", 前缀 '{best_prefix}'" if best_prefix else "") + ")")
    return len(mapping)


def apply_loras(dit, specs, verbose: bool = True) -> int:
    """按顺序挂多个 LoRA。specs 是 (路径, 强度) 的序列。"""
    total = 0
    for path, scale in specs:
        total += apply_lora(dit, path, scale, verbose=verbose)
    return total
