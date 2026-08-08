# MiniMax-H3 on a 64 GB Mac — field notes & tools

Running [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) — the 33B joint **video + audio**
diffusion transformer — end-to-end on a single **M5 Max MacBook Pro, 64 GB**, on top of the
[pipenetwork/minimax-h3-mlx](https://github.com/PipeNetwork/minimax-h3-mlx) MLX port.

Everything below was measured with **same-seed, back-to-back runs on the same machine**, with
frame-level visual checks. This repo redistributes **no model weights** — scripts and notes only.

What runs on 64 GB after the changes described here: t2va, **i2v (keyframe)**, **ref2va
(reference images)**, a Turbo LoRA **merged directly into the quantized DiT**, TeaCache-style
step skipping, and an **8-bit re-quantization of the Qwen3-VL-32B text encoder**.

## Results (10 s clip, 544×960, image-to-video, identical seed)

| Config | Wall clock | vs baseline |
|---|---|---|
| 15 steps, no tricks | 31.3 min | — |
| 15 steps + step skipping (thresh 0.15, ≤2 consecutive) | **16.6 min** | **−47 %** |
| Turbo-merged 8 steps + skipping (≤1 consecutive) | **12.7 min** | **−60 %** |
| Turbo 4 steps | noise / broken | (LoRA is a preview ckpt) |

Cross-platform context, same 10 s / ~0.5 MP class, non-pruned model unless noted:

| System | Config | Time |
|---|---|---|
| RTX 5090 32 GB | NVFP4 **pruned**, 864×480, 10 steps | ~3 min |
| RTX 5090 32 GB | GGUF Q5_1 (6-bit class), 544×960, 20 steps | ~10.3 min |
| **M5 Max 64 GB (this setup)** | 6-bit MLX, turbo 8 steps + skip | **12.7 min** |
| **M5 Max 64 GB (this setup)** | 6-bit MLX, 15 steps + skip | **16.6 min** |
| RTX 5060 Ti 16 GB | ComfyUI native, 960×544 | ~26 min |

A note on the memory angle: an 8-bit non-pruned H3 (~35 GB of weights) does not fit in a
32 GB GPU, but fits comfortably in 64 GB unified memory. Big-RAM Macs can run fidelity
tiers that consumer NVIDIA cards cannot hold resident.

## 1. Two upstream bug fixes for the i2v (keyframe) path

The port's README notes only t2va was validated. i2v crashes twice in the vision path;
both are small fixes in `minimax_h3_mlx/text_encoder.py`.

**Fix 1 — conv3d weights are not transposed to MLX layout.** The checkpoint ships
`patch_embed.proj.weight` as `(O, C, kD, kH, kW)` (torch); MLX conv3d wants channels-last.
In `_load_weights`, before the `module.update` loop:

```python
conv_w = buckets["vision"].get("patch_embed.proj.weight")
if conv_w is not None and conv_w.ndim == 5 and conv_w.shape[1] == 3 and conv_w.shape[-1] != 3:
    buckets["vision"]["patch_embed.proj.weight"] = conv_w.transpose(0, 2, 3, 4, 1)
```

**Fix 2 — `mx.where` cannot scatter compact vision rows into the packed sequence.**
`hidden` is `(num_image_tokens, 5120)` while the sequence also holds text rows, so the
elementwise `where` never broadcasts. Scatter by position instead:

```python
h = hidden.astype(inputs_embeds.dtype)
if h.ndim == 3:
    h = h[0]
positions = mx.array(np.nonzero(np.array(image_mask[0]))[0].astype(np.int32))
scattered = mx.zeros(inputs_embeds.shape, dtype=inputs_embeds.dtype)
scattered = scattered.at[0, positions].add(h)
inputs_embeds = mx.where(image_mask[..., None], scattered, inputs_embeds)
```

Also worth knowing on transformers 5.x: `AutoProcessor` for qwen3_vl now pulls in a
video processor that hard-requires torch — load `AutoImageProcessor.from_pretrained(path,
use_fast=False)` alone instead. And checkpoints saved by transformers ≥5.5 use
`rope_parameters` in `config.json` where mlx-vlm's `TextConfig` expects flat `rope_theta`.

## 2. Staged loading: how 64 GB machines fit a 33B DiT + 32B encoder

Loading everything up front peaks at ~73 GB. But the text encoder is only needed once, at
the start — so: instantiate the encoder alone → encode → release it (`del` + `gc.collect()`
+ `mx.clear_cache()`) → build the pipeline with the encoder skipped, passing the precomputed
`(prompt_embeds, token_tags)` in. Peak residency becomes **max(52 GB encode, 30 GB denoise)**
instead of the sum. ~40 lines across `pipeline.py`/`generate.py`; happy to share as a PR.

Tip: keyframe photos should be thumbnailed to ≤1344 px long edge before the processor — a
12 MP photo becomes ~12k vision tokens and more than doubles the packed sequence for zero
fidelity gain (the DiT canvas is at most 1344 px anyway).

## 3. Conditioning disk cache (free speedup for seed rerolls)

The embeddings depend only on `(prompt, image bytes, encoder dir)` — **not** on seed,
steps, duration or resolution. Hash those inputs, save `prompt_embeds` + `token_tags` to a
safetensors file, and every seed reroll of the same request skips the encoder stage
entirely (1–2 min with the bf16 encoder).

## 4. TeaCache-style step skipping on MLX

Signal = sigma progress since the last *computed* forward; skip when accumulated progress
< threshold. Two protections proved necessary at thresh 0.15: never skip the first 3 /
last 2 steps, and cap consecutive skips (≤2 at 15 steps, ≤1 at 8 steps). Without the cap,
0.15 with 3 consecutive skips produced visible ghosting. An EasyCache-style variant
(measured output change rate per unit sigma) gave the same speed/quality in our grid and
correctly *refuses* to skip at turbo-8 — there is no skippable margin left at 8 steps,
which is a useful sanity signal.

## 5. `merge_turbo.py` — merge a LoRA into an already-quantized model

Merging [larryvrh's Turbo LoRA](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora)
without re-downloading the 66 GB bf16 DiT: per tensor, `mx.dequantize` → `W += B@A·(α/r)`
→ `mx.quantize` back at the **original** bits/group. Handles the port's mixed-bit recipe
by inferring bits from the packed shape (`bits = packed.shape[-1]*32 // (scales.shape[-1]*group)`),
and weight/scales/biases triplets that land in *different* shards (global header index,
compute once, write each piece to its home shard). Non-quantized hits get the delta in
their own dtype; untouched tensors pass through byte-identical.

```
python merge_turbo.py --src models/MiniMax-H3-MLX-6bit --out models/MiniMax-H3-MLX-6bit-turbo
```

Result: 8-step generation is clean and −60 % vs baseline when stacked with step skipping.
4-step collapses to noise (preview checkpoint limitation, not a merge bug — the merge was
verified by structural diff: only LoRA-hit tensors change).

## 6. `te_quantize.py` — 8-bit text encoder

One-shot `nn.quantize` (bits 8, group 64) over the Qwen3-VL-32B conditioner, with a
divisibility predicate: layers whose input dim isn't a multiple of the group size (e.g.
the 1152×4304 vision merger) stay bf16. 66.7 GB → 27.5 GB on disk; encode+release drops
to ~22 s; the encode-phase memory window shrinks by ~20 GB. No visible conditioning
quality loss in same-seed A/B runs (bit-exact reproduction of old bf16 seeds is *not*
preserved — keep the bf16 folder if you need that).

The loader side needs ~10 lines: if an `mlx_quant.json` marker exists in the encoder dir,
replay `nn.quantize` with the same bits/group/predicate on the freshly built modules
*before* loading the shards. Sketch:

```python
marker = te_dir / "mlx_quant.json"
if marker.exists():
    q = json.loads(marker.read_text())
    pred = lambda p, m: (hasattr(m, "to_quantized") and hasattr(m, "weight")
                         and m.weight.shape[-1] % q["group_size"] == 0)
    nn.quantize(self.language, group_size=q["group_size"], bits=q["bits"], class_predicate=pred)
    nn.quantize(self.vision,   group_size=q["group_size"], bits=q["bits"], class_predicate=pred)
```

## 7. Ref2VA (reference images) on MLX

Ported from the upstream diffusers modular pipeline and working: references are packed as
leading condition blocks with their **own** sqrt-area-normalized grids and a +1.0 integer
rotary time slot each, encoded with the exact keyframe VAE recipe (fixed-seed sampled
posterior, fp16 rounding, normalization). Identity transfer verified with a single
reference; encoding the reference at the official **2048 short edge** measurably improves
subject fidelity vs 1024 (fur-color drift on a black-furred subject was fixed by 2048
alone). As far as I can tell this is the first ref2va run on Apple Silicon. Patch
available on request.

## Scaling down: 48 / 36 / 32 GB

I only have a 64 GB machine to test on, but nothing in this stack is 64GB-specific —
staged loading, the conditioning cache and the skip protections work the same on smaller
machines. The memory math for anyone who wants to try:

| RAM | What should fit |
|---|---|
| **48 GB** | This exact setup, as-is: encode peaks ~35 GB with the 8-bit encoder, denoise ~30 GB with the 6-bit DiT. You may need to raise the GPU wired limit (`sudo sysctl iogpu.wired_limit_mb=...`). |
| **36 GB** | Quantize the encoder to 4-bit — `te_quantize.py --bits 4` does it (~14 GB) — and use the official 4-bit DiT (~17 GB). |
| **32 GB** | 4-bit encoder + 4-bit DiT + staged loading keeps both phases under ~20 GB. Untested, but the arithmetic works. |

Two things to know going in: a 4-bit encoder gets a bit duller on complex prompts
(encoder quantization hits prompt adherence before it hits pixels — image quality is the
DiT quant's department), and the conditioning cache matters *more* on small machines:
encode once, and every seed reroll skips the encoder stage entirely.

If you get this running on a smaller machine, please open an issue with your numbers —
I'll link results here.

## Credits

- [PipeNetwork/minimax-h3-mlx](https://github.com/PipeNetwork/minimax-h3-mlx) — the MLX port all of this builds on
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) — model weights (Community License; nothing redistributed here)
- [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) — the Turbo LoRA
- GGUF / NVFP4 / 5060 Ti data points: joeygambino (HF), ai-muninn.com, note.com community tests

Scripts are MIT-licensed. Console output of the scripts is partly in Chinese (my working
language) — the flow is fully documented above. Tested on macOS / M5 Max 64 GB / recent mlx.
