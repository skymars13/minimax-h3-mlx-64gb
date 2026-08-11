# MiniMax-H3 on a 64 GB Mac — field notes & tools

Running [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) — the 33B joint **video + audio**
diffusion transformer — end-to-end on a single **M5 Max MacBook Pro, 64 GB**, on top of the
[pipenetwork/minimax-h3-mlx](https://github.com/PipeNetwork/minimax-h3-mlx) MLX port.

Everything below was measured with **same-seed, back-to-back runs on the same machine**, with
frame-level visual checks. This repo redistributes **no model weights** — scripts and notes only.

What runs on 64 GB after the changes described here: t2va, **i2v (keyframe)**, **fl2va
(first + last frame)**, **ref2va (reference images)**, Turbo LoRAs applied **at runtime on top of
the quantized DiT** (adjustable strength, no second 28 GB copy), TeaCache-style step skipping,
and an **8-bit re-quantization of the Qwen3-VL-32B text encoder**.

## Results (10 s clip, 544×960, image-to-video, identical seed)

| Config | Wall clock | vs baseline |
|---|---|---|
| 15 steps, no tricks | 31.3 min | — |
| 15 steps + step skipping (thresh 0.15, ≤2 consecutive) | 16.6 min | −47 % |
| Turbo v4 LoRA **applied at runtime**, 8 steps + skipping | **14.9 min** | **−52 %** |
| Turbo v4 LoRA **applied at runtime**, 4 steps | **10.5 min** | **−66 %** |

Both v4 rows are frame-checked clean — fur strands, facial structure and bokeh all hold up,
and the 4-step tier shows natural motion blur rather than smear. Two older rows, kept because
they explain the delta: a Turbo **v1** LoRA *merged into* the 6-bit weights ran 13.6 min at
8 steps, and its 4-step tier collapsed into noise. See "Merging attenuates the LoRA" below —
that collapse turned out to be an artifact of merging, not of 4-step sampling.

Cross-platform context, same 10 s / ~0.5 MP class, non-pruned model unless noted:

| System | Config | Time |
|---|---|---|
| RTX 5090 32 GB | NVFP4 **pruned**, 864×480, 10 steps | ~3 min |
| RTX 5090 32 GB | GGUF Q5_1 (6-bit class), 544×960, 20 steps | ~10.3 min |
| **M5 Max 64 GB (this setup)** | 6-bit MLX, turbo v4 runtime, 4 steps | **10.5 min** |
| **M5 Max 64 GB (this setup)** | 6-bit MLX, turbo v4 runtime, 8 steps + skip | **14.9 min** |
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

This works, and it was how I ran for the first few days — but see the next section: merging
into 6-bit weights turned out to cost a lot of the LoRA. Keep this script for the case where
you actually want a self-contained merged checkpoint; otherwise prefer runtime application.

## 6. Merging attenuates the LoRA — apply it at runtime instead

Same LoRA, same strength 1.0, same seed, one variable — merged into the 6-bit weights vs
applied at runtime. The runtime version was dramatically **over-sharpened** (2.2× the bitrate,
fur rendered like crumpled foil); the merged version looked smooth. That is not runtime being
wrong — it is the merge being **lossy**.

The reason is arithmetic. Requantizing `W + ΔW` at 6 bits sets the step size from the range of
`W`, and a rank-64 LoRA's `ΔW` is roughly the same order as that step. Most of the delta is
lost to rounding, so a merged checkpoint carries an attenuated, noisily-rounded version of the
adapter. Two consequences worth knowing:

- The "4-step collapses into noise" result I reported earlier was an artifact of this. With the
  adapter applied at full precision, **4-step generates cleanly** (see the results table).
- A LoRA whose full-strength behaviour is over-sharpened (the v1 Turbo line) looks deceptively
  fine when merged, because merging damps it.

Runtime application (`lora.py`) wraps the hit layers so the forward becomes
`y = base(x) + scale·(x @ Aᵀ) @ Bᵀ`. The base stays 6-bit; `ΔW` is added in full precision.

```
python scripts/generate.py "..." --lora path/to/turbo.safetensors --lora-scale 1.0
```

Costs and benefits, measured:

- **~7 % slower per step** (hot-vs-hot: 125–126 s merged, 133–136 s runtime). The extra cost is
  kernel-launch overhead for 259 small matmuls, not FLOPs — the rank-64 bypass is ~1.5 % of the
  main matmul work.
- **Disk: 744 MB per LoRA version instead of a 28 GB merged copy.**
- Strength becomes a runtime dial (the v4 author's guidance: 1.0 default, 1.05–1.2 for
  smear, 0.8–0.95 for over-sharp grain), and multiple adapters can stack by nesting the wrappers.

Layer mapping is explicit and verified: 200 core linears (50 blocks × qkv/out/fc1/fc2) + 51
AdaLN + 8 token-refiner = **259**, exactly the pair count in the Turbo LoRA. A mismatch raises
instead of silently producing a bad model. One integration detail: the AdaLN projections are
dropped after the modulation cache is built, so the drop path has to unwrap the LoRA wrapper
and free the adapter arrays too, or 13 GB stays resident.

## 7. `te_quantize.py` — 8-bit text encoder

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

## 8. Ref2VA (reference images) on MLX

Ported from the upstream diffusers modular pipeline and working: references are packed as
leading condition blocks with their **own** sqrt-area-normalized grids and a +1.0 integer
rotary time slot each, encoded with the exact keyframe VAE recipe (fixed-seed sampled
posterior, fp16 rounding, normalization). Identity transfer verified with a single
reference; encoding the reference at the official **2048 short edge** measurably improves
subject fidelity vs 1024 (fur-color drift on a black-furred subject was fixed by 2048
alone). As far as I can tell this is the first ref2va run on Apple Silicon. Patch
available on request.

## Scaling down: the rest of Apple's memory ladder

I only have 64 GB to test on, but nothing here is 64GB-specific — staged loading, the
conditioning cache, the skip protections and runtime LoRA all work the same on smaller
machines. Sizes below are Apple's actual configurations (M5 Pro/Max ship 24 / 36 / 48 /
64 / 128 GB), so this is a ladder people can actually buy into:

| RAM | What should fit |
|---|---|
| **128 GB** | Everything, with room to spare — including an 8-bit DiT (~37 GB) and the bf16 encoder if you want bit-exact reproduction of old seeds. |
| **64 GB** | This setup: 8-bit encoder + 6-bit DiT, staged → ~35 GB encode / ~30 GB denoise. |
| **48 GB** | Same recipe, should fit as-is. You may need to raise the GPU wired limit (`sudo sysctl iogpu.wired_limit_mb=…`). |
| **36 GB** | Quantize the encoder to 4-bit — `te_quantize.py --bits 4` (~14 GB) — and use the official 4-bit DiT (~17 GB). |
| **24 GB** | Reported working by a community user on an M4 Pro Mac mini with a 4-bit FL2VA build: 5.2 s at 832×480, 20 steps, ~28.5 min. Tight, but real — and that run had no turbo LoRA and no step skipping, so there is headroom left on the table. |

Two things to know going in: a 4-bit encoder gets duller on complex prompts (encoder
quantization hits prompt adherence before it hits pixels — image quality is the DiT quant's
department), and the conditioning cache matters *more* on small machines, since one encode
then covers every seed reroll.

If you get this running on a smaller machine, please open an issue with your numbers — I'll
link results here.

## Credits

- [PipeNetwork/minimax-h3-mlx](https://github.com/PipeNetwork/minimax-h3-mlx) — the MLX port all of this builds on
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) — model weights (Community License; nothing redistributed here)
- [larryvrh/MiniMax-H3-Turbo-Lora](https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora) — the Turbo LoRA
- GGUF / NVFP4 / 5060 Ti data points: joeygambino (HF), ai-muninn.com, note.com community tests

Scripts are MIT-licensed. Console output of the scripts is partly in Chinese (my working
language) — the flow is fully documented above. Tested on macOS / M5 Max 64 GB / recent mlx.
