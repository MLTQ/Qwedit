#!/usr/bin/env python3
"""Batched 10,000-concept MOSS-Image Visual Autobrane extraction & XBRN v1 pack builder.

Runs on a single CUDA GPU (select via CUDA_VISIBLE_DEVICES):
  Stage 1: Qwen3.5-9B text-only (skips visual.*) with length-sorted right-padded batching (B=24).
           Reuses 1,000 cached visual anchor embeddings from cache_qwen35_embeds.pt and encodes
           the 9,000 new Wikipedia visual concepts after asserting parity vs B=1 unpadded.
  Stage 2: MOSSImageTransformer (42 layers, dim=3072) with exact masked batched SDPA + per-sample
           text-length-aware 4D RoPE (B=20). Asserts >0.9995 cosine parity vs exact B=1 forward.
           Reuses 1,000 cached anchor trajectories from cache_dit_<variant>.npz and extracts all
           8 tap layers [3,9,15,21,22,27,33,39] at denoising steps S1 (sigma=0.91) & S2 (sigma=0.717)
           for the 9,000 new visual concepts.
  Stage 3: Builds MOSS's intrinsic 10,000-concept 64-D visual manifold Z_auto_10k via exact
           centered dual/covariance SVD (in 3072-D -> <1 second!), fits exact full-10K Plato's
           Key operators W_PK[0..7] across steps S1 & S2 (with full 10K calibration!), and exports:
             - results/autobrane/moss-v12-dmd-visual-10k-autobrane.bin (~10.5 MiB)
             - results/autobrane/moss-sft-4step-visual-10k-autobrane.bin (~10.5 MiB)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from safetensors import safe_open
from scipy.linalg import orthogonal_procrustes

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))
import build_moss_autobrane as bma

MOSS_DIR = bma.MOSS_DIR
OUT_DIR = bma.OUT_DIR
VIS_10K_JSON = REPO_ROOT / "data" / "autobrane" / "moss_visual_10000.json"
TAP_LAYERS = bma.TAP_LAYERS  # [3, 9, 15, 21, 22, 27, 33, 39]
K_DIM = bma.K_DIM            # 64


def log_fn(t0: float):
    return lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Stage 1: Fast Length-Sorted Right-Padded Batched Qwen3.5-9B Text Encoding
# ---------------------------------------------------------------------------

def run_stage1_qwen35_10k(
    vis_prompts: list[str],
    cache_1k_path: Path,
    cache_10k_path: Path,
    batch_size: int,
    log,
) -> dict:
    if cache_10k_path.exists():
        log(f"Stage 1 cache hit: {cache_10k_path}")
        return torch.load(cache_10k_path, map_location="cpu", weights_only=False)

    assert len(vis_prompts) == 10000, f"Expected 10000 visual prompts, got {len(vis_prompts)}"
    c1k = torch.load(cache_1k_path, map_location="cpu", weights_only=False)
    anchors_1k: list[torch.Tensor] = c1k["vis_embeds"]
    assert len(anchors_1k) == 1000

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    log("Stage 1: Loading Qwen3.5-9B text-only weights (BF16) for 9,000 new visual concepts...")
    te_dir = MOSS_DIR / "text_encoder"
    tok = AutoTokenizer.from_pretrained(str(MOSS_DIR / "tokenizer"), local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    full_cfg = AutoConfig.from_pretrained(str(te_dir), local_files_only=True)
    text_cfg = full_cfg.text_config

    idx = json.loads((te_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    by_file: dict[str, list[str]] = {}
    for k, fn in idx["weight_map"].items():
        if k.startswith("language_model."):
            by_file.setdefault(fn, []).append(k)

    state_dict: dict[str, torch.Tensor] = {}
    for fn, keys in sorted(by_file.items()):
        with safe_open(te_dir / fn, framework="pt", device="cpu") as sf:
            for k in keys:
                state_dict[k[len("language_model."):]] = sf.get_tensor(k)

    with torch.device("meta"):
        model = Qwen3_5TextModel(text_cfg)
    missing, unexpected = model.load_state_dict(state_dict, strict=True, assign=True)
    del state_dict
    assert not missing and not unexpected
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg, device="cuda")
    model.eval()
    model.to(device="cuda", dtype=torch.bfloat16)
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg, device="cuda")
    log(f"  Qwen3_5TextModel loaded ({torch.cuda.memory_allocated() / (1024**3):.2f} GiB)")

    def format_prompt(p: str) -> str:
        return tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    # 1. Explicit parity assertion: right-padded pure-causal batching (no attention_mask!) vs B=1 unpadded.
    # Because Qwen3.5 full-attention, causal conv1d, and Gated DeltaNet are strictly left-to-right causal,
    # omitting attention_mask avoids HF's M-RoPE/SDPA right-padding branch while keeping 0..L_i-1 exact!
    test_prompts = [vis_prompts[1000], vis_prompts[1001], vis_prompts[2500], vis_prompts[7500]]
    test_fmt = [format_prompt(p) for p in test_prompts]
    with torch.no_grad():
        ref_list = []
        for tf in test_fmt:
            inp1 = tok(tf, return_tensors="pt", truncation=True, max_length=256).to("cuda")
            ref_list.append(model(input_ids=inp1["input_ids"], use_cache=False, return_dict=True).last_hidden_state[0].float())
        inpb = tok(test_fmt, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
        outb = model(input_ids=inpb["input_ids"], use_cache=False, return_dict=True).last_hidden_state.float()
        lens = inpb["attention_mask"].sum(dim=1).tolist()
        min_cos = 1.0
        min_mean_cos = 1.0
        for bi, r in enumerate(ref_list):
            b_slice = outb[bi, : int(lens[bi])]
            assert b_slice.shape == r.shape, f"Shape mismatch {b_slice.shape} vs {r.shape}"
            cos = float(F.cosine_similarity(b_slice.flatten(), r.flatten(), dim=0).item())
            mcos = float(F.cosine_similarity(b_slice.mean(0), r.mean(0), dim=0).item())
            min_cos = min(min_cos, cos)
            min_mean_cos = min(min_mean_cos, mcos)
        log(f"  Qwen3.5-9B batched parity check (B=4 causal vs B=1): min_flat_cos={min_cos:.6f}, min_mean_cos={min_mean_cos:.6f}")
        assert min_mean_cos > 0.9990 and min_cos > 0.9950, f"Batched Qwen3.5 parity failed! flat={min_cos} mean={min_mean_cos}"

    # 2. Pre-tokenize 9,000 new prompts and length-sort for minimal padding overhead
    new_prompts = vis_prompts[1000:]
    n_new = len(new_prompts)
    formatted_new = [format_prompt(p) for p in new_prompts]
    enc_ids = tok(formatted_new, add_special_tokens=False, truncation=True, max_length=256)["input_ids"]
    order = sorted(range(n_new), key=lambda i: len(enc_ids[i]))

    new_embeds: list[torch.Tensor | None] = [None] * n_new
    pad_id = int(tok.pad_token_id)
    t_s1 = time.time()

    with torch.no_grad():
        for start in range(0, n_new, batch_size):
            batch_idx = order[start : start + batch_size]
            seqs = [enc_ids[i] for i in batch_idx]
            max_len = max(len(s) for s in seqs)
            B = len(seqs)
            input_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device="cuda")
            for bi, s in enumerate(seqs):
                L = len(s)
                input_ids[bi, :L] = torch.tensor(s, dtype=torch.long, device="cuda")
            out = model(input_ids=input_ids, use_cache=False, return_dict=True)
            hs = out.last_hidden_state.to(torch.float16).cpu()
            for bi, orig_i in enumerate(batch_idx):
                new_embeds[orig_i] = hs[bi, : len(seqs[bi])].clone()

            done = min(start + batch_size, n_new)
            if done % (batch_size * 25) == 0 or done == n_new:
                rate = done / max(time.time() - t_s1, 1e-3)
                log(f"  [Qwen3.5-9B] {done}/{n_new} new visual prompts ({rate:.1f} prompts/s)")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    all_embeds = list(anchors_1k) + [t for t in new_embeds if t is not None]
    assert len(all_embeds) == 10000
    payload = {"vis_embeds": all_embeds}
    cache_10k_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_10k_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(cache_10k_path)
    log(f"Stage 1 saved -> {cache_10k_path} ({cache_10k_path.stat().st_size / (1024**2):.1f} MiB)")
    return payload


# ---------------------------------------------------------------------------
# Stage 2: Exact Masked Batched MOSSImageTransformer (B=20, 100% B=1 Parity!)
# ---------------------------------------------------------------------------

def _rotate_b(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


def _attn_masked(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rope: torch.Tensor,
    heads: int,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate_b(q.reshape(shape), rope).transpose(1, 2)
    k = _rotate_b(k.reshape(shape), rope).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    out = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=attn_mask)
    return out.transpose(1, 2).flatten(2)


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def build_batched_rope(
    dit,
    height: int,
    width: int,
    text_lengths: list[int],
    max_t_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Exact per-sample 4D RoPE [B, HW + max_t_len, 128] matching MOSSImageTransformer._RoPE."""
    B = len(text_lengths)
    h, w = torch.meshgrid(
        torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij"
    )
    img_hw = height * width
    h_flat = h.flatten().float() - (height - 1) / 2.0
    w_flat = w.flatten().float() - (width - 1) / 2.0

    coords = torch.zeros((B, img_hw + max_t_len, 4), device=device, dtype=torch.float32)
    t_lens_f = torch.tensor(text_lengths, device=device, dtype=torch.float32)
    coords[:, :img_hw, 1] = t_lens_f[:, None]
    coords[:, :img_hw, 2] = h_flat[None, :]
    coords[:, :img_hw, 3] = w_flat[None, :]

    t_arange = torch.arange(max_t_len, device=device, dtype=torch.float32)
    coords[:, img_hw:, 1] = t_arange[None, :]

    bands = dit.rope.bands.to(device=device, dtype=torch.float32)
    phase = coords.unsqueeze(-1) * bands
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).to(torch.bfloat16)


@torch.no_grad()
def batched_prepare_text(
    dit,
    ctx_padded: torch.Tensor,  # [B, T_max, 4096] bf16
    rope_text: torch.Tensor,   # [B, T_max, 128] bf16
    text_mask: torch.Tensor,   # [B, 1, 1, T_max] bool (True = valid key)
) -> torch.Tensor:
    te = dit.text_embedder
    x = te.proj(ctx_padded.to(te.proj.weight.dtype))
    for blk in te.blocks:
        q, k, v = blk.qkv(blk.norm1(x)).chunk(3, -1)
        q = blk.q_norm(q.unflatten(-1, (blk.heads, -1))).flatten(2)
        k = blk.k_norm(k.unflatten(-1, (blk.heads, -1))).flatten(2)
        x = x + blk.proj(_attn_masked(q, k, v, rope_text, blk.heads, text_mask))
        y = blk.norm2(x)
        x = x + blk.ffn_down(_situ(blk.ffn_up(y), blk.ffn_gate(y)))
    return x


@torch.no_grad()
def batched_dit_forward_with_taps(
    dit,
    latents_fp32: torch.Tensor,   # [B, 128, H, W]
    timestep_val: float,
    refined_text: torch.Tensor,   # [B, T_max, 3072] bf16
    rope_full: torch.Tensor,      # [B, HW + T_max, 128] bf16
    full_mask: torch.Tensor,      # [B, 1, 1, HW + T_max] bool (True = valid key)
    tap_layers: list[int],
    capture_taps: bool,
):
    B, _, H, W = latents_fp32.shape
    img_len = H * W

    half = dit.config.freq_dim // 2
    freq = 10000.0 ** (-torch.arange(half, device=latents_fp32.device, dtype=torch.float64) / half)
    phase = float(timestep_val) * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().unsqueeze(0)
    t_emb = dit.time_embedding(emb).float()
    mod = dit.shared_block_modulation(t_emb).view(1, 6, -1)
    head = dit.video_head_modulation(t_emb).view(1, 2, -1)
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(1)

    video = latents_fp32.flatten(2).transpose(1, 2).to(torch.bfloat16).contiguous()
    video = dit.video_embedder(video)
    x = torch.cat((video, refined_text), dim=1)

    tap_set = set(tap_layers) if capture_taps else set()
    tap_pos = {l: idx for idx, l in enumerate(tap_layers)}
    taps_out = np.empty((B, len(tap_layers), dit.config.dim), dtype=np.float16) if capture_taps else None

    for l_idx, layer in enumerate(dit.layers):
        dtype = layer.proj["q"].weight.dtype
        y = (layer.norm1(x) * (1.0 + scale_a[:, None]) + shift_a[:, None]).to(dtype)
        q = layer.q_norm(layer.proj["q"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
        k = layer.k_norm(layer.proj["k"](y).unflatten(-1, (layer.heads, -1))).flatten(2)
        v = layer.proj["v"](y)
        x = x + layer.proj["o"](_attn_masked(q, k, v, rope_full, layer.heads, full_mask)) * gate_a[:, None]
        y = (layer.norm2(x) * (1.0 + scale_f[:, None]) + shift_f[:, None]).to(dtype)
        hidden, gate = layer.proj["ffn_up_gate"](y).chunk(2, -1)
        x = x + layer.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None]

        if l_idx in tap_set:
            v_mean = x[:, :img_len].float().mean(dim=1).cpu().numpy().astype(np.float16)
            taps_out[:, tap_pos[l_idx], :] = v_mean

    x_vid = dit.final_norm_video(x[:, :img_len].to(dit.final_norm_video.weight.dtype))
    x_vid = x_vid * (1.0 + head[:, 1, None]) + head[:, 0, None]
    pred = dit.final_linear_video(x_vid.to(dit.final_linear_video.weight.dtype))
    pred = pred.transpose(1, 2).reshape(B, -1, H, W).float()
    return pred, taps_out


@torch.no_grad()
def extract_variant_10k(
    variant: str,
    all_embeds: list[torch.Tensor],
    cache_1k_dit: Path,
    cache_10k_dit: Path,
    batch_size: int,
    log,
) -> dict:
    if cache_10k_dit.exists():
        log(f"Stage 2 cache hit for '{variant}': {cache_10k_dit}")
        return dict(np.load(cache_10k_dit, allow_pickle=False))

    d1k = np.load(cache_1k_dit, allow_pickle=False)
    vis_steps_1k = d1k["vis_steps"]  # [1000, 4, 8, 3072] fp16
    assert vis_steps_1k.shape[0] == 1000 and vis_steps_1k.shape[2] == len(TAP_LAYERS)

    sys.path.insert(0, str(MOSS_DIR))
    from pipeline_moss_image import MOSSImageScheduler

    dit = bma.load_moss_dit(variant, log)
    sched = MOSSImageScheduler(num_train_timesteps=1000, shift=5.0, training_shift=1.0)
    sched.set_timesteps(4, device="cuda")
    timesteps = [float(x) for x in sched.timesteps]  # [1000.0, 910.0, 717.0, 24.0]
    sigmas = [float(x) for x in sched.sigmas]        # [1.0, 0.91, 0.717, 0.024, 0.0]

    H_lat, W_lat = 16, 16
    img_len = H_lat * W_lat
    D = dit.config.dim
    n_taps = len(TAP_LAYERS)

    gen1 = torch.Generator(device="cpu").manual_seed(424242)
    z_init_base = torch.randn((1, 128, H_lat, W_lat), generator=gen1, dtype=torch.float32).to("cuda")

    # 1. Exact B=4 batched vs B=1 unbatched parity verification on 4 varied-length prompts!
    test_ids = [1000, 1005, 2500, 7500]
    test_embs = [all_embeds[i] for i in test_ids]
    t_lens = [int(e.shape[0]) for e in test_embs]
    t_max = max(t_lens)
    ctx_pad = torch.zeros((4, t_max, 4096), device="cuda", dtype=torch.bfloat16)
    txt_mask = torch.zeros((4, 1, 1, t_max), device="cuda", dtype=torch.bool)
    full_mask = torch.zeros((4, 1, 1, img_len + t_max), device="cuda", dtype=torch.bool)
    full_mask[:, :, :, :img_len] = True
    for bi, e in enumerate(test_embs):
        L = e.shape[0]
        ctx_pad[bi, :L] = e.to(device="cuda", dtype=torch.bfloat16)
        txt_mask[bi, 0, 0, :L] = True
        full_mask[bi, 0, 0, img_len : img_len + L] = True
    rope_b = build_batched_rope(dit, H_lat, W_lat, t_lens, t_max, torch.device("cuda"))
    ref_b = batched_prepare_text(dit, ctx_pad, rope_b[:, img_len:], txt_mask)
    zb = z_init_base.expand(4, -1, -1, -1).clone()
    taps_b_s2 = None
    for s_idx in range(3):
        pred_b, tb = batched_dit_forward_with_taps(
            dit, zb, timesteps[s_idx], ref_b, rope_b, full_mask, TAP_LAYERS, capture_taps=(s_idx == 2)
        )
        if s_idx == 2:
            taps_b_s2 = tb
        zb = zb + (sigmas[s_idx + 1] - sigmas[s_idx]) * pred_b

    min_cos = 1.0
    for bi, e in enumerate(test_embs):
        ctx1 = e.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
        r1 = dit.rope(H_lat, W_lat, ctx1.shape[1], torch.device("cuda")).to(torch.bfloat16)
        ref1 = dit.text_embedder(ctx1, r1[:, img_len:])
        z1 = z_init_base.clone()
        t1_s2 = None
        for s_idx in range(3):
            p1, t1, _, _ = bma.dit_forward_with_taps(
                dit, z1, timesteps[s_idx], ref1, r1, False, TAP_LAYERS, False
            )
            if s_idx == 2:
                t1_s2 = t1
            z1 = z1 + (sigmas[s_idx + 1] - sigmas[s_idx]) * p1
        a = taps_b_s2[bi].astype(np.float64).ravel()
        b = t1_s2.astype(np.float64).ravel()
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        min_cos = min(min_cos, cos)
    log(f"  [{variant}] Batched DiT parity check (B=4 vs B=1, S0->S2): min_cos = {min_cos:.6f}")
    assert min_cos > 0.9995, f"Batched DiT parity failed! min_cos={min_cos}"

    # 2. Extract 9,000 new visual concepts (indices 1000..9999) in length-sorted batches (S0 -> S1 -> S2)
    # Save steps S1 (sigma=0.91) and S2 (sigma=0.717) across ALL 8 taps for all 10,000 concepts!
    all_s12 = np.empty((10000, 2, n_taps, D), dtype=np.float16)
    all_s12[:1000, 0] = vis_steps_1k[:, 1]  # Step 1 (sigma=0.91)
    all_s12[:1000, 1] = vis_steps_1k[:, 2]  # Step 2 (sigma=0.717)

    new_indices = list(range(1000, 10000))
    new_indices.sort(key=lambda idx: int(all_embeds[idx].shape[0]))
    n_new = len(new_indices)

    t_s2 = time.time()
    for start in range(0, n_new, batch_size):
        b_ids = new_indices[start : start + batch_size]
        B = len(b_ids)
        embs = [all_embeds[idx] for idx in b_ids]
        lens = [int(e.shape[0]) for e in embs]
        t_max = max(lens)

        ctx_pad = torch.zeros((B, t_max, 4096), device="cuda", dtype=torch.bfloat16)
        txt_mask = torch.zeros((B, 1, 1, t_max), device="cuda", dtype=torch.bool)
        full_mask = torch.zeros((B, 1, 1, img_len + t_max), device="cuda", dtype=torch.bool)
        full_mask[:, :, :, :img_len] = True
        for bi, e in enumerate(embs):
            L = lens[bi]
            ctx_pad[bi, :L] = e.to(device="cuda", dtype=torch.bfloat16)
            txt_mask[bi, 0, 0, :L] = True
            full_mask[bi, 0, 0, img_len : img_len + L] = True

        rope_b = build_batched_rope(dit, H_lat, W_lat, lens, t_max, torch.device("cuda"))
        ref_b = batched_prepare_text(dit, ctx_pad, rope_b[:, img_len:], txt_mask)

        zb = z_init_base.expand(B, -1, -1, -1).clone()
        # Step 0 (sigma=1.00 -> 0.91)
        pred0, _ = batched_dit_forward_with_taps(
            dit, zb, timesteps[0], ref_b, rope_b, full_mask, TAP_LAYERS, capture_taps=False
        )
        zb = zb + (sigmas[1] - sigmas[0]) * pred0
        # Step 1 (sigma=0.91 -> 0.717) — capture all 8 taps!
        pred1, taps1 = batched_dit_forward_with_taps(
            dit, zb, timesteps[1], ref_b, rope_b, full_mask, TAP_LAYERS, capture_taps=True
        )
        zb = zb + (sigmas[2] - sigmas[1]) * pred1
        # Step 2 (sigma=0.717 -> main synthesis pass) — capture all 8 taps!
        _, taps2 = batched_dit_forward_with_taps(
            dit, zb, timesteps[2], ref_b, rope_b, full_mask, TAP_LAYERS, capture_taps=True
        )

        for bi, orig_idx in enumerate(b_ids):
            all_s12[orig_idx, 0] = taps1[bi]
            all_s12[orig_idx, 1] = taps2[bi]

        done = min(start + batch_size, n_new)
        if done % (batch_size * 25) == 0 or done == n_new:
            rate = done / max(time.time() - t_s2, 1e-3)
            eta = (n_new - done) / max(rate, 1e-3)
            log(f"  [{variant} 10K] {done}/{n_new} ({rate:.1f} concepts/s, ETA {eta:.0f}s)")

    del dit
    gc.collect()
    torch.cuda.empty_cache()

    out_dict = {
        "tap_layers": np.array(TAP_LAYERS, dtype=np.int32),
        "vis_s12": all_s12,  # [10000, 2, 8, 3072] fp16 (S1=0.91, S2=0.717)
    }
    cache_10k_dit.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_10k_dit.with_suffix(".tmp.npz")
    np.savez(tmp, **out_dict)
    tmp.replace(cache_10k_dit)
    log(f"Stage 2 saved -> {cache_10k_dit} ({cache_10k_dit.stat().st_size / (1024**2):.1f} MiB)")
    return out_dict


def pca_manifold_64_large(H: np.ndarray, k_dim: int = 64) -> np.ndarray:
    """Fast O(N D^2) centered feature-covariance SVD for N=10,000, D=3,072 (<1 second!)."""
    X = bma.centered_unit(H)
    Xc = X - X.mean(axis=0, keepdims=True)
    cov = Xc.T @ Xc  # [3072, 3072]
    evals, evecs = np.linalg.eigh(cov)
    V_k = evecs[:, -k_dim:][:, ::-1]
    Z = Xc @ V_k
    return Z.astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 10,000-concept MOSS-Image Visual Autobrane packs")
    ap.add_argument("--variants", default="moss-v12-dmd,moss-sft-4step", help="Comma-separated DiT variants")
    ap.add_argument("--qwen-batch", type=int, default=24)
    ap.add_argument("--dit-batch", type=int, default=20)
    args = ap.parse_args()

    t0 = time.time()
    log = log_fn(t0)

    vis_bank = json.loads(VIS_10K_JSON.read_text(encoding="utf-8"))
    vis_concepts = vis_bank["concepts"]
    vis_prompts = [c["prompt"] for c in vis_concepts]
    vis_labels = np.array([c["domain_idx"] for c in vis_concepts], dtype=np.int32)
    n_doms = len(set(int(x) for x in vis_labels.tolist()))
    log(f"Loaded {len(vis_concepts)} visual concepts across {n_doms} domains")

    qwen_10k = run_stage1_qwen35_10k(
        vis_prompts,
        OUT_DIR / "cache_qwen35_embeds.pt",
        OUT_DIR / "cache_qwen35_vis10k.pt",
        batch_size=args.qwen_batch,
        log=log,
    )
    all_embeds = qwen_10k["vis_embeds"]

    l22_idx = TAP_LAYERS.index(22)
    Z_auto_10k = None
    metrics = {}

    for variant in [v.strip() for v in args.variants.split(",") if v.strip()]:
        c1k = OUT_DIR / f"cache_dit_{variant.replace('-', '_')}.npz"
        c10k = OUT_DIR / f"cache_dit_vis10k_{variant.replace('-', '_')}.npz"
        data = extract_variant_10k(variant, all_embeds, c1k, c10k, batch_size=args.dit_batch, log=log)
        H_s12 = data["vis_s12"]  # [10000, 2, 8, 3072]

        # Build shared intrinsic 10,000-concept visual Autobrane manifold from moss-v12-dmd L22 S2!
        if Z_auto_10k is None:
            log("Computing intrinsic 10,000-concept MOSS Visual Autobrane 64-D manifold (L22 S2)...")
            H_l22_s2 = H_s12[:, 1, l22_idx, :].astype(np.float64)
            Z_auto_10k = pca_manifold_64_large(H_l22_s2, k_dim=K_DIM)

            # Quick domain 25-NN purity check on 2,000 stratified concepts across 10K
            sub_idx = np.arange(0, 10000, 5)
            pur_10k = bma.domain_knn_purity(Z_auto_10k[sub_idx], vis_labels[sub_idx], k=25)
            log(f"  10K Visual Autobrane 25-NN domain purity (2K stratified): {pur_10k*100:.2f}% (chance=5.0%)")
            metrics["vis10k_purity_25nn_strat2k"] = round(pur_10k, 4)

            np.savez_compressed(
                OUT_DIR / "moss_visual_10000_autobrane_atlas.npz",
                Z_autobrane=Z_auto_10k.astype(np.float32),
                domain_idx=vis_labels,
            )

        out_pack = OUT_DIR / f"{variant}-visual-10k-autobrane.bin"
        pcos = bma.export_xbrn_pack(
            out_pack,
            vis_concepts,
            Z_auto_10k,
            H_s12,  # [10000, 2, 8, 3072] -> fits across S1 & S2 on ALL 10,000 concepts!
            np.arange(10000, dtype=np.int32),
            TAP_LAYERS,
            fam_tag=f"MOSS-Image Intrinsic Visual Autobrane · 10,000 Concepts ({variant})",
            mode_str=f"Live Plato's Key · 10K Visual ({variant})",
            log=log,
        )
        metrics[f"{variant}_probe_cos"] = [round(x, 4) for x in pcos]

    (OUT_DIR / "moss_visual_10k_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log("All 10K MOSS Visual Autobrane packs exported cleanly!")


if __name__ == "__main__":
    main()
