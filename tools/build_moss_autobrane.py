#!/usr/bin/env python3
"""Build, analyze, and export MOSS-Image Autobrane & Cross-Modal Xenobrane packs (XBRN v1).

Runs sequentially on a single CUDA GPU (select via CUDA_VISIBLE_DEVICES) so peak VRAM stays
under ~19 GiB in BF16:

  Stage 1: Qwen3.5-9B text-only encoder (skips visual.*) -> encodes 1,000 Visual concepts +
           1,000 FHK-10K anchors + empty "" prompt, saves cache_qwen35_embeds.pt, frees GPU.
  Stage 2: MOSSImageTransformer (42 layers, dim=3072) -> extracts full 42-layer image-token
           and text-token activations + 4-step x 8-tap trajectories + Zero-Text Pure Visual
           Control + Seed-Invariance check for:
             - moss-v12-dmd  (models/Moss_v12_dmd_bf16.safetensors)
             - moss-sft-4step (models/MOSS-Image-SFT + MOSS-Image-SFT-4-steps/lora.safetensors)
             - moss-sft-base (models/MOSS-Image-SFT base, 400 stratified visual concepts for diff)
  Stage 3: Computes 42-layer geometry diagnostics (RankMe, Visual 25-NN purity, Cross-Modal
           PRH Mutual 25-NN & Linear CKA vs FHK-10K Xenobrane, Zero-Text Pure Visual Control,
           SFT vs DMD vs 4-step LoRA distillation craters) and exports XBRN v1 packs:
             - results/autobrane/moss-v12-dmd-visual-autobrane.bin
             - results/autobrane/moss-v12-dmd-fhk-10k-xenobrane.bin
             - results/autobrane/moss-sft-4step-visual-autobrane.bin
             - results/autobrane/moss-sft-4step-fhk-10k-xenobrane.bin
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from scipy.linalg import orthogonal_procrustes

REPO_ROOT = Path(__file__).resolve().parent.parent
XENO_ROOT = Path(os.environ.get("XENOBRANE_ROOT", str(REPO_ROOT.parent / "Xenobrane")))
MOSS_DIR = REPO_ROOT / "models" / "MOSS-Image-SFT"
LORA_4STEP = REPO_ROOT / "models" / "MOSS-Image-SFT-4-steps" / "lora.safetensors"
DMD_V12 = REPO_ROOT / "models" / "Moss_v12_dmd_bf16.safetensors"

VISUAL_BANK_JSON = REPO_ROOT / "data" / "autobrane" / "moss_visual_1000.json"
FHK_10K_JSON = XENO_ROOT / "data" / "probes" / "full_human_knowledge_10000.json"
FHK_10K_ATLAS = XENO_ROOT / "cache" / "analysis" / "platos_key" / "fhk_xenobrane_10000_atlas.npz"

OUT_DIR = REPO_ROOT / "results" / "autobrane"

# 8 live tapped DiT layers matching C++ MossDiT defaults (spanning L0..L41, straddling L22!)
TAP_LAYERS = [3, 9, 15, 21, 22, 27, 33, 39]
K_DIM = 64


def log_fn(t0: float):
    return lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Geometric utilities (exact parity with Xenobrane / LeChatonFat fit_xenobrane)
# ---------------------------------------------------------------------------

def unit_rows(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def centered_unit(H: np.ndarray) -> np.ndarray:
    X = unit_rows(H)
    X = X - X.mean(axis=0, keepdims=True)
    return unit_rows(X)


def vecs_to_lonlat(U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = np.arctan2(U[:, 1], U[:, 0]) / math.pi
    lat = np.arcsin(np.clip(U[:, 2], -1.0, 1.0)) / (0.46 * math.pi)
    return lon.astype(np.float32), np.clip(lat, -1.0, 1.0).astype(np.float32)


def rankme_effective_rank(H: np.ndarray) -> float:
    X = H.astype(np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(num / max(den, 1e-12))


def mutual_knn(X: np.ndarray, Y: np.ndarray, k: int = 25) -> float:
    Ux = centered_unit(X)
    Uy = centered_unit(Y)
    Sx = Ux @ Ux.T
    Sy = Uy @ Uy.T
    np.fill_diagonal(Sx, -2.0)
    np.fill_diagonal(Sy, -2.0)
    nx = np.argpartition(Sx, -k, axis=1)[:, -k:]
    ny = np.argpartition(Sy, -k, axis=1)[:, -k:]
    hits = 0
    for i in range(len(Ux)):
        hits += len(set(nx[i].tolist()).intersection(ny[i].tolist()))
    return float(hits / (len(Ux) * k))


def domain_knn_purity(X: np.ndarray, labels: np.ndarray, k: int = 25) -> float:
    U = centered_unit(X)
    S = U @ U.T
    np.fill_diagonal(S, -2.0)
    nn = np.argpartition(S, -k, axis=1)[:, -k:]
    same = (labels[nn] == labels[:, None]).mean()
    return float(same)


def fit_platos_key_linear(H_src: np.ndarray, Z_tgt: np.ndarray, k_dim: int = 64):
    """Closed-form Plato's Key linear operator R^D -> R^k_dim via thin SVD + Orthogonal Procrustes."""
    X = unit_rows(H_src)
    mu_x = X.mean(axis=0, keepdims=True)
    Xc = X - mu_x
    n_samples, feat_dim = Xc.shape
    eff_k = min(k_dim, n_samples - 1, feat_dim)

    if n_samples > feat_dim:
        evals, evecs = np.linalg.eigh(Xc.T @ Xc)
        V_k = evecs[:, -eff_k:][:, ::-1]
    else:
        evals, evecs = np.linalg.eigh(Xc @ Xc.T)
        top_e = np.maximum(evals[-eff_k:][::-1], 1e-10)
        top_u = evecs[:, -eff_k:][:, ::-1]
        S = np.sqrt(top_e)
        V_k = (Xc.T @ top_u) / S[None, :]

    Z_src = Xc @ V_k
    Zt = Z_tgt[:, :eff_k].astype(np.float64)
    mu_t = Zt.mean(axis=0, keepdims=True)
    Zt_c = Zt - mu_t
    R, _ = orthogonal_procrustes(Z_src, Zt_c)
    W_eff = V_k @ R

    W_pk = np.zeros((feat_dim, k_dim), dtype=np.float64)
    mu_t_full = np.zeros((k_dim,), dtype=np.float64)
    W_pk[:, :eff_k] = W_eff
    mu_t_full[:eff_k] = mu_t[0]
    return mu_x[0], W_pk, mu_t_full


def pca_manifold_64(H: np.ndarray, k_dim: int = 64) -> np.ndarray:
    """Build an intrinsic Autobrane 64-D coordinate manifold directly from H via centered SVD."""
    X = centered_unit(H)
    Xc = X - X.mean(axis=0, keepdims=True)
    evals, evecs = np.linalg.eigh(Xc @ Xc.T)
    top_e = np.maximum(evals[-k_dim:][::-1], 1e-10)
    top_u = evecs[:, -k_dim:][:, ::-1]
    Z = top_u * np.sqrt(top_e)[None, :]
    return Z.astype(np.float64)


# ---------------------------------------------------------------------------
# Stage 1: Qwen3.5-9B Text-Only Encoder (skips visual.* -> fits in ~16.5 GiB)
# ---------------------------------------------------------------------------

def run_stage1_qwen35(vis_prompts: list[str], fhk_prompts: list[str], cache_path: Path, log) -> dict:
    if cache_path.exists():
        log(f"Stage 1 cache hit: {cache_path} — skipping Qwen3.5-9B encoding")
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    log("Stage 1: Loading Qwen3.5-9B text-only weights (skipping visual.*) in BF16...")
    te_dir = MOSS_DIR / "text_encoder"
    tok = AutoTokenizer.from_pretrained(str(MOSS_DIR / "tokenizer"), local_files_only=True)
    full_cfg = AutoConfig.from_pretrained(str(te_dir), local_files_only=True)
    text_cfg = full_cfg.text_config

    idx = json.loads((te_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, fn in wm.items():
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
    assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
    # Re-materialize non-persistent rotary_emb buffers off meta device
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg, device="cuda")
    model.eval()
    model.to(device="cuda", dtype=torch.bfloat16)
    # Keep rotary inv_freq in fp32
    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg, device="cuda")
    vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    log(f"  Qwen3_5TextModel loaded on CUDA ({vram_gb:.2f} GiB allocated)")

    all_prompts = vis_prompts + fhk_prompts + [""]
    embeds_fp16: list[torch.Tensor] = []
    pooled_list: list[np.ndarray] = []

    with torch.no_grad():
        for i, p in enumerate(all_prompts):
            formatted = tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            inputs = tok(formatted, return_tensors="pt", truncation=True, max_length=512).to("cuda")
            out = model(**inputs, use_cache=False, return_dict=True)
            h = out.last_hidden_state[0]  # [T, 4096] bf16
            embeds_fp16.append(h.to(torch.float16).cpu())
            pooled_list.append(h.float().mean(dim=0).cpu().numpy().astype(np.float32))
            if (i + 1) % 250 == 0 or (i + 1) == len(all_prompts):
                log(f"  encoded {i + 1}/{len(all_prompts)} prompts with Qwen3.5-9B")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    n_vis = len(vis_prompts)
    n_fhk = len(fhk_prompts)
    payload = {
        "vis_embeds": embeds_fp16[:n_vis],
        "fhk_embeds": embeds_fp16[n_vis : n_vis + n_fhk],
        "empty_embed": embeds_fp16[-1],
        "vis_qwen_pooled": np.stack(pooled_list[:n_vis], axis=0),
        "fhk_qwen_pooled": np.stack(pooled_list[n_vis : n_vis + n_fhk], axis=0),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(cache_path)
    log(f"Stage 1 saved -> {cache_path} ({cache_path.stat().st_size / (1024**2):.1f} MiB)")
    return payload


# ---------------------------------------------------------------------------
# Stage 2: MOSSImageTransformer 42-layer extraction
# ---------------------------------------------------------------------------

def load_moss_dit(variant: str, log):
    sys.path.insert(0, str(MOSS_DIR))
    from pipeline_moss_image import MOSSImageTransformer

    cfg = json.loads((MOSS_DIR / "transformer" / "config.json").read_text(encoding="utf-8"))
    with torch.device("meta"):
        dit = MOSSImageTransformer(
            dim=cfg["dim"],
            ffn_dim=cfg["ffn_dim"],
            num_heads=cfg["num_heads"],
            num_layers=cfg["num_layers"],
            text_dim=cfg["text_dim"],
            freq_dim=cfg["freq_dim"],
            latent_channels=cfg["latent_channels"],
            rope_base=cfg["rope_base"],
        )

    sd: dict[str, torch.Tensor] = {}
    if variant == "moss-v12-dmd":
        log(f"Loading MOSS DiT variant '{variant}' from {DMD_V12.name}...")
        prefixes = ("model.diffusion_model.", "diffusion_model.", "transformer.")
        with safe_open(DMD_V12, framework="pt", device="cpu") as sf:
            for raw_k in sf.keys():
                k = raw_k
                for pfx in prefixes:
                    if k.startswith(pfx):
                        k = k[len(pfx):]
                        break
                t = sf.get_tensor(raw_k)
                if k.startswith("layers.") and k.endswith(".proj.qkv.weight"):
                    base = k[: -len(".qkv.weight")]
                    q, kk, v = t.chunk(3, dim=0)
                    sd[base + ".q.weight"] = q.contiguous()
                    sd[base + ".k.weight"] = kk.contiguous()
                    sd[base + ".v.weight"] = v.contiguous()
                else:
                    sd[k] = t
    else:
        log(f"Loading MOSS DiT variant '{variant}' from MOSS-Image-SFT/transformer...")
        tr_dir = MOSS_DIR / "transformer"
        idx = json.loads((tr_dir / "diffusion_pytorch_model.safetensors.index.json").read_text(encoding="utf-8"))
        by_file: dict[str, list[str]] = {}
        for k, fn in idx["weight_map"].items():
            by_file.setdefault(fn, []).append(k)
        for fn, keys in sorted(by_file.items()):
            with safe_open(tr_dir / fn, framework="pt", device="cpu") as sf:
                for k in keys:
                    sd[k] = sf.get_tensor(k)

        if variant == "moss-sft-4step":
            log(f"  merging 4-step LoRA from {LORA_4STEP.name} in FP32...")
            lora = {}
            with safe_open(LORA_4STEP, framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    lora[k] = sf.get_tensor(k)
            merged = 0
            for k in list(sd.keys()):
                if k.startswith("layers.") and k.endswith(".weight"):
                    base = "diffusion_model." + k[: -len(".weight")]
                    dk, uk, ak = base + ".lora_down.weight", base + ".lora_up.weight", base + ".alpha"
                    if dk in lora and uk in lora:
                        down = lora[dk].float()
                        up = lora[uk].float()
                        rank = down.shape[0]
                        alpha = float(lora[ak].item()) if ak in lora else float(rank)
                        sd[k] = (sd[k].float() + (alpha / float(rank)) * (up @ down)).to(torch.bfloat16)
                        merged += 1
            del lora
            log(f"  merged {merged} LoRA matrices")

    if "rope.bands" not in sd:
        half_band = (cfg["dim"] // cfg["num_heads"]) // 8
        exp = torch.arange(half_band, dtype=torch.float32) / half_band
        sd["rope.bands"] = 1.0 / (cfg["rope_base"] ** exp)

    # Keep time/modulation layers in fp32 and main weights in bf16 for exact parity
    fp32_prefixes = ("time_embedding.", "shared_block_modulation.", "video_head_modulation.", "rope.bands")
    for k in list(sd.keys()):
        if any(k.startswith(p) for p in fp32_prefixes):
            sd[k] = sd[k].float()
        else:
            sd[k] = sd[k].to(torch.bfloat16)

    missing, unexpected = dit.load_state_dict(sd, strict=True, assign=True)
    del sd
    assert not missing and not unexpected, f"missing={missing} unexpected={unexpected}"
    dit.eval()
    dit.to("cuda")
    # Ensure modulation stays fp32 after .to('cuda')
    dit.time_embedding.float()
    dit.shared_block_modulation.float()
    dit.video_head_modulation.float()
    dit.rope.bands = dit.rope._default_bands(torch.device("cuda"))
    log(f"  DiT '{variant}' ready on CUDA ({torch.cuda.memory_allocated() / (1024**3):.2f} GiB)")
    return dit


@torch.no_grad()
def dit_forward_with_taps(
    dit,
    latents_fp32: torch.Tensor,  # [1, 128, H, W]
    timestep_val: float,
    refined_text: torch.Tensor,  # [1, T, 3072] bf16
    rope_full: torch.Tensor,     # [1, HW+T, 128] bf16
    capture_all_layers: bool,
    tap_layers: list[int],
    capture_text: bool = False,
):
    """Exact MOSSImageTransformer forward pass returning velocity + mean-pooled layer taps."""
    _, _, H, W = latents_fp32.shape
    img_len = H * W

    # Exact FP64 sinusoid -> FP32 MLP modulation
    half = dit.config.freq_dim // 2
    freq = 10000.0 ** (-torch.arange(half, device=latents_fp32.device, dtype=torch.float64) / half)
    phase = float(timestep_val) * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float().unsqueeze(0)
    t_emb = dit.time_embedding(emb).float()
    mod = dit.shared_block_modulation(t_emb).view(1, 6, -1)
    head = dit.video_head_modulation(t_emb).view(1, 2, -1)

    video = latents_fp32.flatten(2).transpose(1, 2).to(torch.bfloat16).contiguous()
    video = dit.video_embedder(video)
    x = torch.cat((video, refined_text), dim=1)

    tap_set = set(tap_layers)
    n_layers = len(dit.layers)
    img_all = np.empty((n_layers, dit.config.dim), dtype=np.float16) if capture_all_layers else None
    txt_all = np.empty((n_layers, dit.config.dim), dtype=np.float16) if (capture_all_layers and capture_text) else None
    img_taps = np.empty((len(tap_layers), dit.config.dim), dtype=np.float16)
    tap_pos = {l: idx for idx, l in enumerate(tap_layers)}

    for l_idx, layer in enumerate(dit.layers):
        x = layer(x, rope_full, mod)
        if capture_all_layers or (l_idx in tap_set):
            v_mean = x[0, :img_len].float().mean(dim=0).cpu().numpy().astype(np.float16)
            if capture_all_layers:
                img_all[l_idx] = v_mean
                if capture_text:
                    txt_all[l_idx] = x[0, img_len:].float().mean(dim=0).cpu().numpy().astype(np.float16)
            if l_idx in tap_set:
                img_taps[tap_pos[l_idx]] = v_mean

    x_vid = dit.final_norm_video(x[:, :img_len].to(dit.final_norm_video.weight.dtype))
    x_vid = x_vid * (1.0 + head[:, 1, None]) + head[:, 0, None]
    pred = dit.final_linear_video(x_vid.to(dit.final_linear_video.weight.dtype))
    pred = pred.transpose(1, 2).reshape(1, -1, H, W).float()
    return pred, img_taps, img_all, txt_all


@torch.no_grad()
def extract_dit_variant(
    variant: str,
    vis_embeds: list[torch.Tensor],
    fhk_embeds: list[torch.Tensor],
    empty_embed: torch.Tensor,
    cache_path: Path,
    log,
    extract_fhk: bool = True,
    vis_indices: list[int] | None = None,
    run_zero_text_ctrl: bool = False,
    run_seed_ctrl: bool = False,
):
    if cache_path.exists():
        log(f"Stage 2 cache hit for '{variant}': {cache_path}")
        return dict(np.load(cache_path, allow_pickle=False))

    sys.path.insert(0, str(MOSS_DIR))
    from pipeline_moss_image import MOSSImageScheduler

    dit = load_moss_dit(variant, log)
    sched = MOSSImageScheduler(num_train_timesteps=1000, shift=5.0, training_shift=1.0)
    sched.set_timesteps(4, device="cuda")
    timesteps = [float(x) for x in sched.timesteps]  # [1000.0, 910.0, 717.0, 24.0]
    sigmas = [float(x) for x in sched.sigmas]        # [1.0, 0.91, 0.717, 0.024, 0.0]

    H_lat, W_lat = 16, 16  # 256x256 -> 256 image tokens
    img_len = H_lat * W_lat
    D = dit.config.dim
    n_layers = len(dit.layers)
    n_taps = len(TAP_LAYERS)

    # Deterministic fixed Gaussian noise z_init (identical across concepts)
    gen1 = torch.Generator(device="cpu").manual_seed(424242)
    z_init_base = torch.randn((1, 128, H_lat, W_lat), generator=gen1, dtype=torch.float32).to("cuda")
    gen2 = torch.Generator(device="cpu").manual_seed(987654)
    z_init_seed2 = torch.randn((1, 128, H_lat, W_lat), generator=gen2, dtype=torch.float32).to("cuda")

    # Precompute refined empty text for Zero-Text Pure Visual Control
    empty_ctx = empty_embed.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
    empty_rope = dit.rope(H_lat, W_lat, empty_ctx.shape[1], torch.device("cuda")).to(torch.bfloat16)
    empty_refined = dit.text_embedder(empty_ctx, empty_rope[:, img_len:])

    def run_bank(embeds_list: list[torch.Tensor], tag: str, capture_text: bool, do_zero_text: bool, do_seed2: bool):
        N = len(embeds_list)
        steps_taps = np.empty((N, 4, n_taps, D), dtype=np.float16)
        all42_img = np.empty((N, n_layers, D), dtype=np.float16)
        all42_txt = np.empty((N, n_layers, D), dtype=np.float16) if capture_text else None

        # Zero-text pure visual control on stratified 200 concepts (every 5th concept = 10/domain)
        zt_idx = list(range(0, N, 5))[:200] if do_zero_text else []
        zt_set = {idx: pos for pos, idx in enumerate(zt_idx)}
        zt_all42 = np.empty((len(zt_idx), n_layers, D), dtype=np.float16) if do_zero_text else None

        # Seed-2 invariance check on stratified 100 concepts (every 10th = 5/domain)
        s2_idx = list(range(0, N, 10))[:100] if do_seed2 else []
        s2_set = {idx: pos for pos, idx in enumerate(s2_idx)}
        s2_taps = np.empty((len(s2_idx), n_taps, D), dtype=np.float16) if do_seed2 else None

        t_start = time.time()
        for i, emb_cpu in enumerate(embeds_list):
            ctx = emb_cpu.unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)
            t_len = ctx.shape[1]
            rope = dit.rope(H_lat, W_lat, t_len, torch.device("cuda")).to(torch.bfloat16)
            refined = dit.text_embedder(ctx, rope[:, img_len:])

            z = z_init_base.clone()
            for s_idx in range(4):
                cap_all = (s_idx == 2)  # Step 2 (sigma=0.717 -> main synthesis pass) gets all 42 layers!
                pred, taps, a_img, a_txt = dit_forward_with_taps(
                    dit, z, timesteps[s_idx], refined, rope,
                    capture_all_layers=cap_all, tap_layers=TAP_LAYERS, capture_text=capture_text,
                )
                steps_taps[i, s_idx] = taps
                if cap_all:
                    all42_img[i] = a_img
                    if capture_text:
                        all42_txt[i] = a_txt
                dt = sigmas[s_idx + 1] - sigmas[s_idx]
                z = z + dt * pred

            # Zero-text pure visual control: take denoised clean latent z (sigma=0), add FRESH
            # independent noise seed2 to sigma=0.45, and run DiT with EMPTY prompt ""!
            if i in zt_set:
                z_clean = z
                sigma_zt = 0.45
                z_noised = (1.0 - sigma_zt) * z_clean + sigma_zt * z_init_seed2
                _, _, zt_a, _ = dit_forward_with_taps(
                    dit, z_noised, sigma_zt * 1000.0, empty_refined, empty_rope,
                    capture_all_layers=True, tap_layers=TAP_LAYERS, capture_text=False,
                )
                zt_all42[zt_set[i]] = zt_a

            # Seed-2 invariance check: full 4-step pass from completely different Gaussian noise
            if i in s2_set:
                z2 = z_init_seed2.clone()
                for s_idx in range(4):
                    pred2, taps2, _, _ = dit_forward_with_taps(
                        dit, z2, timesteps[s_idx], refined, rope,
                        capture_all_layers=False, tap_layers=TAP_LAYERS, capture_text=False,
                    )
                    if s_idx == 2:
                        s2_taps[s2_set[i]] = taps2
                    dt = sigmas[s_idx + 1] - sigmas[s_idx]
                    z2 = z2 + dt * pred2

            if (i + 1) % 100 == 0 or (i + 1) == N:
                rate = (i + 1) / max(time.time() - t_start, 1e-3)
                log(f"  [{variant} | {tag}] {i + 1}/{N} ({rate:.1f} concepts/s)")

        return steps_taps, all42_img, all42_txt, np.array(zt_idx, dtype=np.int32), zt_all42, np.array(s2_idx, dtype=np.int32), s2_taps

    sel_vis = [vis_embeds[i] for i in vis_indices] if vis_indices is not None else vis_embeds
    vis_steps, vis_all42, vis_txt42, zt_idx, zt_all42, s2_idx, s2_taps = run_bank(
        sel_vis, "visual", capture_text=(variant == "moss-v12-dmd"),
        do_zero_text=run_zero_text_ctrl, do_seed2=run_seed_ctrl,
    )

    out_dict: dict[str, np.ndarray] = {
        "tap_layers": np.array(TAP_LAYERS, dtype=np.int32),
        "vis_steps": vis_steps,
        "vis_all42": vis_all42,
    }
    if vis_txt42 is not None:
        out_dict["vis_txt42"] = vis_txt42
    if zt_all42 is not None:
        out_dict["zt_idx"] = zt_idx
        out_dict["zt_all42"] = zt_all42
    if s2_taps is not None:
        out_dict["s2_idx"] = s2_idx
        out_dict["s2_taps"] = s2_taps

    if extract_fhk:
        fhk_steps, fhk_all42, fhk_txt42, fzt_idx, fzt_all42, _, _ = run_bank(
            fhk_embeds, "fhk1k", capture_text=(variant == "moss-v12-dmd"),
            do_zero_text=run_zero_text_ctrl, do_seed2=False,
        )
        out_dict["fhk_steps"] = fhk_steps
        out_dict["fhk_all42"] = fhk_all42
        if fhk_txt42 is not None:
            out_dict["fhk_txt42"] = fhk_txt42
        if fzt_all42 is not None:
            out_dict["fhk_zt_idx"] = fzt_idx
            out_dict["fhk_zt_all42"] = fzt_all42

    del dit
    gc.collect()
    torch.cuda.empty_cache()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    np.savez(tmp, **out_dict)
    tmp.replace(cache_path)
    log(f"Stage 2 saved -> {cache_path} ({cache_path.stat().st_size / (1024**2):.1f} MiB)")
    return out_dict


# ---------------------------------------------------------------------------
# Stage 3: Export XBRN v1 Packs & Run Quantitative Diagnostics
# ---------------------------------------------------------------------------

def export_xbrn_pack(
    out_path: Path,
    concepts: list[dict],
    Z_manifold: np.ndarray,           # [C_full, K_DIM] target manifold coordinates
    H_taps_steps: np.ndarray,         # [N_fit, S_fit, nTaps, H] (stacked across denoising steps)
    fit_indices: np.ndarray,          # [N_fit] indices into Z_manifold
    tap_layers: list[int],
    fam_tag: str,
    mode_str: str,
    log,
) -> list[float]:
    """Fit exact per-layer Plato's Key W_PK[d] across denoising steps and write XBRN v1 pack."""
    C = len(concepts)
    assert Z_manifold.shape[0] == C
    U_bank64 = centered_unit(Z_manifold[:, :K_DIM]).astype(np.float32)

    # Global whitened 360-degree spherical continent coordinates
    mu_g = Z_manifold[:, :3].mean(axis=0, keepdims=True)
    sd_g = np.maximum(Z_manifold[:, :3].std(axis=0, keepdims=True), 1e-6)
    U_glob = unit_rows((Z_manifold[:, :3] - mu_g) / sd_g)
    lon_g, lat_g = vecs_to_lonlat(U_glob)

    # Chunked canopy density topography
    top_k = min(25, max(1, C - 1))
    top_sim = np.empty((C,), dtype=np.float64)
    for a in range(0, C, 1000):
        b = min(C, a + 1000)
        S_blk = U_bank64[a:b] @ U_bank64.T
        for r in range(b - a):
            S_blk[r, a + r] = -2.0
        top_sim[a:b] = np.partition(S_blk, -top_k, axis=1)[:, -top_k:].mean(axis=1)
    canopy_h = ((top_sim - top_sim.min()) / (top_sim.max() - top_sim.min() + 1e-8)).astype(np.float32)

    # 20-domain continent centroids & colors
    dom_palette = [
        "#38bdf8", "#a78bfa", "#fb7185", "#fbbf24", "#34d399",
        "#22d3ee", "#f472b6", "#fb923c", "#60a5fa", "#c084fc",
        "#f87171", "#facc15", "#4ade80", "#2dd4bf", "#818cf8",
        "#e879f9", "#fda4af", "#fde047", "#67e8f9", "#86efac",
    ]
    dom_order, dom_colors, dom_seen = [], [], {}
    for c in concepts:
        dname = c["domain"]
        if dname not in dom_seen:
            di = len(dom_order)
            dom_seen[dname] = di
            dom_order.append(dname)
            dom_colors.append(c.get("color", dom_palette[di % len(dom_palette)]))
    dom_idx_arr = np.array([dom_seen[c["domain"]] for c in concepts], dtype=np.int32)
    dom_centers = []
    for di, dname in enumerate(dom_order):
        idx = np.where(dom_idx_arr == di)[0]
        u_mean = unit_rows(U_glob[idx].mean(axis=0, keepdims=True))
        lo_c, la_c = vecs_to_lonlat(u_mean)
        dom_centers.append({
            "n": dname[:32],
            "c": dom_colors[di],
            "lon": round(float(lo_c[0]), 4),
            "lat": round(float(la_c[0]), 4),
        })

    # Fit per-layer Plato's Key across steps 1, 2, 3 (coarse -> synthesis -> polish) so live
    # denoising steps all project seamlessly into the same 64-D Autobrane coordinate system!
    N_fit, n_steps, num_taps, hidden_dim = H_taps_steps.shape
    use_steps = [1, 2, 3] if n_steps >= 4 else list(range(n_steps))
    Z_fit_one = Z_manifold[fit_indices]
    U_fit_one = U_bank64[fit_indices].astype(np.float64)
    Z_fit_tiled = np.concatenate([Z_fit_one for _ in use_steps], axis=0)

    mu_x_all = np.zeros((num_taps, hidden_dim), dtype=np.float32)
    w_pk_all = np.zeros((num_taps, hidden_dim, K_DIM), dtype=np.float32)
    mu_t_all = np.zeros((num_taps, K_DIM), dtype=np.float32)
    probe_cos = np.zeros((num_taps,), dtype=np.float32)

    for d in range(num_taps):
        H_stack = np.concatenate([H_taps_steps[:, s, d, :].astype(np.float64) for s in use_steps], axis=0)
        mu_x, W_pk, mu_t = fit_platos_key_linear(H_stack, Z_fit_tiled, k_dim=K_DIM)
        # When fitting on an anchor subset (N_fit < C), zero out the subset-vs-full mean offset
        # so live projections onto centered_unit(Z_manifold) aren't biased toward anchor prompt style!
        if N_fit < C:
            mu_t = np.zeros_like(mu_t)
        # Evaluate alignment cosine on primary synthesis step (step 2)
        H_eval = H_taps_steps[:, min(2, n_steps - 1), d, :].astype(np.float64)
        Z_hat = centered_unit(((unit_rows(H_eval) - mu_x) @ W_pk) + mu_t)
        cos_val = float(np.mean(np.sum(Z_hat * U_fit_one, axis=1)))
        mu_x_all[d] = mu_x.astype(np.float32)
        w_pk_all[d] = W_pk.astype(np.float32)
        mu_t_all[d] = mu_t.astype(np.float32)
        probe_cos[d] = cos_val

    tap_labels = [f"L{l}/42" for l in tap_layers]
    c_meta = [
        {
            "n": c["name"].split(":")[0][:32],
            "fn": c["name"][:74],
            "d": c["domain"][:24],
            "x": 1 if c.get("source_kind") == "xeno" else 0,
        }
        for c in concepts
    ]
    meta_bytes = json.dumps(
        {
            "fam_tag": fam_tag,
            "mode": mode_str,
            "tap_labels": tap_labels,
            "domains": dom_centers,
            "concepts": c_meta,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.bin")
    hdr = struct.pack("<4sIIIIIII", b"XBRN", 1, C, K_DIM, num_taps, hidden_dim, 1, len(meta_bytes))
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(np.array(tap_layers, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(probe_cos, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lon_g, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lat_g, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(canopy_h, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(U_bank64, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu_x_all, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(w_pk_all, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu_t_all, dtype=np.float32).tobytes())
        f.write(meta_bytes)
    tmp.replace(out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    log(f"  Exported {out_path.name} ({sz_mb:.2f} MiB) | probe_cos={[round(float(x), 3) for x in probe_cos]}")
    return [float(x) for x in probe_cos]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & analyze MOSS-Image Autobrane & FHK-10K Xenobrane")
    ap.add_argument("--skip-sft-base", action="store_true", help="Skip un-distilled base SFT diff pass")
    args = ap.parse_args()

    t0 = time.time()
    log = log_fn(t0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    vis_bank = json.loads(VISUAL_BANK_JSON.read_text(encoding="utf-8"))
    vis_concepts = vis_bank["concepts"]
    vis_prompts = [c["prompt"] for c in vis_concepts]
    vis_labels = np.array([c["domain_idx"] for c in vis_concepts], dtype=np.int32)

    fhk_bank = json.loads(FHK_10K_JSON.read_text(encoding="utf-8"))
    fhk_concepts_10k = fhk_bank["concepts"]
    fhk_anchors = fhk_concepts_10k[:1000]  # Verified 50/domain x 20 domains
    fhk_prompts = [c["prompt"] for c in fhk_anchors]
    fhk_labels = np.array([c["domain_idx"] for c in fhk_anchors], dtype=np.int32)

    atlas_fhk = np.load(str(FHK_10K_ATLAS), allow_pickle=True)
    Z_xeno_10k = (atlas_fhk["Z_xenobrane"] if "Z_xenobrane" in atlas_fhk else atlas_fhk["Z_xeno"]).astype(np.float64)
    # Zero-center Z_xeno_10k to match centered_unit(Z_xeno_10k) so live Plato's Key mu_t has ~0 bias!
    Z_xeno_10k = Z_xeno_10k[:, :K_DIM] - Z_xeno_10k[:, :K_DIM].mean(axis=0, keepdims=True)
    Z_xeno_1k = Z_xeno_10k[:1000, :K_DIM]
    fam_str = " · ".join(str(x) for x in atlas_fhk["family_names"].tolist()) if "family_names" in atlas_fhk else "6-Family FHK-10K"

    log(f"Loaded {len(vis_concepts)} visual concepts & {len(fhk_concepts_10k)} FHK-10K concepts ({fam_str})")

    # Stage 1: Qwen3.5-9B encodings
    qwen_cache = run_stage1_qwen35(vis_prompts, fhk_prompts, OUT_DIR / "cache_qwen35_embeds.pt", log)

    # Stage 2A: moss-v12-dmd (active Qwedit model, full 42L + Zero-Text Control + Seed-2 check)
    dmd_data = extract_dit_variant(
        "moss-v12-dmd",
        qwen_cache["vis_embeds"],
        qwen_cache["fhk_embeds"],
        qwen_cache["empty_embed"],
        OUT_DIR / "cache_dit_moss_v12_dmd.npz",
        log,
        extract_fhk=True,
        run_zero_text_ctrl=True,
        run_seed_ctrl=True,
    )

    # Stage 2B: moss-sft-4step (4-step LoRA model)
    sft4_data = extract_dit_variant(
        "moss-sft-4step",
        qwen_cache["vis_embeds"],
        qwen_cache["fhk_embeds"],
        qwen_cache["empty_embed"],
        OUT_DIR / "cache_dit_moss_sft_4step.npz",
        log,
        extract_fhk=True,
        run_zero_text_ctrl=False,
        run_seed_ctrl=False,
    )

    # Stage 2C: moss-sft-base (un-distilled base SFT on 400 stratified visual concepts = 20/domain)
    sft_base_idx = []
    for d_i in range(20):
        sft_base_idx.extend(range(d_i * 50, d_i * 50 + 20))
    base_data = None
    if not args.skip_sft_base:
        base_data = extract_dit_variant(
            "moss-sft-base",
            qwen_cache["vis_embeds"],
            qwen_cache["fhk_embeds"],
            qwen_cache["empty_embed"],
            OUT_DIR / "cache_dit_moss_sft_base_400.npz",
            log,
            extract_fhk=False,
            vis_indices=sft_base_idx,
            run_zero_text_ctrl=False,
            run_seed_ctrl=False,
        )

    # -----------------------------------------------------------------------
    # Stage 3: Comprehensive 42-Layer Geometric Diagnostics
    # -----------------------------------------------------------------------
    log("Stage 3: Computing 42-layer MOSS Autobrane & Cross-Modal Xenobrane geometry metrics...")
    vis_all42_dmd = dmd_data["vis_all42"].astype(np.float64)    # [1000, 42, 3072]
    fhk_all42_dmd = dmd_data["fhk_all42"].astype(np.float64)    # [1000, 42, 3072]
    vis_txt42_dmd = dmd_data["vis_txt42"].astype(np.float64)    # [1000, 42, 3072]
    fhk_txt42_dmd = dmd_data["fhk_txt42"].astype(np.float64)    # [1000, 42, 3072]

    qwen_vis = qwen_cache["vis_qwen_pooled"].astype(np.float64)
    qwen_fhk = qwen_cache["fhk_qwen_pooled"].astype(np.float64)

    qwen_fhk_mknn = mutual_knn(qwen_fhk, Z_xeno_1k, k=25)
    qwen_fhk_cka = linear_cka(centered_unit(qwen_fhk), centered_unit(Z_xeno_1k))
    qwen_vis_purity = domain_knn_purity(qwen_vis, vis_labels, k=25)
    log(f"  Qwen3.5-9B baseline: Visual 25-NN purity={qwen_vis_purity:.4f} | FHK-1K Mutual 25-NN={qwen_fhk_mknn:.4f}, CKA={qwen_fhk_cka:.4f}")

    layer_sweep = []
    best_vis_layer = 0
    best_vis_purity = -1.0
    best_fhk_layer = 0
    best_fhk_mknn = -1.0

    for l in range(42):
        H_v = vis_all42_dmd[:, l, :]
        H_f = fhk_all42_dmd[:, l, :]
        v_pur = domain_knn_purity(H_v, vis_labels, k=25)
        v_rank = rankme_effective_rank(H_v)
        f_mknn = mutual_knn(H_f, Z_xeno_1k, k=25)
        f_cka = linear_cka(centered_unit(H_f), centered_unit(Z_xeno_1k))
        f_pur = domain_knn_purity(H_f, fhk_labels, k=25)
        img_vs_qwen = mutual_knn(H_v, qwen_vis, k=25)
        img_vs_txt = mutual_knn(H_v, vis_txt42_dmd[:, l, :], k=25)
        layer_sweep.append({
            "layer": l,
            "vis_25nn_purity": round(v_pur, 4),
            "vis_rankme": round(v_rank, 2),
            "fhk_mutual_25nn": round(f_mknn, 4),
            "fhk_linear_cka": round(f_cka, 4),
            "fhk_25nn_purity": round(f_pur, 4),
            "img_vs_qwen35_mknn": round(img_vs_qwen, 4),
            "img_vs_dit_text_mknn": round(img_vs_txt, 4),
        })
        if v_pur > best_vis_purity:
            best_vis_purity = v_pur
            best_vis_layer = l
        if f_mknn > best_fhk_mknn:
            best_fhk_mknn = f_mknn
            best_fhk_layer = l

    log(f"  MOSS-v12-DMD Visual 25-NN Purity PEAK: L{best_vis_layer}/42 = {best_vis_purity:.4f} (random chance = 0.0500, {best_vis_purity/0.05:.1f}x chance)")
    log(f"  MOSS-v12-DMD Cross-Modal FHK-1K Mutual 25-NN PEAK: L{best_fhk_layer}/42 = {best_fhk_mknn:.4f} (CKA = {layer_sweep[best_fhk_layer]['fhk_linear_cka']:.4f}, random = 0.0250)")

    # Zero-Text Pure Visual Control (empty prompt "", noised clean latent sigma=0.45)
    zt_idx = dmd_data["zt_idx"]
    zt_all42 = dmd_data["zt_all42"].astype(np.float64)
    zt_labels = vis_labels[zt_idx]
    zt_sweep = []
    best_zt_layer, best_zt_pur = 0, -1.0
    for l in range(42):
        pur = domain_knn_purity(zt_all42[:, l, :], zt_labels, k=9)  # 10/domain -> max 9 same-domain
        vs_cond = mutual_knn(zt_all42[:, l, :], vis_all42_dmd[zt_idx, l, :], k=15)
        zt_sweep.append({"layer": l, "zero_text_9nn_purity": round(pur, 4), "vs_text_cond_15nn": round(vs_cond, 4)})
        if pur > best_zt_pur:
            best_zt_pur = pur
            best_zt_layer = l
    log(f"  Zero-Text Pure Visual Control (empty prompt ''): PEAK L{best_zt_layer}/42 purity={best_zt_pur:.4f} (chance=0.045, {best_zt_pur/0.045:.1f}x!) | vs text-cond 15-NN={zt_sweep[best_zt_layer]['vs_text_cond_15nn']:.4f}")

    # Zero-Text Pure Visual Cross-Modal FHK check
    fzt_idx = dmd_data["fhk_zt_idx"]
    fzt_all42 = dmd_data["fhk_zt_all42"].astype(np.float64)
    fzt_best_mknn = max(mutual_knn(fzt_all42[:, l, :], Z_xeno_1k[fzt_idx], k=15) for l in range(42))
    fzt_best_cka = max(linear_cka(centered_unit(fzt_all42[:, l, :]), centered_unit(Z_xeno_1k[fzt_idx])) for l in range(42))
    log(f"  Zero-Text Pure Visual vs 6-Family Text LLM Xenobrane (FHK 200): peak 15-NN={fzt_best_mknn:.4f} (chance=0.075), CKA={fzt_best_cka:.4f}")

    # Seed-2 invariance check across the 8 tapped layers
    s2_idx = dmd_data["s2_idx"]
    s2_taps = dmd_data["s2_taps"].astype(np.float64)
    s1_taps = dmd_data["vis_steps"][s2_idx, 2, :, :].astype(np.float64)
    seed_invariance = {}
    for d_i, l in enumerate(TAP_LAYERS):
        cka_s = linear_cka(centered_unit(s1_taps[:, d_i, :]), centered_unit(s2_taps[:, d_i, :]))
        mknn_s = mutual_knn(s1_taps[:, d_i, :], s2_taps[:, d_i, :], k=15)
        seed_invariance[f"L{l}"] = {"seed1_vs_seed2_cka": round(cka_s, 4), "seed1_vs_seed2_15nn": round(mknn_s, 4)}
    log(f"  Seed-1 vs Seed-2 Invariance at L22: CKA={seed_invariance['L22']['seed1_vs_seed2_cka']:.4f}, Mutual 15-NN={seed_invariance['L22']['seed1_vs_seed2_15nn']:.4f}")

    # Per-step Diffusion Progressive Greebling metrics across Steps 0 -> 3 at L22 (tap index 4)
    step_greebling = []
    d_l22 = TAP_LAYERS.index(22)
    for s_idx in range(4):
        Hs = dmd_data["vis_steps"][:, s_idx, d_l22, :].astype(np.float64)
        Hf = dmd_data["fhk_steps"][:, s_idx, d_l22, :].astype(np.float64)
        step_greebling.append({
            "step": s_idx,
            "vis_25nn_purity": round(domain_knn_purity(Hs, vis_labels, k=25), 4),
            "vis_rankme": round(rankme_effective_rank(Hs), 2),
            "fhk_mutual_25nn": round(mutual_knn(Hf, Z_xeno_1k, k=25), 4),
            "fhk_linear_cka": round(linear_cka(centered_unit(Hf), centered_unit(Z_xeno_1k)), 4),
        })
    log("  Diffusion Progressive Greebling at L22 (Step 0 -> 3): " +
        " -> ".join(f"S{r['step']}(pur={r['vis_25nn_purity']:.3f},rk={r['vis_rankme']:.1f})" for r in step_greebling))

    # Per-Domain FHK-1K Cross-Modal Alignment (Visual/Concrete vs Abstract Domains!)
    fhk_best_H = fhk_all42_dmd[:, best_fhk_layer, :]
    mu_f, W_f, mt_f = fit_platos_key_linear(fhk_best_H, Z_xeno_1k, k_dim=K_DIM)
    Z_hat_f = centered_unit(((unit_rows(fhk_best_H) - mu_f) @ W_f) + mt_f)
    U_xeno_1k = centered_unit(Z_xeno_1k)
    per_concept_cos = np.sum(Z_hat_f * U_xeno_1k, axis=1)
    fhk_dom_scores = []
    for d_i in range(20):
        idx_d = np.where(fhk_labels == d_i)[0]
        d_name = fhk_anchors[int(idx_d[0])]["domain"]
        fhk_dom_scores.append({
            "domain": d_name,
            "mean_cos": round(float(per_concept_cos[idx_d].mean()), 4),
        })
    fhk_dom_scores.sort(key=lambda r: r["mean_cos"], reverse=True)
    log("  Top-3 Cross-Modal FHK Domains: " + ", ".join(f"{r['domain']} ({r['mean_cos']:.3f})" for r in fhk_dom_scores[:3]))
    log("  Bottom-3 Cross-Modal FHK Domains: " + ", ".join(f"{r['domain']} ({r['mean_cos']:.3f})" for r in fhk_dom_scores[-3:]))

    # Distillation Diff: SFT-Base vs DMD-v12 vs SFT-4step-LoRA at L22
    distill_diff = {}
    vis_sft4_l22 = sft4_data["vis_all42"][:, 22, :].astype(np.float64)
    vis_dmd_l22 = vis_all42_dmd[:, 22, :]
    distill_diff["dmd_vs_sft4_1k_mknn"] = round(mutual_knn(vis_dmd_l22, vis_sft4_l22, k=25), 4)
    distill_diff["dmd_vs_sft4_1k_cka"] = round(linear_cka(centered_unit(vis_dmd_l22), centered_unit(vis_sft4_l22)), 4)
    distill_diff["sft4_vis_25nn_purity_L22"] = round(domain_knn_purity(vis_sft4_l22, vis_labels, k=25), 4)
    distill_diff["sft4_fhk_mutual_25nn_L22"] = round(mutual_knn(sft4_data["fhk_all42"][:, 22, :].astype(np.float64), Z_xeno_1k, k=25), 4)
    if base_data is not None:
        b_idx = np.array(sft_base_idx, dtype=np.int32)
        H_base_l22 = base_data["vis_all42"][:, 22, :].astype(np.float64)
        H_dmd_sub = vis_dmd_l22[b_idx]
        H_sft4_sub = vis_sft4_l22[b_idx]
        distill_diff["base_vs_dmd_400_cka"] = round(linear_cka(centered_unit(H_base_l22), centered_unit(H_dmd_sub)), 4)
        distill_diff["base_vs_dmd_400_mknn"] = round(mutual_knn(H_base_l22, H_dmd_sub, k=20), 4)
        distill_diff["base_vs_sft4_400_cka"] = round(linear_cka(centered_unit(H_base_l22), centered_unit(H_sft4_sub)), 4)
        distill_diff["base_vs_sft4_400_mknn"] = round(mutual_knn(H_base_l22, H_sft4_sub, k=20), 4)
        # Domain-by-domain drift from un-distilled Base SFT -> DMD v12
        Z_base = pca_manifold_64(H_base_l22, k_dim=K_DIM)
        mu_b, W_b, mt_b = fit_platos_key_linear(H_dmd_sub, Z_base, k_dim=K_DIM)
        Z_dmd_al = centered_unit(((unit_rows(H_dmd_sub) - mu_b) @ W_b) + mt_b)
        U_base = centered_unit(Z_base)
        cos_bd = np.sum(Z_dmd_al * U_base, axis=1)
        sub_labels = vis_labels[b_idx]
        dom_drift = []
        for d_i in range(20):
            m = (sub_labels == d_i)
            dom_drift.append({
                "domain": vis_concepts[d_i * 50]["domain"],
                "base_to_dmd_cos": round(float(cos_bd[m].mean()), 4),
            })
        dom_drift.sort(key=lambda r: r["base_to_dmd_cos"])
        distill_diff["most_shifted_domains_base_to_dmd"] = dom_drift[:5]
        distill_diff["most_preserved_domains_base_to_dmd"] = dom_drift[-5:][::-1]
        log(f"  Distillation Diff (L22, 400 visual): Base vs DMD CKA={distill_diff['base_vs_dmd_400_cka']:.4f} (20-NN={distill_diff['base_vs_dmd_400_mknn']:.4f}) | Base vs 4-step LoRA CKA={distill_diff['base_vs_sft4_400_cka']:.4f} (20-NN={distill_diff['base_vs_sft4_400_mknn']:.4f})")

    # -----------------------------------------------------------------------
    # Build MOSS's Own Native Visual Autobrane Manifold (Z_auto_vis64)
    # Use a clean mid-layer core average around MOSS's empirical peak (L18..L24)
    # so the planet coordinates are rock-solid, smooth, and 100% intrinsic to MOSS!
    # -----------------------------------------------------------------------
    core_layers = list(range(max(0, best_vis_layer - 3), min(42, best_vis_layer + 4)))
    H_core_vis = np.mean([centered_unit(vis_all42_dmd[:, l, :]) for l in core_layers], axis=0)
    Z_auto_vis = pca_manifold_64(H_core_vis, k_dim=K_DIM)

    # Save visual atlas NPZ for reproducibility / future live refitting
    np.savez(
        OUT_DIR / "moss_visual_1000_autobrane_atlas.npz",
        Z_autobrane=Z_auto_vis.astype(np.float32),
        core_layers=np.array(core_layers, dtype=np.int32),
        best_vis_layer=np.array(best_vis_layer, dtype=np.int32),
        tap_layers=np.array(TAP_LAYERS, dtype=np.int32),
    )

    log("Exporting 4 production XBRN v1 packs...")
    fit_idx_1k = np.arange(1000, dtype=np.int32)
    pcos_dmd_vis = export_xbrn_pack(
        OUT_DIR / "moss-v12-dmd-visual-autobrane.bin",
        vis_concepts,
        Z_auto_vis,
        dmd_data["vis_steps"],
        fit_idx_1k,
        TAP_LAYERS,
        fam_tag=f"MOSS-v12-DMD Native Visual Autobrane (Core L{core_layers[0]}-L{core_layers[-1]}, 20 Visual Domains)",
        mode_str="MOSS-v12-DMD Visual Autobrane (1,000 visual concepts, 8-layer DiT stack)",
        log=log,
    )
    pcos_dmd_fhk = export_xbrn_pack(
        OUT_DIR / "moss-v12-dmd-fhk-10k-xenobrane.bin",
        fhk_concepts_10k,
        Z_xeno_10k[:, :K_DIM],
        dmd_data["fhk_steps"],
        fit_idx_1k,
        TAP_LAYERS,
        fam_tag=f"Cross-Modal FHK-10K Xenobrane ({fam_str})",
        mode_str="MOSS-v12-DMD -> FHK-10K Cross-Modal Plato's Key (1,000 anchors -> 10,000 concepts)",
        log=log,
    )
    pcos_sft4_vis = export_xbrn_pack(
        OUT_DIR / "moss-sft-4step-visual-autobrane.bin",
        vis_concepts,
        Z_auto_vis,
        sft4_data["vis_steps"],
        fit_idx_1k,
        TAP_LAYERS,
        fam_tag=f"MOSS-SFT-4Step Native Visual Autobrane (Shared Visual Planet, 20 Visual Domains)",
        mode_str="MOSS-SFT-4Step Visual Autobrane (1,000 visual concepts, 8-layer DiT stack)",
        log=log,
    )
    pcos_sft4_fhk = export_xbrn_pack(
        OUT_DIR / "moss-sft-4step-fhk-10k-xenobrane.bin",
        fhk_concepts_10k,
        Z_xeno_10k[:, :K_DIM],
        sft4_data["fhk_steps"],
        fit_idx_1k,
        TAP_LAYERS,
        fam_tag=f"Cross-Modal FHK-10K Xenobrane ({fam_str})",
        mode_str="MOSS-SFT-4Step -> FHK-10K Cross-Modal Plato's Key (1,000 anchors -> 10,000 concepts)",
        log=log,
    )

    metrics = {
        "tap_layers": TAP_LAYERS,
        "core_layers": core_layers,
        "best_vis_layer": best_vis_layer,
        "best_vis_25nn_purity": round(best_vis_purity, 4),
        "best_fhk_layer": best_fhk_layer,
        "best_fhk_mutual_25nn": round(best_fhk_mknn, 4),
        "best_fhk_linear_cka": layer_sweep[best_fhk_layer]["fhk_linear_cka"],
        "qwen35_baseline": {
            "vis_25nn_purity": round(qwen_vis_purity, 4),
            "fhk_mutual_25nn": round(qwen_fhk_mknn, 4),
            "fhk_linear_cka": round(qwen_fhk_cka, 4),
        },
        "zero_text_pure_visual_control": {
            "best_layer": best_zt_layer,
            "best_9nn_purity": round(best_zt_pur, 4),
            "vs_text_cond_15nn_at_best": zt_sweep[best_zt_layer]["vs_text_cond_15nn"],
            "fhk_200_best_15nn": round(fzt_best_mknn, 4),
            "fhk_200_best_cka": round(fzt_best_cka, 4),
            "layer_sweep": zt_sweep,
        },
        "seed_invariance": seed_invariance,
        "step_greebling_L22": step_greebling,
        "fhk_domain_alignment": fhk_dom_scores,
        "distillation_diff": distill_diff,
        "layer_sweep_42": layer_sweep,
        "pack_probe_cos": {
            "moss-v12-dmd-visual-autobrane": [round(x, 4) for x in pcos_dmd_vis],
            "moss-v12-dmd-fhk-10k-xenobrane": [round(x, 4) for x in pcos_dmd_fhk],
            "moss-sft-4step-visual-autobrane": [round(x, 4) for x in pcos_sft4_vis],
            "moss-sft-4step-fhk-10k-xenobrane": [round(x, 4) for x in pcos_sft4_fhk],
        },
    }
    metrics_path = OUT_DIR / "moss_autobrane_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"ALL DONE -> metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
