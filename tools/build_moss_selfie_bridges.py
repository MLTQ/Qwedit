#!/usr/bin/env python3
"""Build Cross-Species Plato's Key Text SelfIE Bridges (XBRG v1) from MOSS-Image -> sibling LLMs.

Maps MOSS-Image DiT L22 residual activations [3072] into the calibrated SelfIE injection basis
of local sibling LLMs so hovering any peak on MOSS's 3D Autobrane can ask a companion LLM
("Neuralese" Cross-Species SelfIE via POST /v1/xenobrane/decode_peak) what MOSS is thinking
in plain English (~150 ms):

  - bridge_moss_to_lechaton.bin  (NemoChonk-95B,  H=3072, B19 -> inject_block=8,  http://127.0.0.1:8007)
  - bridge_moss_to_qwunner.bin   (Qwen4-35B-A3B,  H=2048, L8  -> inject_block=1,  http://127.0.0.1:8004)
  - bridge_moss_to_mask.bin      (Muse-Glimmer-1.5, H=6656, L18 -> inject_block=10, http://127.0.0.1:8008)

Binary format XBRG v1:
  Header (32 bytes, little-endian <4sIIIIIII):
    magic="XBRG", version=1, srcDim=3072, dstDim, rank, injectBlock, srcLayer=22, metaBytes
  Payload (all float32 C-contiguous):
    muSrc[srcDim]
    U_left[srcDim * rank]
    V_right[rank * dstDim]
    muDst[dstDim]
    utf8 metaJson[metaBytes]

Runtime projection (C++ <0.2 ms):
  x  = unit(h_src) - muSrc
  t  = x @ U_left           # [rank]
  y  = muDst + t @ V_right  # [dstDim]
  h_dst = unit(y)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes

REPO_ROOT = Path(__file__).resolve().parent.parent
XENO_CACHE = Path(os.environ.get("XENOBRANE_ROOT", str(REPO_ROOT.parent / "Xenobrane"))) / "cache" / "analysis" / "platos_key"
MASK_ROOT = Path(os.environ.get("MASK_ROOT", str(REPO_ROOT.parent / "Mask")))
OUT_DIR = REPO_ROOT / "results" / "autobrane"

MOSS_CACHE = OUT_DIR / "cache_dit_moss_v12_dmd.npz"
NEMOCHONK_CACHE = XENO_CACHE / "cache_nemochonk_fhk_10000.npz"
QWEN4_CACHE = XENO_CACHE / "cache_qwen4_fhk_10000.npz"
MASK_PACK = MASK_ROOT / "results" / "xenobrane" / "muse-glimmer-1-5-fhk-10k-xenobrane.bin"


def unit_rows(H: np.ndarray) -> np.ndarray:
    X = H.astype(np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def fit_ridge_raw(
    H_src: np.ndarray,
    H_dst: np.ndarray,
    lam: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fast O(N^3) dual Ridge fit (Xc -> Yc) with variance-preserving norm calibration."""
    X = unit_rows(H_src)
    Y = unit_rows(H_dst)
    mu_src = X.mean(axis=0)
    mu_dst = Y.mean(axis=0)
    Xc = X - mu_src[None, :]
    Yc = Y - mu_dst[None, :]

    N = Xc.shape[0]
    G = Xc @ Xc.T + lam * np.eye(N, dtype=np.float64)
    A = np.linalg.solve(G, Yc)          # [N, dstDim]
    W = Xc.T @ A                        # [srcDim, dstDim]

    Y_hat_c = Xc @ W
    true_rms = float(np.sqrt(np.mean(np.sum(Yc ** 2, axis=1))))
    pred_rms = float(np.sqrt(np.mean(np.sum(Y_hat_c ** 2, axis=1))))
    gain = float(np.clip(true_rms / max(pred_rms, 1e-8), 0.5, 3.0))
    return mu_src, W * gain, mu_dst, gain


def fit_ridge_factored(
    H_src: np.ndarray,
    H_dst: np.ndarray,
    rank: int = 256,
    lam: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit Ridge map (Xc -> Yc) and factor into low-rank U_left [srcDim, r], V_right [r, dstDim]."""
    mu_src, W_cal, mu_dst, gain = fit_ridge_raw(H_src, H_dst, lam=lam)
    # Fast randomized/Gram-based top-r SVD: W_cal^T W_cal or W_cal W_cal^T via eigh is 5x faster than full svd
    src_dim, dst_dim = W_cal.shape
    if src_dim <= dst_dim:
        evals, U = np.linalg.eigh(W_cal @ W_cal.T)
        r = min(rank, src_dim)
        s = np.sqrt(np.maximum(evals[-r:][::-1], 0.0))
        U_r = U[:, -r:][:, ::-1]
        Vt_r = (U_r.T @ W_cal) / np.maximum(s[:, None], 1e-12)
    else:
        evals, V = np.linalg.eigh(W_cal.T @ W_cal)
        r = min(rank, dst_dim)
        s = np.sqrt(np.maximum(evals[-r:][::-1], 0.0))
        V_r = V[:, -r:][:, ::-1]
        U_r = (W_cal @ V_r) / np.maximum(s[None, :], 1e-12)
        Vt_r = V_r.T
    sq = np.sqrt(s)
    U_left = U_r * sq[None, :]
    V_right = sq[:, None] * Vt_r
    return mu_src, U_left, V_right, mu_dst, gain


def evaluate_bridge_cv(
    H_src: np.ndarray,
    H_dst: np.ndarray,
    rank: int = 256,
    lam_grid: tuple[float, ...] = (1.0, 3.0, 10.0, 25.0, 60.0),
    n_folds: int = 5,
) -> dict:
    """5-fold CV over ridge lambda measuring held-out cosine, centered cosine, and top-1/top-5 retrieval."""
    (void_rank := rank)
    N = len(H_src)
    perm = np.arange(N)
    rng = np.random.default_rng(42)
    rng.shuffle(perm)
    folds = np.array_split(perm, n_folds)

    X_all = unit_rows(H_src)
    Y_all = unit_rows(H_dst)
    best = None
    for lam in lam_grid:
        cos_full_list, cos_ctr_list, top1_list, top5_list = [], [], [], []
        for f_idx in range(n_folds):
            va = folds[f_idx]
            tr = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            mu_s, W_cal, mu_d, _ = fit_ridge_raw(H_src[tr], H_dst[tr], lam=lam)

            X_va = X_all[va]
            Y_va = Y_all[va]
            Yc_va = Y_va - mu_d[None, :]
            Yc_hat = (X_va - mu_s[None, :]) @ W_cal
            Y_hat = unit_rows(mu_d[None, :] + Yc_hat)

            cos_full = float(np.mean(np.sum(Y_hat * Y_va, axis=1)))
            cos_ctr = float(np.mean(np.sum(unit_rows(Yc_hat) * unit_rows(Yc_va), axis=1)))

            S = unit_rows(Yc_hat) @ unit_rows(Yc_va).T
            ranks = np.argsort(-S, axis=1)
            gt = np.arange(len(va))
            top1 = float(np.mean(ranks[:, 0] == gt))
            top5 = float(np.mean([gt[i] in ranks[i, :5] for i in range(len(va))]))

            cos_full_list.append(cos_full)
            cos_ctr_list.append(cos_ctr)
            top1_list.append(top1)
            top5_list.append(top5)

        rec = {
            "lambda": lam,
            "cv_cos_full": float(np.mean(cos_full_list)),
            "cv_cos_centered": float(np.mean(cos_ctr_list)),
            "cv_top1_of_200": float(np.mean(top1_list)),
            "cv_top5_of_200": float(np.mean(top5_list)),
        }
        if best is None or rec["cv_cos_centered"] > best["cv_cos_centered"]:
            best = rec
    assert best is not None
    return best


def read_xbrn_tap_operator(pack_path: Path, target_block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Read (muX, W_pk, muT, hiddenDim, actualBlock) for the tap closest to target_block from XBRN v1."""
    with open(pack_path, "rb") as f:
        hdr = f.read(32)
        magic, ver, C, K, n_taps, H, live, meta_len = struct.unpack("<4sIIIIIII", hdr)
        assert magic == b"XBRN" and ver == 1
        taps = list(struct.unpack(f"<{n_taps}i", f.read(4 * n_taps)))
        _pcos = np.frombuffer(f.read(4 * n_taps), dtype=np.float32)
        f.seek(4 * C * 3 + 4 * C * K, 1)  # skip lon, lat, canopyH, uXeno
        mu_x_all = np.frombuffer(f.read(4 * n_taps * H), dtype=np.float32).reshape(n_taps, H).copy()
        w_pk_all = np.frombuffer(f.read(4 * n_taps * H * K), dtype=np.float32).reshape(n_taps, H, K).copy()
        mu_t_all = np.frombuffer(f.read(4 * n_taps * K), dtype=np.float32).reshape(n_taps, K).copy()
    best_d = int(np.argmin([abs(t - target_block) for t in taps]))
    return mu_x_all[best_d], w_pk_all[best_d], mu_t_all[best_d], H, taps[best_d]


def write_xbrg_v1(
    out_path: Path,
    mu_src: np.ndarray,
    U_left: np.ndarray,
    V_right: np.ndarray,
    mu_dst: np.ndarray,
    inject_block: int,
    src_layer: int,
    meta: dict,
) -> None:
    src_dim, rank = U_left.shape
    rank2, dst_dim = V_right.shape
    assert rank == rank2 and mu_src.shape == (src_dim,) and mu_dst.shape == (dst_dim,)
    meta_bytes = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdr = struct.pack(
        "<4sIIIIIII",
        b"XBRG", 1, src_dim, dst_dim, rank, inject_block, src_layer, len(meta_bytes),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.bin")
    with open(tmp, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(mu_src, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(U_left, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(V_right, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu_dst, dtype=np.float32).tobytes())
        f.write(meta_bytes)
    tmp.replace(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Cross-Species MOSS -> LLM Text SelfIE bridges (XBRG v1)")
    ap.add_argument("--rank", type=int, default=256, help="Low-rank bridge factor dimension")
    args = ap.parse_args()

    t0 = time.time()
    print(f"Loading MOSS-v12-DMD FHK-1K activations from {MOSS_CACHE}...", flush=True)
    moss = np.load(MOSS_CACHE, allow_pickle=False)
    # Multi-step stack (steps 1, 2, 3) at L22 (tap index 4 in [3,9,15,21,22,27,33,39]) -> robust across denoising steps!
    tap_layers = moss["tap_layers"].tolist()
    l22_idx = tap_layers.index(22)
    H_moss_s2 = moss["fhk_steps"][:, 2, l22_idx, :].astype(np.float64)  # [1000, 3072] synthesis step
    # Stack steps 1, 2, 3 for training so bridge works cleanly across early/mid/late denoising steps
    H_moss_steps = np.concatenate(
        [moss["fhk_steps"][:, s, l22_idx, :].astype(np.float64) for s in (1, 2, 3)], axis=0
    )  # [3000, 3072]

    summary = {}

    # 1. MOSS L22 [3072] -> LeChatonFat (NemoChonk-95B B19 [3072], inject_block=8, :8007)
    if NEMOCHONK_CACHE.exists():
        nc = np.load(NEMOCHONK_CACHE, allow_pickle=False)
        nc_blocks = nc["tap_blocks"].tolist()
        b19_idx = nc_blocks.index(19) if 19 in nc_blocks else 2
        H_nc = nc["H_layers"][b19_idx, :1000, :].astype(np.float64)
        cv = evaluate_bridge_cv(H_moss_s2, H_nc, rank=args.rank)
        # Fit final bridge on stacked denoising steps (3x1000) with 3x lambda scaling
        H_nc_tiled = np.concatenate([H_nc, H_nc, H_nc], axis=0)
        mu_s, U_l, V_r, mu_d, gain = fit_ridge_factored(
            H_moss_steps, H_nc_tiled, rank=args.rank, lam=cv["lambda"] * 3.0
        )
        out_p = OUT_DIR / "bridge_moss_to_lechaton.bin"
        meta = {
            "id": "lechaton",
            "name": "LeChatonFat · NemoChonk-95B",
            "short_name": "LeChaton :8007",
            "url": "http://127.0.0.1:8007/v1/xenobrane/decode_peak",
            "health_url": "http://127.0.0.1:8007/health",
            "dst_layer": f"B{nc_blocks[b19_idx]}/40",
            "inject_block": 8,
            "patch_scale": 1.0,
            "patch_blend": 1.0,
            "style": "identity",
            "cv": cv,
            "variance_gain": round(gain, 4),
        }
        write_xbrg_v1(out_p, mu_s, U_l, V_r, mu_d, inject_block=8, src_layer=22, meta=meta)
        sz = out_p.stat().st_size / (1024 * 1024)
        print(
            f"  [LeChatonFat] -> {out_p.name} ({sz:.2f} MiB) | "
            f"CV cos_ctr={cv['cv_cos_centered']:.3f} full={cv['cv_cos_full']:.3f} "
            f"top1={cv['cv_top1_of_200']*100:.1f}% top5={cv['cv_top5_of_200']*100:.1f}% (lam={cv['lambda']}, gain={gain:.2f})",
            flush=True,
        )
        summary["lechaton"] = meta

    # 2. MOSS L22 [3072] -> Qwunner (Qwen4-35B-A3B L8 [2048], inject_block=1, :8004)
    if QWEN4_CACHE.exists():
        qw = np.load(QWEN4_CACHE, allow_pickle=False)
        qw_layers = qw["layers"].tolist()
        # Qwunner's calibrated SelfIE anchor is L8 (6/6 sub-peak separation at inject_block=1!)
        l8_idx = qw_layers.index(8) if 8 in qw_layers else 0
        H_qw = qw["H_layers"][l8_idx, :1000, :].astype(np.float64)
        cv = evaluate_bridge_cv(H_moss_s2, H_qw, rank=args.rank)
        H_qw_tiled = np.concatenate([H_qw, H_qw, H_qw], axis=0)
        mu_s, U_l, V_r, mu_d, gain = fit_ridge_factored(
            H_moss_steps, H_qw_tiled, rank=args.rank, lam=cv["lambda"] * 3.0
        )
        out_p = OUT_DIR / "bridge_moss_to_qwunner.bin"
        meta = {
            "id": "qwunner",
            "name": "Qwunner · Qwen4-35B-A3B",
            "short_name": "Qwunner :8004",
            "url": "http://127.0.0.1:8004/v1/xenobrane/decode_peak",
            "health_url": "http://127.0.0.1:8004/health",
            "dst_layer": f"L{qw_layers[l8_idx]}/40",
            "inject_block": 1,
            "patch_scale": 1.0,
            "patch_blend": 1.0,
            "style": "identity",
            "cv": cv,
            "variance_gain": round(gain, 4),
        }
        write_xbrg_v1(out_p, mu_s, U_l, V_r, mu_d, inject_block=1, src_layer=22, meta=meta)
        sz = out_p.stat().st_size / (1024 * 1024)
        print(
            f"  [Qwunner]     -> {out_p.name} ({sz:.2f} MiB) | "
            f"CV cos_ctr={cv['cv_cos_centered']:.3f} full={cv['cv_cos_full']:.3f} "
            f"top1={cv['cv_top1_of_200']*100:.1f}% top5={cv['cv_top5_of_200']*100:.1f}% (lam={cv['lambda']}, gain={gain:.2f})",
            flush=True,
        )
        summary["qwunner"] = meta

    # 3. MOSS L22 [3072] -> Mask (Muse-Glimmer-1.5 L18 [6656], inject_block=10, :8008)
    # Composed via shared 64-D FHK-10K Xenobrane: MOSS W_PK [3072->64] * Mask W_PK^+ [64->6656]!
    moss_fhk_pack = OUT_DIR / "moss-v12-dmd-fhk-10k-xenobrane.bin"
    if MASK_PACK.exists() and moss_fhk_pack.exists():
        mu_m, W_moss, _mut_m, H_m, b_m = read_xbrn_tap_operator(moss_fhk_pack, 22)
        mu_k, W_mask, mut_k, H_k, b_k = read_xbrn_tap_operator(MASK_PACK, 18)
        # Regularized pseudoinverse W_mask^+ [64, 6656] = (W_mask^T W_mask + 1e-4 I)^{-1} W_mask^T
        G = W_mask.astype(np.float64).T @ W_mask.astype(np.float64) + 1e-4 * np.eye(64)
        W_mask_pinv = np.linalg.solve(G, W_mask.astype(np.float64).T)  # [64, 6656]
        # Note: mu_t_k is absorbed into mu_dst via mu_dst = mu_k - mut_k @ W_mask_pinv
        mu_dst_mask = mu_k.astype(np.float64) - mut_k.astype(np.float64) @ W_mask_pinv
        out_p = OUT_DIR / "bridge_moss_to_mask.bin"
        meta = {
            "id": "mask",
            "name": "Mask · Muse-Glimmer-1.5",
            "short_name": "Mask :8008",
            "url": "http://127.0.0.1:8008/v1/xenobrane/decode_peak",
            "health_url": "http://127.0.0.1:8008/health",
            "dst_layer": f"L{b_k}/56 (64-D Xenobrane Bridge)",
            "inject_block": 10,
            "patch_scale": 1.0,
            "patch_blend": 1.0,
            "style": "identity",
            "rank_mode": "platos_key_64d_compose",
        }
        write_xbrg_v1(
            out_p,
            mu_m.astype(np.float64),
            W_moss.astype(np.float64),
            W_mask_pinv,
            mu_dst_mask,
            inject_block=10,
            src_layer=b_m,
            meta=meta,
        )
        sz = out_p.stat().st_size / (1024 * 1024)
        print(
            f"  [Mask]        -> {out_p.name} ({sz:.2f} MiB) | 64-D Xenobrane composition L{b_m} -> L{b_k}",
            flush=True,
        )
        summary["mask"] = meta

    (OUT_DIR / "selfie_bridges_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {len(summary)} XBRG v1 bridges exported.", flush=True)


if __name__ == "__main__":
    main()
