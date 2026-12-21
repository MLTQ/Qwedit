#!/usr/bin/env python3
"""End-to-end live verification of MOSS Autobrane inside qwedit-serve:

Tests against a live qwedit-serve instance:
  1. /health autobrane telemetry block
  2. Baseline generation (512x512, fixed seed) -> /v1/autobrane/last_run (8 taps x N steps + 16x16 L22 spatial grid)
  3. Live projection through moss-v12-dmd-visual-autobrane.bin & moss-v12-dmd-fhk-10k-xenobrane.bin
  4. Spatial Quadrant Probing (left half vs right half of a split-composition prompt!)
  5. Live 3D Concept Sculpting via /v1/autobrane/sculpt_locks (same seed, comparing pixel delta + Autobrane shift!)
  6. Live Free-Form Concept Extraction via /v1/autobrane/extract
  7. Visual SelfIE ("Render Peak") via /v1/autobrane/render_peak
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


def load_xbrn(path: Path) -> dict:
    data = path.read_bytes()
    magic, ver, C, K, nTaps, H, flags, metaBytes = struct.unpack_from("<4sIIIIIII", data, 0)
    assert magic == b"XBRN" and ver == 1, f"Bad XBRN header: {magic} v{ver}"
    off = 32
    tap_blocks = np.frombuffer(data, dtype="<i4", count=nTaps, offset=off).copy(); off += 4 * nTaps
    probe_cos = np.frombuffer(data, dtype="<f4", count=nTaps, offset=off).copy(); off += 4 * nTaps
    lon = np.frombuffer(data, dtype="<f4", count=C, offset=off).copy(); off += 4 * C
    lat = np.frombuffer(data, dtype="<f4", count=C, offset=off).copy(); off += 4 * C
    canopy = np.frombuffer(data, dtype="<f4", count=C, offset=off).copy(); off += 4 * C
    u_xeno = np.frombuffer(data, dtype="<f4", count=C * K, offset=off).reshape(C, K).copy(); off += 4 * C * K
    mu_x = np.frombuffer(data, dtype="<f4", count=nTaps * H, offset=off).reshape(nTaps, H).copy(); off += 4 * nTaps * H
    w_pk = np.frombuffer(data, dtype="<f4", count=nTaps * H * K, offset=off).reshape(nTaps, H, K).copy(); off += 4 * nTaps * H * K
    mu_t = np.frombuffer(data, dtype="<f4", count=nTaps * K, offset=off).reshape(nTaps, K).copy(); off += 4 * nTaps * K
    meta = json.loads(data[off : off + metaBytes].decode("utf-8"))
    return {
        "C": C, "K": K, "nTaps": nTaps, "H": H, "tap_blocks": tap_blocks,
        "probe_cos": probe_cos, "u_xeno": u_xeno, "mu_x": mu_x, "w_pk": w_pk, "mu_t": mu_t,
        "meta": meta,
    }


def project_z64(pack: dict, h_vec: np.ndarray, tap_idx: int) -> np.ndarray:
    h = h_vec.astype(np.float64)
    h = h / max(np.linalg.norm(h), 1e-8)
    z = (h - pack["mu_x"][tap_idx]) @ pack["w_pk"][tap_idx] + pack["mu_t"][tap_idx]
    z = z / max(np.linalg.norm(z), 1e-8)
    return z


def top_k_concepts(pack: dict, z64: np.ndarray, k: int = 5) -> list[tuple[str, str, float]]:
    sims = pack["u_xeno"] @ z64.astype(np.float32)
    idx = np.argsort(sims)[::-1][:k]
    cs = pack["meta"]["concepts"]
    return [(cs[int(i)]["n"], cs[int(i)]["d"], float(sims[int(i)])) for i in idx]


def lift_concept_dir(pack: dict, concept_idx: int, tap_idx: int) -> np.ndarray:
    """W_PK^+ contrastive lifting from 64-D concept back to 3072-D unit residual direction."""
    z = pack["u_xeno"][concept_idx].astype(np.float64)
    w = pack["w_pk"][tap_idx].astype(np.float64)  # [H, 64]
    # W_pk columns are orthonormal (V_k @ R), so W_pk^+ == W_pk.T!
    d = w @ (z - pack["mu_t"][tap_idx].astype(np.float64))
    d = d / max(np.linalg.norm(d), 1e-8)
    return d.astype(np.float32)


def http_json(url: str, body: dict | None = None, timeout: int = 180) -> dict:
    if body is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default="http://127.0.0.1:8016")
    ap.add_argument("--vis-pack", default=str(repo_root / "results/autobrane/moss-v12-dmd-visual-10k-autobrane.bin"))
    ap.add_argument("--fhk-pack", default=str(repo_root / "results/autobrane/moss-v12-dmd-fhk-10k-xenobrane.bin"))
    ap.add_argument("--out-dir", default=str(repo_root / "results/autobrane/live_verify"))
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = args.server_url.rstrip("/")

    vis_pack = load_xbrn(Path(args.vis_pack))
    fhk_pack = load_xbrn(Path(args.fhk_pack))
    l22_idx = int(np.argmin(np.abs(vis_pack["tap_blocks"] - 22)))

    print("1. Checking /health...")
    h = http_json(f"{base}/health")
    assert h["status"] == "ok" and "autobrane" in h, f"Bad health: {h}"
    print(f"   model={h['model_id']} loaded={h['loaded']} gpu={h['gpu']['name']} engine={h['gpu']['engine_mib']:.0f} MiB")

    # Clear any prior sculpt locks
    http_json(f"{base}/v1/autobrane/sculpt_locks", {"locks": []})

    # 2. Split-composition scene to test BOTH global Autobrane AND Left-vs-Right Spatial Patch Probing!
    split_prompt = (
        "A split diptych photograph: on the left side, a snowy white barn owl perched in pine snow; "
        "on the right side, a steaming bowl of Japanese tonkotsu ramen with chopsticks on dark wood."
    )
    print("2. Generating baseline split-scene image (512x512, seed=77777)...")
    base_png = out_dir / "01_baseline_split.png"
    gen0 = http_json(f"{base}/v1/images/generations", {
        "prompt": split_prompt,
        "width": 512, "height": 512, "steps": args.steps, "guidance_scale": 1.0,
        "seed": 77777, "response_format": "file", "out_path": str(base_png),
    })
    print(f"   saved {base_png} in {gen0['qwedit']['total_ms']:.0f} ms (peak {gen0['qwedit']['peak_vram_mib']:.0f} MiB)")

    # 3. Fetch /v1/autobrane/last_run & inspect steps + spatial grid!
    run = http_json(f"{base}/v1/autobrane/last_run?include_spatial=1")
    assert run["complete"] and len(run["frames"]) == args.steps
    assert "spatial_grid_f16_b64" in run
    print(f"3. /v1/autobrane/last_run: run_id={run['run_id']} frames={len(run['frames'])} taps={run['tap_layers']} grid={run['spatial_grid_h']}x{run['spatial_grid_w']}")

    # Decode last synthesis step taps
    mid_frame = run["frames"][min(len(run["frames"]) - 1, (len(run["frames"]) * 2) // 3)]
    taps = np.frombuffer(base64.b64decode(mid_frame["taps_f16_b64"]), dtype="<f2").astype(np.float32)
    taps = taps.reshape(len(run["tap_layers"]), run["hidden_dim"])
    z_vis = project_z64(vis_pack, taps[l22_idx], l22_idx)
    z_fhk = project_z64(fhk_pack, taps[l22_idx], l22_idx)
    print("   Whole-Image L22 Top-5 Visual Autobrane:", [(n, round(c, 3)) for n, _, c in top_k_concepts(vis_pack, z_vis, 5)])
    print("   Whole-Image L22 Top-5 FHK-10K Xenobrane:", [(n, round(c, 3)) for n, _, c in top_k_concepts(fhk_pack, z_fhk, 5)])

    # 4. Spatial Patch Probing: Left half (owl!) vs Right half (ramen!)
    grid = np.frombuffer(base64.b64decode(run["spatial_grid_f16_b64"]), dtype="<f2").astype(np.float32)
    grid = grid.reshape(run["spatial_grid_h"], run["spatial_grid_w"], run["hidden_dim"])
    h_left = grid[:, :6, :].mean(axis=(0, 1))
    h_right = grid[:, 10:, :].mean(axis=(0, 1))
    z_left = project_z64(vis_pack, h_left, l22_idx)
    z_right = project_z64(vis_pack, h_right, l22_idx)
    print("4. Spatial Patch Probe (L22 16x16 grid):")
    print("   LEFT  half Top-5:", [(n, d, round(c, 3)) for n, d, c in top_k_concepts(vis_pack, z_left, 5)])
    print("   RIGHT half Top-5:", [(n, d, round(c, 3)) for n, d, c in top_k_concepts(vis_pack, z_right, 5)])

    # 5. Free-form concept extraction via /v1/autobrane/extract
    print("5. Testing /v1/autobrane/extract for 'Japanese ukiyo-e woodblock print'...")
    ext = http_json(f"{base}/v1/autobrane/extract", {"prompt": "An authentic traditional Japanese ukiyo-e woodblock print with crisp sumi ink outlines and mineral pigments"})
    ext_taps = np.frombuffer(base64.b64decode(ext["taps_f16_b64"]), dtype="<f2").astype(np.float32)
    ext_taps = ext_taps.reshape(ext["num_taps"], ext["hidden_dim"])
    z_ext = project_z64(vis_pack, ext_taps[l22_idx], l22_idx)
    print("   Extracted Top-5 Visual Matches:", [(n, round(c, 3)) for n, _, c in top_k_concepts(vis_pack, z_ext, 5)])

    # 6. Live 3D Concept Sculpting via /v1/autobrane/sculpt_locks (steer baseline split scene toward Ukiyo-e!)
    h_ext = ext_taps[l22_idx].astype(np.float64)
    h_ext = h_ext / max(np.linalg.norm(h_ext), 1e-8)
    steer_dir = (h_ext - vis_pack["mu_x"][l22_idx].astype(np.float64))
    steer_dir = (steer_dir / max(np.linalg.norm(steer_dir), 1e-8)).astype(np.float32)

    print("6. Locking Ukiyo-e visual steer vector & re-generating SAME SEED (77777)...")
    lk_resp = http_json(f"{base}/v1/autobrane/sculpt_locks", {
        "locks": [{
            "id": "ukiyoe_test",
            "label": "Ukiyo-e Woodblock",
            "strength": 0.42,
            "ablate": False,
            "layer_min": 14,
            "layer_max": 28,
            "apply_image": True,
            "apply_text": False,
            "sigma_min": 0.35,
            "sigma_max": 2.0,
            "box": [0.0, 0.0, 1.0, 1.0],
            "direction_f32_b64": base64.b64encode(steer_dir.tobytes()).decode("ascii"),
        }]
    })
    assert lk_resp["ok"] and lk_resp["count"] == 1
    sculpt_png = out_dir / "02_sculpted_ukiyoe.png"
    http_json(f"{base}/v1/images/generations", {
        "prompt": split_prompt,
        "width": 512, "height": 512, "steps": args.steps, "guidance_scale": 1.0,
        "seed": 77777, "response_format": "file", "out_path": str(sculpt_png),
    })
    img0 = np.asarray(Image.open(base_png), dtype=np.float32)
    img1 = np.asarray(Image.open(sculpt_png), dtype=np.float32)
    mad = float(np.mean(np.abs(img1 - img0)))
    run_s = http_json(f"{base}/v1/autobrane/last_run?include_spatial=0")
    mid_s = run_s["frames"][min(len(run_s["frames"]) - 1, (len(run_s["frames"]) * 2) // 3)]
    taps_s = np.frombuffer(base64.b64decode(mid_s["taps_f16_b64"]), dtype="<f2").astype(np.float32).reshape(len(run_s["tap_layers"]), run_s["hidden_dim"])
    z_vis_s = project_z64(vis_pack, taps_s[l22_idx], l22_idx)
    print(f"   Sculpted pixel MAD vs baseline = {mad:.2f} / 255")
    print("   Sculpted L22 Top-5 Visual Autobrane:", [(n, round(c, 3)) for n, _, c in top_k_concepts(vis_pack, z_vis_s, 5)])

    # Clear locks before Visual SelfIE
    http_json(f"{base}/v1/autobrane/sculpt_locks", {"locks": []})

    # 7. Visual SelfIE ("Render Peak") from lifted W_PK^+ direction (e.g., Neon Cyberpunk or Aurora Borealis)
    cs = vis_pack["meta"]["concepts"]
    target_cid = next(i for i, c in enumerate(cs) if "Aurora Borealis" in c["n"])
    peak_dir = lift_concept_dir(vis_pack, target_cid, l22_idx)
    print(f"7. Testing Visual SelfIE (/v1/autobrane/render_peak) on concept '{cs[target_cid]['n']}' (W_PK^+)...")
    peak_resp = http_json(f"{base}/v1/autobrane/render_peak", {
        "direction_f32_b64": base64.b64encode(peak_dir.tobytes()).decode("ascii"),
        "strength": 0.48,
        "width": 512,
        "height": 512,
        "seed": 424242,
        "steps": args.steps,
    })
    assert peak_resp["ok"]
    selfie_out = out_dir / "03_visual_selfie_aurora.png"
    selfie_out.write_bytes(base64.b64decode(peak_resp["b64_json"]))
    print(f"   Visual SelfIE saved -> {selfie_out} ({peak_resp['total_ms']:.0f} ms)")
    print("\nALL LIVE AUTOBRANE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
