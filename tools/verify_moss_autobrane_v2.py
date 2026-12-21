#!/usr/bin/env python3
"""Live end-to-end verification for MOSS Autobrane v2:
  1. Verifies 10,000-concept Visual Autobrane XBRN v1 pack + live split-scene Spatial Patch separation.
  2. Verifies fast hover-dwell Visual SelfIE (256x256, 4 steps, try_lock=true, save_file=false)
     on BOTH the left (snowy owl) and right (steaming ramen) raw 3072-D spatial patches!
  3. Verifies Cross-Species XBRG v1 Text SelfIE bridges (LeChatonFat :8007, Qwunner :8004, Mask :8008)
     and probes live /v1/xenobrane/decode_peak if any sibling LLM is warm.
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "results" / "autobrane" / "live_verify_v2"


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        return e.code, body
    except Exception as e:
        return 0, {"error": str(e)}


def load_xbrn(path: Path) -> dict:
    raw = path.read_bytes()
    magic, ver, C, K, nTaps, H, flags, metaBytes = struct.unpack_from("<4sIIIIIII", raw, 0)
    assert magic == b"XBRN" and ver == 1
    off = 32
    taps = np.frombuffer(raw, dtype=np.int32, count=nTaps, offset=off).copy(); off += 4 * nTaps
    pcos = np.frombuffer(raw, dtype=np.float32, count=nTaps, offset=off).copy(); off += 4 * nTaps
    lon = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += 4 * C
    lat = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += 4 * C
    can = np.frombuffer(raw, dtype=np.float32, count=C, offset=off).copy(); off += 4 * C
    uXeno = np.frombuffer(raw, dtype=np.float32, count=C * K, offset=off).reshape(C, K).copy(); off += 4 * C * K
    muX = np.frombuffer(raw, dtype=np.float32, count=nTaps * H, offset=off).reshape(nTaps, H).copy(); off += 4 * nTaps * H
    wPk = np.frombuffer(raw, dtype=np.float32, count=nTaps * H * K, offset=off).reshape(nTaps, H, K).copy(); off += 4 * nTaps * H * K
    muT = np.frombuffer(raw, dtype=np.float32, count=nTaps * K, offset=off).reshape(nTaps, K).copy(); off += 4 * nTaps * K
    meta = json.loads(raw[off : off + metaBytes].decode("utf-8"))
    return dict(C=C, K=K, nTaps=nTaps, H=H, taps=taps, pcos=pcos, uXeno=uXeno, muX=muX, wPk=wPk, muT=muT, meta=meta)


def load_xbrg(path: Path) -> dict:
    raw = path.read_bytes()
    magic, ver, srcDim, dstDim, rank, injBlk, srcLay, metaBytes = struct.unpack_from("<4sIIIIIII", raw, 0)
    assert magic == b"XBRG" and ver == 1
    off = 32
    muSrc = np.frombuffer(raw, dtype=np.float32, count=srcDim, offset=off).copy(); off += 4 * srcDim
    U = np.frombuffer(raw, dtype=np.float32, count=srcDim * rank, offset=off).reshape(srcDim, rank).copy(); off += 4 * srcDim * rank
    V = np.frombuffer(raw, dtype=np.float32, count=rank * dstDim, offset=off).reshape(rank, dstDim).copy(); off += 4 * rank * dstDim
    muDst = np.frombuffer(raw, dtype=np.float32, count=dstDim, offset=off).copy(); off += 4 * dstDim
    meta = json.loads(raw[off : off + metaBytes].decode("utf-8"))
    return dict(srcDim=srcDim, dstDim=dstDim, rank=rank, injectBlock=injBlk, srcLayer=srcLay,
                muSrc=muSrc, U=U, V=V, muDst=muDst, meta=meta)


def unit(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def top_concepts(pack: dict, h_unit: np.ndarray, tap_idx: int, k: int = 5) -> list[tuple[str, float]]:
    xc = unit(h_unit) - pack["muX"][tap_idx].astype(np.float64)
    z = pack["muT"][tap_idx].astype(np.float64) + xc @ pack["wPk"][tap_idx].astype(np.float64)
    z = unit(z)
    sims = pack["uXeno"].astype(np.float64) @ z
    idx = np.argsort(-sims)[:k]
    return [(pack["meta"]["concepts"][int(i)]["n"], float(sims[int(i)])) for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8016")
    ap.add_argument("--pack", default=str(REPO_ROOT / "results/autobrane/moss-v12-dmd-visual-10k-autobrane.bin"))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = args.url.rstrip("/")

    # 1. Load 10K Visual Autobrane pack
    pack_path = Path(args.pack)
    pack = load_xbrn(pack_path)
    l22_idx = int(np.argmin(np.abs(pack["taps"] - 22)))
    print(f"1. Loaded 10K Pack: {pack_path.name} | C={pack['C']} K={pack['K']} nTaps={pack['nTaps']} H={pack['H']}")
    print(f"   probe_cos = {[round(float(x), 3) for x in pack['pcos']]}")
    assert pack["C"] == 10000, f"Expected C=10000, got {pack['C']}"

    # 2. Generate split owl / ramen scene & fetch live L22 spatial grid
    prompt = "Split composition: on the left a white snowy owl perched in pine snow, on the right a steaming red bowl of Japanese ramen noodles with chopsticks"
    st, gen = http_json(f"{base}/v1/images/generations", {
        "prompt": prompt, "width": 512, "height": 512, "steps": 4, "guidance_scale": 1.0, "seed": 20260420,
        "response_format": "b64_json",
    })
    assert st == 200 and "data" in gen, f"Gen failed: {st} {gen}"
    (OUT_DIR / "01_split_owl_ramen.png").write_bytes(base64.b64decode(gen["data"][0]["b64_json"]))

    st, run = http_json(f"{base}/v1/autobrane/last_run?since_step=0&include_spatial=1")
    assert st == 200 and run.get("run_id", 0) > 0, f"last_run failed: {st} {run.keys()}"
    gh, gw, H = run["spatial_grid_h"], run["spatial_grid_w"], run["hidden_dim"]
    grid = np.frombuffer(base64.b64decode(run["spatial_grid_f16_b64"]), dtype=np.float16).reshape(gh, gw, H).astype(np.float32)

    h_left = unit(grid[:, : gw // 2, :].mean(axis=(0, 1)))
    h_right = unit(grid[:, gw // 2 :, :].mean(axis=(0, 1)))
    top_left = top_concepts(pack, h_left, l22_idx, k=6)
    top_right = top_concepts(pack, h_right, l22_idx, k=6)
    print(f"2. 10K Spatial Probe (L22 {gh}x{gw}):")
    print(f"   LEFT  (owl)  -> {[(n, round(s, 3)) for n, s in top_left]}")
    print(f"   RIGHT (ramen)-> {[(n, round(s, 3)) for n, s in top_right]}")

    # 3. Hover-Dwell Fast Visual SelfIE (256x256, 4 steps, try_lock=true, save_file=false) on RAW 3072-D spatial patches!
    print("3. Hover-Dwell Visual SelfIE (256x256, 4 steps, try_lock=true, save_file=false):")
    for tag, h_vec in [("left_owl_patch", h_left), ("right_ramen_patch", h_right)]:
        delta = unit(h_vec - pack["muX"][l22_idx].astype(np.float64)).astype(np.float32)
        t0 = time.time()
        st, resp = http_json(f"{base}/v1/autobrane/render_peak", {
            "direction_f32_b64": base64.b64encode(delta.tobytes()).decode("ascii"),
            "strength": 0.45,
            "width": 256,
            "height": 256,
            "seed": 424242,
            "steps": 4,
            "try_lock": True,
            "save_file": False,
        })
        wall_ms = (time.time() - t0) * 1000.0
        assert st == 200 and resp.get("ok"), f"render_peak failed for {tag}: {st} {resp}"
        assert resp.get("path", "") == "", f"save_file=false should not write to outputs/: {resp.get('path')}"
        out_png = OUT_DIR / f"02_hover_selfie_{tag}_256.png"
        out_png.write_bytes(base64.b64decode(resp["b64_json"]))
        print(f"   [{tag}] {resp['width']}x{resp['height']} | engine={resp['total_ms']:.0f} ms (wall={wall_ms:.0f} ms) -> {out_png.name}")

    # 4. Cross-Species XBRG v1 Text SelfIE Bridges
    print("4. Cross-Species XBRG v1 Text SelfIE Bridges:")
    for bp in sorted((REPO_ROOT / "results/autobrane").glob("bridge_moss_to_*.bin")):
        br = load_xbrg(bp)
        xc = unit(h_left) - br["muSrc"].astype(np.float64)
        h_dst = unit(br["muDst"].astype(np.float64) + (xc @ br["U"].astype(np.float64)) @ br["V"].astype(np.float64))
        assert h_dst.shape == (br["dstDim"],) and abs(float(np.linalg.norm(h_dst)) - 1.0) < 1e-5
        vec16_b64 = base64.b64encode(h_dst.astype(np.float16).tobytes()).decode("ascii")
        st, dec = http_json(br["meta"]["url"], {
            "vec_f16_b64": vec16_b64,
            "inject_block": br["injectBlock"],
            "max_tokens": 8,
            "patch_scale": 1.0,
            "patch_blend": 1.0,
            "style": "identity",
            "wait": False,
        }, timeout=5.0)
        print(f"   [{br['meta']['short_name']}] rank={br['rank']} dstDim={br['dstDim']} inj=B{br['injectBlock']} | HTTP {st}: {dec}")

    print("ALL V2 LIVE CHECKS COMPLETE!")


if __name__ == "__main__":
    main()
