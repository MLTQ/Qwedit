#!/usr/bin/env python3
"""Offline HuggingFace -> QPack v1 converter for OpenMOSS-Team/MOSS-Image-SFT (+ 4-step/3-step LoRA).

Packs:
  - dit.qpack:          MOSSImageTransformer (INT6_G64 or INT4_G64, with optional FP32-merged LoRA)
  - text_encoder.qpack: Qwen3.5-9B text layers (INT4_G64, skips visual.*, FP16 CPU embed_tokens)
  - vae.qpack:          AutoencoderKLFlux2 decoder + BN stats (FP32, ~135 MB)
  - tokenizer.json:     Copied from HF checkpoint
  - manifest.json:      Model geometry & runtime defaults
"""

import argparse
import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def align64(n: int) -> int:
    return (n + 63) & ~63


def quantize_int4_g64(w: torch.Tensor):
    """Symmetric group-64 signed INT4 in [-7, 7], stored as unsigned nibble (q + 8)."""
    assert w.ndim == 2 and w.shape[1] % 64 == 0
    wf = w.detach().float().contiguous()
    N, K = wf.shape
    wg = wf.view(N, K // 64, 64)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / 7.0).clamp(min=1e-8).to(torch.float16)
    scales_f = scales.float().unsqueeze(-1)
    q = torch.round(wg / scales_f).clamp(-7, 7).to(torch.int16) + 8  # [0..15]
    q = q.view(N, K // 2, 2).to(torch.uint8)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous().numpy().tobytes()
    scale_bytes = scales.contiguous().numpy().tobytes()
    return packed, scale_bytes


def quantize_int6_g64(w: torch.Tensor):
    """Symmetric group-64 signed INT6 in [-31, 31], stored as unsigned 6-bit (q + 32), 4 vals / 3 bytes."""
    assert w.ndim == 2 and w.shape[1] % 64 == 0
    wf = w.detach().float().contiguous()
    N, K = wf.shape
    wg = wf.view(N, K // 64, 64)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / 31.0).clamp(min=1e-8).to(torch.float16)
    scales_f = scales.float().unsqueeze(-1)
    q = (torch.round(wg / scales_f).clamp(-31, 31).to(torch.int32) + 32).view(N, K // 4, 4)
    bits = q[..., 0] | (q[..., 1] << 6) | (q[..., 2] << 12) | (q[..., 3] << 18)
    b0 = (bits & 0xFF).to(torch.uint8)
    b1 = ((bits >> 8) & 0xFF).to(torch.uint8)
    b2 = ((bits >> 16) & 0xFF).to(torch.uint8)
    packed = torch.stack((b0, b1, b2), dim=-1).contiguous().numpy().tobytes()
    scale_bytes = scales.contiguous().numpy().tobytes()
    return packed, scale_bytes


class QPackWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.entries = []  # (name, dtype, shape, data_bytes, scale_bytes)

    def add_fp32(self, name: str, t: torch.Tensor):
        arr = t.detach().float().contiguous().numpy().tobytes()
        self.entries.append((name, "fp32", list(t.shape), arr, b""))

    def add_fp16(self, name: str, t: torch.Tensor):
        arr = t.detach().to(torch.float16).contiguous().numpy().tobytes()
        self.entries.append((name, "fp16", list(t.shape), arr, b""))

    def add_quant(self, name: str, t: torch.Tensor, mode: str):
        if mode == "int4_g64":
            data, scales = quantize_int4_g64(t)
        elif mode == "int6_g64":
            data, scales = quantize_int6_g64(t)
        elif mode == "fp16":
            self.add_fp16(name, t)
            return
        else:
            raise ValueError(f"Unsupported quant mode: {mode}")
        self.entries.append((name, mode, list(t.shape), data, scales))

    def write(self):
        # Compute two-pass offsets so JSON header size is exact
        meta_placeholder = {"tensors": {}}
        for name, dt, shape, data, scales in self.entries:
            meta_placeholder["tensors"][name] = {
                "dtype": dt,
                "shape": shape,
                "data_offset": 0,
                "data_bytes": len(data),
                "scale_offset": 0,
                "scale_bytes": len(scales),
            }
        # Reserve enough padding for exact 64-byte aligned payload start
        est_json = json.dumps(meta_placeholder, separators=(",", ":")).encode("utf-8")
        payload_start = align64(16 + len(est_json) + len(self.entries) * 32 + 256)

        cur = payload_start
        meta = {"tensors": {}}
        for name, dt, shape, data, scales in self.entries:
            d_off = cur
            cur = align64(cur + len(data))
            s_off = 0
            if scales:
                s_off = cur
                cur = align64(cur + len(scales))
            meta["tensors"][name] = {
                "dtype": dt,
                "shape": shape,
                "data_offset": d_off,
                "data_bytes": len(data),
                "scale_offset": s_off,
                "scale_bytes": len(scales),
            }

        header_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
        assert 16 + len(header_bytes) <= payload_start, "Header overflow"

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            f.write(b"QWPK")
            f.write(struct.pack("<IQ", 1, len(header_bytes)))
            f.write(header_bytes)
            f.write(b"\x00" * (payload_start - (16 + len(header_bytes))))
            for name, dt, shape, data, scales in self.entries:
                info = meta["tensors"][name]
                assert f.tell() == info["data_offset"]
                f.write(data)
                pad_d = align64(len(data)) - len(data)
                if pad_d:
                    f.write(b"\x00" * pad_d)
                if scales:
                    assert f.tell() == info["scale_offset"]
                    f.write(scales)
                    pad_s = align64(len(scales)) - len(scales)
                    if pad_s:
                        f.write(b"\x00" * pad_s)
        tmp_path.replace(self.out_path)
        size_mb = self.out_path.stat().st_size / (1024 * 1024)
        print(f"  wrote {self.out_path.name}: {size_mb:.1f} MiB ({len(self.entries)} tensors)", flush=True)


def iter_sharded_tensors(folder: Path, index_name: str):
    index_path = folder / index_name
    if index_path.exists():
        with open(index_path) as f:
            wm = json.load(f)["weight_map"]
        by_file = {}
        for k, fn in wm.items():
            by_file.setdefault(fn, []).append(k)
        for fn, keys in sorted(by_file.items()):
            with safe_open(folder / fn, framework="pt", device="cpu") as sf:
                for k in sorted(keys):
                    yield k, sf.get_tensor(k)
    else:
        st_files = sorted(folder.glob("*.safetensors"))
        assert len(st_files) == 1, f"Expected 1 safetensors file in {folder}"
        with safe_open(st_files[0], framework="pt", device="cpu") as sf:
            for k in sorted(sf.keys()):
                yield k, sf.get_tensor(k)


def iter_dit_tensors(src_dir: Path, dit_override: Path | None):
    if dit_override is None:
        yield from iter_sharded_tensors(src_dir / "transformer", "diffusion_pytorch_model.safetensors.index.json")
        return

    print(f"  loading single-file DiT override: {dit_override}", flush=True)
    prefixes = ("model.diffusion_model.", "diffusion_model.", "transformer.")
    with safe_open(dit_override, framework="pt", device="cpu") as sf:
        for raw_k in sorted(sf.keys()):
            k = raw_k
            for pfx in prefixes:
                if k.startswith(pfx):
                    k = k[len(pfx):]
                    break
            t = sf.get_tensor(raw_k)
            if k.startswith("layers.") and k.endswith(".proj.qkv.weight"):
                base = k[:-len(".qkv.weight")]
                q, kk, v = t.chunk(3, dim=0)
                yield base + ".q.weight", q.contiguous()
                yield base + ".k.weight", kk.contiguous()
                yield base + ".v.weight", v.contiguous()
            else:
                yield k, t


def pack_dit(src_dir: Path, out_dir: Path, dit_quant: str, lora_path: Path | None, lora_strength: float,
             dit_override: Path | None = None):
    print(f"[1/3] Packing MOSS DiT ({dit_quant})...", flush=True)
    t0 = time.time()
    lora_tensors = {}
    if lora_path is not None:
        print(f"  loading LoRA: {lora_path} (strength={lora_strength})", flush=True)
        with safe_open(lora_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                lora_tensors[k] = sf.get_tensor(k)

    fp32_prefixes = (
        "time_embedding.",
        "shared_block_modulation.",
        "video_head_modulation.",
    )
    keep_fp16_names = {
        "video_embedder.weight",
        "final_linear_video.weight",
        "text_embedder.proj.weight",
    }

    w = QPackWriter(out_dir / "dit.qpack")
    merged_count = 0
    for k, tensor in iter_dit_tensors(src_dir, dit_override):
        if k == "rope.bands":
            continue  # derived analytically in FP32

        # Check if LoRA applies to `layers.{i}.proj.{name}.weight`
        if lora_tensors and k.startswith("layers.") and k.endswith(".weight"):
            lora_base = "diffusion_model." + k[:-len(".weight")]
            down_k = lora_base + ".lora_down.weight"
            up_k = lora_base + ".lora_up.weight"
            alpha_k = lora_base + ".alpha"
            if down_k in lora_tensors and up_k in lora_tensors:
                down = lora_tensors[down_k].float()
                up = lora_tensors[up_k].float()
                rank = down.shape[0]
                alpha = float(lora_tensors[alpha_k].item()) if alpha_k in lora_tensors else float(rank)
                scale = lora_strength * (alpha / float(rank))
                tensor = tensor.float() + scale * (up @ down)
                merged_count += 1

        if any(k.startswith(p) for p in fp32_prefixes):
            w.add_fp32(k, tensor)
        elif tensor.ndim == 2 and k not in keep_fp16_names and (tensor.shape[1] % 64 == 0):
            w.add_quant(k, tensor, dit_quant)
        else:
            w.add_fp16(k, tensor)

    if lora_path is not None:
        print(f"  merged {merged_count} LoRA weight matrices in FP32 before quantization", flush=True)
    w.write()
    print(f"  done in {time.time() - t0:.1f}s", flush=True)


def pack_text_encoder(src_dir: Path, out_dir: Path, te_quant: str):
    print(f"[2/3] Packing Qwen3.5-9B text encoder ({te_quant}, skipping visual.*)...", flush=True)
    t0 = time.time()
    w = QPackWriter(out_dir / "text_encoder.qpack")

    fp32_suffixes = (".conv1d.weight", ".A_log", ".dt_bias", ".linear_attn.norm.weight")
    keep_fp16_suffixes = (
        ".embed_tokens.weight",
        ".in_proj_a.weight",
        ".in_proj_b.weight",
    )

    for k, tensor in iter_sharded_tensors(src_dir / "text_encoder", "model.safetensors.index.json"):
        if k.startswith("visual.") or k.startswith("mtp.") or k == "lm_head.weight":
            continue
        if k.endswith(".conv1d.weight") and tensor.ndim == 3:
            tensor = tensor.squeeze(1).contiguous()
        if any(k.endswith(s) for s in fp32_suffixes):
            w.add_fp32(k, tensor)
        elif any(k.endswith(s) for s in keep_fp16_suffixes) or tensor.ndim != 2:
            w.add_fp16(k, tensor)
        elif tensor.shape[1] % 64 == 0:
            w.add_quant(k, tensor, te_quant)
        else:
            w.add_fp16(k, tensor)

    w.write()
    print(f"  done in {time.time() - t0:.1f}s", flush=True)


def pack_vae(src_dir: Path, out_dir: Path):
    print("[3/3] Packing Flux2 VAE decoder (FP32)...", flush=True)
    t0 = time.time()
    w = QPackWriter(out_dir / "vae.qpack")
    vae_file = src_dir / "vae" / "diffusion_pytorch_model.safetensors"
    with safe_open(vae_file, framework="pt", device="cpu") as sf:
        for k in sorted(sf.keys()):
            if k == "bn.num_batches_tracked":
                continue
            if k.startswith("bn.") or k.startswith("post_quant_conv.") or k.startswith("decoder."):
                w.add_fp32(k, sf.get_tensor(k))
    w.write()
    print(f"  done in {time.time() - t0:.1f}s", flush=True)


def pack_lora_unmerged(lora_path: Path, out_dir: Path, lora_strength: float):
    """Packs LoRA weights as rescaled FP16 (max_abs=1 per matrix) + FP32 eff_scale so tiny
    sub-quantization distillation deltas (~1e-5 RMS) are preserved with full 11-bit mantissa."""
    print(f"[LoRA] Packing unmerged rescaled-FP16 LoRA from {lora_path}...", flush=True)
    t0 = time.time()
    w = QPackWriter(out_dir / "lora.qpack")
    with safe_open(lora_path, framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        count = 0
        for i in range(64):
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                base_k = f"diffusion_model.layers.{i}.proj.{name}"
                dk = base_k + ".lora_down.weight"
                uk = base_k + ".lora_up.weight"
                ak = base_k + ".alpha"
                if dk not in keys or uk not in keys:
                    continue
                down = sf.get_tensor(dk).float()
                up = sf.get_tensor(uk).float()
                rank = down.shape[0]
                alpha = float(sf.get_tensor(ak).item()) if ak in keys else float(rank)
                s_down = max(float(down.abs().max().item()), 1e-12)
                s_up = max(float(up.abs().max().item()), 1e-12)
                eff_scale = lora_strength * (alpha / float(rank)) * s_down * s_up
                out_pfx = f"layers.{i}.proj.{name}"
                w.add_fp16(out_pfx + ".lora_down", down / s_down)
                w.add_fp16(out_pfx + ".lora_up", up / s_up)
                w.add_fp32(out_pfx + ".eff_scale", torch.tensor([eff_scale], dtype=torch.float32))
                count += 1
    w.write()
    print(f"  packed {count} unmerged LoRA adapters in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Pack MOSS-Image-SFT (+ optional LoRA) to QPack v1")
    ap.add_argument("--src", type=Path, required=True, help="Path to HF MOSS-Image-SFT directory")
    ap.add_argument("--dit-override", type=Path, default=None,
                    help="Optional single-file ComfyUI/diffusers MOSS DiT .safetensors (e.g. DMD finetune)")
    ap.add_argument("--out", type=Path, required=True, help="Output QPack model directory")
    ap.add_argument("--lora", type=Path, default=None, help="Optional LoRA .safetensors")
    ap.add_argument("--lora-mode", choices=["unmerged", "merged"], default="unmerged",
                    help="unmerged (recommended for 4-step DMD) or merged")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--dit-quant", choices=["int4_g64", "int6_g64", "fp16"], default="int4_g64")
    ap.add_argument("--te-quant", choices=["int4_g64", "int6_g64"], default="int4_g64")
    ap.add_argument("--reuse-te-vae", type=Path, default=None,
                    help="Optional existing packed dir to hardlink (or symlink) text_encoder.qpack and vae.qpack from")
    ap.add_argument("--steps", type=int, default=4, help="Default inference steps in manifest")
    ap.add_argument("--guidance", type=float, default=1.0, help="Default CFG guidance scale")
    ap.add_argument("--shift", type=float, default=5.0, help="Default flow-matching shift")
    ap.add_argument("--model-id", type=str, default=None)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    merge_lora = args.lora if (args.lora is not None and args.lora_mode == "merged") else None
    pack_dit(args.src, args.out, args.dit_quant, merge_lora, args.lora_strength, args.dit_override)
    lora_file = ""
    if args.lora is not None and args.lora_mode == "unmerged":
        pack_lora_unmerged(args.lora, args.out, args.lora_strength)
        lora_file = "lora.qpack"

    if args.reuse_te_vae is not None:
        for fn in ("text_encoder.qpack", "vae.qpack"):
            src_f = (args.reuse_te_vae / fn).resolve()
            dst = args.out / fn
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                os.link(src_f, dst)
                print(f"  reused {fn} (hardlink -> {src_f})", flush=True)
            except OSError:
                dst.symlink_to(src_f)
                print(f"  reused {fn} (symlink -> {src_f})", flush=True)
    else:
        pack_text_encoder(args.src, args.out, args.te_quant)
        pack_vae(args.src, args.out)

    shutil.copy2(args.src / "tokenizer" / "tokenizer.json", args.out / "tokenizer.json")

    with open(args.src / "transformer" / "config.json") as f:
        dit_cfg = json.load(f)
    with open(args.src / "text_encoder" / "config.json") as f:
        te_cfg = json.load(f)["text_config"]
    with open(args.src / "vae" / "config.json") as f:
        vae_cfg = json.load(f)

    model_id = args.model_id or args.out.name
    quant_desc = f"dit:{args.dit_quant}" + ("+lora_fp16" if lora_file else "") + f",te:{args.te_quant},vae:fp32"
    manifest = {
        "model_id": model_id,
        "model_family": "moss_image",
        "quant_mode": quant_desc,
        "default_steps": args.steps,
        "default_guidance": args.guidance,
        "default_shift": args.shift,
        "default_uncond_skip_layers": [22],
        "dit_file": "dit.qpack",
        "lora_file": lora_file,
        "text_encoder_file": "text_encoder.qpack",
        "vae_file": "vae.qpack",
        "tokenizer_file": "tokenizer.json",
        "dit": {
            "dim": dit_cfg["dim"],
            "ffn_dim": dit_cfg["ffn_dim"],
            "num_heads": dit_cfg["num_heads"],
            "num_layers": dit_cfg["num_layers"],
            "text_dim": dit_cfg["text_dim"],
            "freq_dim": dit_cfg["freq_dim"],
            "latent_channels": dit_cfg["latent_channels"],
            "rope_base": dit_cfg["rope_base"],
        },
        "text_encoder": {
            "hidden_size": te_cfg["hidden_size"],
            "intermediate_size": te_cfg["intermediate_size"],
            "num_layers": te_cfg["num_hidden_layers"],
            "num_attention_heads": te_cfg["num_attention_heads"],
            "num_key_value_heads": te_cfg["num_key_value_heads"],
            "head_dim": te_cfg["head_dim"],
            "partial_rotary_factor": te_cfg["partial_rotary_factor"],
            "rope_theta": te_cfg["rope_parameters"]["rope_theta"],
            "rms_eps": te_cfg["rms_norm_eps"],
            "linear_num_key_heads": te_cfg["linear_num_key_heads"],
            "linear_num_value_heads": te_cfg["linear_num_value_heads"],
            "linear_head_dim": te_cfg["linear_key_head_dim"],
            "vocab_size": te_cfg["vocab_size"],
            "layer_types": te_cfg["layer_types"],
        },
        "vae": {
            "latent_channels": vae_cfg["latent_channels"],
            "out_channels": vae_cfg["out_channels"],
            "norm_num_groups": vae_cfg["norm_num_groups"],
            "batch_norm_eps": vae_cfg["batch_norm_eps"],
            "decoder_block_out_channels": vae_cfg.get("decoder_block_out_channels", vae_cfg["block_out_channels"]),
            "layers_per_block": vae_cfg["layers_per_block"],
            "mid_block_add_attention": vae_cfg["mid_block_add_attention"],
        },
    }
    with open(args.out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Manifest written to {args.out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
