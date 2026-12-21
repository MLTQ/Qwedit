"""HTTP client, on-demand autostart, and Hermes tool handlers for Qwedit.

All CUDA inference runs inside the zero-Python `qwedit-serve` daemon on the configured GPU
(~4.0 GiB peak VRAM, auto-unloading to 0 B after idle timeout), keeping the gateway light
and responsive.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _as_bool(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default


def _as_int(v: Any, default: int) -> int:
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _as_float(v: Any, default: float) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "square": (1024, 1024),
    "fast": (512, 512),
    "512": (512, 512),
    "16:9": (1280, 720),
    "landscape": (1280, 720),
    "9:16": (720, 1280),
    "portrait": (720, 1280),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "3:2": (1200, 800),
    "2:3": (800, 1200),
}


def _snap16(val: int, lo: int = 256, hi: int = 1536) -> int:
    clamped = max(lo, min(hi, int(val)))
    return max(lo, (clamped // 16) * 16)


@dataclass
class Settings:
    url: str = "http://127.0.0.1:8006"
    repo: str = "~/Qwedit"
    model_dir: str = "~/Qwedit/models/moss-sft-4step-q4"
    output_dir: str = "~/.hermes/image_cache"
    autostart: bool = True
    device: int = 0
    max_vram_mib: int = 5888
    idle_unload_seconds: int = 300
    startup_timeout: float = 30.0
    request_timeout: float = 180.0

    @classmethod
    def from_context(cls, ctx: Any) -> "Settings":
        get = ctx.get_config
        s = cls(
            url=str(get("url", cls.url) or cls.url),
            repo=str(get("repo", cls.repo) or cls.repo),
            model_dir=str(get("model_dir", cls.model_dir) or cls.model_dir),
            output_dir=str(get("output_dir", cls.output_dir) or cls.output_dir),
            autostart=_as_bool(get("autostart", True), True),
            device=_as_int(get("device", 0), 0),
            max_vram_mib=_as_int(get("max_vram_mib", 5888), 5888),
            idle_unload_seconds=_as_int(get("idle_unload_seconds", 300), 300),
            startup_timeout=_as_float(get("startup_timeout", 30.0), 30.0),
            request_timeout=_as_float(get("request_timeout", 180.0), 180.0),
        )
        s.url = os.environ.get("QWEDIT_URL", s.url)
        s.repo = os.environ.get("QWEDIT_REPO", s.repo)
        s.model_dir = os.environ.get("QWEDIT_MODEL_DIR", s.model_dir)
        s.output_dir = os.environ.get("QWEDIT_OUTPUT_DIR", s.output_dir)
        s.autostart = _as_bool(os.environ.get("QWEDIT_AUTOSTART"), s.autostart)
        if os.environ.get("QWEDIT_DEVICE"):
            s.device = _as_int(os.environ.get("QWEDIT_DEVICE"), s.device)
        return s

    @property
    def repo_path(self) -> Path:
        return Path(self.repo).expanduser().resolve()

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir).expanduser().resolve()

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir).expanduser().resolve()

    @property
    def server_binary(self) -> Path | None:
        candidate = self.repo_path / "build" / "apps" / "serve" / "qwedit-serve"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
        which = shutil.which("qwedit-serve")
        return Path(which) if which else None


class Client:
    def __init__(self, settings: Settings):
        self.settings = settings

    # -- transport ---------------------------------------------------------
    def _request(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        method: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = self.settings.url.rstrip("/") + path
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req_method = method or ("POST" if data is not None else "GET")
        req = urllib.request.Request(url, data=data, headers=headers, method=req_method)
        with urllib.request.urlopen(req, timeout=timeout or self.settings.request_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self, timeout: float = 2.5) -> dict[str, Any] | None:
        try:
            data = self._request("/health", method="GET", timeout=timeout)
            if isinstance(data, dict) and data.get("status") == "ok" and "model_family" in data:
                return data
            return None
        except Exception:
            return None

    def _stop_managed_server(self) -> None:
        # Unload VRAM cleanly first, then stop any local qwedit-serve on our port if switching models.
        try:
            self._request("/v1/unload", body={}, method="POST", timeout=10.0)
        except Exception:
            pass
        port = str(urlparse(self.settings.url).port or 8006)
        subprocess.run(
            ["pkill", "-f", f"qwedit-serve.*--port {port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.health(timeout=0.5) is None:
                return
            time.sleep(0.25)

    def ensure_server(self, model_dir: Path | None = None) -> None:
        target_dir = (model_dir or self.settings.model_path).expanduser().resolve()
        h = self.health()
        if h is not None:
            want_id = None
            manifest_path = target_dir / "manifest.json"
            if manifest_path.is_file():
                try:
                    want_id = json.loads(manifest_path.read_text()).get("model_id")
                except Exception:
                    want_id = None
            if model_dir is None or not want_id or h.get("model_id") == want_id:
                return
            if not self.settings.autostart:
                raise RuntimeError(
                    f"qwedit-serve is running '{h.get('model_id')}' instead of '{want_id}' and autostart=false."
                )
            self._stop_managed_server()

        s = self.settings
        if not s.autostart:
            raise RuntimeError(
                f"Qwedit server is not running at {s.url}. Start it with: "
                f"CUDA_DEVICE_ORDER=PCI_BUS_ID {s.repo_path}/build/apps/serve/qwedit-serve "
                f"--model-dir {target_dir} --device {s.device} --port {urlparse(s.url).port or 8006} "
                f"--no-preload --idle-unload {s.idle_unload_seconds}"
            )
        binary = s.server_binary
        if binary is None:
            raise RuntimeError(
                f"qwedit-serve binary not found under {s.repo_path}/build/apps/serve or PATH."
            )
        if not (target_dir / "manifest.json").is_file():
            raise RuntimeError(f"Qwedit model manifest not found at {target_dir}/manifest.json")

        parsed = urlparse(s.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8006
        log_path = s.repo_path / ".local" / "qwedit-serve.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        s.output_path.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
        cmd = [
            str(binary),
            "--model-dir",
            str(target_dir),
            "--host",
            host,
            "--port",
            str(port),
            "--device",
            str(s.device),
            "--max-vram-mib",
            str(s.max_vram_mib),
            "--idle-unload",
            str(s.idle_unload_seconds),
            "--output-dir",
            str(s.output_path),
            "--no-preload",
        ]
        with open(log_path, "ab") as fh:
            subprocess.Popen(
                cmd,
                cwd=str(s.repo_path),
                stdout=fh,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                env=env,
            )

        deadline = time.monotonic() + s.startup_timeout
        while time.monotonic() < deadline:
            if self.health(timeout=1.5) is not None:
                return
            time.sleep(0.4)
        tail = log_path.read_text(errors="replace")[-800:] if log_path.exists() else "(no log)"
        raise RuntimeError(
            f"qwedit-serve did not become healthy at {s.url} within {s.startup_timeout:.0f}s.\nLog tail:\n{tail}"
        )

    def _call(
        self,
        path: str,
        body: dict[str, Any] | None = None,
        method: str | None = None,
        model_dir: Path | None = None,
    ) -> dict[str, Any]:
        self.ensure_server(model_dir=model_dir)
        try:
            return self._request(path, body=body, method=method)
        except urllib.error.HTTPError as e:
            try:
                return json.loads(e.read().decode("utf-8"))
            except Exception:
                return {"error": f"HTTP {e.code}: {e.reason}"}
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            # Daemon may have exited; attempt one autostart + retry.
            self.ensure_server(model_dir=model_dir)
            try:
                return self._request(path, body=body, method=method)
            except urllib.error.HTTPError as e:
                try:
                    return json.loads(e.read().decode("utf-8"))
                except Exception:
                    return {"error": f"HTTP {e.code}: {e.reason}"}
            except Exception as e:
                return {"error": f"Qwedit server unreachable: {e}"}

    def _resolve_model_dir(self, model_name: str | None) -> Path | None:
        if not model_name:
            return None
        clean = model_name.strip()
        if not clean:
            return None
        cand = Path(clean).expanduser()
        if cand.is_dir() and (cand / "manifest.json").is_file():
            return cand.resolve()
        in_repo = self.settings.repo_path / "models" / clean
        if in_repo.is_dir() and (in_repo / "manifest.json").is_file():
            return in_repo.resolve()
        raise RuntimeError(f"Unknown Qwedit model '{clean}'. Check qwedit_status for available_models.")

    # -- handlers ----------------------------------------------------------
    def generate(self, args: dict[str, Any]) -> dict[str, Any]:
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required"}

        try:
            model_dir = self._resolve_model_dir(args.get("model"))
        except RuntimeError as exc:
            return {"ok": False, "error": str(exc)}

        width = args.get("width")
        height = args.get("height")
        aspect = str(args.get("aspect_ratio") or "").strip().lower()
        if width is None and height is None:
            w, h = ASPECT_PRESETS.get(aspect, (1024, 1024))
        else:
            w = _snap16(_as_int(width, 1024))
            h = _snap16(_as_int(height, 1024))

        raw_out = str(args.get("out_path") or "").strip()
        if raw_out:
            out_file = Path(raw_out).expanduser().resolve()
        else:
            self.settings.output_path.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_file = self.settings.output_path / f"qwedit_{stamp}_{secrets.token_hex(3)}.png"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        body: dict[str, Any] = {
            "prompt": prompt,
            "width": w,
            "height": h,
            "out_path": str(out_file),
            "response_format": "file",
        }
        if args.get("negative_prompt"):
            body["negative_prompt"] = str(args["negative_prompt"])
        if args.get("steps") is not None:
            body["steps"] = max(1, min(60, _as_int(args["steps"], 4)))
        if args.get("guidance_scale") is not None:
            body["guidance_scale"] = max(0.0, min(15.0, _as_float(args["guidance_scale"], 1.0)))
        if args.get("shift") is not None:
            body["shift"] = max(0.1, min(20.0, _as_float(args["shift"], 5.0)))
        if args.get("seed") is not None:
            body["seed"] = max(0, _as_int(args["seed"], 0))

        resp = self._call("/v1/images/generations", body=body, method="POST", model_dir=model_dir)
        if "error" in resp:
            return {"ok": False, "error": resp["error"]}

        data_list = resp.get("data") or []
        saved_path = (data_list[0].get("path") if data_list else None) or str(out_file)
        meta = resp.get("qwedit") or {}
        return {
            "ok": True,
            "path": saved_path,
            "media_tag": f"MEDIA:{saved_path}",
            "width": meta.get("width", w),
            "height": meta.get("height", h),
            "seed": meta.get("seed"),
            "steps": meta.get("steps"),
            "encode_ms": round(float(meta.get("encode_ms", 0.0)), 1),
            "denoise_ms": round(float(meta.get("denoise_ms", 0.0)), 1),
            "decode_ms": round(float(meta.get("decode_ms", 0.0)), 1),
            "total_ms": round(float(meta.get("total_ms", 0.0)), 1),
            "peak_vram_mib": round(float(meta.get("peak_vram_mib", 0.0)), 1),
            "delivery_hint": (
                f"To display or attach this image on Telegram/Discord/WhatsApp/Slack/Signal/Web, "
                f"include MEDIA:{saved_path} in your reply. In CLI/TUI, state {saved_path}."
            ),
        }

    def status(self, _args: dict[str, Any]) -> dict[str, Any]:
        models_root = self.settings.repo_path / "models"
        available_models: list[str] = []
        if models_root.is_dir():
            for p in sorted(models_root.iterdir()):
                if p.is_dir() and (p / "manifest.json").is_file():
                    available_models.append(p.name)

        h = self.health(timeout=2.5)
        if h is None:
            return {
                "running": False,
                "url": self.settings.url,
                "autostart": self.settings.autostart,
                "configured_model": self.settings.model_path.name,
                "available_models": available_models,
                "hint": "qwedit_generate automatically starts qwedit-serve on GPU 0 (0 B VRAM when idle).",
            }
        return {"running": True, "url": self.settings.url, "available_models": available_models, **h}

    def unload(self, _args: dict[str, Any]) -> dict[str, Any]:
        if self.health(timeout=2.0) is None:
            return {"ok": True, "running": False, "loaded": False, "engine_mib": 0.0}
        return self._call("/v1/unload", body={}, method="POST")


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


TOOLS: dict[str, tuple[str, dict[str, Any]]] = {
    "qwedit_generate": (
        "Generate an image locally on a CUDA GPU using Qwedit (zero-Python "
        "C++/CUDA MOSS-Image-SFT 4-step engine, ~4.0 GiB peak VRAM, free and "
        "private). Excels at photorealism, crisp bilingual English/Chinese typography (put exact "
        "text in quotes), and structured MOSS JSON bounding-box layout prompts "
        "(bbox_coord_space='abs_centralized', bbox_format='yxyx'). Automatically starts "
        "qwedit-serve on demand with 5-minute idle VRAM auto-unload. Returns the absolute PNG path "
        "and a MEDIA:<path> tag for attaching/displaying the image.",
        {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "Detailed image description in natural language, or a MOSS JSON layout "
                        "string with summary.caption, items, bbox_coord_space='abs_centralized', "
                        "and bbox_format='yxyx'."
                    ),
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Optional packed model folder name from qwedit_status.available_models "
                        "(e.g. 'moss-sft-4step-q4' for 4-step typography/layouts at 4.01 GiB, or "
                        "'moss-v12-dmd-q6' for 8-14 step DMD photorealism at 4.62 GiB)."
                    ),
                },
                "aspect_ratio": {
                    "type": "string",
                    "enum": ["1:1", "fast", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"],
                    "default": "1:1",
                    "description": (
                        "Convenient resolution preset when width/height are omitted: "
                        "1:1=1024x1024, fast=512x512, 16:9=1280x720, 9:16=720x1280, "
                        "4:3=1152x864, 3:4=864x1152, 3:2=1200x800, 2:3=800x1200."
                    ),
                },
                "width": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 1536,
                    "description": "Explicit width in pixels (snapped to a multiple of 16). Overrides aspect_ratio.",
                },
                "height": {
                    "type": "integer",
                    "minimum": 256,
                    "maximum": 1536,
                    "description": "Explicit height in pixels (snapped to a multiple of 16). Overrides aspect_ratio.",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "default": 4,
                    "description": "Denoising steps. Keep 4 (default) for the 4-step distilled LoRA pack.",
                },
                "guidance_scale": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 12.0,
                    "default": 1.0,
                    "description": "CFG guidance scale. Keep 1.0 for the 4-step distilled LoRA pack (CFG>1 doubles step time).",
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "Optional negative prompt (only active when guidance_scale > 1.0).",
                },
                "seed": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional fixed RNG seed for reproducible renders or prompt variations.",
                },
                "out_path": {
                    "type": "string",
                    "description": "Optional absolute output PNG path. Defaults to ~/.hermes/image_cache/qwedit_*.png.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    ),
    "qwedit_status": (
        "Check Qwedit local image-generation daemon status, active GPU, loaded model, and "
        "VRAM usage. Cheap read-only check — does not start the daemon or load weights.",
        {"type": "object", "properties": {}, "additionalProperties": False},
    ),
    "qwedit_unload": (
        "Immediately unload Qwedit model weights from GPU VRAM so engine VRAM drops "
        "to 0 MiB (keeping the lightweight HTTP daemon ready to reload on the next qwedit_generate).",
        {"type": "object", "properties": {}, "additionalProperties": False},
    ),
}


def register_tools(ctx: Any, client: Client) -> None:
    handlers = {
        "qwedit_generate": lambda args, **_: _json(client.generate(args)),
        "qwedit_status": lambda args, **_: _json(client.status(args)),
        "qwedit_unload": lambda args, **_: _json(client.unload(args)),
    }
    for name, (description, schema) in TOOLS.items():
        ctx.register_tool(
            name=name,
            toolset="qwedit",
            schema=dict(schema, description=description),
            handler=handlers[name],
            description=description,
            emoji="🎨",
        )
