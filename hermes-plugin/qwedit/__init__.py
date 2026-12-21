"""Qwedit plugin: local MOSS-Image generation backed by the resident qwedit-serve C++/CUDA daemon."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .tools import Client, Settings, register_tools

__all__ = ["register"]


def register(ctx: Any) -> None:
    settings = Settings.from_context(ctx)
    client = Client(settings)
    register_tools(ctx, client)
    skill_path = Path(__file__).parent / "skills" / "qwedit" / "SKILL.md"
    if skill_path.exists():
        ctx.register_skill(
            name="qwedit-image-gen",
            path=skill_path,
            description=(
                "Use when generating local images on a CUDA GPU via Qwedit "
                "(MOSS-Image-SFT 4-step, bilingual text rendering, JSON bounding-box layouts)."
            ),
        )
