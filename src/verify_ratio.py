#!/usr/bin/env python3
"""Verify that a generated video meets a challenge's minimum AI-generation ratio.

The manifest describes every clip used in the final cut and the length of the
finished video. This tool computes how much of the final runtime was generated
by a given family of models (for example Wan 3.0) and exits non-zero when the
ratio is below the required threshold, so it can run as a CI gate.

Manifest format (UTF-8 JSON):

    {
      "final_duration_s": 30.0,
      "clips": [
        {"id": "clip1", "model": "video_wan_3_0", "duration_s": 15.0},
        {"id": "card",  "model": "html_card",       "duration_s": 7.5}
      ]
    }

Usage:
    python verify_ratio.py manifest.json --family video_wan_3_0 --min-ratio 0.75
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Variants that count as the same model family.
FAMILY_ALIASES = {
    "video_wan_3_0": {"video_wan_3_0", "video_wan_3_0_fast"},
    "video_wan_3_0_fast": {"video_wan_3_0_fast", "video_wan_3_0"},
}


@dataclass
class Clip:
    id: str
    model: str
    duration_s: float


def load_manifest(path: Path) -> tuple[float, list[Clip]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "final_duration_s" not in data:
        raise ValueError("manifest is missing 'final_duration_s'")
    final_duration = float(data["final_duration_s"])
    if final_duration <= 0:
        raise ValueError("'final_duration_s' must be greater than zero")
    clips = [
        Clip(
            id=str(item.get("id", index)),
            model=str(item["model"]),
            duration_s=float(item["duration_s"]),
        )
        for index, item in enumerate(data.get("clips", []))
    ]
    if not clips:
        raise ValueError("manifest contains no clips")
    for clip in clips:
        if clip.duration_s < 0:
            raise ValueError(f"clip {clip.id} has a negative duration")
    return final_duration, clips


def family_of(model: str) -> set[str]:
    return FAMILY_ALIASES.get(model, {model})


def count_family(clips: list[Clip], family: str) -> float:
    target = family_of(family)
    return sum(c.duration_s for c in clips if c.model in target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--family", default="video_wan_3_0",
                        help="model family that counts as AI-generated footage")
    parser.add_argument("--min-ratio", type=float, default=0.75,
                        help="minimum required share of the final runtime")
    args = parser.parse_args(argv)

    try:
        final_duration, clips = load_manifest(args.manifest)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    covered = count_family(clips, args.family)
    ratio = covered / final_duration if final_duration else 0.0
    used = sum(c.duration_s for c in clips)

    print(f"final duration : {final_duration:.2f} s")
    print(f"clips used     : {used:.2f} s across {len(clips)} clip(s)")
    print(f"{args.family:<18}: {covered:.2f} s")
    print(f"ratio          : {ratio * 100:.1f} % (required >= {args.min_ratio * 100:.0f} %)")

    if used > final_duration + 0.05:
        print("error: clip durations exceed the final runtime", file=sys.stderr)
        return 1
    if ratio < args.min_ratio:
        print("error: ratio below the required threshold", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
