"""Tests for the flova-qoder-video-pipeline helpers."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import make_subtitles  # noqa: E402
import verify_ratio  # noqa: E402


class SubtitleTests(unittest.TestCase):
    def write_manifest(self, payload) -> Path:
        directory = Path(tempfile.mkdtemp())
        path = directory / "cues.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_loads_sorted_cues(self):
        path = self.write_manifest([
            {"start": 5.0, "end": 7.0, "zh": "b", "en": "B"},
            {"start": 0.0, "end": 2.0, "zh": "a", "en": "A"},
        ])
        cues = make_subtitles.load_manifest(path)
        self.assertEqual([c.zh for c in cues], ["a", "b"])

    def test_rejects_overlapping_cues(self):
        path = self.write_manifest([
            {"start": 0.0, "end": 3.0, "zh": "a", "en": ""},
            {"start": 2.0, "end": 4.0, "zh": "b", "en": ""},
        ])
        with self.assertRaises(ValueError):
            make_subtitles.load_manifest(path)

    def test_rejects_too_short_cue(self):
        path = self.write_manifest([{"start": 0.0, "end": 0.3, "zh": "a", "en": ""}])
        with self.assertRaises(ValueError):
            make_subtitles.load_manifest(path)

    def test_timestamps(self):
        self.assertEqual(make_subtitles.srt_timestamp(3661.5), "01:01:01,500")
        self.assertEqual(make_subtitles.ass_timestamp(3661.5), "1:01:01.50")

    def test_writes_both_files(self):
        path = self.write_manifest([
            {"start": 0.0, "end": 2.5, "zh": "无限创造", "en": "Unlimited Creation"},
        ])
        cues = make_subtitles.load_manifest(path)
        out = path.with_suffix("")
        make_subtitles.write_ass(cues, out.with_suffix(".ass"), 1280, 720)
        make_subtitles.write_srt(cues, out.with_suffix(".srt"))
        ass = out.with_suffix(".ass").read_text(encoding="utf-8")
        srt = out.with_suffix(".srt").read_text(encoding="utf-8")
        self.assertIn("Style: ZH", ass)
        self.assertIn("无限创造", ass)
        self.assertIn("00:00:00,000 --> 00:00:02,500", srt)


class RatioTests(unittest.TestCase):
    def test_counts_family_including_fast_variant(self):
        clips = [
            verify_ratio.Clip("a", "video_wan_3_0", 15.0),
            verify_ratio.Clip("b", "video_wan_3_0_fast", 2.0),
            verify_ratio.Clip("c", "html_card", 13.0),
        ]
        covered = verify_ratio.count_family(clips, "video_wan_3_0")
        self.assertEqual(covered, 17.0)

    def test_example_manifest_passes_threshold(self):
        final_duration, clips = verify_ratio.load_manifest(
            ROOT / "examples" / "manifest.example.json"
        )
        covered = verify_ratio.count_family(clips, "video_wan_3_0")
        self.assertEqual(final_duration, 30.0)
        self.assertGreaterEqual(covered / final_duration, 0.75)

    def test_cli_fails_below_threshold(self):
        directory = Path(tempfile.mkdtemp())
        manifest = directory / "m.json"
        manifest.write_text(json.dumps({
            "final_duration_s": 10.0,
            "clips": [{"id": "a", "model": "video_wan_3_0", "duration_s": 1.0}],
        }), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(SRC / "verify_ratio.py"), str(manifest),
             "--family", "video_wan_3_0", "--min-ratio", "0.75"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("below the required threshold", result.stderr)


if __name__ == "__main__":
    unittest.main()
