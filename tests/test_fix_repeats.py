"""Tests for fix_repeats. Run from the repo root: python3 -m unittest discover tests"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fix_repeats as fr  # noqa: E402


def pattern(n, every=4, motion=3.0):
    """Luma diffs for n frames where every `every`-th frame repeats its predecessor."""
    return [None] + [0.05 if k % every == 0 else motion for k in range(1, n)]


class PlanTests(unittest.TestCase):
    def test_fills_every_single_repeat_between_its_neighbours(self):
        d = pattern(25)
        plan = fr.plan_fills(d, [0.0] * 25)
        self.assertEqual([f["frame"] for f in plan["fills"]], [4, 8, 12, 16, 20])
        self.assertEqual(plan["fills"][0], {"frame": 4, "a": 3, "b": 5, "t": 0.5})
        self.assertEqual(plan["cuts"], [])

    def test_no_fill_next_to_a_cut(self):
        d = pattern(25)
        h = [0.0] * 25
        h[9] = 0.5  # frame 9 starts a new shot, right after the repeat at 8
        plan = fr.plan_fills(d, h)
        self.assertEqual(plan["cuts"], [9])
        self.assertNotIn(8, [f["frame"] for f in plan["fills"]])
        self.assertIn({"frames": [8, 8], "why": "next to a cut"}, plan["skipped"])

    def test_explicit_cuts_override_detection(self):
        d = pattern(25)
        h = [0.0] * 25
        h[9] = 0.5
        plan = fr.plan_fills(d, h, cuts=[13])
        self.assertEqual(plan["cuts"], [13])
        self.assertIn(8, [f["frame"] for f in plan["fills"]])
        self.assertNotIn(12, [f["frame"] for f in plan["fills"]])

    def test_two_frame_run_gets_thirds(self):
        d = [None, 3, 3, 0.1, 0.1, 3, 3]
        plan = fr.plan_fills(d, [0.0] * 7)
        self.assertEqual([(f["frame"], f["a"], f["b"], f["t"]) for f in plan["fills"]],
                         [(3, 2, 5, 0.3333), (4, 2, 5, 0.6667)])

    def test_long_holds_and_still_shots_are_left_alone(self):
        hold = [None, 3, 3] + [0.1] * 5 + [3, 3]
        self.assertEqual(fr.plan_fills(hold, [0.0] * len(hold))["skipped"][0]["why"], "long hold")
        still = [None, 0.6, 0.6, 0.1, 0.6, 0.6]
        self.assertEqual(fr.plan_fills(still, [0.0] * len(still))["skipped"][0]["why"], "still shot")

    def test_skip_ranges(self):
        d = pattern(25)
        plan = fr.plan_fills(d, [0.0] * 25, skip=frozenset(fr.parse_ranges("7-13")))
        self.assertEqual([f["frame"] for f in plan["fills"]], [4, 16, 20])
        self.assertEqual(fr.parse_ranges("1-3, 7"), {1, 2, 3, 7})


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class DetectionTests(unittest.TestCase):
    """End to end detection on a synthetic clip: 18 fps motion padded to 24 fps, then a hard cut."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.clip = os.path.join(cls.tmp, "clip.mkv")
        src = "testsrc2=size=320x180:rate=18:duration=2"
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", src, "-f", "lavfi", "-i", src,
            "-filter_complex",
            "[0:v]fps=24[a];[1:v]negate,hue=h=120,fps=24[b];[a][b]concat=n=2:v=1[v]",
            "-map", "[v]", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", cls.clip], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_finds_repeats_and_the_cut(self):
        d = fr.luma_diffs(self.clip)
        h = fr.hist_diffs(self.clip)
        self.assertEqual(len(d), 96)
        self.assertEqual(len(h), 96)
        repeats = [k for k in range(1, 96) if d[k] < fr.REPEAT]
        self.assertAlmostEqual(len(repeats) / 95, 0.25, delta=0.03)  # 1 in 4
        plan = fr.plan_fills(d, h)
        self.assertEqual(plan["cuts"], [48])  # second shot starts at 2 s * 24 fps
        filled = {f["frame"] for f in plan["fills"]}
        self.assertTrue(filled and filled <= set(repeats))
        for f in plan["fills"]:  # never interpolate across the cut
            self.assertTrue(f["b"] < 48 or f["a"] >= 48)

    def test_dry_run_cli(self):
        self.assertEqual(fr.main([self.clip, "--dry-run"]), 0)


if __name__ == "__main__":
    unittest.main()
