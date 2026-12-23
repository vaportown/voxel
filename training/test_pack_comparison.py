from base64 import b64decode
from io import BytesIO
import json
import math
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import unittest
import wave

from training.pack_comparison import pack


def samples(uri):
    prefix, payload = uri.split(",", 1)
    if prefix != "data:audio/wav;base64":
        raise ValueError("Expected a WAV data URI")
    with wave.open(BytesIO(b64decode(payload, validate=True)), "rb") as audio:
        count = audio.getnframes()
        fmt = audio.getnchannels(), audio.getsampwidth(), audio.getframerate()
        return fmt, struct.unpack(f"<{count}h", audio.readframes(count))


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.rows = [{"split": "validation", "text": "Skip this."}]
        for i in range(1, 33):
            self.rows.append({"split": "test", "text": f"Sentence {i}."})
            if i % 4 == 1:
                (self.work / f"reference-{i}.f32").write_bytes(
                    struct.pack("<4f", 0, .25, -.5, .25))
                (self.work / f"take-{i}-delivery.f32").write_bytes(
                    struct.pack("<5f", 0, 0, -.004, 0, 0))

    def test_standalone_round_uses_held_out_indices_and_escaped_text(self):
        self.rows[1]["text"] = "Don’t </sCript><script>change()</script>."
        output = pack(self.work, self.rows, "delivery")
        self.assertEqual(output, self.work / "comparison.html")
        page = output.read_text(encoding="utf-8")
        self.assertIn('name="experiment" content="delivery"', page)
        self.assertNotIn('src="./compare.mjs"', page)
        self.assertEqual(page.lower().count("</script>"), 2)
        self.assertIn('<script type="module">', page)
        self.assertIn("export function init()", page)
        data = re.search(r'<script id="trials" type="application/json">(.*?)</script>', page)
        pairs = json.loads(data.group(1))
        self.assertEqual([r["text"] for r in pairs], [r["text"] for r in self.rows[1::4]])
        for pair in pairs:
            a, b = (samples(pair[key]) for key in ("kokoro", "voxel"))
            self.assertEqual(a[0], (1, 2, 24000))
            self.assertEqual(b[0], a[0])
            self.assertEqual((len(a[1]), len(b[1])), (4, 5))
            rms = [math.sqrt(sum(s*s for s in x) / len(x)) for x in (a[1], b[1])]
            self.assertAlmostEqual(*rms, delta=1)
            self.assertEqual(max(map(abs, a[1] + b[1])), int(0.97 * 32767))

    def test_reject_invalid_audio_and_incomplete_rounds(self):
        for bad in (b"", b"x", bytes(4), struct.pack("<f", math.nan), struct.pack("<f", math.inf)):
            (self.work / "reference-1.f32").write_bytes(bad)
            with self.assertRaises(ValueError):
                pack(self.work, self.rows, "delivery")
        with self.assertRaisesRegex(ValueError, "eight"):
            pack(self.work, self.rows[:5], "delivery")
        with self.assertRaisesRegex(ValueError, "variant"):
            pack(self.work, self.rows, "../other")
        self.assertFalse((self.work / "comparison.html").exists())
