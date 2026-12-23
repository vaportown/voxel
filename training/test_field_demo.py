from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
import wave

from . import field_demo, resynthesis


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class FieldDemo(unittest.TestCase):
    def test_same_voices_and_positions_after_partition(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for parts in (1, 2):
                rows = resynthesis.sentences("rebuild")[::parts]
                (root / "fresh.json").write_text(json.dumps(rows))
                for i in (0, 2, 24, 26):
                    for name in resynthesis.NAMES:
                        np.full(80, .25, dtype="<f4").tofile(root / f"fresh-{i//parts}-{name}.f32")
                dest = root / str(parts)
                field_demo.export(root, dest, parts)
                self.assertEqual(sorted(p.stem for p in dest.iterdir()), ["clips", "fd1", "sm2", "vc0", "vc1"])
                with wave.open(str(dest / "vc1.wav")) as clip:
                    self.assertEqual((clip.getframerate(), clip.getnframes()), (24000, 18320))
                (root / "fresh-0-vc1.f32").write_bytes(b"")
                with self.assertRaises(ValueError):
                    field_demo.export(root, root / f"bad-{parts}", parts)
            for file in (root / "1").iterdir():
                self.assertEqual(file.read_bytes(), (root / "2" / file.name).read_bytes())
