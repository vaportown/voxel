from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import phase_check


class PhaseCheck(unittest.TestCase):
    def test_lock_requires_all_weights_and_recomputes_the_decision(self):
        a = dict(id="n5", words=120, bounded=24, raw=24, characters=52, utmos=2.2)
        b = dict(a, id="g4", bounded=22, utmos=2.0)
        self.assertEqual(phase_check.decision([a, b]), "n5")
        with self.assertRaises(ValueError):
            phase_check.decision([a, a])
        with TemporaryDirectory() as root:
            work = Path(root)
            out = work / "out"
            out.mkdir()
            pins = {}
            for name in ["context-net", "recurrent", "dilated"]:
                (out / (name + ".json")).write_text(name)
                pins[name] = sha256(name.encode()).hexdigest()
            manifest = dict(development=[b, a], winner="n5", sha256=pins)
            with self.assertRaises(ValueError):
                phase_check.lock(work, dict(manifest, winner="g4"))
            self.assertFalse((out / "locked.json").exists())
            self.assertEqual(phase_check.lock(work, manifest), "n5")
            (out / "dilated.json").write_text("changed")
            with self.assertRaises(ValueError):
                phase_check.lock(work, manifest)
