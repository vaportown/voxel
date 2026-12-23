import unittest
from . import shape, shape_select


class Shortlist(unittest.TestCase):
    def test_split_identity(self):
        rows = shape.prompts(["m4"], 1)
        for r in rows:
            r.update(quality={"m4": dict(utmos=2.5)}, heard={"m4": dict(ctc="", whisper="")})
        shape_select.check(rows, ["m4"], 1)
        with self.assertRaises(ValueError):
            shape_select.check(rows, ["m4"], 0)
        with self.assertRaises(ValueError):
            shape_select.check(rows, ["m4", "n5"], 1)
        rows[0]["quality"]["m4"]["utmos"] = float("nan")
        with self.assertRaises(ValueError):
            shape_select.check(rows, ["m4"], 1)
