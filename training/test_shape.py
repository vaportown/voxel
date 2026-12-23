import unittest

from . import phase_audit, shape


class TestSearch(unittest.TestCase):
    def test_disjoint_panels(self):
        panels = [shape.prompts(["m4"], i) for i in (0, 1)]
        for panel in panels:
            self.assertEqual(len(panel), 24)
            self.assertEqual(sum(r["set"] == "ordinary" for r in panel), 12)
        self.assertEqual({r["text"] for panel in panels for r in panel},
                         {text for _, text in phase_audit.manifest()})

    def test_bounded_edits(self):
        rows = [dict(text="I see.", heard={"m4": dict(ctc="i see", whisper="and a a a")},
                     quality={"m4": dict(utmos=2.)})]
        entry, = shape.ranking(rows, ["m4"])
        self.assertEqual((entry["bounded"], entry["raw"], entry["words"]), (2, 4, 2))
