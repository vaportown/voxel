from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import rare_probe as probe, shape_check, tournament as t


class InputPairing(unittest.TestCase):
    def test_variant_and_compound_reach_both_front_ends(self):
        script = """
            import { main } from "./lab-render.mjs";
            const lines = [];
            const factory = () => (_, line) => {
              lines.push(line.map(row => row[2]));
              return Float32Array.of(.2);
            };
            for (const part of ["0", "1"]) main(process.argv[1], "fresh", part, factory);
            console.log(JSON.stringify(lines));
        """
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cmudict.dict").write_text(
                "read R EH1 D\nread(2) R IY1 D\nspace-ship S P EY1 S SH IH2 P\n")
            names = ["sm2", "teacher"]
            t.bench.save(root / "fresh.json", [
                dict(text="Read space ship.", input="read(2) space-ship.", names=names),
                dict(text="Read.", names=names)])
            lines = subprocess.check_output(["node", "--input-type=module", "-e", script, tmp], cwd=t.HERE)
            self.assertEqual(json.loads(lines), [["ɹid", "speɪs", "ʃɪp"], ["ɹɛd"]])
            self.assertEqual(t.load(root, "fresh-0-audio")["0"]["input"], "ɹˈiːd spˈAsʃˌɪp.")
            self.assertEqual(t.load(root, "fresh-1-audio")["1"]["input"], "ɹˈɛd.")


class RareProbe(unittest.TestCase):
    def test_spacing_requires_full_tokens_in_order(self):
        for text in ("the SUNFLOWER", "sun-flower", "Sun  Flower", "sun flower today"):
            self.assertTrue(probe.spacing_hit("sunflower", text))
        self.assertTrue(probe.spacing_hit("artist's", "ARTISTS"))
        self.assertTrue(probe.spacing_hit("ice cream", "icecream"))
        for text in ("", "sun flowers", "as unflower", "sun and flower", "flower sun"):
            self.assertFalse(probe.spacing_hit("sunflower", text))

    def test_paired_report_preserves_raw_counts_and_the_locked_comparison(self):
        heldout = [dict(index=i, set="heldout", text="Our sunflower.", input="our sunflower(2).",
                        target="sunflower", cached={}) for i in range(50)]

        def decode(work, stage, cases, *, renderer):
            self.assertEqual((stage, renderer), ("fresh", "shape-render.mjs"))
            self.assertEqual(len(cases), 50)
            for row in cases:
                self.assertNotIn("cached", row)
                self.assertEqual(row["input"], "our sunflower(2).")
                names = row.pop("names")
                self.assertEqual(names, ["wb1", "sm2", "teacher"])
                row["heard"] = {n: dict(ctc="our sunflower", whisper="our sunflower") for n in names}
            cases[0]["heard"]["wb1"]["ctc"] = "our sun flower"
            cases[1]["heard"]["teacher"]["ctc"] = "our"
            cases[2]["heard"]["teacher"]["ctc"] = cases[2]["heard"]["wb1"]["ctc"] = ""
            return cases

        def rate(work, rows):
            for row in rows:
                row["quality"] = {n: dict(utmos=3., equalEdges=3.25) for n in row["heard"]}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cache").mkdir()
            (root / "out").mkdir()
            t.bench.save(root / "out/locked.json", dict(run="selection"))
            pins = {}
            for name in ("adapt-report.json", "plan.json"):
                (root / "cache" / name).write_bytes(b"test")
                pins[name] = sha256(b"test").hexdigest()
            with patch.dict(t.PINS, pins), patch.dict(os.environ, GITHUB_RUN_ID="run", GITHUB_SHA="sha"), \
                    patch.object(shape_check, "verify", return_value=("wb1", "sm2")) as verify, \
                    patch.object(t, "previous", return_value=dict(heldout=heldout, benchmark=[{}])), \
                    patch.object(t.quality96, "prefetch") as prefetch, patch.object(t, "run", decode), \
                    patch.object(shape_check, "rate", rate), patch("builtins.print"):
                probe.main(root)
                verify.assert_called_once_with(root, words=True)
                prefetch.assert_called_once_with(root, reference=True)
                (root / "cache/plan.json").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "metadata"):
                    probe.cases(root, "wb1", "sm2")
            data = t.load(root / "out", "rare")
            self.assertEqual((data["run"], data["selectionRun"]), ("run", "selection"))
            self.assertEqual(data["quality"]["wb1"], 3.)
            self.assertEqual(data["equalEdges"]["teacher"], 3.25)
            self.assertNotIn("paired", data["scores"]["sm2"]["ctc"])
            self.assertEqual(data["scores"]["wb1"]["ctc"]["word_edits"], 4)
            self.assertEqual(data["scores"]["wb1"]["ctc"]["hits"], 48)
            self.assertEqual(data["targets"]["wb1"]["ctc"],
                             dict(hits=48, spacingHits=49, teacherHits=48,
                                  missedWhenTeacherHit=1, missedByBoth=1, hitWhenTeacherMissed=1))
            self.assertEqual(data["targets"]["wb1"]["whisper"]["hits"], 50)
            data["rows"][0]["heard"].pop("teacher")
            with self.assertRaises(ValueError):
                probe.report(data["rows"], "wb1", "sm2")
            with self.assertRaises(ValueError):
                probe.report(data["rows"][1:], "wb1", "sm2")
