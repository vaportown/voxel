from importlib.util import find_spec
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import resynthesis, sweep, tournament, vocoder, phase_audit


class Resynthesis(unittest.TestCase):
    def test_fixed_panels(self):
        self.assertEqual(resynthesis.sentences(), resynthesis.sentences("resynthesis"))
        texts = set()
        for panel in ("resynthesis", "rebuild", "restore"):
            rows = resynthesis.sentences(panel)
            self.assertEqual([r["set"] for r in rows], ["ordinary"] * 24 + ["transitions"] * 24)
            self.assertTrue(all(r["names"] == list(resynthesis.NAMES) for r in rows))
            texts.update(r["text"] for r in rows)
        self.assertEqual(len(texts), 144)
        with self.assertRaises(ValueError):
            resynthesis.sentences("field")

    @unittest.skipUnless(find_spec("numpy"), "CPU speech worker")
    def test_render_reuses_both_voices_and_preserves_order_for_the_collector(self):
        import numpy as np
        rows = resynthesis.sentences()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def path(i,n):
                return root/f"fresh-{i}-{n}.f32"

            info = {"2":dict(samples=1248, metrics={n:dict(ms=20.,rms=.1,peak=.2,rail=0) for n in ("fd1","sm2")})}
            for n,v in (("fd1",.12),("sm2",.23)):
                np.full(1248,v,dtype=np.float32).tofile(path(2,n))
            with patch.object(vocoder,"predictor",return_value=lambda x:-x):
                resynthesis.render(root,[2],rows,info,path)
            for variant,n in resynthesis.SOURCES.items():
                actual = np.fromfile(path(2,variant),dtype="<f4")
                np.testing.assert_array_equal(actual,-np.fromfile(path(2,n),dtype="<f4"))
            self.assertEqual(list(info["2"]["metrics"]), list(resynthesis.NAMES[:-1]))
            info["2"]["metrics"] = {n: info["2"]["metrics"][n] for n in ("fd1", "sm2")}
            with patch.object(vocoder,"predictor",return_value=lambda x:x), self.assertRaisesRegex(ValueError, "Invalid resynthesis"):
                resynthesis.render(root,[2],rows,info,path)

    @unittest.skipUnless(find_spec("numpy"), "CPU speech worker")
    def test_regression_decodes_only_the_requested_voices(self):
        import numpy as np
        # Exercise the actual shard writers with fixed signals, without loading
        # any speech models. Include a sentinel and the reverse condition order.
        cases = [dict(set="benchmark", index=i, text="Mother says the soup is cold.", names=names)
                 for i, names in enumerate([["vc1", "sm2", "base"], ["sm2", "vc1"]])]
        script = """
          import { main } from "./lab-render.mjs";
          const amplitudes = {fd1: .25, sm2: .125, base: .0625};
          const factory = () => name => new Float32Array(1024).fill(amplitudes[name]);
          for (const part of ["0", "1"]) main(process.argv[1], "regression", part, factory);
        """
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "cmudict.dict").write_text("cold K OW1 L D\n")
            tournament.bench.save(work / "regression.json", cases)
            subprocess.run(["node", "--input-type=module", "-e", script, tmp],
                           cwd=Path(__file__).parent, check=True)

            def decode(path):
                x = np.fromfile(path, dtype="<f4")
                self.assertEqual(len(x), 1024)
                return {-.25: "candidate", .125: "reference", .0625: "baseline"}[float(x[0])]

            engines = dict.fromkeys(("ctc", "whisper"), SimpleNamespace(recognizer=lambda _: decode))
            with patch.object(vocoder, "predictor", return_value=lambda x: -x), \
                    patch.object(tournament.bench, "ENGINES", engines), \
                    patch.object(tournament.teacher, "synthesizer", side_effect=AssertionError):
                for i, row in enumerate(cases):
                    self.assertFalse((work / f"regression-{i}-vc1.f32").exists())
                    raw = tournament.load(work, f"regression-{i}-audio")[str(i)]["metrics"]
                    tournament.worker(work, "regression", i)
                    result = tournament.load(work, f"regression-{i}-heard")[str(i)]
                    self.assertEqual(list(result["audio"]), row["names"])
                    self.assertEqual(list(result["heard"]), row["names"])
                    self.assertEqual(result["heard"]["vc1"], dict.fromkeys(engines, "candidate"))
                    self.assertEqual(result["heard"]["sm2"], dict.fromkeys(engines, "reference"))
                    self.assertFalse((work / f"regression-{i}-vc0.f32").exists())
                    audio = result["audio"]["vc1"]
                    self.assertEqual((audio["rms"], audio["peak"], audio["rail"]), (.25, .25, 0))
                    self.assertEqual(audio["seconds"], 1024 / 24000)
                    self.assertEqual(audio["ms"], raw["fd1"]["ms"] + audio["vocoderMs"])
                    actual = {k: v for k, v in row.items() if k != "names"}
                    sweep.check_row(row, dict(actual, **result), "regression")
                (work / "regression-0-fd1.f32").write_bytes(b"short")
                with self.assertRaisesRegex(ValueError, "input length"):
                    tournament.worker(work, "regression", 0)

    @patch.object(phase_audit,"DRAWS",80)
    def test_time_excludes_loading_and_counts_the_source_once(self):
        cases = resynthesis.sentences()
        rows = []
        for row in cases:
            r = row.copy()
            names = r.pop("names")
            r["heard"] = {n:dict(ctc="",whisper="") for n in names}
            r["audio"] = {n:dict(ms=10.,rms=.1,peak=.2,rail=0) for n in names[:-1]}
            for name in ("vc1","vc0"):
                r["audio"][name].update(ms=25.,vocoderMs=15.,seconds=1.5)
            r["quality"] = {n:dict(utmos=3.,equalEdges=3.) for n in names}
            sweep.check_row(row,r,"fresh")
            rows.append(r)
        report = dict(rows=rows,winner="vc1")
        audit = resynthesis.summarize(report)
        with self.assertRaises(ValueError):
            resynthesis.summarize(report, "rebuild")
        for panel in ("rebuild", "restore"):
            new_rows = [dict(r, text=c["text"]) for r, c in zip(rows, resynthesis.sentences(panel), strict=True)]
            self.assertEqual(resynthesis.summarize(dict(report, rows=new_rows), panel)["cost"], audit["cost"])
        self.assertEqual(audit["cost"]["vc1"]["extraMsPerSecond"],10.)
        self.assertAlmostEqual(audit["cost"]["vc0"]["totalMsPerSecond"],25/1.5)
        rows[0]["audio"]["vc0"]["ms"] = 40.
        with self.assertRaises(ValueError):
            resynthesis.summarize(report)

    @patch.object(phase_audit, "DRAWS", 80)
    def test_confirmation_preserves_panel_and_group_counts(self):
        def make(panel):
            rows = resynthesis.sentences(panel)
            for row in rows:
                names = row.pop("names")
                row["heard"] = {n: dict(whisper="", ctc="") for n in names}
                row["quality"] = {n: dict(utmos=2., equalEdges=3.) for n in names}
                # A fixed effect within each stratum makes every paired
                # bootstrap draw equal if and only if strata are preserved.
                if panel == "restore" and row["set"] == "ordinary":
                    row["quality"]["vc1"]["utmos"] += 1.
            return dict(run="17", commit="abc", winner="vc1", selectionRun="fixed-resynthesis", rows=rows)

        first, second = make("rebuild"), make("restore")
        scores = resynthesis.confirmation(first, second)
        for key, delta in (("combined", .25), ("ordinary", .5), ("transitions", 0.)):
            self.assertEqual(scores[key]["paired"]["sm2"]["utmos"]["ci95"], [delta, delta])
        self.assertEqual(scores["combined"]["words"], 587)
        for invalid in (dict(second, run="18"), dict(second, winner="vc0"), first, make("resynthesis")):
            with self.assertRaises(ValueError):
                resynthesis.confirmation(first, invalid)
