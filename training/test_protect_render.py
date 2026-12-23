from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
import unittest

from . import protect, tournament as t, vocoder


@unittest.skipUnless(find_spec("numpy"), "CPU evaluation")
class Protection(unittest.TestCase):
    def test_shared_decode_with_and_without_the_regression_sentinel(self):
        import numpy as np
        rows = [dict(set="benchmark", index=i, text="Mother says the soup is cold.", names=names)
                for i, names in enumerate([["pr1", "vc1", "sm2", "base"], ["pr1", "vc1", "sm2"]])]
        # Render synthetic tones on the actual phone clock, with a small
        # stub for the decoder and no teacher or recognizer downloads.
        script = """
          import { main } from "./lab-render.mjs";
          import { plan } from "../plan.mjs";
          const factory = () => (name, line) => {
            if (!["fd1","sm2","base"].includes(name)) throw Error("Unexpected voice");
            const samples = Math.ceil(plan(line).seconds*24000);
            return Float32Array.from({length:samples},(_,i) => .2*Math.sin(i));
          };
          for (const part of ["0","1"]) main(process.argv[1], "regression", part, factory);
        """
        engines = dict.fromkeys(("ctc", "whisper"), SimpleNamespace(recognizer=lambda _: lambda f: "speech"))
        with TemporaryDirectory() as tmp, patch.object(t.bench, "ENGINES", engines), \
                patch.object(vocoder, "predictor") as predictor:
            predictor.return_value.side_effect = lambda x: x * .5
            root = Path(tmp)
            (root / "cmudict.dict").write_text("cold K OW1 L D\n")
            t.bench.save(root / "regression.json", rows)
            subprocess.run(["node", "--input-type=module", "-e", script, tmp],
                           cwd=Path(__file__).parent, check=True)
            for i, case in enumerate(rows):
                t.worker(root, "regression", i)
                r = t.load(root, f"regression-{i}-heard")[str(i)]
                self.assertEqual(list(r["heard"]), case["names"])
                m = r["audio"]
                self.assertEqual(list(m), case["names"])
                self.assertLess(m["pr1"]["cue"]["burst"]["sumDb"], m["vc1"]["cue"]["burst"]["sumDb"])
                self.assertAlmostEqual(m["vc1"]["ms"] + m["pr1"]["correctionMs"], m["pr1"]["ms"])
            self.assertEqual(predictor.return_value.call_count, 2)

    def test_fresh_panel_uses_the_filtered_signal_once(self):
        import numpy as np
        with TemporaryDirectory() as tmp, patch.object(vocoder, "predictor") as predictor:
            root = Path(tmp)
            rows = protect.sentences("fieldprotect")[:1]
            info = {"0": dict(metrics={"fd1": dict(ms=1), "sm2": dict(ms=3)}, samples=1200,
                              obstruents=[[.01,.03,"fricative"]])}
            def path(i, n):
                return root / n
            x = np.linspace(-.25,.25,1200, dtype="<f4")
            x.tofile(path(0, "fd1"))
            predictor.return_value.side_effect = lambda x: x * .5
            protect.render(root, [0], rows, info, path, regression=False)
            predictor.return_value.assert_called_once()
            np.testing.assert_array_equal(predictor.return_value.call_args.args[0], x)
            self.assertEqual(list(info["0"]["metrics"]), list(protect.NAMES[:-1]))
            for mode in protect.MODES:
                self.assertEqual(path(0,mode).stat().st_size, x.nbytes)
            np.testing.assert_array_equal(np.fromfile(path(0,"vc1"), dtype="<f4"), x*.5)
