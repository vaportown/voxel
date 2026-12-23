from copy import deepcopy
import unittest

from . import benchmark96 as bench, paired_96


def fixture():
    rows = []
    for prompt in bench.corpus():
        text = prompt["text"][:-1].lower()
        heard = {n: dict(ctc=text, whisper=text) for n in ("trial", "control", "base")}
        heard["base"]["ctc"] = ""
        rows.append(dict(set="benchmark", heard=heard, **prompt))
    rows[0]["heard"]["control"]["ctc"] += " extra"
    rows[-1]["heard"]["trial"]["whisper"] += " extra"
    scores = {n: {e: dict(word_edits=int((n == "control") == (e == "ctc")), words=658)
                  for e in bench.ENGINES} for n in ("trial", "control")}
    return dict(rows=rows, winner="trial", comparison="control", scores=dict(benchmark=scores))


class PairedBenchmark(unittest.TestCase):
    def test_direct_comparison_ignores_historical_base_and_preserves_direction(self):
        data = fixture()
        scores = paired_96.compare(data)["scores"]
        self.assertEqual(scores["ctc"]["better"], 1)
        self.assertEqual(scores["ctc"]["wer_delta"], -1 / 658)
        self.assertEqual(scores["whisper"]["worse"], 1)
        self.assertEqual(scores["whisper"]["wer_delta"], 1 / 658)
        self.assertEqual(scores["ctc"]["tied"], 95)
        self.assertEqual(scores["ctc"]["wer_delta_ci95"][1], 0)

    def test_rejects_mixed_reports_and_missing_transcripts(self):
        data = fixture()
        for change in (lambda d: d["rows"].reverse(), lambda d: d["rows"].pop(),
                       lambda d: d.update(comparison="trial"),
                       lambda d: d["rows"][0]["heard"]["control"].pop("ctc"),
                       lambda d: d["rows"][1]["heard"]["trial"].update(ctc="")):
            altered = deepcopy(data)
            change(altered)
            with self.assertRaises(ValueError):
                paired_96.compare(altered)
