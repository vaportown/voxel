import unittest

from .shape_oracle import ENVELOPE, NAMES, SWAPS, differences


class ShapeOracle(unittest.TestCase):
    def test_both_shape_paths_recover_the_same_full_change(self):
        rows = [dict(text="A dog.", heard={n: dict(ctc="a dog", whisper="a") for n in ENVELOPE},
                     quality={n: dict(utmos=1 + i / 2) for i, n in enumerate(ENVELOPE)})]
        rows[0]["heard"]["full"]["ctc"] = "dog"
        results = differences(rows, SWAPS)
        for path in [("levelOnPrediction", "broadOnTeacher", "fineOnTeacher"),
                     ("broadOnPrediction", "fineOnPrediction", "levelOnFull")]:
            self.assertEqual(sum(results[k]["utmosDelta"] for k in path),
                             results["fullAndLevel"]["utmosDelta"])
            self.assertEqual(sum(results[k]["ctc"]["wer_delta"] for k in path), .5)

    def test_paired_changes_follow_factor_direction_and_count_actual_words(self):
        rows = []
        for text in ["Our dog.", "The sky is blue."]:
            heard = {n: dict(ctc=text[:-1].lower(), whisper="") for n in NAMES}
            quality = {n: dict(utmos=2.) for n in NAMES}
            rows.append(dict(text=text, heard=heard, quality=quality))
        rows[0]["heard"]["predictedProgrammed"]["ctc"] = "dog"
        rows[0]["quality"]["predictedMeasured"]["utmos"] = 3.
        change = differences(rows)
        effect = change["pitchOnPrediction"]
        self.assertEqual((effect["utmosDelta"], effect["higher"], effect["lower"]), (.5, 1, 0))
        self.assertAlmostEqual(effect["ctc"]["wer_delta"], -1 / 6)
        self.assertAlmostEqual(change["voicing"]["ctc"]["wer_delta"], 1 / 6)
        self.assertEqual(change["pitchOnTeacher"]["utmosDelta"], 0)
        self.assertEqual(change["spectrumOnMeasured"]["utmosDelta"], -.5)
