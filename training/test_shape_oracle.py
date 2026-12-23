import unittest

from .shape_oracle import NAMES, differences


class ShapeOracle(unittest.TestCase):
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
