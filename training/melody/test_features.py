"""Check causal controls and invertible pitch encodings without fitting a model."""

import unittest

from training.melody.features import features, midi, rules


class FeatureTest(unittest.TestCase):
    def test_recover_pitches_and_tonic(self):
        self.assertEqual([midi(d, 60) for d in [-8, -1, 0, 7]], [47, 59, 60, 72])
        for tonic in (58, 60, 65):
            for degree in range(-7, 8):
                prefix = [degree, 2, -1]
                target = [midi(d, tonic) for d in prefix]
                for variant in ("absolute", "interval", "degree"):
                    x = features(prefix, [1] * 3, tonic, variant)
                    self.assertEqual(x[4:], [0.0] * 8)
                    self.assertEqual(round(x[3] * 12 + 60), tonic)
                    if variant == "absolute":
                        decoded = [round(v * 12 + 60) for v in x[:3]]
                    elif variant == "interval":
                        last = round(x[2] * 12 + tonic)
                        decoded = [round(v * 12 + last) for v in x[:2]] + [last]
                    else:
                        decoded = [midi(round(v * 7), tonic) for v in x[:3]]
                    self.assertEqual(decoded, target)

    def test_copy_prefers_length_then_recency(self):
        self.assertEqual(rules([0, 1, 2]), {"pair": 0, "copy": 0, "motion": 1, "repeat": 0})
        self.assertEqual(rules([0, 1, 3, 1, 5, 0, 1])["copy"], 2)
        self.assertEqual(rules([0, 1, 3, 0, 1, 5, 0, 1])["copy"], 4)
        self.assertEqual(rules([2, 2, 2])["copy"], 0)

    def test_programmed_linear_logits(self):
        for step in range(-14, 15):
            predictions = rules([0, 0, step])
            for name, x in (("motion", step), ("repeat", 0)):
                winner = max(range(-7, 8), key=lambda k: 2 * k * x - k * k)
                self.assertEqual(predictions[name], winner)

    def test_combined_is_union(self):
        def encode(name):
            return features([0, 2, 4, 3, 0, 2, 4], [1, 1, 1, 1, 1, 1, 2], 62, name)

        combined = encode("combined")
        self.assertEqual(len(combined), 12)
        self.assertTrue(all(isinstance(v, float) for v in combined))
        self.assertEqual(combined[:4], encode("degree")[:4])
        self.assertEqual(combined[4:], [0.5, 0, 1, 1, 1/3, 1/3, 0.75, -1/7])
        for name, start, end in (("rhythm", 4, 7), ("harmony", 7, 10), ("motif", 10, 12)):
            expected = encode("degree")
            expected[start:end] = combined[start:end]
            self.assertEqual(encode(name), expected)

    def test_bad_prefix(self):
        for beats in ([1, 1], [1, 1, 0], [1, 1, float("nan")]):
            with self.assertRaises(ValueError):
                features([0, 1, 2], beats, 60, "rhythm")
        with self.assertRaises(ValueError):
            features([0, 1, 2], [1] * 3, 60, "unknown")
