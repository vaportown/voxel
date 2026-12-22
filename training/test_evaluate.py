import unittest

from training.evaluate import score


class BenchmarkTest(unittest.TestCase):
    def test_only_audio_identifiers_reach_the_decoder(self):
        inputs = [("She sang.", "first.f32"), ("Was it you?", "second.f32")]
        calls = []

        def recognize(file):
            calls.append(file)
            return {"first.f32": " SHE   sang ", "second.f32": "was it me"}[file]

        self.assertEqual(score(recognize, inputs), {
            "words": 5, "word_edits": 1, "characters": 18, "character_edits": 3,
            "sentences": 2, "exact": 1,
        })
        self.assertEqual(calls, ["first.f32", "second.f32"])
