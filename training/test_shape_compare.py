import unittest
from .shape_compare import choose


def result(name, ctc, whisper, quality):
    return dict(id=name, words=308, raw=ctc + whisper, bounded=ctc + whisper,
                ctc=ctc, whisper=whisper, utmos=quality, characters=100)


class Comparison(unittest.TestCase):
    def test_no_trade_across_recognizers(self):
        base = result("k4", 39, 18, 2.66)
        rejected = [base, result("eg0", 40, 14, 2.71), result("h2", 27, 19, 2.7),
                    result("wt0", 39, 18, 2.9), result("eg1", 31, 16, 2.62)]
        self.assertIsNone(choose(rejected))
        self.assertEqual(choose(rejected + [result("h1", 37, 18, 2.65)]), "h1")


class ReservedPrompts(unittest.TestCase):
    def test_next_panel_is_disjoint_from_both_speech_panels(self):
        from . import shape_audit, phase_audit, tournament
        import re
        data = tournament.load(tournament.HERE, "shape-holdback")
        self.assertEqual(set(data), set(phase_audit.SETS))
        triples = set()

        def phrases(text):
            words = text[:-1].lower().split()
            return set(zip(words, words[1:], words[2:]))

        for _, text in phase_audit.manifest() + shape_audit.manifest():
            triples.update(phrases(text))
        for sentences in data.values():
            self.assertEqual(len(sentences), 24)
            for text in sentences:
                self.assertTrue(re.fullmatch(r"[A-Z][a-z]*(?: (?:[a-z]+|I)){4,8}[.?]", text))
                self.assertFalse(phrases(text) & triples)
                triples.update(phrases(text))
