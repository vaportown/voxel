from importlib.util import find_spec
import unittest
from unittest.mock import patch

from . import lyric


class Lyric(unittest.TestCase):
    def test_panel(self):
        rows, filters = lyric.prompts()
        self.assertEqual(len(rows), 48)
        self.assertEqual(sum(len(r["text"].split()) for r in rows), 240)
        self.assertEqual(tuple(filters), ("thirdNotch", "lowNotch", "wideNotch"))
        self.assertEqual(rows[0]["names"], ("speechCore", "upper", *filters))
        self.assertEqual({(r["pitch"], r["ms"]) for r in rows},
                         {(53, 300), (53, 500), (65, 300), (65, 500)})

    def test_missing_and_gross_pitch_count_for_both_trackers(self):
        row = dict(targets=[450]*4, tracks={"upper": [225, 150, 450, 0]},
                   thirdDb={"upper": [-22, -23, -20, -18]},
                   audio={"upper": dict(peak=.6, rail=0, samples=9600)})
        stats = {"upper": dict(gross=2, frames=4, voiced=3)}
        local = dict(local=dict(gross=0, frames=4, voiced=2))
        with patch.object(lyric.shape_anchor, "diagnostics", return_value=local):
            result = lyric.diagnostics(stats, [row])["upper"]
        self.assertEqual((result["half"], result["third"], result["failed"]), (1, 1, 3))
        self.assertEqual(result["diagnostics"]["local"]["failed"], 2)
        self.assertEqual(result["medianThirdDb"], -21)

    def test_register_depth(self):
        previous = {row["text"] for split in ("lyric", "lyric-confirm") for row in lyric.prompts(split)[0]}
        rows, settings = lyric.prompts("lyric-bass")
        self.assertFalse(previous.intersection(row["text"] for row in rows))
        self.assertEqual(settings["halfDepth"], dict(settings["lowNotch"], lowDepth=.5))
        self.assertEqual(settings["fullDepth"], dict(settings["lowNotch"], lowDepth=1))

    def test_confirmation_locks_low_notch_and_uses_new_lyrics(self):
        development, filters = lyric.prompts()
        rows, selected = lyric.prompts("lyric-confirm")
        self.assertEqual(selected, {"lowNotch": filters["lowNotch"]})
        self.assertEqual({r["names"] for r in rows}, {("speechCore", "upper", "lowNotch")})
        self.assertEqual({r["set"] for r in rows}, {"lyric-confirm"})
        self.assertFalse({r["text"] for r in development} & {r["text"] for r in rows})
        self.assertEqual(len(rows), 48)

    def test_range_groups_repeats_and_compares_only_the_selected_depth(self):
        rows, filters = lyric.prompts("lyric-range")
        self.assertEqual(tuple(filters), ("lowNotch", "fullDepth"))
        self.assertEqual({r["names"] for r in rows}, {("speechCore", "upper", "lowNotch", "fullDepth")})
        self.assertEqual(len(rows), 48)
        for r in rows:
            text = r["text"][:-1].lower()
            low = r["pitch"] == 53
            r.update(targets=[300, 300], tracks=dict(lowNotch=[300, 150 if low else 300],
                                                    fullDepth=[300, 300]),
                     local=dict(lowNotch=dict(hz=[300, 300]), fullDepth=dict(hz=[300, 0 if low else 300])),
                     heard=dict(lowNotch=dict(ctc=text, whisper=text + " word"),
                                fullDepth=dict(ctc=text, whisper=text)),
                     audio=dict(lowNotch=dict(samples=7200, frames=2, sustainDb=-20),
                                fullDepth=dict(samples=7200, frames=2, sustainDb=-20.25 if low else -20)))
        paired = lyric.transfer(rows)
        self.assertEqual(paired["praat"]["groups"], 12)
        self.assertEqual(paired["praat"]["ci95"], [-.25, -.25])
        self.assertEqual(paired["local"]["ci95"], [.25, .25])
        self.assertEqual(paired["ctc"]["pairedGroups"]["wer_delta_ci95"], [0, 0])
        self.assertEqual(paired["whisper"]["pairedGroups"]["wer_delta_ci95"], [-.2, -.2])
        self.assertEqual(paired["matchedPower"], dict(performances=48, frames=96,
                                                      medianAbsDeltaDb=.125, maxAbsDeltaDb=.25))
        rows[-1]["audio"]["fullDepth"]["frames"] = 1
        with self.assertRaises(ValueError):
            lyric.transfer(rows)

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_per_condition_counts_and_grouped_transcript_pairs(self):
        for split in ("lyric", "lyric-confirm", "lyric-range"):
            with self.subTest(split=split):
                self.check_scores(split)

    def check_scores(self, split):
        rows, filters = lyric.prompts(split)
        names = rows[0]["names"]
        for r in rows:
            changed = r["pitch"] == 65 and r["ms"] == 500
            r.update(targets=[450, 450], tracks={}, thirdDb={}, oddHalfDb={}, audio={}, heard={}, local={})
            for n in names:
                altered = changed and n == "lowNotch"
                hz = [450, 150 if altered else 450]
                r["tracks"][n] = hz
                r["thirdDb"][n] = r["oddHalfDb"][n] = [-30, -35]
                r["audio"][n] = dict(peak=.6, rail=0, samples=9600, sustainDb=-20, frames=2)
                r["local"][n] = dict(hz=hz, similarity=[[.9, .8, .7]]*2)
                text = r["text"][:-1].lower()
                r["heard"][n] = dict(ctc=text, whisper=text + (" word" if altered else ""))
        result = lyric.summary(rows, names)
        if split == "lyric-range":
            self.assertEqual(result["vsLowNotch"]["fullDepth"]["praat"]["failedDelta"], -12)
            for pitch, delta in (("53", 0), ("65", -12)):
                self.assertEqual(result["byPitchVsLowNotch"][pitch]["local"]["failedDelta"], delta)
        self.assertEqual(set(result["vsUpper"]), set(filters))
        self.assertEqual(result["vsUpper"]["lowNotch"]["whisper"]["groups"], 12)
        self.assertEqual(result["stats"]["lowNotch"]["failed"], 12)
        pitch = result["pitchVsUpper"]["lowNotch"]["praat"]
        self.assertEqual((pitch["groups"], pitch["more"], pitch["failedDelta"]), (12, 12, 12))
        self.assertEqual(pitch["ci95"], [.125, .125])
        for condition, block in result["byScore"].items():
            expected = 12 if condition == "65-500" else 0
            self.assertEqual(block["stats"]["lowNotch"]["third"], expected)
            self.assertEqual(block["scores"]["lowNotch"]["whisper"]["word_edits"], expected)
            self.assertEqual(block["scores"]["lowNotch"]["ctc"]["word_edits"], 0)
