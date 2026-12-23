from importlib.util import find_spec
import unittest
from unittest.mock import patch

from . import entry


class Entry(unittest.TestCase):
    def test_reuses_range_grid_and_checks_transcripts(self):
        rows, filters = entry.prompts()
        self.assertEqual(tuple(filters), ("sonorant", "gentleEntry", "fullEntry"))
        self.assertEqual(len(rows), 48)
        self.assertEqual({r["names"] for r in rows}, {entry.NAMES})
        for r in rows:
            r.update(heard={"fullDepth": dict(ctc="same", whisper="same")})
        before = entry.baseline_check(rows)
        rows[-1]["heard"]["fullDepth"]["ctc"] = ""
        self.assertNotEqual(entry.baseline_check(rows)["actual"], before["actual"])

    def test_confirm_uses_new_lyrics_and_only_the_selected_filter(self):
        previous, filters = entry.prompts()
        rows, selected = entry.prompts("entry-confirm")
        self.assertEqual(selected, {"fullEntry": filters["fullEntry"]})
        self.assertEqual({r["names"] for r in rows}, {("fullDepth", "fullEntry")})
        self.assertEqual({r["set"] for r in rows}, {"entry-confirm"})
        self.assertEqual(len(rows), 48)
        self.assertFalse({r["text"] for r in rows} & {r["text"] for r in previous})

    def test_attack_counts_include_missing_pitch_and_empty_takes(self):
        rows = [dict(attacks=[]), dict(attacks=[
            dict(target=400, oscillator=200, praat={"fullDepth": p}, local={"fullDepth": q})
            for p, q in [(400, 0), (200, 400), (0, 400)]])]
        stats = entry.attack_stats(rows, "fullDepth")
        self.assertEqual(stats["praat"]["frames"], 3)
        self.assertEqual(stats["praat"]["gross"], 1)
        self.assertEqual(stats["praat"]["missing"], 1)
        self.assertEqual(stats["praat"]["failed"], 2)
        self.assertEqual(stats["local"]["failed"], 1)
        self.assertEqual(stats["local"]["vsOscillator"]["failed"], 3)
        self.assertIsNone(entry.attack_stats(rows[:1], "fullDepth")["local"]["medianCents"])
        rows[1]["attacks"][0]["praat"]["fullDepth"] = float("nan")
        with self.assertRaises(ValueError):
            entry.attack_stats(rows, "fullDepth")

    @patch.object(entry.t.bench, "RESAMPLES", 50)
    def test_paired_intervals_separate_attacks_and_sustains(self):
        rows = []
        for pitch in (53, 65):
            for i in range(12):
                attack = dict(target=400, oscillator=400, praat={}, local={})
                r = dict(text=f"Line {i}.", pitch=pitch, attacks=[attack], targets=[400],
                         tracks={}, local={}, heard={})
                for n in entry.NAMES:
                    altered = n == "fullEntry" and pitch == 65
                    r["heard"][n] = dict(ctc=f"line {i}", whisper="line" if altered else f"line {i}")
                    r["tracks"][n] = [0 if altered else 400]
                    r["local"][n] = dict(hz=[400])
                    attack["praat"][n] = 400 if altered else 200
                    attack["local"][n] = 400
                rows.append(r)
        stats = entry.comparisons(rows)["fullEntry"]
        self.assertEqual(stats["praat"]["ci95"], [.5, .5])
        self.assertEqual(stats["attacks"]["praat"]["ci95"], [-.5, -.5])
        self.assertEqual(stats["local"]["failedDelta"], 0)
        self.assertEqual(stats["whisper"]["groups"], 12)
        self.assertEqual(stats["whisper"]["pairedGroups"]["word_edits_delta"], 12)
        names = ("fullDepth", "fullEntry")
        for row in rows:
            row["heard"] = {n: row["heard"][n] for n in names}
            for attack in row["attacks"]:
                for key in ("praat", "local"):
                    attack[key] = {n: attack[key][n] for n in names}
        with patch.object(entry, "statistics", return_value={}), patch.object(entry, "baseline_check") as check:
            report = entry.summary(rows, "entry-confirm")
        check.assert_not_called()
        self.assertNotIn("baselineCheck", report)
        self.assertEqual(report["vsFullDepth"], {"fullEntry": stats})
        self.assertEqual(report["byPitchVsFullDepth"]["65"]["fullEntry"]["praat"]["failedDelta"], 12)
        rows[0]["attacks"] = rows[12]["attacks"] = []
        self.assertIsNone(entry.comparisons(rows, names)["fullEntry"]["attacks"])

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    @patch.object(entry.t.bench, "RESAMPLES", 50)
    def test_summary_separates_pitch_registers_and_uses_full_depth_levels(self):
        rows, _ = entry.prompts()
        for r in rows:
            r.update(targets=[400], heard={}, audio={}, local={}, tracks={}, attacks=[],
                     oddHalfDb={}, thirdDb={})
            for n in entry.NAMES:
                text = r["text"][:-1].lower()
                high = n == "sonorant" and r["pitch"] == 65
                r["heard"][n] = dict(ctc=text, whisper=text)
                r["audio"][n] = dict(sustainDb=-21 if high else -20, samples=9600, peak=.6, rail=0)
                r["tracks"][n] = [200 if high else 400]
                r["local"][n] = dict(hz=[400], similarity=[[.9, .8, .7]])
                r["oddHalfDb"][n] = r["thirdDb"][n] = [-30]
        report = entry.summary(rows)
        self.assertIn("baselineCheck", report)
        self.assertEqual(report["stats"]["sonorant"]["maxSustainDeltaDb"], 1)
        self.assertEqual(report["byPitch"]["53"]["sonorant"]["failed"], 0)
        self.assertEqual(report["byPitch"]["65"]["sonorant"]["failed"], 24)
        self.assertEqual(report["byPitchVsFullDepth"]["65"]["sonorant"]["local"]["failedDelta"], 0)
