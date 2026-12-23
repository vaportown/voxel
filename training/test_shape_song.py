from importlib.util import find_spec
import unittest

from . import shape_song as song


class Melody(unittest.TestCase):
    def test_separate_downward_octaves_from_upward_and_unvoiced(self):
        row = dict(targets=[450]*6, tracks={n: [225, 150, 900, 450, 0, 228] for n in song.NAMES})
        stats = song.directional({n: {} for n in song.NAMES}, [row])
        self.assertEqual(stats["upper"], dict(half=2, third=1))

    def test_lyrics_at_each_register_and_duration(self):
        rows = song.prompts()
        self.assertEqual(len(rows), 48)
        self.assertEqual(len({r["text"] for r in rows}), 12)
        self.assertEqual(rows[0]["names"], ("speechCore", "upper", "hybrid", "harmonic"))

    @unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
    def test_shared_pitch_windows_and_paired_lyrics(self):
        rows = song.prompts()
        for row in rows:
            row["targets"] = [300, 300, 300]
            row["tracks"] = {n: [300, 150, 300] for n in song.NAMES}
            row["tracks"]["upper"] = [300, 300, 0]
            row["oddHalfDb"] = {n: [-10]*3 for n in song.NAMES}
            row["audio"] = {n: dict(sustainDb=-20) for n in song.NAMES}
            row["heard"] = {n: dict.fromkeys(("ctc", "whisper"), row["text"][:-1].lower())
                            for n in song.NAMES}
        result = song.summary(rows)
        self.assertEqual(result["stats"]["harmonic"]["matched"]["frames"], 96)
        self.assertEqual(result["byScore"]["53-270"]["stats"]["hybrid"]["half"], 12)
        self.assertEqual(result["vsUpper"]["harmonic"]["ctc"]["groups"], 12)
