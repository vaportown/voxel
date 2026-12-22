"""Test alignment without the teacher, network, or scientific packages."""
import unittest

from training.teacher import boundaries


class TeacherTest(unittest.TestCase):
    def test_sentence_pause_does_not_extend_the_last_speech_coda(self):
        # Markers, two words separated by a space, and a long period.
        words = ["mi", "it"]
        durations = [5, 3, 6, 2, 6, 4, 30, 8]
        song = boundaries(words, durations, 2)
        speech = boundaries(words, durations, 2, speech=True)
        self.assertEqual(speech[0], song[0])
        self.assertEqual(speech[0][-1], speech[1][0])
        self.assertEqual(speech[1][:3], song[1][:3])
        self.assertAlmostEqual(speech[1][-1], (26 - 3) * 0.025)
        self.assertAlmostEqual(song[1][-1] - speech[1][-1], 15 * 0.025)
        with self.assertRaises(ValueError):
            boundaries(words, durations[:-1], 2, speech=True)
