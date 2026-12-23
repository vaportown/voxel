from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from . import listening, listening_decode, tournament as t


class ListeningDecode(unittest.TestCase):
    def test_one_ctc_pass_per_take_keeps_all_costs_and_the_open_transcripts(self):
        names = ["sm2", "teacher"]
        pair = listening.cases(names)[2:4]
        self.assertEqual([r["text"] for r in pair], ["Did you hear bin?", "Did you hear pin?"])
        texts = [f"Say {word}." for word in ("pie", "tie", "kite", "guy")]
        choice = dict(text=texts[2], alternatives=texts, set="listening", names=names)
        rows = [*pair, dict(text="Please sing.", set="ordinary", names=names), choice]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            t.bench.save(root / "fresh.json", rows)
            info = {}
            for i in range(len(rows)):
                info[i] = dict(samples=1, input="ipa", metrics={"sm2": {"rms": .2}})
                (root / f"fresh-{i}-sm2.f32").write_bytes(bytes(4))
            t.bench.save(root / "fresh-0-audio.json", info)
            audio = Mock()
            audio.tofile.side_effect = lambda path: path.write_bytes(bytes(4))
            synth = Mock(return_value=(audio, None))
            ctc = Mock(return_value="ordinary")
            ctc.compare.side_effect = [(" OPEN  result ", costs) for costs in
                                       [[i + .5, i + 2.5] for i in range(4)] + [[4, 3, 1, 2]] * 2]
            whisper = Mock(return_value="Whisper  output")
            with patch.object(t.bench, "PARTS", 1), \
                    patch.object(t.teacher, "synthesizer", return_value=synth), \
                    patch.object(t.bench.ENGINES["ctc"], "recognizer", return_value=ctc), \
                    patch.object(t.bench.ENGINES["whisper"], "recognizer", return_value=whisper):
                t.worker(root, "fresh", 0)
            labels = ["DID|YOU|HEAR|BIN", "DID|YOU|HEAR|PIN"]
            paths = [[root / f"fresh-{i}-{name}.f32" for name in names] for i in range(len(rows))]
            self.assertEqual(ctc.compare.call_args_list,
                             [call(p, order) for group, order in zip(paths[:2], (labels, labels[::-1]))
                              for p in group] +
                             [call(p, ["SAY|PIE", "SAY|TIE", "SAY|KITE", "SAY|GUY"]) for p in paths[3]])
            self.assertEqual(ctc.call_args_list, [call(p) for p in paths[2]])
            self.assertEqual(whisper.call_args_list, [call(p) for group in paths for p in group])
            whisper.compare.assert_not_called()
            result = t.load(root, "fresh-0-heard")
            for i in range(2):
                row = result[str(i)]
                self.assertEqual(row["audio"], info[i]["metrics"])
                for j, name in enumerate(names):
                    self.assertEqual(row["losses"][name], [2*i + j + .5, 2*i + j + 2.5])
                    self.assertEqual(row["heard"][name], dict(ctc="open result", whisper="whisper output"))
            self.assertNotIn("losses", result["2"])
            for name in names:
                self.assertEqual(result["3"]["losses"][name], [4, 3, 1, 2])
                self.assertEqual(result["3"]["heard"][name], dict(ctc="open result", whisper="whisper output"))

    def test_four_way_labels_must_be_distinct_and_include_the_spoken_text(self):
        for choices in (["One.", "Two."], ["One.", "Two.", "Three.", "Two?"],
                        ["Two.", "Three.", "Four.", "Five."]):
            with self.assertRaises(ValueError):
                listening_decode.labels(dict(text="One.", alternatives=choices))
