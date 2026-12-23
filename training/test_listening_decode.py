from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

from . import listening, tournament as t


class ListeningDecode(unittest.TestCase):
    def test_one_ctc_pass_per_take_keeps_both_costs_and_the_open_transcripts(self):
        names = ["sm2", "teacher"]
        pair = listening.cases(names)[2:4]
        self.assertEqual([r["text"] for r in pair], ["Did you hear bin?", "Did you hear pin?"])
        rows = [*pair, dict(text="Please sing.", set="ordinary", names=names)]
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
            ctc.compare.side_effect = [(" OPEN  result ", [i + .5, i + 2.5]) for i in range(4)]
            whisper = Mock(return_value="Whisper  output")
            with patch.object(t.bench, "PARTS", 1), \
                    patch.object(t.teacher, "synthesizer", return_value=synth), \
                    patch.object(t.bench.ENGINES["ctc"], "recognizer", return_value=ctc), \
                    patch.object(t.bench.ENGINES["whisper"], "recognizer", return_value=whisper):
                t.worker(root, "fresh", 0)
            labels = ["DID|YOU|HEAR|BIN", "DID|YOU|HEAR|PIN"]
            paths = [[root / f"fresh-{i}-{name}.f32" for name in names] for i in range(3)]
            self.assertEqual(ctc.compare.call_args_list,
                             [call(p, order) for group, order in zip(paths[:2], (labels, labels[::-1]))
                              for p in group])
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
