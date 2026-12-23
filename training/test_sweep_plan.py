import io
import json
import unittest
from contextlib import redirect_stdout

from .sweep_plan import main, plan


class SweepPlan(unittest.TestCase):
    def assert_matrix(self, model, limit, counts):
        result = plan(model, limit)
        self.assertEqual(result["limit"], limit)
        workers = []
        collect = []
        for lane, parts in counts.items():
            name = "phase-" + lane
            workers.extend(dict(lane=name, part=i, parts=parts) for i in range(parts))
            if parts > 1:
                collect.append(dict(lane=name, parts=parts))
        self.assertEqual(result["workers"], workers)
        self.assertEqual(result["collect"], collect)

    def test_stop_wave(self):
        for limit in (1, 2, 4, 6):
            self.assert_matrix("phase-vot-later", limit, dict(votlate=1, votback=2 if limit >= 4 else 1, safety=1))
            self.assert_matrix("phase-vot-context", limit, dict(votcontext=1))
            self.assert_matrix("phase-feedback", limit, dict(feedbacktext=2 if limit >= 4 else 1,
                                                           feedbackcheck=2 if limit == 6 else 1, safety=1))
            self.assert_matrix("phase-feedback-context", limit, dict(feedbackrepeat=max(1, limit//2),
                                                                   feedbackhalf=2 if limit >= 4 else 1))
            shards = 2 if limit == 6 else 1
            self.assert_matrix("phase-field", limit, dict(fieldvocoder=shards, fieldtext=1, fieldcheck=1, fieldconfirm=1, safety=1))
            self.assert_matrix("phase-nuclei", limit, dict(fieldnuclei=2, fieldjoins=2, fieldrepeat=3, safety=1))
            self.assert_matrix("phase-protect", limit, dict(fieldprotect=2, fieldretain=2, fieldregress=2, safety=1))
            self.assert_matrix("phase-field-repeat", limit, dict(fieldback=2 if limit >= 4 else 1,
                                                                fieldrebuild=shards, fieldrestore=shards))
            self.assert_matrix("phase-field-fit", limit, dict(fieldfit=3))
            self.assert_matrix("phase-feedback-fit", limit, dict(feedbackfit=min(limit, 2)))
            self.assert_matrix("phase-vot-fit", limit, dict(votfit=min(limit, 2)))
            self.assert_matrix("phase-wave-fit", limit, dict(wavefit=min(limit, 2)))
            parts = 2 if limit == 6 else 1
            self.assert_matrix("phase-vot", limit, dict(vottext=parts, votchoices=1, votcheck=parts, safety=1))
            self.assert_matrix("phase-wave", limit, dict(wavetext=parts, wavepairs=1, wavecheck=parts, safety=1))

    def test_sharded_sweeps(self):
        self.assert_matrix("phase-labial", 6, dict(labialtext=2, labialpairs=1, labialcheck=2, safety=1))
        self.assert_matrix("phase-labial", 4, dict(labialtext=1, labialpairs=1, labialcheck=1, safety=1))
        self.assert_matrix("phase-clock", 6, dict(transferplace=2, clockpairs=1, clockcheck=2, safety=1))
        self.assert_matrix("phase-place", 6, dict(placetext=2, placepairs=1, placecheck=2, safety=1))
        self.assert_matrix("phase-place", 4, dict(placetext=1, placepairs=1, placecheck=1, safety=1))
        self.assert_matrix("phase-shared", 6, dict(shared=5, safety=1))
        self.assert_matrix("phase-sibilants", 6, dict(jetpairs=3, jetcheck=2, safety=1))
        self.assert_matrix("phase-fricatives", 6, dict(barpairs=3, barcheck=2, safety=1))
        self.assert_matrix("phase-hearing", 6, dict(cycletext=2, cyclepairs=2, cyclecheck=2))
        self.assert_matrix("phase-listen", 6, dict(passage=2, listening=2, flowcheck=2))
        self.assert_matrix("phase-dispersion", 6, dict(dispersion=5, safety=1))
        self.assert_matrix("phase-cycle", 6, dict(cycle=5, safety=1))
        self.assert_matrix("phase-flow", 6, dict(flow=5, safety=1))
        self.assert_matrix("phase-wordcheck", 6, dict(words=3, wordcheck=3))
        self.assert_matrix("phase-wordcheck", 2, dict(words=1, wordcheck=1))
        self.assert_matrix("phase-diction", 4, dict(diction=4))
        self.assert_matrix("phase-transfer", 6, dict(holdback=3, recheck=3))
        self.assert_matrix("phase-verify", 6, dict(newtext=3, backtest=2, reprise=1))
        self.assert_matrix("phase-articulate", 6, dict(guide=4, lyric=1))
        self.assert_matrix("phase-switch", 6, dict(voicing=4, range=1))
        self.assert_matrix("phase-voice", 6, dict(mask=1, ranges=4))
        self.assert_matrix("phase-combine", 6, dict(duel=2, combine=2, localized=2))
        self.assert_matrix("phase-clarify", 6, dict(edges=2, cues=2, weights=2))
        self.assert_matrix("phase-evaluate", 6, dict(held=2, again=2, register=1, anchor=1))

    def test_reduced_capacity_does_not_add_waves(self):
        self.assert_matrix("phase-transfer", 4, dict(holdback=2, recheck=2))
        self.assert_matrix("phase-switch", 4, dict(voicing=3, range=1))
        self.assert_matrix("phase-clarify", 4, dict(edges=2, cues=1, weights=1))
        self.assert_matrix("phase-evaluate", 4, dict(held=1, again=1, register=1, anchor=1))
        self.assert_matrix("phase-voice", 2, dict(mask=1, ranges=1))
        self.assert_matrix("phase-combine", 1, dict(duel=1, combine=1, localized=1))

    def test_other_sweeps_only_run_each_lane_once(self):
        groups = {
            "phase-labial-fit": "labialfit",
            "phase-landing": "landing",
            "phase-onsets": "entry rare",
            "phase-periodicity": "periodicity",
            "phase-timbre": "vowels sustain",
            "phase-tract": "tract",
            "phase-registers": "bass",
            "phase-phonetics": "phonetics",
            "phase": "blends synths wide singing",
            "phase-probe": "regression pulses pace filters oracle",
            "phase-sequence": "gru conv aligned",
            "phase-refine": "impulses details",
            "phase-check": "confirm repeat thirds",
            "phase-shape": "accents clarity sequence strength refine split",
            "phase-diagnostics": "cross scale melody",
            "phase-spectrum": "envelope broad winner",
        }
        for model, names in groups.items():
            for limit in (1, 2, 4, 6):
                with self.subTest(model=model, limit=limit):
                    self.assert_matrix(model, limit, dict.fromkeys(names.split(), 1))

    def test_actions_output(self):
        for args in (["phase-transfer"], ["phase-switch", "2"]):
            with redirect_stdout(io.StringIO()) as output:
                main(args)
            rows = [line.split("=", 1) for line in output.getvalue().splitlines()]
            self.assertEqual([k for k, _ in rows], ["workers", "collect", "limit"])
            decoded = {k: json.loads(v) for k, v in rows}
            self.assertEqual(decoded, plan(args[0], 6 if len(args) == 1 else 2))

    def test_invalid_inputs_fail_before_writing_outputs(self):
        for args in ([], ["phase-typo"], ["phase", "6", "2"], ["phase", "0"],
                     ["phase", "3"], ["phase", "8"], ["phase", "2\nlimit=6"]):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertTrue(exc.exception.code)
                self.assertEqual(output.getvalue(), "")
