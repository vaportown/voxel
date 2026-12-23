import os
from pathlib import Path
import unittest
from unittest.mock import patch

from . import shape, sweep


def panel(lane="ranges", stage="develop", parts=3):
    cases, rows = [], []
    for i in range(7):
        # The second group restarts at zero. Sorting on index loses panel order.
        prompt = dict(index=i % 4, set="first" if i < 4 else "second", text=f"Play note {i}.")
        names = ["m4", "rp2"]
        if stage == "fresh":
            names.append("teacher")
        if stage == "regression" and i in (0, 2, 3, 4, 5, 6):
            names.append("base")
        case = dict(prompt, names=names)
        line = prompt["text"][:-1].lower()
        heard = {name: dict(ctc=line, whisper=line) for name in names}
        if i == 5:
            heard["m4"]["ctc"] = "play note"
        audio = {n: dict(ms=10.0, rms=.07, peak=.44, rail=0) for n in names if n != "teacher"}
        row = dict(prompt, audio=audio, heard=heard)
        if stage == "regression":
            case["cached"] = dict(ctc=line, whisper=line)
            heard.setdefault("base", case["cached"].copy())
        else:
            row["quality"] = {n: dict(utmos=2 + i / 3) for n in names}
            if stage == "fresh":
                for metrics in row["quality"].values():
                    metrics["equalEdges"] = 3.5
        cases.append(case)
        rows.append(row)
    bundles = [dict(header=dict(lane=lane, part=i, parts=parts, commit="abc", run="17"),
                    rows=rows[i::parts]) for i in range(parts)]
    return cases, rows, bundles


@patch.dict(os.environ, GITHUB_RUN_ID="17", GITHUB_SHA="abc")
class Assemble(unittest.TestCase):
    def test_whole_pairs_stay_together_and_only_listening_rows_have_costs(self):
        cases, rows, _ = panel(stage="fresh")
        for case, row in zip(cases, rows):
            case["set"] = row["set"] = "listening"
            row["losses"] = {k: [1., 2.] for k in case["names"]}
        bundles = [dict(header=sweep.identity("listening", p, 2),
                        rows=[rows[i] for i in sweep.positions("listening", 6, p, 2)])
                   for p in range(2)]
        self.assertEqual(bundles[0]["rows"], [rows[i] for i in (0, 1, 4, 5)])
        self.assertEqual(sweep.assemble("listening", "fresh", cases[:6], bundles), rows[:6])
        with self.assertRaises(ValueError):
            sweep.positions("listening", 7, 0, 2)
        with self.assertRaises(ValueError):
            sweep.check_row(dict(cases[0], set="ordinary"), dict(rows[0], set="ordinary"), "fresh")
        for costs in ([0], [1, float("inf")], [-1, 2], [True, 2]):
            rows[0]["losses"]["m4"] = costs
            with self.assertRaises(ValueError):
                sweep.assemble("listening", "fresh", cases[:6], bundles)

    def test_stop_pairs_and_balanced_sentence_blocks_share_a_worker(self):
        for lane, count in (("placetext", 48), ("placepairs", 36), ("transferplace", 48),
                            ("clockpairs", 36), ("labialpairs", 32), ("wavepairs", 32)):
            cases = sweep.shape_check.confirm_cases("pc2", flow=lane)
            blocks = [sweep.positions(lane, count, i, 2) for i in range(2)]
            self.assertEqual(sorted(sum(blocks, [])), list(range(len(cases))))
            for indices in blocks:
                self.assertEqual(len(indices), count // 2)
                for i in indices:
                    self.assertIn(i ^ 1, indices)
                    self.assertEqual(cases[i]["set"], cases[i ^ 1]["set"])

    def test_feedback_contexts_share_a_worker(self):
        for parts in (2, 3):
            shards = [sweep.positions("feedbackrepeat", 64, i, parts) for i in range(parts)]
            self.assertEqual(sorted(k for indices in shards for k in indices), list(range(64)))
            for indices in shards:
                self.assertEqual(indices[1::2], [i+1 for i in indices[::2]])

    def test_vot_quartets_share_a_worker(self):
        rows = sweep.shape_check.confirm_cases("vt1", flow="votchoices")
        self.assertEqual(len(rows), 24)
        for part in range(2):
            indices = sweep.positions("votchoices", len(rows), part, 2)
            self.assertEqual(len(indices), 12)
            for i in indices:
                self.assertEqual(rows[i]["group"] % 2, part)
                self.assertEqual(rows[i]["stop"], "ptkg"[i % 4])
        with self.assertRaises(ValueError):
            sweep.positions("votchoices", 22, 0, 2)

    def test_matched_fricative_contexts_share_a_worker(self):
        cases = sweep.shape_check.confirm_cases("vb1", flow="barpairs")
        self.assertEqual(len(cases), 48)
        for parts in (2, 3):
            blocks = [sweep.positions("barpairs", len(cases), i, parts) for i in range(parts)]
            self.assertEqual(sorted(sum(blocks, [])), list(range(48)))
            for indices in blocks:
                for j in indices:
                    self.assertIn(j ^ 1, indices)
                    self.assertIn(j ^ 2, indices)
                    self.assertEqual(cases[j]["target"], cases[j ^ 2]["target"])
                    self.assertNotEqual(cases[j]["context"], cases[j ^ 2]["context"])
        with self.assertRaises(ValueError):
            sweep.positions("barpairs", 46, 0, 2)

    def test_restore_uneven_groups_and_full_panel_statistics(self):
        configs = {"rp2": {}}
        for parts in (2, 3, 4, 5, 6):
            with self.subTest(parts=parts):
                cases, rows, bundles = panel(parts=parts)
                restored = sweep.assemble("ranges", "develop", cases, bundles)
                self.assertEqual(restored, rows)
                report = shape.development_report(configs, restored)
                self.assertEqual(report, shape.development_report(configs, rows))
                self.assertEqual(report["scores"]["m4"]["ctc"]["word_edits"], 1)
                self.assertEqual(report["quality"]["rp2"], 3)
                self.assertEqual(report["best"], "rp2")

    def test_reject_wrong_origin_or_partition(self):
        for key, value in dict(lane="edges", run="18", commit="xyz", parts=4, part=0).items():
            with self.subTest(field=key):
                cases, _, bundles = panel()
                bundles[1]["header"][key] = value
                with self.assertRaises(ValueError):
                    sweep.assemble("ranges", "develop", cases, bundles)

    def test_missing_repeated_or_reordered_results(self):
        changes = {
            "empty": lambda b: b.clear(),
            "boolean part": lambda b: b[0]["header"].update(part=False),
            "missing part": lambda b: b.pop(),
            "duplicate part": lambda b: b.append(b[0]),
            "missing row": lambda b: b[1]["rows"].pop(),
            "duplicate row": lambda b: b[1]["rows"].append(b[1]["rows"][0]),
            "wrong order": lambda b: b[0]["rows"].reverse(),
            "boolean index": lambda b: b[0]["rows"][0].update(index=False),
            "wrong group": lambda b: b[0]["rows"][0].update(set="second"),
            "wrong text": lambda b: b[0]["rows"][0].update(text="Different prompt."),
        }
        for change, mutate in changes.items():
            cases, _, bundles = panel()
            mutate(bundles)
            with self.subTest(change=change), self.assertRaises(ValueError):
                sweep.assemble("ranges", "develop", cases, bundles)

    def test_baseline_checked_on_sentinel_and_cached_rows(self):
        for i in (0, 1):
            cases, rows, bundles = panel("again", "regression")
            self.assertEqual(sweep.assemble("again", "regression", cases, bundles), rows)
            self.assertEqual("base" in rows[i]["audio"], i == 0)
            rows[i]["heard"]["base"]["whisper"] = "changed"
            with self.assertRaises(ValueError):
                sweep.assemble("again", "regression", cases, bundles)

    def test_complete_voices_and_ratings(self):
        changes = {
            "missing recognizer": lambda r: r["heard"]["rp2"].pop("whisper"),
            "missing transcript": lambda r: r["heard"]["rp2"].update(ctc=None),
            "missing teacher": lambda r: r["heard"].pop("teacher"),
            "unexpected audio": lambda r: r["audio"].update(teacher={}),
            "empty metrics": lambda r: r["audio"]["m4"].clear(),
            "nonfinite timing": lambda r: r["audio"]["rp2"].update(ms=float("inf")),
            "inconsistent levels": lambda r: r["audio"]["m4"].update(peak=.01),
            "out of range": lambda r: r["audio"]["rp2"].update(peak=1.1),
            "invalid rail count": lambda r: r["audio"]["rp2"].update(rail=.5),
            "missing quality": lambda r: r.pop("quality"),
            "missing rating": lambda r: r["quality"].pop("teacher"),
            "missing matched rating": lambda r: r["quality"]["teacher"].pop("equalEdges"),
            "nonfinite rating": lambda r: r["quality"]["rp2"].update(equalEdges=float("nan")),
            "boolean rating": lambda r: r["quality"]["m4"].update(utmos=True),
            "too high": lambda r: r["quality"]["rp2"].update(utmos=5.1),
            "too low": lambda r: r["quality"]["rp2"].update(utmos=0),
        }
        for change, mutate in changes.items():
            cases, rows, bundles = panel("held", "fresh")
            self.assertEqual(sweep.assemble("held", "fresh", cases, bundles), rows)
            mutate(rows[-1])
            with self.subTest(change=change), self.assertRaises(ValueError):
                sweep.assemble("held", "fresh", cases, bundles)

    def test_voice_order_matters_for_ranking(self):
        for key in ("audio", "heard", "quality"):
            cases, rows, bundles = panel()
            rows[3][key] = dict(reversed(rows[3][key].items()))
            with self.assertRaises(ValueError):
                sweep.assemble("ranges", "develop", cases, bundles)


class Diction(unittest.TestCase):
    def test_word_panels_assign_sm2_and_keep_regression_sentinels(self):
        work = Path("experiment")
        names = ("wb1", "sm2")
        with patch.object(sweep.shape_check, "verify", return_value=names) as verify:
            stage, models, rows = sweep.panel(work, "words")
            self.assertEqual((stage, models), ("fresh", names))
            self.assertEqual(len(rows), 48)
            self.assertEqual(rows[0]["names"], ["wb1", "sm2", "rp2", "teacher"])
            self.assertTrue(verify.call_args.kwargs["words"])
            prompts = [dict(index=i, set="benchmark", text=f"Test line {i}.") for i in range(5)]
            pins = dict.fromkeys(("plan.json", "adapt-report.json"), sweep.sha256(b"cache").hexdigest())
            with patch.dict(sweep.t.PINS, pins), patch.object(Path, "read_bytes", return_value=b"cache"), \
                    patch.object(sweep.t, "previous", return_value={"benchmark": prompts}):
                stage, models, rows = sweep.panel(work, "wordcheck")
            self.assertEqual((stage, models), ("regression", names))
            self.assertTrue(verify.call_args.kwargs["words"])
            for i, row in enumerate(rows):
                self.assertEqual(row["names"], [*names, "base"] if i in (0, 2, 4) else list(names))

    def test_word_lanes_require_broad_model_even_for_non_sm_winners(self):
        work = Path("experiment")
        with patch.object(Path, "exists", return_value=False):
            for lane, stage in (("diction", "develop"), ("words", "fresh"), ("wordcheck", "regression")):
                files = sweep.replay_files(work, lane, stage)
                self.assertIn("out/broad-net.json", files)
                self.assertEqual("cache/plan.json" in files, stage == "regression")
                self.assertEqual("cache/adapt-report.json" in files, stage == "regression")
            self.assertNotIn("out/broad-net.json", sweep.replay_files(work, "newtext", "fresh"))


class Prefetch(unittest.TestCase):
    def test_only_requested_weights_are_fetched_on_a_cold_cache(self):
        root = Path("shared")
        with patch.object(sweep.t.quality96, "prefetch") as decoders, \
                patch.object(sweep.phase.lab_quality, "weights") as ratings, \
                patch.object(sweep.t.teacher, "asset") as teacher:
            sweep.prefetch(root, "judges")
            decoders.assert_called_once_with(root)
            ratings.assert_called_once_with(root)
            teacher.assert_not_called()
            sweep.prefetch(root, "teacher")
            self.assertEqual([call.args for call in teacher.call_args_list],
                             [(root / "kokoro", name) for name in sweep.t.teacher.PINS])
            with self.assertRaises(ValueError):
                sweep.prefetch(root, "unknown")
            decoders.assert_called_once()
            ratings.assert_called_once()
