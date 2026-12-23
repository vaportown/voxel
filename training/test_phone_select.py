import unittest

from . import phone_select, shape_check


class Selection(unittest.TestCase):
    def test_lock_chooses_a_challenger_even_if_the_controls_win(self):
        records = [dict(id=name, words=300, bounded=i, raw=i, characters=i, utmos=3.)
                   for i, name in enumerate(("m4", "k4", "rp2", "uv2", "ph0", "ph1",
                                             "ph2", "ph3", "ph4", "sm0", "sm1", "sm2", "sm3"))]
        self.assertEqual(phone_select.decision(records), "ph0")
        records[-1]["utmos"] = 4.
        self.assertEqual(phone_select.decision(records), "sm3")
        with self.assertRaises(ValueError):
            phone_select.decision(records[:-1])

    def test_clarity_panel_remains_separate(self):
        new = shape_check.confirm_cases("ph1", clarity=True)
        self.assertEqual(len(new), 48)
        self.assertEqual(new[0]["names"], ["ph1", "m4", "rp2", "teacher"])
        self.assertEqual([r["index"] for r in new], list(range(48)))
        prior = {r["text"] for split in (False, True) for r in shape_check.confirm_cases("ph1", split)}
        self.assertFalse(prior.intersection(r["text"] for r in new))
