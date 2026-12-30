"""Check the sparse diagnostic using synthetic, independently generated clocks."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_auction_sample import Clock  # noqa: E402
from audit_idle_sample import LAST, LUNCH, calibrate_idle, read_idle  # noqa: E402


DAY = "20261228"


def panel():
    clocks = {}
    for step, prefix, market in ((30, 600000, "SH"), (60, 1, "SZ")):
        for i in range(step * 4):
            phase, n = divmod(i, 4)
            symbol = f"{prefix + i:06d}.{market}"
            clocks[symbol] = Clock(
                DAY, symbol, phase, False, n * 250, phase, 240 // step
            )
    return clocks


def observation(c, *, close_cut=400, conflict=False):
    # Synthesize ticks over the actual minute boundaries, including the
    # second immediately preceding 12:53 and 12:55.
    times = []
    for tick in range(46260 + c.wait_phase, 46620, c.step):
        actual = 1000 * (tick + c.phase - c.wait_phase + int(c.delayed)) + c.offset_ms
        if 1250 <= actual - 46380000 < 8250 and not conflict:
            continue
        if 0 <= actual - 46500000 < 15000:
            continue
        times.append(tick)
    times.append(54000)
    if c.phase == LAST % c.step and (c.offset_ms + 1000 * int(c.delayed)) < close_cut:
        times.append(LAST)
    return tuple(times)


class TestIdleSample(unittest.TestCase):
    def setUp(self):
        self.panel = panel()
        self.calls = []

    def run_case(self, *, close_cut=400, conflict=None):
        def read(symbol):
            self.calls.append(symbol)
            return observation(
                self.panel[symbol], close_cut=close_cut, conflict=conflict == symbol
            )

        return calibrate_idle(reversed(list(self.panel.values())), read)

    def test_sparse_bisection_on_mixed_market_clock(self):
        result = self.run_case()
        self.assertFalse(result.reason)
        self.assertEqual(set(self.calls), result.anchors)
        self.assertEqual(len(self.calls), len(result.anchors))
        self.assertLess(len(self.calls), len(self.panel) // 5)
        self.assertEqual(result.bounds["12:53"], (1000, 1250, 8000, 8250))
        self.assertEqual(result.bounds["12:55"], (-250, 0, 14750, 15000))
        self.assertEqual(result.bounds["15:01:30"], (250, 500))
        self.assertFalse(result.uncertain)
        for s, c in self.panel.items():
            if s in result.anchors:
                continue
            expected = observation(c)
            for sec, present in result.slots[s].items():
                self.assertEqual(present, sec in expected)
            self.assertEqual(LAST in result.slots[s], c.phase == LAST % c.step)

    def test_wraparound_and_early_idle_phase(self):
        late = Clock(DAY, "603001.SH", 29, True, 40, 29, 7)
        early = Clock(DAY, "603002.SH", 8, False, 50, 7, 8)
        for c in (late, early):
            self.panel[c.symbol] = c
        result = self.run_case()
        self.assertFalse(result.reason)
        self.assertEqual(result.slots[late.symbol], {46379: True, 46499: False})
        self.assertEqual(result.slots[early.symbol], {46387: False, 46507: False})
        self.assertNotIn(LAST, result.slots[late.symbol])

    def test_disagreement_vetoes_only_the_ambiguous_slot_for_every_member(self):
        for s in ["603001.SH", "603002.SH", "603003.SH", "603004.SH"]:
            self.panel[s] = Clock(DAY, s, 1, False, 250, 1, 8)
        result = self.run_case(conflict="603004.SH")
        self.assertFalse(result.reason)
        self.assertNotIn("603003.SH", result.anchors)
        self.assertIn("603004.SH", result.anchors)
        self.assertGreater(len(result.uncertain), 2)
        for s, slots in result.uncertain.items():
            c = self.panel[s]
            self.assertEqual(slots, {LUNCH[0] + c.phase})
            self.assertNotIn(LUNCH[0] + c.phase, result.slots[s])
            self.assertFalse(result.slots[s][LUNCH[1] + c.phase])

    def test_no_terminal_observation_is_a_supported_one_sided_bound(self):
        result = self.run_case(close_cut=0)
        self.assertFalse(result.reason)
        self.assertEqual(result.bounds["15:01:30"], (None, 0))
        self.assertFalse(any(s.get(LAST, False) for s in result.slots.values()))

    def test_bad_or_unsupported_clocks_do_not_produce_a_partial_patch(self):
        def no_file(_):
            raise FileNotFoundError("missing")

        for callback in [
            no_file,
            lambda _: (),
            lambda _: (54000, 54090),
            lambda _: (46270, 46300, 46300, 54000),
            lambda _: (46270, 46300, 54000),
        ]:
            result = calibrate_idle(self.panel.values(), callback)
            self.assertTrue(result.reason)
            self.assertFalse(result.slots)
        self.assertFalse(calibrate_idle([], no_file).slots)
        one_side = [v for v in self.panel.values() if v.step == 60]
        self.assertFalse(calibrate_idle(one_side, no_file).slots)
        c = one_side[0]
        for other in [c, replace(c, day="20261229", symbol="000999.SZ")]:
            with self.assertRaises(ValueError):
                calibrate_idle([c, other], no_file)

    def test_reader_requires_matching_identity_order_and_a_current_export(self):
        with tempfile.TemporaryDirectory() as temp:
            s = "600000.SH"
            path = Path(temp) / s / "行情.csv"
            path.parent.mkdir()

            def write(ticks):
                lines = [f"{s},x,{DAY},{tick},unused" for tick in ticks]
                path.write_text("header\n" + "\n".join(lines) + "\n", encoding="utf8")

            write([93000000, 125100000, 125300000, 150000000, 150130000])
            self.assertEqual(read_idle(temp, DAY, s), (46260, 46380, 54000, 54090))
            with self.assertRaises(ValueError):
                read_idle(temp, "20261229", s)
            for ticks in [
                [93000000, 150000000],
                [125100000, 125300000],
                [125100000, 150000000, 150131000],
                [125100000, 125100000, 150000000],
                [125100000, 150000010],
            ]:
                write(ticks)
                with self.assertRaises(ValueError):
                    read_idle(temp, DAY, s)


if __name__ == "__main__":
    unittest.main()
