"""Only same-session clock observations may enter the sampling experiment."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_auction_sample import (  # noqa: E402
    Clock,
    Result,
    calibrate,
    load_clocks,
    read_wait,
    sample_static,
    verify_offsets,
)


DAY = "20261221"


def panel():
    # Several names share exactly the same tick. Only one may be queried.
    clocks = {}
    for i, t in enumerate(range(-15000, 15000, 250)):
        for prefix, exchange, step in [(600000, "SH", 30), (1, "SZ", 60)]:
            symbol = f"{prefix + i:06d}.{exchange}"
            phase, ms = divmod(t, 1000)
            c = Clock(DAY, symbol, phase % step, False, ms, phase % step, 240 // step)
            clocks[symbol] = c
    return clocks


class TestAuctionSample(unittest.TestCase):
    def setUp(self):
        self.clocks = panel()
        self.calls = []

    def run_case(self, hit):
        def read(symbol):
            self.calls.append(symbol)
            c = self.clocks[symbol]
            if hit(c.mark_ms):
                return tuple(t for t in c.grid if t != c.slot)
            return c.grid

        return calibrate(reversed(list(self.clocks.values())), read)

    def test_single_band_wraps_across_zero_and_leaves_both_markets_out(self):
        result = self.run_case(lambda t: -1000 <= t <= 1000)
        self.assertEqual(result.status, "gap")
        self.assertEqual(result.bounds_ms, (-1125, 1125))
        self.assertEqual(result.anchors, set(self.calls))
        self.assertEqual(len(self.calls), len(result.anchors))
        self.assertLess(len(self.calls), 33)
        wanted = {s: c.slot for s, c in self.clocks.items() if abs(c.mark_ms) <= 1000}
        self.assertEqual(result.omissions, wanted)
        for suffix in [".SH", ".SZ"]:
            self.assertTrue(
                any(s.endswith(suffix) for s in wanted.keys() - result.anchors)
            )

    def test_phase_for_matching_is_distinct_from_the_wait_second(self):
        delayed = Clock(DAY, "600000.SH", 29, True, 20, 29, 7)
        self.assertEqual((delayed.mark_ms, delayed.slot), (20, 34019))
        self.assertEqual(delayed.grid[-1], 34169)
        early = Clock(DAY, "600001.SH", 22, False, 44, 21, 8)
        self.assertEqual((early.mark_ms, early.slot), (-7956, 34011))
        sz = Clock(DAY, "000001.SZ", 57, False, 1494, 57, 4)
        self.assertEqual((sz.mark_ms, sz.slot), (-1506, 34017))

    def test_no_sampled_gap_is_distinct_from_insufficient_evidence(self):
        full = self.run_case(lambda t: False)
        self.assertEqual(full.status, "no_gap")
        self.assertFalse(full.omissions)
        self.assertEqual(len(full.anchors), 21)
        for clocks in [[], list(self.clocks.values())[:12]]:
            partial = calibrate(clocks, lambda s: self.clocks[s].grid)
            self.assertEqual(partial.status, "inconclusive")
            self.assertFalse(partial.omissions)

    def test_unsupported_shapes_never_propose_a_correction(self):
        for shape in [
            lambda t: t == 0,
            lambda t: t < -12000,
            lambda t: -5000 <= t <= 5000,
            lambda t: t in (-3000, 3000),
        ]:
            result = self.run_case(shape)
            self.assertEqual(result.status, "inconclusive")
            self.assertFalse(result.omissions)

    def test_bad_anchor_or_missing_file_fails_closed(self):
        def unavailable(_):
            raise FileNotFoundError("not available")

        for call in [unavailable, lambda s: (), lambda s: self.clocks[s].grid[::-1]]:
            result = calibrate(self.clocks.values(), call)
            self.assertEqual(result.status, "inconclusive")
            self.assertFalse(result.omissions)

    def test_invalid_clock_parameters_and_mixed_inventory(self):
        clock = next(iter(self.clocks.values()))
        for invalid in [
            {"phase": -1},
            {"offset_ms": 3000},
            {"offset_ms": None},
            {"delayed": 2},
            {"wait_n": 1},
            {"day": "20260230"},
            {"symbol": "../600000.SH"},
        ]:
            with self.assertRaises(ValueError):
                replace(clock, **invalid)
        for other in [clock, replace(clock, day="20261222", symbol="600999.SH")]:
            with self.assertRaises(ValueError):
                calibrate([clock, other], lambda _: self.fail("unexpected probe"))


class TestAuctionInputs(unittest.TestCase):
    def test_v2_clock_inventory_recovers_old_wait_phase_and_checks_grid(self):
        cols = "date symbol version phase delayed offset_ms wait_prints wait_omitted_times wait_reported_ms wait_clock_ms"
        valid = "20261221 600000.SH 2 22 0 44 0 0 33981000 34011000,34041000,34071000,34101000,34131000,34161000,34191000"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clocks.tsv"

            def write(row):
                path.write_text(
                    (cols + "\n" + row + "\n").replace(" ", "\t"), encoding="utf8"
                )

            write(valid)
            self.assertEqual(load_clocks(path, DAY)[0].slot, 34011)
            for invalid in [
                valid.replace(" 2 ", " 1 "),
                valid.replace("34011000", "34012000"),
                valid.replace("44 0 0", "44 1 0"),
                valid + "\n" + valid,
            ]:
                write(invalid)
                with self.assertRaises(ValueError):
                    load_clocks(path, DAY)

    def test_wind_reader_checks_date_order_and_scope_and_ignores_prices(self):
        with tempfile.TemporaryDirectory() as tmp:
            symbol = "600000.SH"
            root = Path(tmp) / symbol
            root.mkdir()

            def write(ticks):
                (root / "行情.csv").write_bytes(
                    b"header\n"
                    + b"".join(
                        f"{symbol},x,{DAY},{t},ignored\n".encode() for t in ticks
                    )
                )

            write([92500000, 92601000, 92701000, 93000000])
            self.assertEqual(read_wait(tmp, DAY, symbol), (33961, 34021))
            with self.assertRaises(ValueError):
                read_wait(tmp, "20261222", symbol)
            for ticks in [
                [92500000, 92600000],
                [92500000, 92600001, 93000000],
                [92500000, 92601000, 92601000, 93000000],
            ]:
                write(ticks)
                with self.assertRaises(ValueError):
                    read_wait(tmp, DAY, symbol)

    def test_offsets_exclude_probes_and_count_shifts_separately(self):
        clocks = [
            Clock(DAY, s, 0, False, 10, 0, 8)
            for s in ("600000.SH", "600001.SH", "600002.SH")
        ]
        result = Result(
            "gap", frozenset({"600000.SH"}), {"600000.SH": 34020, "600001.SH": 34020}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "offsets.tsv"
            path.write_text(
                "day\tsymbol\tonly\thms\n"
                "20261221\t600000.SH\ttdx\t92700000\n"
                "20261221\t600001.SH\ttdx\t92700000\n"
                "20261221\t600002.SH\ttdx\t92700000\n"
                "20261221\t600002.SH\twind\t92701000\n",
                encoding="utf8",
            )
            report = verify_offsets(clocks, result, path)
            self.assertEqual(report["held_out"], 2)
            self.assertEqual(report["missing_one"], 1)
            self.assertEqual(report["correct_omission_second"], 1)
            self.assertEqual(report["remaining_clock_mismatches"], 1)

    def test_only_a_static_copy_can_change(self):
        frame = pd.DataFrame(
            {
                "seconds": [33960, 34020, 34080, 34140],
                "_row_source": ["clock", "reported", "clock", "clock"],
                "volume": 0,
                "amount": 0,
                "cum_volume": 8,
                "bid_vol1": 20,
                "ask_vol1": 30,
            }
        )
        saved = frame.copy()
        trial = sample_static(frame, 34020)
        self.assertEqual(trial.seconds.tolist(), [33960, 34080, 34140])
        pd.testing.assert_frame_equal(frame, saved)
        for key, value in [
            ("volume", 1),
            ("amount", 1),
            ("cum_volume", 0),
            ("ask_vol1", 0),
            ("bid_vol1", float("nan")),
            ("_row_source", "replayed"),
        ]:
            changed = frame.copy()
            changed.loc[1, key] = value
            self.assertIs(sample_static(changed, 34020), changed)
        self.assertIs(sample_static(frame, None), frame)
        self.assertIs(sample_static(frame, 34021), frame)


if __name__ == "__main__":
    unittest.main()
