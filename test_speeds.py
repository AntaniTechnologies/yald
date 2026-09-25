"""Unit tests for the speed sampling / smoothing algorithm in yald.py."""

import io
import unittest

from rich.console import Console

from yald import (
    IDLE_CLEAR_TICKS,
    MetricSnapshot,
    MetricsCollector,
    SlotData,
    make_metrics_panel,
)


def make_slot(processed=0, cache=0, decoded=0, processing=True) -> SlotData:
    sd = SlotData()
    sd.is_processing = processing
    sd.n_prompt_tokens_processed = processed
    sd.n_prompt_tokens_cache = cache
    sd.n_decoded = decoded
    return sd


def make_snapshot(ts, slots=(), prefill=False, inference=False) -> MetricSnapshot:
    snap = MetricSnapshot(timestamp=ts)
    snap.slots = list(slots)
    snap.is_prefill = prefill
    snap.is_inference = inference
    return snap


def feed(collector, snap):
    """Feed a snapshot through _calculate_speeds the way the poll loop does."""
    collector._calculate_speeds(snap)
    collector._history.append(snap)


class TestPrefillSpeed(unittest.TestCase):
    def setUp(self):
        self.c = MetricsCollector()

    def test_fast_prefill_not_capped(self):
        """A model legitimately prefilling at 1200 tok/s must read ~1200."""
        ts = 1000.0
        processed = 0
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        for _ in range(12):
            ts += 0.5
            processed += 600  # 600 tokens / 0.5 s = 1200 tok/s
            snap = make_snapshot(ts, [make_slot(processed)], prefill=True)
            feed(self.c, snap)
        self.assertGreater(snap.prefill_speed, 1000.0)
        self.assertAlmostEqual(snap.prefill_speed, 1200.0, delta=60.0)

    def test_cache_tokens_excluded_from_speed(self):
        """A KV-cache hit must not register as an instantaneous speed spike."""
        ts = 1000.0
        feed(self.c, make_snapshot(ts, [make_slot(processed=10)], prefill=True))
        ts += 0.5
        # Steady real processing: 200 tok/s (first tick only warms up)
        feed(self.c, make_snapshot(
            ts, [make_slot(processed=110)], prefill=True))
        ts += 0.5
        feed(self.c, make_snapshot(
            ts, [make_slot(processed=210)], prefill=True))
        base_speed = self.c._prefill_ema
        ts += 0.5
        # Same real work plus an 8000-token cache hit in this window.
        feed(self.c, make_snapshot(
            ts, [make_slot(processed=310, cache=8000)], prefill=True))
        self.assertAlmostEqual(self.c._prefill_ema, base_speed, delta=1e-6)

    def test_counter_reset_does_not_cancel_or_spike(self):
        """New request resets counters: rebaseline silently, keep sampling."""
        ts = 1000.0
        processed = 0
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        for _ in range(8):
            ts += 0.5
            processed += 250  # 500 tok/s
            feed(self.c, make_snapshot(
                ts, [make_slot(processed)], prefill=True))
        good = self.c._prefill_ema

        # New request: counter drops back to a small value.
        processed = 7
        ts += 0.5
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        self.assertAlmostEqual(self.c._prefill_ema, good, delta=1e-9)

        # Next window resumes normal work and must be accepted again.
        ts += 0.5
        processed += 250
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        self.assertGreater(self.c._prefill_ema, 400.0)

    def test_glitch_sample_rejected_by_median_filter(self):
        """A single absurd delta is dropped instead of jerking the display."""
        ts = 1000.0
        processed = 0
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        for _ in range(8):
            ts += 0.5
            processed += 150  # 300 tok/s
            feed(self.c, make_snapshot(
                ts, [make_slot(processed)], prefill=True))
        before = self.c._prefill_ema

        ts += 0.5
        processed += 50000  # 100000 tok/s artifact
        feed(self.c, make_snapshot(ts, [make_slot(processed)], prefill=True))
        self.assertEqual(self.c._prefill_ema, before)

    def test_multi_slot_aggregation(self):
        """Two prefilling slots sum their throughput."""
        ts = 1000.0
        feed(self.c, make_snapshot(
            ts, [make_slot(processed=0), make_slot(processed=0)],
            prefill=True))
        for _ in range(8):
            ts += 0.5
            snap = make_snapshot(
                ts,
                [make_slot(processed=150 * (_ + 1)),
                 make_slot(processed=150 * (_ + 1))],
                prefill=True)
            feed(self.c, snap)
        self.assertAlmostEqual(snap.prefill_speed, 600.0, delta=30.0)

    def test_phase_attribution_decode_window(self):
        """Deltas from a decoding slot go to inference, never to prefill."""
        ts = 1000.0
        # Slot decoding at 40 tok/s.
        feed(self.c, make_snapshot(ts, [make_slot(decoded=0)],
                                   inference=True))
        for _ in range(8):
            ts += 0.5
            feed(self.c, make_snapshot(
                ts, [make_slot(decoded=20 * (_ + 1),
                               processed=100 + 50 * (_ + 1))],
                inference=True))
        self.assertGreater(self.c._inference_ema, 30.0)
        self.assertEqual(self.c._prefill_ema, 0.0)


class TestIdleHandling(unittest.TestCase):
    def setUp(self):
        self.c = MetricsCollector()
        ts = 1000.0
        feed(self.c, make_snapshot(ts, [make_slot(processed=0)],
                                   prefill=True))
        for i in range(4):
            ts += 0.5
            feed(self.c, make_snapshot(
                ts, [make_slot(processed=150 * (i + 1))], prefill=True))

    def test_transient_idle_tick_preserves_state(self):
        idle = make_snapshot(1010.0)
        feed(self.c, idle)
        self.assertTrue(self.c._prefill_samples)
        feed(self.c, make_snapshot(1010.5))
        self.assertTrue(self.c._prefill_samples)

    def test_sustained_idle_clears_state(self):
        ts = 1010.0
        for _ in range(IDLE_CLEAR_TICKS):
            ts += 0.5
            feed(self.c, make_snapshot(ts))
        self.assertFalse(self.c._prefill_samples)
        self.assertFalse(self.c._inference_samples)
        self.assertEqual(self.c._prefill_ema, 0.0)
        self.assertFalse(self.c._slot_baselines)

    def test_resume_after_transient_idle(self):
        """Work continues smoothly across a single idle poll."""
        feed(self.c, make_snapshot(1010.0))          # transient idle
        snap = make_snapshot(1010.5,
                             [make_slot(processed=750)], prefill=True)
        feed(self.c, snap)
        self.assertGreater(snap.prefill_speed, 0.0)


class TestDraftAcceptance(unittest.TestCase):
    def setUp(self):
        self.c = MetricsCollector()

    def test_prometheus_draft_acceptance_counters(self):
        for prefix in ("llamacpp:", "llamacpp_"):
            with self.subTest(prefix=prefix):
                snapshot = MetricSnapshot(timestamp=1000.0)
                self.c._parse_prometheus(
                    f"{prefix}spec_decode_num_draft_tokens_total 4\n"
                    f"{prefix}spec_decode_num_accepted_tokens_total 3\n",
                    snapshot,
                )
                self.assertEqual(snapshot.spec_draft_total, 4)
                self.assertEqual(snapshot.spec_accepted_total, 3)

    def test_draft_acceptance_render(self):
        output = io.StringIO()
        console = Console(file=output, width=120)
        console.print(make_metrics_panel(MetricSnapshot(
            timestamp=1000.0,
            spec_draft_total=4,
            spec_accepted_total=3,
        )))
        rendered = output.getvalue()
        self.assertIn("Draft Acc:", rendered)
        self.assertIn("3/4", rendered)
        self.assertIn("75.0%", rendered)

    def test_draft_acceptance_without_drafts_renders_dash(self):
        output = io.StringIO()
        console = Console(file=output, width=120)
        console.print(make_metrics_panel(MetricSnapshot(timestamp=1000.0)))
        self.assertIn("Draft Acc:", output.getvalue())
        self.assertIn("—", output.getvalue())


if __name__ == "__main__":
    unittest.main()
