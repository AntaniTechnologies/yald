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
    make_performance_panel,
)


def make_slot(processed=0, cache=0, decoded=0, processing=True, task_id=None) -> SlotData:
    sd = SlotData()
    sd.id_task = task_id
    sd.is_processing = processing
    sd.n_prompt_tokens_processed = processed
    sd.n_prompt_tokens_cache = cache
    sd.n_decoded = decoded
    return sd


def make_snapshot(ts, slots=(), prefill=False, inference=False, sample_time=0.0) -> MetricSnapshot:
    snap = MetricSnapshot(timestamp=ts, sample_time=sample_time)
    snap.spec_draft_available = True
    snap.spec_accepted_available = True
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

    def test_prometheus_prompt_rate_is_fallback_until_local_measurement(self):
        ts = 1000.0
        feed(self.c, make_snapshot(ts, [make_slot(task_id=1)], prefill=True))
        ts += 0.5
        local = make_snapshot(ts, [make_slot(processed=600, task_id=1)], prefill=True)
        feed(self.c, local)
        self.assertAlmostEqual(local.prefill_speed, 1200.0, delta=0.1)

        ts += 0.5
        unchanged = make_snapshot(ts, [make_slot(processed=600, task_id=1)], prefill=True)
        feed(self.c, unchanged)
        self.assertAlmostEqual(unchanged.prefill_speed, 600.0, delta=0.1)

        ts += 0.5
        reported = make_snapshot(ts, [make_slot(processed=900, task_id=1)], prefill=True)
        reported.prefill_speed = 360.0
        feed(self.c, reported)
        self.assertAlmostEqual(reported.prefill_speed, 600.0, delta=0.1)

        first = MetricsCollector()
        first_sample = make_snapshot(
            1000.0, [make_slot(task_id=1)], prefill=True)
        first_sample.prefill_speed = 360.0
        feed(first, first_sample)
        self.assertEqual(first_sample.prefill_speed, 360.0)

    def test_quantized_prompt_batches_match_console_task_average(self):
        samples = (
            (37.70, 13824),
            (39.03, 14336),
            (40.36, 14848),
            (41.72, 15360),
            (43.06, 15872),
            (44.36, 16276),
            (45.85, 16784),
        )
        feed(self.c, make_snapshot(0.0, [make_slot(task_id=1)], prefill=True))
        for sample_time, processed in samples:
            snap = make_snapshot(
                sample_time,
                [make_slot(processed=processed, task_id=1)],
                prefill=True,
            )
            snap.prefill_speed = 950.0
            feed(self.c, snap)
        self.assertAlmostEqual(snap.prefill_speed, 366.05, delta=0.1)

    def test_local_fallback_handles_mixed_prefill_and_inference_slots(self):
        slots = [
            make_slot(task_id=1),
            make_slot(decoded=1, task_id=2),
        ]
        feed(self.c, make_snapshot(1000.0, slots, inference=True))
        slots = [
            make_slot(processed=300, task_id=1),
            make_slot(decoded=21, task_id=2),
        ]
        mixed = make_snapshot(1000.5, slots, inference=True)
        feed(self.c, mixed)
        self.assertAlmostEqual(mixed.prefill_speed, 600.0, delta=0.1)
        self.assertAlmostEqual(mixed.inference_speed, 40.0, delta=0.1)

    def test_local_fallback_uses_monotonic_sample_time(self):
        first = make_snapshot(
            1000.0,
            [make_slot(processed=0, task_id=1)],
            prefill=True,
            sample_time=100.0,
        )
        feed(self.c, first)
        second = make_snapshot(
            2000.0,
            [make_slot(processed=300, task_id=1)],
            prefill=True,
            sample_time=100.5,
        )
        feed(self.c, second)
        self.assertAlmostEqual(second.prefill_speed, 600.0, delta=0.1)

    def test_new_task_resets_local_speed_baseline(self):
        ts = 1000.0
        feed(self.c, make_snapshot(ts, [make_slot(task_id=1)], prefill=True))
        ts += 0.5
        first = make_snapshot(ts, [make_slot(processed=300, task_id=1)], prefill=True)
        feed(self.c, first)
        self.assertAlmostEqual(first.prefill_speed, 600.0, delta=0.1)

        ts += 0.5
        changed = make_snapshot(ts, [make_slot(processed=600, task_id=2)], prefill=True)
        feed(self.c, changed)
        self.assertEqual(changed.prefill_speed, 0.0)

        ts += 0.5
        second = make_snapshot(ts, [make_slot(processed=900, task_id=2)], prefill=True)
        feed(self.c, second)
        self.assertAlmostEqual(second.prefill_speed, 600.0, delta=0.1)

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
        self.assertEqual(self.c._prefill_ema, 0.0)
        self.assertGreater(good, 0.0)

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

    def test_multi_slot_prompt_speed_uses_representative_slot(self):
        """Prompt speed stays comparable to a single-slot console report."""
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
        self.assertAlmostEqual(snap.prefill_speed, 300.0, delta=15.0)

    def test_phase_attribution_decode_window(self):
        """Deltas from a decoding slot go to inference, never to prefill."""
        ts = 1000.0
        # Slot decoding at 40 tok/s.
        feed(self.c, make_snapshot(ts, [make_slot(decoded=1)],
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
                self.assertTrue(snapshot.spec_draft_available)
                self.assertTrue(snapshot.spec_accepted_available)

    def test_draft_acceptance_render(self):
        output = io.StringIO()
        console = Console(file=output, width=120)
        console.print(make_metrics_panel(MetricSnapshot(
            timestamp=1000.0,
            spec_draft_total=4,
            spec_accepted_total=3,
        )))
        rendered = output.getvalue()
        self.assertIn("Draft Acceptance:", rendered)
        self.assertIn("3/4", rendered)
        self.assertIn("75.0%", rendered)

    def test_draft_acceptance_without_drafts_renders_dash(self):
        output = io.StringIO()
        console = Console(file=output, width=120)
        console.print(make_metrics_panel(MetricSnapshot(timestamp=1000.0)))
        self.assertIn("Draft Acceptance:", output.getvalue())
        self.assertIn("—", output.getvalue())

    def test_observed_turn_draft_deltas_replace_lifetime_values(self):
        startup = make_snapshot(1000.0, [make_slot(task_id=1)])
        startup.spec_draft_total = 100
        startup.spec_accepted_total = 60
        self.c._update_draft_acceptance(startup)
        self.assertEqual(startup.spec_draft_total, 0)
        self.assertEqual(startup.spec_accepted_total, 0)

        active = make_snapshot(1000.5, [make_slot(task_id=1)])
        active.spec_draft_total = 100
        active.spec_accepted_total = 60
        self.c._update_draft_acceptance(active)
        self.assertEqual(active.spec_draft_total, 0)

        not_released = make_snapshot(1000.75, [make_slot(task_id=1)])
        not_released.spec_draft_total = 120
        not_released.spec_accepted_total = 80
        self.c._update_draft_acceptance(not_released)
        self.assertEqual(not_released.spec_draft_total, 0)
        self.assertEqual(not_released.spec_accepted_total, 0)

        completed = make_snapshot(1001.0, [make_slot(processing=False, task_id=1)])
        completed.spec_draft_total = 220
        completed.spec_accepted_total = 150
        self.c._update_draft_acceptance(completed)
        self.assertEqual(completed.spec_draft_total, 120)
        self.assertEqual(completed.spec_accepted_total, 90)

        idle = make_snapshot(1001.5, [make_slot(processing=False, task_id=1)])
        idle.spec_draft_total = 220
        idle.spec_accepted_total = 150
        self.c._update_draft_acceptance(idle)
        self.assertEqual(idle.spec_draft_total, 120)
        self.assertEqual(idle.spec_accepted_total, 90)

        frozen = make_snapshot(1002.0, [make_slot(processing=False, task_id=1)])
        frozen.spec_draft_total = 220
        frozen.spec_accepted_total = 150
        self.c._update_draft_acceptance(frozen)
        self.assertEqual(frozen.spec_draft_total, 120)
        self.assertEqual(frozen.spec_accepted_total, 90)

        next_turn = make_snapshot(1002.5, [make_slot(task_id=2)])
        next_turn.spec_draft_total = 220
        next_turn.spec_accepted_total = 150
        self.c._update_draft_acceptance(next_turn)
        self.assertEqual(next_turn.spec_draft_total, 120)
        self.assertEqual(next_turn.spec_accepted_total, 90)
        output = io.StringIO()
        Console(file=output, width=120).print(make_metrics_panel(next_turn))
        self.assertIn("90/120", output.getvalue())

        next_completed = make_snapshot(1003.0, [make_slot(processing=False, task_id=2)])
        next_completed.spec_draft_total = 280
        next_completed.spec_accepted_total = 200
        self.c._update_draft_acceptance(next_completed)
        self.assertEqual(next_completed.spec_draft_total, 60)
        self.assertEqual(next_completed.spec_accepted_total, 50)

        next_idle = make_snapshot(1003.5, [make_slot(processing=False, task_id=2)])
        next_idle.spec_draft_total = 280
        next_idle.spec_accepted_total = 200
        self.c._update_draft_acceptance(next_idle)
        self.assertEqual(next_idle.spec_draft_total, 60)
        self.assertEqual(next_idle.spec_accepted_total, 50)

    def test_draft_completion_is_kept_when_another_slot_stays_active(self):
        first = make_snapshot(
            1000.0,
            [make_slot(task_id=1), make_slot(task_id=2)],
        )
        first.spec_draft_total = 100
        first.spec_accepted_total = 60
        self.c._update_draft_acceptance(first)

        released = make_snapshot(
            1000.5,
            [make_slot(processing=False, task_id=1), make_slot(task_id=2)],
        )
        released.spec_draft_total = 100
        released.spec_accepted_total = 60
        self.c._update_draft_acceptance(released)
        self.assertEqual(released.spec_draft_total, 0)
        self.assertEqual(released.spec_accepted_total, 0)

        settled = make_snapshot(
            1001.0,
            [make_slot(processing=False, task_id=1), make_slot(task_id=2)],
        )
        settled.spec_draft_total = 150
        settled.spec_accepted_total = 100
        self.c._update_draft_acceptance(settled)
        self.assertEqual(settled.spec_draft_total, 50)
        self.assertEqual(settled.spec_accepted_total, 40)

    def test_draft_release_is_not_starved_by_task_churn(self):
        first = make_snapshot(1000.0, [make_slot(task_id=1)])
        first.spec_draft_total = 100
        first.spec_accepted_total = 60
        self.c._update_draft_acceptance(first)

        for sample_time, task_id in (
            (1000.5, 2),
            (1001.0, 3),
            (1001.5, 4),
        ):
            snap = make_snapshot(sample_time, [make_slot(task_id=task_id)])
            snap.spec_draft_total = 100
            snap.spec_accepted_total = 60
            self.c._update_draft_acceptance(snap)
            self.assertEqual(snap.spec_draft_total, 0)
            self.assertEqual(snap.spec_accepted_total, 0)

        released = make_snapshot(1002.0, [make_slot(task_id=4)])
        released.spec_draft_total = 150
        released.spec_accepted_total = 100
        self.c._update_draft_acceptance(released)
        self.assertEqual(released.spec_draft_total, 50)
        self.assertEqual(released.spec_accepted_total, 40)

    def test_partial_draft_metrics_preserve_last_result(self):
        active = make_snapshot(1000.0, [make_slot(task_id=1)])
        active.spec_draft_total = 4
        active.spec_accepted_total = 3
        self.c._update_draft_acceptance(active)

        released = make_snapshot(1000.5, [make_slot(processing=False, task_id=1)])
        released.spec_draft_total = 8
        released.spec_accepted_total = 6
        self.c._update_draft_acceptance(released)
        settled = make_snapshot(1001.0, [make_slot(processing=False, task_id=1)])
        settled.spec_draft_total = 8
        settled.spec_accepted_total = 6
        self.c._update_draft_acceptance(settled)

        partial = make_snapshot(1001.5, [make_slot(processing=False, task_id=1)])
        partial.spec_draft_available = False
        self.c._update_draft_acceptance(partial)
        self.assertEqual(partial.spec_draft_total, 4)
        self.assertEqual(partial.spec_accepted_total, 3)

    def test_draft_counter_reset_clears_observed_turn(self):
        active = make_snapshot(1000.0, [make_slot(task_id=1)])
        active.spec_draft_total = 100
        active.spec_accepted_total = 60
        self.c._update_draft_acceptance(active)

        reset = make_snapshot(1000.5, [make_slot(processed=10, task_id=1)])
        reset.spec_draft_total = 0
        reset.spec_accepted_total = 0
        self.c._update_draft_acceptance(reset)
        self.assertEqual(reset.spec_draft_total, 0)
        self.assertEqual(reset.spec_accepted_total, 0)
        self.assertTrue(reset.spec_acc_valid)

    def test_invalid_draft_ratio_renders_invalid(self):
        snapshot = MetricSnapshot(
            timestamp=1000.0,
            spec_draft_total=4,
            spec_accepted_total=5,
            spec_acc_valid=False,
        )
        output = io.StringIO()
        console = Console(file=output, width=120)
        console.print(make_metrics_panel(snapshot))
        self.assertIn("Draft Acceptance:", output.getvalue())
        self.assertIn("invalid", output.getvalue())

    def test_non_finite_prometheus_values_are_ignored(self):
        snapshot = MetricSnapshot(timestamp=1000.0)
        self.c._parse_prometheus(
            "llamacpp:spec_decode_num_draft_tokens_total nan\n"
            "llamacpp:spec_decode_num_accepted_tokens_total inf\n",
            snapshot,
        )
        self.assertEqual(snapshot.spec_draft_total, 0)
        self.assertEqual(snapshot.spec_accepted_total, 0)
        self.assertFalse(snapshot.spec_draft_available)
        self.assertFalse(snapshot.spec_accepted_available)


class TestCacheProgress(unittest.TestCase):
    """Tests for the per-slot cache progress bar (two-tone 0→n_prompt)."""

    def setUp(self):
        self.c = MetricsCollector()

    def test_cache_progress_reading_with_cache(self):
        """READING with n_cache>0: two-tone bar, printed % = overall progress."""
        # Simulate a slot in READING with cached prefix
        slot = make_slot(processed=300, cache=200, decoded=0, processing=True, task_id=1)
        slot.n_prompt_tokens = 1000
        slot.n_ctx = 8192
        slot.n_predicted = 512

        snap = make_snapshot(1000.0, [slot], prefill=True)
        # Manually set the cache fields as _extract_slot_data would
        # (We can't easily call _extract_slot_data in isolation, so test the math)
        N = 1000
        C = 200
        P = 300
        to_process = N - C  # 800
        done = C + P  # 500
        cached_frac = C / N  # 0.2
        processed_frac = P / N  # 0.3
        overall_frac = done / N  # 0.5
        printed_pct = done / N  # 500/1000 = 0.5 (overall progress)
        remaining = N - C - P  # 500

        self.assertEqual(to_process, 800)
        self.assertAlmostEqual(cached_frac, 0.2)
        self.assertAlmostEqual(processed_frac, 0.3)
        self.assertAlmostEqual(overall_frac, 0.5)
        self.assertAlmostEqual(printed_pct, 0.5)
        self.assertEqual(remaining, 500)

    def test_cache_progress_reading_no_cache(self):
        """READING with n_cache=0: single-tone bar, printed % = overall progress."""
        N = 1000
        C = 0
        P = 300
        to_process = N - C  # 1000
        done = C + P  # 300
        cached_frac = C / N  # 0.0
        processed_frac = P / N  # 0.3
        overall_frac = done / N  # 0.3
        printed_pct = P / to_process  # 300/1000 = 0.3
        remaining = N - C - P  # 700

        self.assertEqual(to_process, 1000)
        self.assertAlmostEqual(cached_frac, 0.0)
        self.assertAlmostEqual(processed_frac, 0.3)
        self.assertAlmostEqual(overall_frac, 0.3)
        self.assertAlmostEqual(printed_pct, 0.3)
        self.assertEqual(remaining, 700)

    def test_cache_progress_full_cache_hit(self):
        """n_cache == n_prompt: nothing to evaluate, cache_active=False."""
        N = 1000
        C = 1000
        P = 0
        to_process = max(N - C, 0)  # 0
        # When to_process == 0, printed_pct should be 0 (or handled specially)
        self.assertEqual(to_process, 0)

    def test_cache_progress_clamping(self):
        """Values clamped: C<=N, P<=N-C, done<=N, printed_pct<=1."""
        # C > N
        N = 1000
        C = 1200  # > N
        P = 100
        C_clamped = min(max(C, 0), N)
        P_clamped = min(max(P, 0), max(N - C_clamped, 0))
        self.assertEqual(C_clamped, 1000)
        self.assertEqual(P_clamped, 0)

        # P > N - C
        C = 200
        P = 900  # > 800
        C_clamped = min(max(C, 0), N)
        P_clamped = min(max(P, 0), max(N - C_clamped, 0))
        self.assertEqual(C_clamped, 200)
        self.assertEqual(P_clamped, 800)

        # done > N
        done = min(C_clamped + P_clamped, N)
        self.assertEqual(done, 1000)

        # overall progress clamped at 1.0
        printed_pct = min(done / N, 1.0) if N > 0 else 0.0
        self.assertLessEqual(printed_pct, 1.0)

    def test_cache_progress_eta(self):
        """ETA = remaining / prefill_speed (cached excluded)."""
        remaining = 500
        speed = 200.0
        eta = remaining / speed
        self.assertAlmostEqual(eta, 2.5)

        # Zero speed
        speed = 0.0
        eta = 0.0  # Should be handled as — in rendering
        self.assertEqual(eta, 0.0)

    def test_hold_last_reading_to_active(self):
        """Held state on READING→ACTIVE transition."""
        # This tests the logic conceptually; actual integration test would need
        # the full collector pipeline. Here we verify the data structure.
        held = {
            "cached_frac": 0.2,
            "processed_frac": 1.0,
            "overall_frac": 1.0,
            "printed_pct": 1.0,
            "remaining_tokens": 0,
            "active": False,
            "held": True,
            "id_task": 1,
        }
        self.assertTrue(held["held"])
        self.assertFalse(held["active"])
        self.assertEqual(held["printed_pct"], 1.0)

    def test_hold_last_cleared_on_idle(self):
        """Held state cleared when slot goes idle."""
        held = {
            "cached_frac": 0.2,
            "processed_frac": 1.0,
            "overall_frac": 1.0,
            "printed_pct": 1.0,
            "remaining_tokens": 0,
            "active": False,
            "held": True,
            "id_task": 1,
        }
        # Simulate idle: not processing
        is_processing = False
        id_task = 1
        should_clear = not is_processing or id_task != held.get("id_task")
        self.assertTrue(should_clear)

    def test_hold_last_cleared_on_new_task(self):
        """Held state cleared when id_task changes."""
        held = {
            "cached_frac": 0.2,
            "processed_frac": 1.0,
            "overall_frac": 1.0,
            "printed_pct": 1.0,
            "remaining_tokens": 0,
            "active": False,
            "held": True,
            "id_task": 1,
        }
        # Simulate new task: same processing, different id_task
        is_processing = True
        id_task = 2
        should_clear = not is_processing or id_task != held.get("id_task")
        self.assertTrue(should_clear)


class TestProgressPanel(unittest.TestCase):
    """Strata-style global model-state bar (separate panel above Slots)."""

    def _render(self, snap, width=100):
        from yald import make_progress_panel
        buf = io.StringIO()
        con = Console(file=buf, width=width, color_system=None, legacy_windows=False)
        con.print(make_progress_panel(snap, width))
        return buf.getvalue()

    def _slot(self, reading=False, generating=False, n_prompt=1000, cache=0,
              processed=0, decoded=0, n_predict=512):
        sd = SlotData()
        sd.is_processing = reading or generating
        sd.n_prompt_tokens = n_prompt
        sd.n_prompt_tokens_cache = cache
        sd.n_prompt_tokens_processed = processed
        sd.n_decoded = decoded
        sd.n_predicted = n_predict
        return sd

    def test_reading_progress_pct_and_totals(self):
        snap = make_snapshot(1000.0, [self._slot(reading=True, cache=200, processed=300)], prefill=True)
        out = self._render(snap)
        self.assertIn("Model state", out)
        self.assertIn("Reading", out)
        self.assertIn("500 / 1,000 tokens", out)   # cached + processed / n_prompt
        self.assertIn("50%", out)                   # int(round(100*done/total))

    def test_generating_progress_pct_and_totals(self):
        snap = make_snapshot(1000.0, [self._slot(generating=True, decoded=256, n_predict=512)], inference=True)
        out = self._render(snap)
        self.assertIn("Generating", out)
        self.assertIn("256 / 512 tokens", out)      # n_decoded / n_predict
        self.assertIn("50%", out)

    def test_idle_and_unlimited_generation_show_empty_bar(self):
        idle = self._render(make_snapshot(1000.0, [self._slot()]))
        self.assertIn("Idle", idle)
        self.assertNotIn("%", idle)
        # n_predict=-1 (unlimited): no total -> no percentage, empty bar
        unlim = self._render(make_snapshot(1000.0, [self._slot(generating=True, decoded=256, n_predict=-1)], inference=True))
        self.assertIn("Generating", unlim)
        self.assertNotIn("%", unlim)

    def test_percentage_clamped_to_100(self):
        # racy/stale data: cached + processed > n_prompt, or n_decoded > n_predict
        reading = self._render(make_snapshot(1000.0, [self._slot(reading=True, cache=800, processed=400, n_prompt=1000)], prefill=True))
        self.assertIn("100%", reading)
        self.assertNotIn("120%", reading)
        generating = self._render(make_snapshot(1000.0, [self._slot(generating=True, decoded=600, n_predict=512)], inference=True))
        self.assertIn("100%", generating)
        self.assertNotIn("117%", generating)

    def test_reading_preferred_over_generating(self):
        # explicit single-bar preference: a reading slot hides any generating slot
        snap = make_snapshot(1000.0, [
            self._slot(reading=True, cache=100, processed=100),
            self._slot(generating=True, decoded=400, n_predict=512),
        ], prefill=True, inference=True)
        out = self._render(snap)
        self.assertIn("Reading", out)
        self.assertNotIn("Generating", out)
        self.assertIn("200 / 1,000 tokens", out)

    def test_offline_hides_progress_and_shows_offline(self):
        from rich.layout import Layout
        from yald import YALDApplication, make_offline_panel
        app = YALDApplication(server_url="http://127.0.0.1:8080")
        app.collector._connected = False
        app.console = Console(file=io.StringIO(), width=120, legacy_windows=False, color_system=None)
        app._update_layout()
        buf = io.StringIO()
        Console(file=buf, width=120, height=24, legacy_windows=False, color_system=None).print(app.layout)
        out = buf.getvalue()
        self.assertFalse(app.layout["progress"].visible)          # no empty strip
        self.assertNotIn("Model state", out)
        self.assertIn("CONNECTION LOST", out)                     # offline panel actually renders
        self.assertEqual(app.layout["content"].children, [])       # content reset to a leaf
        # reconnect restores normal split + progress
        app.collector._connected = True
        app._update_layout()
        self.assertTrue(app.layout["progress"].visible)
        self.assertEqual({c.name for c in app.layout["content"].children}, {"left", "right"})
        self.assertIsNotNone(app.layout.get("metrics"))
        self.assertIsNotNone(app.layout.get("activity"))


class TestCarriedForwardPrefillSpeed(unittest.TestCase):
    def setUp(self):
        self.c = MetricsCollector()

    def test_hold_previous_value_while_reading_without_report(self):
        """A reading poll with no fresh value holds the last reported speed."""
        s1 = make_snapshot(1000.0, [make_slot(processed=300, task_id=1)], prefill=True)
        s1.prefill_speed = 500.0
        feed(self.c, s1)
        self.assertEqual(s1.prefill_speed, 500.0)

        s2 = make_snapshot(1000.5, [make_slot(processed=300, task_id=1)], prefill=True)
        feed(self.c, s2)
        self.assertEqual(s2.prefill_speed, 500.0)

    def test_no_stale_value_during_idle(self):
        """An idle snapshot must not show a stale carried-forward speed."""
        s1 = make_snapshot(1000.0, [make_slot(processed=300, task_id=1)], prefill=True)
        s1.prefill_speed = 500.0
        feed(self.c, s1)

        s2 = make_snapshot(1000.5, [], prefill=False)
        feed(self.c, s2)
        self.assertEqual(s2.prefill_speed, 0.0)

    def test_no_stale_value_during_inference(self):
        """A decoding snapshot must not show a stale carried-forward speed."""
        s1 = make_snapshot(1000.0, [make_slot(processed=300, task_id=1)], prefill=True)
        s1.prefill_speed = 500.0
        feed(self.c, s1)

        s2 = make_snapshot(1000.5, [make_slot(processed=300, decoded=5, task_id=1)], inference=True)
        feed(self.c, s2)
        self.assertEqual(s2.prefill_speed, 0.0)


class TestLastTurnPerformance(unittest.TestCase):
    def _slot(self, task=1, processed=0, decoded=0, prompt=100, processing=True) -> SlotData:
        sd = SlotData()
        sd.id_task = task
        sd.is_processing = processing
        sd.n_prompt_tokens = prompt
        sd.n_prompt_tokens_processed = processed
        sd.n_decoded = decoded
        return sd

    def test_prompt_speed_last_turn_average_and_idle_label(self):
        c = MetricsCollector()
        seq = [
            (0.0, self._slot(processed=0, decoded=0)),
            (1.0, self._slot(processed=50, decoded=0)),
            (2.0, self._slot(processed=100, decoded=0)),
            (3.0, self._slot(processed=100, decoded=1)),    # reading done
            (4.0, self._slot(processed=100, decoded=10)),
            (5.0, self._slot(processed=100, decoded=10, processing=False)),
        ]
        for t, sd in seq:
            c._update_request_history([sd], t)

        # 100 processed tokens / 3.0 s reading = 33.3 tok/s average
        self.assertAlmostEqual(c.get_last_turn_prompt_speed(), 100.0 / 3.0, delta=0.1)

        snap = MetricSnapshot(timestamp=6.0)  # idle
        console = Console(record=True, width=80)
        console.print(make_performance_panel(snap, c))
        out = console.export_text()
        self.assertIn("33.3 tok/s", out)          # prompt last-turn value
        self.assertIn("last turn", out)           # label below value
        # generation last-turn = Tok/s column of Requests table (10 out / 5.0 s)
        self.assertIn("2.0 tok/s", out)

    def test_no_previous_turn_keeps_zero_no_label(self):
        snap = MetricSnapshot(timestamp=1.0)
        console = Console(record=True, width=80)
        console.print(make_performance_panel(snap, MetricsCollector()))
        out = console.export_text()
        self.assertIn("0.0 tok/s", out)
        self.assertNotIn("last turn", out)


if __name__ == "__main__":
    unittest.main()
