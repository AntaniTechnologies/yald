"""
YALD - Yet Another Llama Dashboard (v1.13.1)

A real-time terminal UI for monitoring llama-server instances.

Copyright 2026 Antani Technologies BV

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import asyncio
import json
import math
import os
import signal
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import aiohttp
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.console import Group
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# Speed calculation tuning
# ---------------------------------------------------------------------------

# Rolling window used for median-based outlier rejection.
SPEED_WINDOW = 20
# A candidate sample is rejected if it exceeds this multiple of the running
# median of recent accepted samples (relative glitch filter).
SPEED_OUTLIER_FACTOR = 5.0
# Absolute sanity ceiling far above any real token rate; filters division
# artifacts from near-zero poll intervals without capping fast models.
SPEED_SANITY_CEILING = 20000.0
# Exponential moving average factor for display smoothing.
SPEED_EMA_ALPHA = 0.3
# Consecutive idle polls required before speed state is cleared.
IDLE_CLEAR_TICKS = 3


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SlotData:
    """Per-slot data snapshot."""
    id_task: Optional[int] = None
    n_ctx: int = 0
    is_processing: bool = False
    n_prompt_tokens: int = 0
    n_prompt_tokens_processed: int = 0
    n_prompt_tokens_cache: int = 0
    n_decoded: int = 0
    n_predicted: int = 0
    n_remain: int = 0
    kv_cache_tokens: int = 0
    kv_cache_usage: float = 0.0
    prompt_progress: float = 0.0
    reasoning_format: str = ""
    reasoning_in_content: bool = False
    # Cache progress bar fields (two-tone 0→n_prompt, printed % = uncached progress)
    cache_cached_frac: float = 0.0       # cached / n_prompt
    cache_processed_frac: float = 0.0    # processed_this_turn / n_prompt
    cache_overall_frac: float = 0.0      # (cached + processed) / n_prompt (bar fill)
    cache_printed_pct: float = 0.0       # overall progress (cached + processed) / n_prompt
    cache_to_process: int = 0            # n_prompt - cached
    cache_remaining_tokens: int = 0      # n_prompt - cached - processed
    cache_eta_seconds: float = 0.0       # remaining / prefill_speed
    prefill_speed: float = 0.0           # per-slot prefill speed (tok/s)
    cache_active: bool = False           # currently in READING with something to evaluate
    cache_held: bool = False             # held last value (READING→ACTIVE transition)


@dataclass
class MetricSnapshot:
    """Immutable snapshot of all metrics at a point in time."""

    timestamp: float
    sample_time: float = 0.0
    # Slot / context
    context_tokens: int = 0        # n_prompt_tokens_processed + n_decoded
    slot_capacity: int = 1         # n_ctx for the active slot
    n_prompt_tokens: int = 0       # full prompt length (including KV-cached prefix)
    n_prompt_tokens_processed: int = 0  # tokens actually evaluated this turn
    n_prompt_tokens_cache: int = 0      # prefix tokens reused from KV cache
    n_decoded: int = 0                  # tokens generated so far this turn
    prompt_progress: float = 0.0        # 0.0 – 1.0
    # State (derived from is_processing + n_decoded)
    is_prefill: bool = False
    is_inference: bool = False
    # Speed
    prefill_speed: float = 0.0     # tok/s during prefill
    inference_speed: float = 0.0   # tok/s during generation
    # Prometheus cumulative counters (used for delta-based speed)
    prompt_tokens_total: int = 0
    tokens_predicted_total: int = 0
    spec_draft_total: int = 0
    spec_accepted_total: int = 0
    spec_draft_available: bool = False
    spec_accepted_available: bool = False
    spec_acc_valid: bool = True
    n_tokens_max: int = 0
    n_tokens_predicted: int = 0        # params["n_predict"] — max generation budget for this slot
    # Concurrency
    requests_processing: int = 0
    requests_deferred: int = 0
    # KV cache: derived from /slots fields (cache + processed + decoded) / n_ctx
    kv_cache_usage: float = 0.0    # 0.0 – 1.0
    kv_cache_tokens: int = 0       # total tokens occupying KV cache
    # Cache progress (global / slot-0 mirror)
    cache_cached_frac: float = 0.0
    cache_processed_frac: float = 0.0
    cache_overall_frac: float = 0.0
    cache_printed_pct: float = 0.0
    cache_to_process: int = 0
    cache_remaining_tokens: int = 0
    cache_eta_seconds: float = 0.0
    # Totals
    n_decode_total: int = 0
    # Reasoning (model-specific)
    reasoning_format: str = ""
    reasoning_in_content: bool = False
    # Model identification from /metrics or /props
    model_name: str = ""
    # Server facts from /props
    build_info: str = ""
    total_slots: int = 0
    is_sleeping: bool = False
    modalities: dict = None   # {"vision": bool, "video": bool, "audio": bool}
    speculative_types: str = ""
    # Per-slot data (v2)
    slots: list[SlotData] = None

    def __post_init__(self):
        if self.slots is None:
            self.slots = []
        if self.modalities is None:
            self.modalities = {}


# ---------------------------------------------------------------------------
# Metrics collector
# ---------------------------------------------------------------------------

class MetricsCollector:
    """Async background collector for llama-server metrics.

    Replaces threading.Lock + polling Thread with a single asyncio loop.
    Because the event loop is single-threaded, all mutations to shared state
    are inherently serial — no lock is ever needed.
    """

    HEALTH_ENDPOINT   = "/health"
    SLOTS_ENDPOINT    = "/slots"
    METRICS_ENDPOINT  = "/metrics"
    PROPS_ENDPOINT    = "/props"

    # Consecutive failed poll cycles required before reporting OFFLINE.
    # At a 500 ms poll interval this means ~2 s of genuine unreachability,
    # which filters out transient timeouts / connection resets under load.
    OFFLINE_THRESHOLD = 4

    def __init__(self, server_url: str = "http://127.0.0.1:8080",
                 poll_interval: float = 0.5):
        self.server_url    = server_url
        self.poll_interval = poll_interval

        self._running = False
        self._poll_task: Optional[asyncio.Task[None]] = None
        self._session: Optional[aiohttp.ClientSession] = None

        self._current: MetricSnapshot = MetricSnapshot(timestamp=time.time())
        self._history: list[MetricSnapshot] = []
        self._history_max = 60          # ~30 s of history at 500 ms poll

        self._connected      = False
        self._last_error: Optional[str] = None
        self._consecutive_failures: int = 0
        self._success_after_offline: int = 0
        # True while llama-server responds with HTTP 503 (model loading).
        # The server is reachable in this state — not offline.
        self._server_loading = False

        self._state_log: list[tuple[float, str]] = []
        self._log_max   = 10
        self._last_state: str = ""      # FIX 9: empty so first IDLE is recorded

        # Raw /slots list for per-slot UI
        self._raw_slots: list[dict] = []
        # Last raw /metrics text for --debug logging
        self._last_metrics_text: Optional[str] = None

        # Persistent "high-water" values so the UI doesn't reset to 0 mid-session
        self._max_prompt_tokens: int = 0
        self._max_processed: int     = 0
        self._max_context: int       = 0
        self._last_slot_capacity: int = 0
        # Per-slot KV cache high-watermarks (preserved when slot goes idle)
        self._slot_kv_high: dict[int, int] = {}
        # Per-slot KV cache last-seen values (when actively processing)
        # Used to show the last active value when slot transitions to Idle
        self._slot_kv_last: dict[int, int] = {}

        # Per-slot held cache-progress state (for READING→ACTIVE hold-last)
        self._slot_cacheprog_last: dict[int, dict] = {}

        # Last-seen runtime values (not maximums) — used as safeguard when a
        # value drops to 0 mid-request (e.g. prompt consumed but slot not yet
        # cleared by llama.cpp).  The high-water marks above are secondary
        # fallbacks when no previous value has been recorded yet.
        self._prev_context_tokens: int = 0
        self._prev_prompt_tokens: int  = 0
        self._last_reasoning_format: str  = ""
        self._last_reasoning_in_content: bool = False
        self._last_prompt_progress: float = 0.0

        self._draft_tasks: Optional[tuple[tuple[int, int], ...]] = None
        self._draft_baseline: Optional[tuple[int, int]] = None
        self._last_draft_draft: int = 0
        self._last_draft_accepted: int = 0
        self._last_draft_valid: bool = True
        self._draft_pending: bool = False

        # Speed sampling: rolling windows feed a median-based outlier filter,
        # accepted samples update an EMA used for display.  No hard cap on the
        # displayed value — fast models (prefill >1000 tok/s) must read true.
        self._prefill_samples: deque[float]   = deque(maxlen=SPEED_WINDOW)
        self._inference_samples: deque[float] = deque(maxlen=SPEED_WINDOW)
        self._prefill_ema: float   = 0.0
        self._inference_ema: float = 0.0
        # Last-seen per-slot (n_processed, n_decoded, id_task) baselines for
        # delta computation; rebaselined on task changes or counter resets.
        self._slot_baselines: dict[int, tuple[int, int, Optional[int]]] = {}
        self._prefill_task_starts: dict[int, tuple[int, float]] = {}
        self._slot_speed_ema: dict[int, float] = {}
        # Consecutive idle polls; buffers are cleared only after a sustained
        # idle period so transient gaps between requests don't reset smoothing.
        self._idle_ticks: int = 0
        # Last non-zero prefill speed carried across polls when llama.cpp
        # reports no fresh value; updated only when a new value arrives.
        self._last_prefill_speed: float = 0.0

        # Local request history (lost on close): last 25 finished requests.
        self._request_history: list[dict] = []
        self._slot_task_last: dict[int, dict] = {}
        # Per-turn prompt-speed tracking: reading-phase spans per slot, the
        # finished reading average for the current turn per slot, and the last
        # completed turn's average prefill speed (processed / reading time,
        # KV-cache excluded) shown when PROMPT SPEED is idle.
        self._reading_spans: dict[int, dict] = {}
        self._turn_prompt_speed: dict[int, float] = {}
        self._last_turn_prompt_speed: float = 0.0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        self._running = True
        self._session = self._make_session()
        self._poll_task = asyncio.create_task(self._poll_loop())

    @staticmethod
    def _make_session() -> aiohttp.ClientSession:
        """Create a session with a hardened connector.

        * limit_per_host keeps connection churn bounded.
        * enable_cleanup_closed proactively discards half-closed sockets,
          which llama-server produces when it times out idle keep-alive
          connections (a classic source of spurious resets).
        """
        connector = aiohttp.TCPConnector(
            limit_per_host=8,
            enable_cleanup_closed=True,
            ttl_dns_cache=300,
        )
        return aiohttp.ClientSession(connector=connector)

    async def _recreate_session(self) -> None:
        """Discard all pooled connections and start fresh.

        Used after repeated connection failures — stale/poisoned keep-alive
        sockets would otherwise keep failing even though the server is fine.
        """
        if self._session:
            await self._session.close()
        self._session = self._make_session()

    async def stop(self) -> None:
        self._running = False
        if self._poll_task and not self._poll_task.done():
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        if self._session:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # aiohttp helpers
    # ------------------------------------------------------------------

    async def _fetch_text(
        self, session: aiohttp.ClientSession, endpoint: str,
        ignore_errors: bool = False,
    ) -> Optional[str]:
        """Fetch raw text from *endpoint*.  Raises on error unless *ignore_errors*."""
        # Generous timeouts: llama-server can legitimately take several
        # seconds to answer while under heavy prefill/load.  A short total
        # timeout made healthy servers look offline.
        timeout = aiohttp.ClientTimeout(total=6.0, connect=2.0, sock_read=4.0)
        try:
            async with session.get(
                f"{self.server_url}{endpoint}", timeout=timeout,
            ) as resp:
                resp.raise_for_status()
                return await resp.text()
        except Exception:
            if ignore_errors:
                return None
            raise

    async def _fetch_json(
        self, session: aiohttp.ClientSession, endpoint: str,
        ignore_errors: bool = False,
    ) -> Optional[dict | list]:
        """Fetch JSON from *endpoint*.  Returns None on error if *ignore_errors*."""
        try:
            text = await self._fetch_text(session, endpoint, ignore_errors=False)
            if text is None:
                return None
            return json.loads(text)
        except Exception:
            if ignore_errors:
                return None
            raise

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _extract_slot_data(self, slot: dict, slot_data: SlotData, slot_idx: int = 0) -> None:
        """Pull fields from a /slots JSON slot object into *slot_data*.

        *slot_idx* is used to track per-slot KV cache high-watermarks.
        """
        # Extract is_processing early - used for KV high-watermark guard
        is_processing = slot.get("is_processing", False)

        n_ctx       = slot.get("n_ctx", 1)
        n_processed = slot.get("n_prompt_tokens_processed", 0)
        n_cache     = slot.get("n_prompt_tokens_cache", 0)
        n_prompt    = slot.get("n_prompt_tokens", 0)
        params_raw  = slot.get("params", {})
        n_predicted = params_raw.get("n_predict", 0)

        # n_decoded lives in next_token[0]["n_decoded"], NOT at the top level.
        next_token = slot.get("next_token", [])
        n_decoded = 0
        n_remain = 0
        if next_token and isinstance(next_token, list) and len(next_token) > 0:
            first_token = next_token[0]
            if isinstance(first_token, dict):
                n_decoded = first_token.get("n_decoded", 0)
                n_remain = first_token.get("n_remain", 0)

        slot_data.id_task = slot.get("id_task")
        slot_data.n_ctx = n_ctx
        slot_data.n_prompt_tokens_processed = n_processed
        slot_data.n_prompt_tokens_cache = n_cache
        slot_data.n_decoded = n_decoded
        slot_data.n_predicted = n_predicted
        slot_data.n_remain = n_remain
        slot_data.is_processing = slot.get("is_processing", False)

        # Guard: slot is_processing=True but n_prompt==0 (task just finished,
        # prompt consumed, slot hasn't been cleared by llama.cpp yet).
        # Use the last-seen runtime value so Context Usage doesn't blink to 0%.
        if n_prompt == 0 and self._prev_prompt_tokens > 0:
            n_prompt = self._prev_prompt_tokens
        # No previous value yet (first request) — fall back to the historical
        # maximum, which is better than 0 but still illogical when the prior
        # request was much larger than the current one.
        if n_prompt == 0 and self._max_context > 0:
            n_prompt = self._max_context
        # Startup edge case: neither previous nor high-water values exist, and
        # the slot has been activated by a real request (i.e. n_ctx was seen at
        # least once and _last_slot_capacity > 0), but llama-server reports
        # n_prompt==0 after prompt consumption. Fall back to n_ctx as the
        # best available signal that context is in use.
        if n_prompt == 0 and n_ctx > 0 and self._last_slot_capacity > 0:
            n_prompt = n_ctx

        # KV cache occupancy: prefix reused + tokens evaluated this turn +
        # tokens generated so far.  All three live in the KV cache simultaneously.
        kv_tokens = n_cache + n_processed + n_decoded
        slot_data.kv_cache_tokens = kv_tokens
        slot_data.kv_cache_usage = kv_tokens / n_ctx if n_ctx > 0 else 0.0

        # Prompt progress: fraction of the full prompt that has been loaded into
        # the KV cache (either reused from a prior request or freshly evaluated).
        if n_prompt > 0:
            slot_data.prompt_progress = min((n_cache + n_processed) / n_prompt, 1.0)
        else:
            slot_data.prompt_progress = 0.0

        slot_data.reasoning_format = params_raw.get("reasoning_format", "")
        slot_data.reasoning_in_content = params_raw.get("reasoning_in_content", False)

        # Assign n_prompt after safeguard logic so the effective value is used
        slot_data.n_prompt_tokens = n_prompt

        # Update high-water marks
        if n_ctx > self._last_slot_capacity:
            self._last_slot_capacity = n_ctx
        if n_prompt > self._max_prompt_tokens:
            self._max_prompt_tokens = n_prompt
        if n_processed > self._max_processed:
            self._max_processed = n_processed
        if n_prompt > self._max_context:
            self._max_context = n_prompt
        if slot_data.prompt_progress > 0:
            self._last_prompt_progress = slot_data.prompt_progress
        if slot_data.reasoning_format:
            self._last_reasoning_format = slot_data.reasoning_format
            self._last_reasoning_in_content = slot_data.reasoning_in_content

        # KV cache high-watermark (preserved when slot goes idle)
        # Only update when slot is actively processing to avoid capturing stale
        # values when the slot transitions from Active to Idle state.
        if is_processing and kv_tokens > 0:
            if slot_idx not in self._slot_kv_high or kv_tokens > self._slot_kv_high[slot_idx]:
                self._slot_kv_high[slot_idx] = kv_tokens
            # Also track the last-seen KV tokens while actively processing
            # This is the value we want to show when the slot goes idle
            self._slot_kv_last[slot_idx] = kv_tokens

        # --- Cache progress bar (two-tone 0→n_prompt, printed % = uncached progress) ---
        # Compute effective N, C, P with clamping
        N = n_prompt
        C = min(max(n_cache, 0), N)
        P = min(max(n_processed, 0), max(N - C, 0))
        to_process = max(N - C, 0)
        done = min(C + P, N)

        slot_data.cache_cached_frac = C / N if N > 0 else 0.0
        slot_data.cache_processed_frac = P / N if N > 0 else 0.0
        slot_data.cache_overall_frac = done / N if N > 0 else 0.0
        slot_data.cache_to_process = to_process
        slot_data.cache_printed_pct = (done / N) if N > 0 else 0.0
        slot_data.cache_remaining_tokens = max(N - C - P, 0)

        # READING = is_processing && n_decoded == 0
        reading_now = is_processing and n_decoded == 0
        # Active if READING and there's something to evaluate (n_cache < n_prompt)
        slot_data.cache_active = reading_now and to_process > 0

        # Hold-last logic: if we were cache_active and now we're not (READING→ACTIVE),
        # store the last values for display. Also clear on idle/new task.
        last = self._slot_cacheprog_last.get(slot_idx)
        was_cache_active = last is not None and last.get("active", False)

        if slot_data.cache_active:
            # Currently in READING with work to do - update held state
            self._slot_cacheprog_last[slot_idx] = {
                "cached_frac": slot_data.cache_cached_frac,
                "processed_frac": slot_data.cache_processed_frac,
                "overall_frac": slot_data.cache_overall_frac,
                "printed_pct": slot_data.cache_printed_pct,
                "remaining_tokens": slot_data.cache_remaining_tokens,
                "active": True,
                "held": False,
            }
            slot_data.cache_held = False
        elif was_cache_active and not slot_data.cache_active:
            # Transitioned out of cache-active READING (e.g., READING→ACTIVE or READING→IDLE)
            # Hold the last values
            last["active"] = False
            last["held"] = True
            slot_data.cache_held = True
            # Copy held values to slot_data for rendering
            slot_data.cache_cached_frac = last["cached_frac"]
            slot_data.cache_processed_frac = last["processed_frac"]
            slot_data.cache_overall_frac = last["overall_frac"]
            slot_data.cache_printed_pct = last["printed_pct"]
            slot_data.cache_remaining_tokens = last["remaining_tokens"]
        elif not slot_data.cache_active and not was_cache_active:
            # Not in cache-active state and wasn't before - clear held if any
            if last is not None and last.get("held", False):
                # Check if we should clear: idle (not processing) or new task (id_task changed)
                if not is_processing or slot_data.id_task != last.get("id_task"):
                    self._slot_cacheprog_last.pop(slot_idx, None)
                    slot_data.cache_held = False
            else:
                slot_data.cache_held = False

        # Store id_task in held state for new-task detection
        if slot_idx in self._slot_cacheprog_last:
            self._slot_cacheprog_last[slot_idx]["id_task"] = slot_data.id_task

        # Update last-seen values for the safeguard logic
        self._prev_context_tokens = n_prompt
        self._prev_prompt_tokens = n_prompt

    def _apply_cached_slot_data(self, snapshot: MetricSnapshot) -> None:
        """Restore high-water / last-seen values when no active slot is found."""
        snapshot.context_tokens = self._max_context
        snapshot.slot_capacity = self._last_slot_capacity if self._last_slot_capacity > 0 else 1
        snapshot.n_prompt_tokens = self._max_prompt_tokens
        snapshot.n_prompt_tokens_processed = self._max_processed
        snapshot.n_prompt_tokens_cache = 0
        snapshot.n_decoded = 0
        snapshot.prompt_progress = 0.0
        snapshot.kv_cache_tokens = 0
        snapshot.kv_cache_usage = 0.0
        # Cache progress
        snapshot.cache_cached_frac = 0.0
        snapshot.cache_processed_frac = 0.0
        snapshot.cache_overall_frac = 0.0
        snapshot.cache_printed_pct = 0.0
        snapshot.cache_to_process = 0
        snapshot.cache_remaining_tokens = 0
        snapshot.cache_eta_seconds = 0.0

    # ------------------------------------------------------------------
    # Collection loop
    # ------------------------------------------------------------------

    def _register_failure(self, message: str) -> None:
        """Count a failed poll cycle; flip OFFLINE only after a sustained outage."""
        self._consecutive_failures += 1
        self._last_error = message
        if self._consecutive_failures >= self.OFFLINE_THRESHOLD:
            self._connected = False

    async def _poll_loop(self) -> None:
        """Async polling loop — runs until *stop()* cancels this task.

        Error-handling policy:
        * Transport errors (timeout / connection reset) count toward the
          OFFLINE threshold (OFFLINE_THRESHOLD consecutive failures).
        * HTTP 503 means "model loading" — the server is reachable, so this
          never counts as offline.
        * Data errors (bad JSON) keep the last good snapshot and never flip
          connectivity — they are a parsing problem, not an outage.
        """
        while self._running:
            try:
                snapshot = await self._fetch_and_parse()
                self._update_state(snapshot)

                self._current = snapshot
                self._history.append(snapshot)
                if len(self._history) > self._history_max:
                    self._history.pop(0)
                self._consecutive_failures = 0
                self._server_loading = False
                if not self._connected:
                    self._success_after_offline += 1
                    if self._success_after_offline >= 2:
                        self._connected = True
                        self._success_after_offline = 0
                        self._last_error = None
                else:
                    self._last_error = None

            except asyncio.TimeoutError:
                # NOTE: caught before ClientConnectionError because
                # aiohttp.ServerTimeoutError inherits from both.
                self._register_failure("Request timeout")

            except aiohttp.ClientResponseError as e:
                if e.status == 503:
                    # llama-server returns 503 while loading the model.
                    # Reachable — show LOADING instead of OFFLINE.
                    self._server_loading = True
                    self._consecutive_failures = 0
                    self._last_error = "Server loading (HTTP 503)"
                else:
                    self._register_failure(f"HTTP {e.status}")

            except aiohttp.ClientConnectionError as e:
                self._register_failure(f"Connection error ({type(e).__name__})")
                # Repeated resets usually mean stale pooled sockets —
                # rebuild the session so the next cycle starts clean.
                if self._consecutive_failures >= 2:
                    await self._recreate_session()

            except (json.JSONDecodeError, ValueError) as e:
                # Malformed / truncated response body: not a connectivity
                # problem.  Keep the last good snapshot and retry next cycle.
                self._last_error = f"Bad response from server ({e})"
                self._consecutive_failures = 0

            except Exception as e:
                self._register_failure(f"{type(e).__name__}: {e}")

            await asyncio.sleep(self.poll_interval)

    # ------------------------------------------------------------------
    # Fetch + parse
    # ------------------------------------------------------------------

    async def _fetch_and_parse(self) -> MetricSnapshot:
        """Fan out /health, /slots, /metrics, /props concurrently, then parse."""
        now = time.time()
        snapshot = MetricSnapshot(timestamp=now)

        # ---- concurrent fan-out of all four endpoints -----------------
        session = self._session  # guaranteed non-None after start()

        # /slots is the primary endpoint — its failure means offline.
        # All others are optional: we use a sentinel to distinguish
        # "not fetched" from "fetched but empty".
        _SENTINEL = object()

        # Fetch /slots (required) alongside /health, /metrics, /props (optional)
        health_ok, slots_resp, metrics_text, props_resp = await asyncio.gather(
            self._health_check(session),
            self._fetch_slots_with_retry(session),
            self._fetch_metrics_text(session),
            self._fetch_props(session),
        )
        snapshot.sample_time = time.monotonic()

        # If /slots failed, propagate the exception (handled in _poll_loop)
        # Otherwise slots_resp is a list
        slots: list[dict] = slots_resp  # type: ignore[assignment]
        self._raw_slots = slots

        # --- /health (informational — success just confirms connectivity)
        # No action needed; health_ok is True when the endpoint responded.

        # State detection: "state" integer is NOT in the /slots JSON.
        # Use is_processing (bool, top-level) combined with n_decoded which is
        # nested at slot["next_token"][0]["n_decoded"].
        #   is_processing=False            → IDLE
        #   is_processing=True, n_decoded=0 → READING  (evaluating prompt)
        #   is_processing=True, n_decoded>0 → INFERENCE (generating tokens)

        # Per-slot state detection for accurate reporting
        any_processing = False
        any_decoding = False
        per_slot_data: list[SlotData] = []

        for slot_idx, slot in enumerate(slots):
            slot_data = SlotData()
            self._extract_slot_data(slot, slot_data, slot_idx)
            per_slot_data.append(slot_data)

            if slot_data.is_processing:
                any_processing = True
                if slot_data.n_decoded > 0:
                    any_decoding = True

        self._update_request_history(per_slot_data, now)

        # Snapshot state from aggregated per-slot data
        snapshot.is_prefill = any_processing and not any_decoding
        snapshot.is_inference = any_processing and any_decoding
        snapshot.slots = per_slot_data

        # Reset prompt_progress when not prefilling — there's nothing to show.
        if not snapshot.is_prefill:
            self._last_prompt_progress = 0.0

        # Populate global aggregate fields from the first populated SlotData.
        # The per-slot loop above already parsed all slots into snapshot.slots
        # and updated the high-water mark state variables.  We reuse the first
        # SlotData (which carries the effective n_prompt after safeguard logic)
        # to back-fill the global snapshot fields that the UI reads.
        if snapshot.slots:
            first = snapshot.slots[0]
            # Compute context_tokens = n_prompt_tokens_processed + n_decoded
            # (matching v1 semantics, not n_prompt which includes KV-cached prefix)
            snapshot.context_tokens = first.n_prompt_tokens_processed + first.n_decoded
            snapshot.slot_capacity  = first.n_ctx if first.n_ctx > 0 else 1
            snapshot.n_prompt_tokens      = first.n_prompt_tokens
            snapshot.n_prompt_tokens_processed = first.n_prompt_tokens_processed
            snapshot.n_prompt_tokens_cache     = first.n_prompt_tokens_cache
            snapshot.n_decoded             = first.n_decoded
            snapshot.prompt_progress       = first.prompt_progress
            snapshot.kv_cache_tokens       = first.kv_cache_tokens
            snapshot.kv_cache_usage        = first.kv_cache_usage
            snapshot.reasoning_format      = first.reasoning_format
            snapshot.reasoning_in_content  = first.reasoning_in_content
            # Cache progress (global mirror from slot 0)
            snapshot.cache_cached_frac      = first.cache_cached_frac
            snapshot.cache_processed_frac   = first.cache_processed_frac
            snapshot.cache_overall_frac     = first.cache_overall_frac
            snapshot.cache_printed_pct      = first.cache_printed_pct
            snapshot.cache_to_process       = first.cache_to_process
            snapshot.cache_remaining_tokens = first.cache_remaining_tokens
            snapshot.cache_eta_seconds      = first.cache_eta_seconds
        else:
            self._apply_cached_slot_data(snapshot)

        # --- /props (primary; model name from llama.cpp props endpoint) ----------
        # /props is the preferred source - it provides both model_alias (short name)
        # and model_path (full path). Use model_alias if available, else basename of model_path.
        if props_resp is not None:
            model_alias = props_resp.get("model_alias", "")
            model_path  = props_resp.get("model_path", "")
            if model_alias:
                # model_alias should be a short name, but apply basename for safety
                snapshot.model_name = os.path.basename(model_alias).replace(".gguf", "")
            elif model_path:
                # Extract just the filename, remove .gguf extension
                snapshot.model_name = os.path.basename(model_path).replace(".gguf", "")

            # Server facts from /props (build info, slot count, sleep state,
            # modalities, speculative type) — independent of /metrics.
            snapshot.build_info = props_resp.get("build_info", "") or ""
            snapshot.total_slots = int(props_resp.get("total_slots") or 0)
            snapshot.is_sleeping = bool(props_resp.get("is_sleeping", False))
            modalities = props_resp.get("modalities")
            if isinstance(modalities, dict):
                snapshot.modalities = modalities
            ds = props_resp.get("default_generation_settings") or {}
            params = ds.get("params") or {}
            if isinstance(params, dict):
                snapshot.speculative_types = params.get("speculative.types", "") or ""

        # --- /metrics (always parsed; counters independent of /props) ----------
        # Previously gated on `not snapshot.model_name`, which meant /props
        # success silently skipped requests_processing/deferred + totals.
        # to_metrics() in server-task.cpp emits these as llamacpp:* gauges/counters.
        if metrics_text is not None:
            self._last_metrics_text = metrics_text
            self._parse_prometheus(metrics_text, snapshot)
            self._update_draft_acceptance(snapshot)
        else:
            self._last_metrics_text = None
            self._set_draft_snapshot(snapshot)

        self._calculate_speeds(snapshot)
        return snapshot

    async def _health_check(self, session: aiohttp.ClientSession) -> bool:
        """Return True if /health responded with 2xx."""
        try:
            await self._fetch_text(session, self.HEALTH_ENDPOINT)
            return True
        except Exception:
            return False

    async def _fetch_slots(self, session: aiohttp.ClientSession) -> list[dict]:
        """Fetch /slots.  Raises on error — this is the primary endpoint."""
        text = await self._fetch_text(session, self.SLOTS_ENDPOINT)
        return json.loads(text)  # type: ignore[return-value]

    async def _fetch_slots_with_retry(self, session: aiohttp.ClientSession) -> list[dict]:
        """Fetch /slots with one in-cycle retry on transient failures.

        A single hiccup (reset, truncated body) no longer wastes the whole
        poll cycle or counts toward the OFFLINE threshold.  HTTP status
        errors are *not* retried (deterministic, e.g. 503 loading), and
        neither are timeouts — a timed-out request has already consumed the
        full timeout budget, so an immediate retry would just double the
        worst-case outage-detection latency.
        """
        try:
            return await self._fetch_slots(session)
        except (aiohttp.ClientResponseError, asyncio.TimeoutError):
            raise
        except Exception as e:
            await asyncio.sleep(0.25)
            try:
                return await self._fetch_slots(session)
            except Exception:
                raise e

    async def _fetch_metrics_text(self, session: aiohttp.ClientSession) -> Optional[str]:
        """Fetch /metrics text.  Returns None if unavailable."""
        try:
            return await self._fetch_text(session, self.METRICS_ENDPOINT)
        except Exception:
            return None

    async def _fetch_props(self, session: aiohttp.ClientSession) -> Optional[dict]:
        """Fetch /props JSON.  Returns None if unavailable."""
        try:
            return await self._fetch_json(session, self.PROPS_ENDPOINT)
        except Exception:
            return None

    def _set_draft_snapshot(self, snapshot: MetricSnapshot) -> None:
        snapshot.spec_draft_total = self._last_draft_draft
        snapshot.spec_accepted_total = self._last_draft_accepted
        snapshot.spec_acc_valid = self._last_draft_valid

    def _update_draft_acceptance(self, snapshot: MetricSnapshot) -> None:
        if not snapshot.spec_draft_available or not snapshot.spec_accepted_available:
            self._set_draft_snapshot(snapshot)
            return

        totals = (snapshot.spec_draft_total, snapshot.spec_accepted_total)
        active = tuple(
            (i, slot_data.id_task)
            for i, slot_data in enumerate(snapshot.slots)
            if slot_data.is_processing and type(slot_data.id_task) is int
        )

        if self._draft_tasks is None or self._draft_baseline is None:
            self._draft_tasks = active
            self._draft_baseline = totals
            self._draft_pending = False
            self._set_draft_snapshot(snapshot)
            return

        if totals[0] < self._draft_baseline[0] or totals[1] < self._draft_baseline[1]:
            self._draft_tasks = active
            self._draft_baseline = totals
            self._draft_pending = False
            self._last_draft_draft = 0
            self._last_draft_accepted = 0
            self._last_draft_valid = True
            self._set_draft_snapshot(snapshot)
            return

        if active != self._draft_tasks:
            had_active = bool(self._draft_tasks)
            self._draft_tasks = active
            if totals == self._draft_baseline:
                if had_active:
                    self._draft_pending = True
                else:
                    self._draft_baseline = totals
                self._set_draft_snapshot(snapshot)
                return
            self._draft_pending = True

        if totals != self._draft_baseline and (self._draft_pending or not active):
            drafted = totals[0] - self._draft_baseline[0]
            accepted = totals[1] - self._draft_baseline[1]
            self._last_draft_draft = drafted
            self._last_draft_accepted = accepted
            self._last_draft_valid = accepted <= drafted
            self._draft_baseline = totals
            self._draft_pending = False

        self._set_draft_snapshot(snapshot)

    # ------------------------------------------------------------------
    # Prometheus parser
    # ------------------------------------------------------------------

    def _parse_prometheus(self, text: str, snapshot: MetricSnapshot) -> None:
        """Parse Prometheus exposition format into *snapshot*."""
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue

            raw_name = parts[0]
            label_idx = raw_name.find('{')
            metric_name = raw_name[:label_idx] if label_idx != -1 else raw_name

            try:
                value = float(parts[1])
            except ValueError:
                continue
            if not math.isfinite(value) or value < 0:
                continue

            # Cumulative token counters (used for delta-speed in _calculate_speeds)
            if metric_name in ("llamacpp:prompt_tokens_total",
                               "llamacpp_prompt_tokens_total"):
                snapshot.prompt_tokens_total = int(value)

            elif metric_name in ("llamacpp:n_tokens_max",
                                 "llamacpp_n_tokens_max"):
                snapshot.n_tokens_max = int(value)

            elif metric_name in ("llamacpp:tokens_predicted_total",
                                 "llamacpp_tokens_predicted_total"):
                snapshot.tokens_predicted_total = int(value)

            # Direct speed metrics are fallback rates when positive.
            elif metric_name in ("llamacpp:prompt_tokens_seconds",
                                 "llamacpp_prompt_tokens_seconds"):
                if snapshot.prefill_speed == 0.0:
                    snapshot.prefill_speed = value

            elif metric_name in ("llamacpp:predicted_tokens_seconds",
                                 "llamacpp_predicted_tokens_seconds"):
                if snapshot.inference_speed == 0.0:
                    snapshot.inference_speed = value

            elif metric_name in ("llamacpp:spec_decode_num_draft_tokens_total",
                                  "llamacpp_spec_decode_num_draft_tokens_total"):
                snapshot.spec_draft_total = int(value)
                snapshot.spec_draft_available = True

            elif metric_name in ("llamacpp:spec_decode_num_accepted_tokens_total",
                                  "llamacpp_spec_decode_num_accepted_tokens_total"):
                snapshot.spec_accepted_total = int(value)
                snapshot.spec_accepted_available = True

            elif metric_name in ("llamacpp:n_decode_total",
                                 "llamacpp_n_decode_total"):
                snapshot.n_decode_total = int(value)

            elif metric_name in ("llamacpp:requests_processing",
                                 "llamacpp_requests_processing"):
                snapshot.requests_processing = int(value)

            elif metric_name in ("llamacpp:requests_deferred",
                                 "llamacpp_requests_deferred"):
                snapshot.requests_deferred = int(value)

            # Model name fallback (only when /props didn't provide one;
            # no such metric in current server to_metrics(), kept for compat)
            elif metric_name in ("llama_model_name", "llamacpp:llama_model_name"):
                if snapshot.model_name:
                    continue
                # Handle both old format (filename="...") and potential new formats
                # that might use different label names
                if 'filename="' in line:
                    raw_path = line.split('filename="')[1].split('"')[0]
                    snapshot.model_name = os.path.basename(raw_path).replace(".gguf", "")

    # ------------------------------------------------------------------
    # Speed calculation (FIXED: robust sampling, no hard cap)
    # ------------------------------------------------------------------

    def _accept_speed_sample(self, samples: deque, ema_attr: str,
                             speed: float) -> bool:
        """Filter a candidate speed sample and update the EMA if accepted.

        Rejection rules (in order):
        1. Non-positive or above the absolute sanity ceiling.
        2. Above SPEED_OUTLIER_FACTOR × the running median of accepted
           samples (once the window has data).

        There is deliberately NO low absolute cap: fast models legitimately
        prefill at >1000 tok/s and must be displayed truthfully.
        """
        if speed <= 0 or speed > SPEED_SANITY_CEILING:
            return False
        if samples:
            median = statistics.median(samples)
            if median > 0 and speed > median * SPEED_OUTLIER_FACTOR:
                return False
        samples.append(speed)

        prev = getattr(self, ema_attr)
        updated = speed if prev <= 0.0 else \
            prev + SPEED_EMA_ALPHA * (speed - prev)
        setattr(self, ema_attr, updated)
        return True

    def _calculate_speeds(self, current: MetricSnapshot) -> None:
        """Calculate smoothed speeds from per-slot token-counter deltas.

        Design notes:
        - Generation uses per-slot counter deltas against persistent baselines.
        - Prefill uses each task's cumulative processed/elapsed average, so
          quantized token batches are not divided by a single poll interval.
        - KV-cache tokens are excluded: a cache hit is not processed work.
        - Prometheus rates fill the first sample; task averages override them
          once local task timing is available.
        - Per-slot prefill speed is tracked for per-slot ETA.
        """
        is_active = current.is_prefill or current.is_inference

        # Clear stale state only after sustained idleness so transient gaps
        # between back-to-back requests don't reset smoothing mid-stream.
        if not is_active:
            self._idle_ticks += 1
            if self._idle_ticks >= IDLE_CLEAR_TICKS:
                self._prefill_samples.clear()
                self._inference_samples.clear()
                self._prefill_ema = 0.0
                self._inference_ema = 0.0
                self._slot_baselines.clear()
                self._prefill_task_starts.clear()
                self._last_prefill_speed = 0.0
            if current.prefill_speed > 0.0:
                self._last_prefill_speed = current.prefill_speed
            return

        self._idle_ticks = 0

        if not current.slots:
            return

        previous = self._history[-1] if self._history else None
        if previous is None:
            time_delta = 0.0
        elif current.sample_time > 0 and previous.sample_time > 0:
            time_delta = current.sample_time - previous.sample_time
        else:
            time_delta = current.timestamp - previous.timestamp

        pred_delta = 0
        prefill_candidates: list[float] = []
        sample_clock = (
            current.sample_time if current.sample_time > 0 else current.timestamp
        )

        for i, slot_data in enumerate(current.slots):
            seen = (
                slot_data.n_prompt_tokens_processed,
                slot_data.n_decoded,
                slot_data.id_task,
            )
            baseline = self._slot_baselines.get(i)
            reset = baseline is not None and (
                seen[0] < baseline[0] or seen[1] < baseline[1]
            )
            new_task = baseline is not None and seen[2] != baseline[2]

            if baseline is None or reset or new_task:
                self._slot_speed_ema.pop(i, None)
                self._slot_baselines[i] = seen
                if slot_data.is_processing and slot_data.n_decoded == 0:
                    self._prefill_task_starts[i] = (seen[0], sample_clock)
                else:
                    self._prefill_task_starts.pop(i, None)
                if reset or new_task:
                    self._last_prefill_speed = 0.0
                    if seen[1] > 0:
                        self._inference_samples.clear()
                        self._inference_ema = 0.0
                    else:
                        self._prefill_samples.clear()
                        self._prefill_ema = 0.0
                continue

            proc_delta = seen[0] - baseline[0]
            dec_delta = seen[1] - baseline[1]
            self._slot_baselines[i] = seen

            if baseline[1] > 0:
                pred_delta += dec_delta
                self._prefill_task_starts.pop(i, None)
            elif slot_data.is_processing and slot_data.n_decoded == 0:
                task_start = self._prefill_task_starts.get(i)
                if task_start is not None:
                    elapsed = sample_clock - task_start[1]
                    processed = seen[0] - task_start[0]
                    if elapsed > 0 and processed > 0:
                        slot_speed = processed / elapsed
                        prefill_candidates.append(slot_speed)
                        prev_speed = self._slot_speed_ema.get(i, 0.0)
                        self._slot_speed_ema[i] = (
                            slot_speed if prev_speed <= 0.0
                            else 0.4 * slot_speed + 0.6 * prev_speed
                        )

        for i in tuple(self._slot_baselines):
            if i >= len(current.slots):
                del self._slot_baselines[i]
                self._prefill_task_starts.pop(i, None)

        prefill_candidate = max(prefill_candidates) if prefill_candidates else 0.0
        prefill_sample_accepted = False
        if prefill_candidate > 0.0:
            prefill_sample_accepted = self._accept_speed_sample(
                self._prefill_samples, "_prefill_ema", prefill_candidate)
        if time_delta > 0 and pred_delta > 0:
            self._accept_speed_sample(
                self._inference_samples, "_inference_ema",
                pred_delta / time_delta)

        prefill_active = any(
            slot_data.is_processing and slot_data.n_decoded == 0
            for slot_data in current.slots
        )
        inference_active = any(
            slot_data.is_processing and slot_data.n_decoded > 0
            for slot_data in current.slots
        )
        if prefill_candidates and prefill_active:
            current.prefill_speed = (
                prefill_candidate if prefill_sample_accepted else self._prefill_ema
            )
        elif current.prefill_speed <= 0.0 and prefill_active and self._prefill_ema > 0.0:
            current.prefill_speed = self._prefill_ema
        if current.inference_speed <= 0.0 and inference_active and self._inference_ema > 0.0:
            current.inference_speed = self._inference_ema

        # Assign per-slot prefill speed and compute ETA
        for i, slot_data in enumerate(current.slots):
            # Per-slot smoothed speed; fall back to the global prefill EMA when
            # this slot has no local measurement yet.
            slot_speed = self._slot_speed_ema.get(i, 0.0)
            if slot_speed <= 0.0 and slot_data.is_processing and slot_data.n_decoded == 0:
                slot_speed = self._prefill_ema
            slot_data.prefill_speed = slot_speed

            # ETA only while actively reading (prefill in progress)
            reading = slot_data.is_processing and slot_data.n_decoded == 0
            if reading and slot_speed > 0.0 and slot_data.cache_remaining_tokens > 0:
                slot_data.cache_eta_seconds = slot_data.cache_remaining_tokens / slot_speed
            else:
                slot_data.cache_eta_seconds = 0.0

        if current.prefill_speed > 0.0:
            self._last_prefill_speed = current.prefill_speed
        elif prefill_active:
            current.prefill_speed = self._last_prefill_speed

        # Update global snapshot cache progress from first slot (for any global rendering)
        if current.slots:
            first = current.slots[0]
            current.cache_cached_frac = first.cache_cached_frac
            current.cache_processed_frac = first.cache_processed_frac
            current.cache_overall_frac = first.cache_overall_frac
            current.cache_printed_pct = first.cache_printed_pct
            current.cache_to_process = first.cache_to_process
            current.cache_remaining_tokens = first.cache_remaining_tokens
            current.cache_eta_seconds = first.cache_eta_seconds

    # ------------------------------------------------------------------
    # State log
    # ------------------------------------------------------------------

    def _update_state(self, snapshot: MetricSnapshot) -> None:
        if snapshot.is_prefill:
            current_state = "READING"
        elif snapshot.is_inference:
            current_state = "ACTIVE"
        else:
            current_state = "IDLE"

        if current_state != self._last_state:
            self._state_log.append((snapshot.timestamp, current_state))
            if len(self._state_log) > self._log_max:
                self._state_log.pop(0)
            self._last_state = current_state

    # ------------------------------------------------------------------
    # Public accessors (no locks — single-threaded event loop)
    # ------------------------------------------------------------------

    def get_snapshot(self) -> MetricSnapshot:
        return self._current

    def is_connected(self) -> bool:
        return self._connected

    def is_loading(self) -> bool:
        """True while the server responds with HTTP 503 (model loading)."""
        return self._server_loading

    def get_last_error(self) -> Optional[str]:
        return self._last_error

    def get_state_log(self) -> list[tuple[float, str]]:
        return list(self._state_log)

    def get_raw_slots(self) -> list[dict]:
        """Return the most recent raw /slots list."""
        return list(self._raw_slots)

    def get_last_metrics_text(self) -> Optional[str]:
        """Return the most recent raw /metrics text (None if unavailable)."""
        return self._last_metrics_text

    def get_slot_kv_high(self) -> dict[int, int]:
        """Return the per-slot KV cache high-watermark dictionary."""
        return dict(self._slot_kv_high)

    def get_slot_kv_last(self) -> dict[int, int]:
        """Return the per-slot KV cache last-seen dictionary (when actively processing)."""
        return dict(self._slot_kv_last)

    def get_slot_cacheprog_last(self) -> dict[int, dict]:
        """Return the per-slot held cache-progress state for READING→ACTIVE hold-last."""
        return {k: dict(v) for k, v in self._slot_cacheprog_last.items()}

    def get_request_history(self) -> list[dict]:
        """Return the last 25 finished requests (newest first)."""
        return list(reversed(self._request_history))

    def get_last_turn_prompt_speed(self) -> float:
        """Last completed turn's average prefill speed (tok/s, KV-cache excluded)."""
        return self._last_turn_prompt_speed

    def _update_request_history(self, slots: list[SlotData], now: float) -> None:
        """Finalize finished requests from per-slot id_task transitions."""
        for idx, sd in enumerate(slots):
            prev = self._slot_task_last.get(idx)
            request_ended = (
                prev is not None
                and (sd.id_task != prev["id_task"] or not sd.is_processing)
                and prev["was_processing"]
                and (prev["n_prompt"] > 0 or prev["n_decoded"] > 0)
            )
            if request_ended:
                started = prev.get("started", now)
                duration = max(now - started, 0.0)
                output = prev["n_decoded"]
                tok_s = (output / duration) if duration > 0 and output > 0 else None
                self._request_history.append({
                    "time": now,
                    "prompt_tokens": prev["n_prompt"],
                    "output_tokens": output,
                    "cached_tokens": prev["n_cache"],
                    "duration": duration,
                    "tok_s": tok_s,
                })
                if len(self._request_history) > 25:
                    self._request_history.pop(0)

            # Per-turn prompt speed: reading-phase span per slot; on reading
            # end, record processed tokens / reading time (KV-cache excluded).
            reading = sd.is_processing and sd.n_decoded == 0
            span = self._reading_spans.get(idx)
            processed = sd.n_prompt_tokens_processed
            if reading:
                if (span is None or span["task"] != sd.id_task
                        or processed < span["processed_end"]):
                    span = {"task": sd.id_task, "start": now,
                            "processed_start": processed, "processed_end": processed}
                    self._reading_spans[idx] = span
                span["processed_end"] = processed
            elif span is not None:
                self._reading_spans.pop(idx, None)
                span["processed_end"] = max(span["processed_end"], processed)
                processed_total = span["processed_end"] - span["processed_start"]
                reading_time = now - span["start"]
                if processed_total > 0 and reading_time > 0:
                    self._turn_prompt_speed[idx] = processed_total / reading_time
            if request_ended:
                self._last_turn_prompt_speed = self._turn_prompt_speed.pop(
                    idx, self._last_turn_prompt_speed)
                self._reading_spans.pop(idx, None)

            started = None
            if sd.is_processing and (prev is None or sd.id_task != prev["id_task"]):
                started = now
            elif prev is not None and prev.get("started") is not None:
                started = prev["started"]
            self._slot_task_last[idx] = {
                "id_task": sd.id_task,
                "n_prompt": sd.n_prompt_tokens,
                "n_decoded": sd.n_decoded,
                "n_cache": sd.n_prompt_tokens_cache,
                "was_processing": sd.is_processing,
                "started": started,
            }


# ---------------------------------------------------------------------------
# Layout builder
# ---------------------------------------------------------------------------

def create_layout() -> Layout:
    layout = Layout()
    layout.split(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=3),
    )
    layout["body"].split(
        Layout(name="progress", size=4),
        Layout(name="content"),
    )
    _split_content(layout["body"]["content"])
    return layout


def _split_content(content: Layout) -> None:
    """Fill the content layout with the normal left/right (metrics + slots) split."""
    content.split_row(
        Layout(name="left",       ratio=2),
        Layout(name="right",      ratio=3),
    )
    content["left"].split(
        Layout(name="metrics"),
        Layout(name="performance", size=6),
    )
    content["right"].split(
        Layout(name="activity"),
    )


# ---------------------------------------------------------------------------
# Panel builders
# ---------------------------------------------------------------------------

def make_header(
    connected: bool,
    server_url: str = "",
    error: Optional[str] = None,
    loading: bool = False,
    is_sleeping: bool = False,
) -> Panel:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    title = Text()
    title.append("YALD", style="bold cyan")
    title.append(" Yet Another Llama Dashboard", style="dim white")

    if loading:
        # HTTP 503 — server reachable, model still loading. Not offline.
        status = Text("● LOADING", style="bold dark_orange")
        if error:
            status.append(f" ({error})", style="dim")
    elif connected and is_sleeping:
        status = Text("● SLEEPING", style="bold yellow on black")
    elif connected:
        status = Text("● ONLINE", style="bold green")
    else:
        status = Text("● OFFLINE / DISCONNECTED", style="bold red")
        if error:
            status.append(f" ({error})", style="dim red")

    # Right side: server address (stripped of scheme), then status icon
    if server_url:
        addr = server_url.removeprefix("https://").removeprefix("http://")
        right = Text()
        right.append(f"{addr}  ", style="dim yellow")
        right.append(status)
    else:
        right = status

    header = Table.grid(expand=True)
    header.add_column(justify="left")
    header.add_column(justify="center", ratio=1)
    header.add_column(justify="right")
    header.add_row(title, Text(now, style="bold yellow"), right)

    return Panel(header, style="bold white on blue")


def make_metrics_panel(snapshot: MetricSnapshot, _frame: int = 0) -> Panel:
    """Left panel: state, context, progress, token counts, queue, KV cache."""

    table = Table.grid(expand=True)
    table.add_column(style="cyan", width=22)
    table.add_column(style="bold white")

    # --- Context usage bar -----------------------------------------------
    # Context occupancy = full prompt length + generated tokens.
    # The full prompt occupies the KV cache regardless of how much was
    # freshly evaluated this turn — the cached prefix still holds tokens.
    # Colour coding: green <= 69.9%, yellow 70–80%, red > 80%.
    max_ctx       = snapshot.slot_capacity if snapshot.slot_capacity > 0 else 1
    ctx_tokens    = snapshot.n_prompt_tokens + snapshot.n_decoded
    ctx_ratio     = min(ctx_tokens / max_ctx, 1.0)
    # Guard: never display exactly 100.0% — cap at 99.5% to leave a visual
    # safety buffer.  This also covers the idle-cached-state edge case.
    if ctx_ratio >= 1.0:
        ctx_ratio = 0.995
    ctx_filled    = int(ctx_ratio * 20)
    ctx_pct       = round(ctx_ratio * 100, 1)

    # Colour-coded bar: green <= 69.9%, orange 70–85%, red > 85%.
    if ctx_pct > 85:
        bar_style = 'red'
    elif ctx_pct >= 70:
        bar_style = 'dark_orange'
    else:
        bar_style = 'green'

    # Blink when > 95 % — toggle visibility every 10 frames ≈ 1 s at 10 FPS.
    _blink_off = (ctx_pct > 95) and (_frame % 20 < 10)
    if _blink_off:
        context_bar = "░" * 20
        context_row = f"[dim][{context_bar}] {ctx_ratio:.1%}[/dim]"
    else:
        context_bar = f'[{bar_style}]{"█" * ctx_filled}{"░" * (20 - ctx_filled)}[/{bar_style}]'
        context_row = f"[{context_bar}] {ctx_ratio:.1%} "

    table.add_row("Max Context:",   f"{snapshot.slot_capacity:,}")
    table.add_row("Context Usage:", context_row)
    table.add_row("")

    # Removed: Prompt Progress bar — each slot now has its own prompt progress.

    # --- Token counts ----------------------------------------------------
    table.add_row("Tokens Max:",    f"{snapshot.n_prompt_tokens:,}")
    table.add_row("Processed:",        f"{snapshot.n_prompt_tokens_processed:,}")
    table.add_row("Generated:",        f"{snapshot.n_decoded:,}")

    # --- Server facts (from /props) --------------------------------------
    if snapshot.build_info:
        table.add_row("Build:",        snapshot.build_info)
    if snapshot.total_slots > 0:
        table.add_row("Slots:",        f"{snapshot.total_slots}")
    if snapshot.speculative_types:
        table.add_row("Speculative:",  snapshot.speculative_types)
    enabled = [m for m, on in snapshot.modalities.items() if on]
    table.add_row("Modalities:", f"{', '.join(enabled)}" if enabled else "—")
    if not snapshot.spec_acc_valid:
        table.add_row("Draft Acceptance:", "invalid")
    elif snapshot.spec_draft_total > 0:
        _acc = snapshot.spec_accepted_total / snapshot.spec_draft_total * 100
        # ponytail: color thresholds are a UI heuristic; tune if draft-acc
        # semantics warrant different bands.
        if _acc <= 49.9:
            _acc_style = 'red'
        elif _acc <= 59.9:
            _acc_style = 'dark_orange'
        else:
            _acc_style = 'green'
        table.add_row("Draft Acceptance:", f"[{_acc_style}]{snapshot.spec_accepted_total:,}/{snapshot.spec_draft_total:,} ({_acc:.1f}%)[/{_acc_style}]")
    else:
        table.add_row("Draft Acceptance:", "—")

    table.add_row("")

    # --- Concurrency -------------------------------------------------------
    table.add_row("Processing:",   f"{snapshot.requests_processing}")
    table.add_row("Deferred:",     f"{snapshot.requests_deferred}")

    table.add_row("")

    # --- Model identification -------------------------------------------
    if snapshot.model_name:
        table.add_row("")
        table.add_row("Model:", "")
        model_table = Table(expand=True, show_header=False, show_footer=False, box=None)
        model_table.add_column(style="dark_orange")
        model_table.add_row(snapshot.model_name)
        return Panel(Group(table, model_table), title="[bold]Metrics[/bold]", border_style="cyan")

    return Panel(table, title="[bold]Metrics[/bold]", border_style="cyan")


def make_performance_panel(snapshot: MetricSnapshot,
                            collector: MetricsCollector) -> Panel:
    """Right panel: prompt & generation speeds side by side on one line.

    Generation is aggregate; prompt speed represents the fastest active slot.
    """

    def _speed_text(value: float, active_style: str, unit_style: str) -> Text:
        t = Text(f"{value:.1f}", style=active_style if value > 0 else "dim")
        t.append(" tok/s", style=unit_style if value > 0 else "dim")
        return t

    # Use the collector's smoothed speed values (which now aggregate correctly)
    prefill_value = snapshot.prefill_speed
    infer_value   = snapshot.inference_speed

    # When idle (nothing showing a live 0.0), fall back to last-turn average.
    slots = snapshot.slots or []
    prompt_active = any(s.is_processing and s.n_decoded == 0 for s in slots)
    inference_active = any(s.is_processing and s.n_decoded > 0 for s in slots)

    prefill_label = None
    if not prompt_active and prefill_value <= 0.0:
        last_turn = collector.get_last_turn_prompt_speed() if collector else 0.0
        if last_turn > 0.0:
            prefill_value = last_turn
            prefill_label = "last turn"

    infer_label = None
    if not inference_active and infer_value <= 0.0:
        history = collector.get_request_history() if collector else []
        if history and history[0].get("tok_s") is not None:
            infer_value = history[0]["tok_s"]
            infer_label = "last turn"

    prefill_text = _speed_text(prefill_value, "bold magenta", "dim magenta")
    infer_text   = _speed_text(infer_value, "bold green", "dim green")

    # 3-column grid: label | divider | value — mirrors Metrics panel width.
    perf_table = Table.grid(expand=True)
    perf_table.add_column(style="cyan", width=22)
    perf_table.add_column(style="dim", width=1)
    perf_table.add_column(style="bold white")

    # Top row: labels with vertical divider
    perf_table.add_row("PROMPT SPEED:", " ", "GENERATION SPEED:")
    # Value row
    perf_table.add_row(prefill_text, " ", infer_text)
    # "last turn" label row below values (blank when active / no history)
    perf_table.add_row(
        Text(prefill_label, style="dim") if prefill_label else "", " ",
        Text(infer_label, style="dim") if infer_label else "")
    # Spacer row
    perf_table.add_row("", " ", "")

    return Panel(perf_table, title="[bold]Performance[/bold]", border_style="green", padding=(0, 0))


def _build_slot_cell(slot_data: SlotData, slot_idx: int,
                     held: Optional[dict] = None) -> Panel:
    """Build a single cell for one slot quadrant with state, progress bars, tokens.

    Fixed inner height of 11 lines, yielding exactly 13 character rows
    including the top/bottom panel borders — never expands regardless of
    content length.

    Uses SlotData which contains pre-computed cache progress fields.
    """
    # Only lines that are actually printed — no empty padding at the bottom.

    # Use held state if available (for READING→ACTIVE hold-last)
    if held and held.get("held", False):
        cache_cached_frac = held.get("cached_frac", 0.0)
        cache_processed_frac = held.get("processed_frac", 0.0)
        cache_overall_frac = held.get("overall_frac", 0.0)
        cache_printed_pct = held.get("printed_pct", 0.0)
        cache_remaining_tokens = held.get("remaining_tokens", 0)
        cache_eta_seconds = 0.0  # ETA is 0 when held (completed)
        cache_active = False
    else:
        cache_cached_frac = slot_data.cache_cached_frac
        cache_processed_frac = slot_data.cache_processed_frac
        cache_overall_frac = slot_data.cache_overall_frac
        cache_printed_pct = slot_data.cache_printed_pct
        cache_remaining_tokens = slot_data.cache_remaining_tokens
        cache_eta_seconds = slot_data.cache_eta_seconds
        cache_active = slot_data.cache_active

    is_processing = slot_data.is_processing
    n_ctx = slot_data.n_ctx
    n_prompt = slot_data.n_prompt_tokens
    n_processed = slot_data.n_prompt_tokens_processed
    n_cache = slot_data.n_prompt_tokens_cache
    n_decoded = slot_data.n_decoded
    n_predict = slot_data.n_predicted
    n_remain = slot_data.n_remain

    # Determine state and color
    if not is_processing and n_decoded == 0:
        state_label = f"Slot {slot_idx} ○"
        state_style = "dim"
        border_style = "blue"
        state_text = ""
    elif is_processing and n_decoded == 0:
        state_label = f"Slot {slot_idx} ●"
        state_style = "bold white on magenta"
        border_style = "magenta"
        state_text = "READING"
    elif is_processing and n_decoded > 0:
        state_label = f"Slot {slot_idx} ●"
        state_style = "bold white on green"
        border_style = "green"
        state_text = "ACTIVE"
    else:
        # Processing but n_decoded==0 yet — still prefill
        state_label = f"Slot {slot_idx} ●"
        state_style = "bold white on blue"
        border_style = "blue"
        state_text = "IDLE"

    gen_label = f"Gen: ({n_decoded}/{n_predict})"

    # Prompt label: show (cached + processed) / n_prompt
    if n_prompt > 0:
        prog_label = f"Prompt: ({n_cache + n_processed:,}/{n_prompt:,})"
    else:
        prog_label = "Prompt: (0/0)"

    # --- Cache progress bar (two-tone 0→n_prompt, printed % = uncached progress) ---
    # Render 20-char bar with cached (dark_orange), processed (magenta), empty (dim)
    bar_width = 20
    cached_w = int(cache_cached_frac * bar_width)
    processed_w = int(cache_processed_frac * bar_width)
    # Ensure we don't exceed bar_width
    if cached_w + processed_w > bar_width:
        processed_w = max(0, bar_width - cached_w)
    empty_w = bar_width - cached_w - processed_w

    # Build cache_label as a Text object with proper styling (not markup strings)
    cache_label = Text("Cache: [", style="cyan")
    if cached_w > 0:
        cache_label.append("█" * cached_w, style="dark_orange")
    if processed_w > 0:
        cache_label.append("█" * processed_w, style="magenta")
    if empty_w > 0:
        cache_label.append("░" * empty_w, style="dim")
    cache_label.append("] ", style="cyan")

    # Printed percentage: overall prompt progress (cached + processed) / n_prompt
    if cache_active or held:
        if cache_printed_pct >= 1.0:
            pct_str = "100%"
        else:
            pct_str = f"{cache_printed_pct * 100:.1f}%"
    else:
        pct_str = "—"

    # Cache hit rate: fraction of the prompt reused from KV cache (free work)
    if (cache_active or held) and cache_cached_frac > 0.0:
        hit_str = f"hit {cache_cached_frac * 100:.0f}%"
    else:
        hit_str = ""

    # ETA
    if cache_active and cache_eta_seconds > 0:
        if cache_eta_seconds < 1:
            eta_str = "ETA <1s"
        else:
            eta_str = f"ETA ~{cache_eta_seconds:.0f}s"
    elif held and held.get("held", False):
        eta_str = "ETA 0s"
    else:
        eta_str = "ETA —"

    cache_label.append(pct_str, style="bold white")
    cache_label.append("  ", style="")
    cache_label.append(hit_str, style="dim")
    cache_label.append("  ", style="")
    cache_label.append(eta_str, style="dim")

    # --- Remaining tokens -----------------------------------------------
    rem_label = ""
    if n_predict > 0:
        rem = n_remain
        rem_label = f"  Remaining: {rem:,} tok"

    # --- Assemble cell content -----------------------------------------------
    lines: list[Text] = [
        Text(f"{state_label}  {state_text}", style=state_style),
        Text(gen_label, style="bold white"),
        Text(prog_label, style="bold white"),
        cache_label,
    ]
    if rem_label:
        lines.append(Text(rem_label, style="dim"))

    inner = Table.grid(expand=False)
    inner.add_column()
    for line in lines:
        inner.add_row(line)

    return Panel(inner, title=None, border_style=border_style, expand=False)


def make_activity_panel(connected: bool, slots: list[SlotData], term_height: int,
                        slot_kv_high: Optional[dict[int, int]] = None,
                        slot_kv_last: Optional[dict[int, int]] = None,
                        slot_cacheprog_last: Optional[dict[int, dict]] = None,
                        request_history: Optional[list[dict]] = None,
                        term_width: int = 80) -> Panel:
    """Activity panel: 4 slot quadrants (Slot 0-3) + a Requests table below.

    Each quadrant prints only the lines that are actually shown — no empty
    padding at the bottom — freeing space for the Requests table.  The
    Requests table shows up to 12 recent finished requests (newest first);
    the title reports how many rows fit and how many are kept (max 25).
    """
    quad = Table.grid(expand=True)
    quad.add_column(justify="center", ratio=1)
    quad.add_column(justify="center", ratio=1)

    top_cells = [None, None]
    for slot_idx in range(0, 2):
        if slot_idx < len(slots):
            held = slot_cacheprog_last.get(slot_idx) if slot_cacheprog_last else None
            top_cells[slot_idx] = _build_slot_cell(slots[slot_idx], slot_idx, held)
        else:
            top_cells[slot_idx] = None
    quad.add_row(*top_cells)

    bottom_cells = [None, None]
    for slot_idx in range(2, 4):
        if slot_idx < len(slots):
            held = slot_cacheprog_last.get(slot_idx) if slot_cacheprog_last else None
            bottom_cells[slot_idx - 2] = _build_slot_cell(slots[slot_idx], slot_idx, held)
        else:
            bottom_cells[slot_idx - 2] = None
    quad.add_row(*bottom_cells)

    # --- Requests table (refactored from YASD's make_requests_panel) ---------
    history = request_history or []
    kept = len(history)
    rows = min(len(history), 12)

    table = Table.grid(expand=True)
    table.add_column(style="cyan", width=14, justify="left")
    table.add_column(style="bold white", width=10, justify="left")
    table.add_column(ratio=15, justify="right")
    table.add_column(ratio=15, justify="right")
    table.add_column(ratio=15, justify="right")
    table.add_column(ratio=13, justify="right")
    table.add_column(width=14, justify="right")

    table.add_row("Time", "Status", "Prompt", "Reused", "Output", "Tok/s", "Duration")
    for r in history[:rows]:
        t = datetime.fromtimestamp(r["time"]).strftime("%H:%M:%S") if r.get("time") else "—"
        prompt = r.get("prompt_tokens")
        output = r.get("output_tokens")
        cached = r.get("cached_tokens")
        tok_s = r.get("tok_s")
        duration = r.get("duration")
        dur = f"{duration:.1f} s" if duration is not None else "—"
        table.add_row(t, "Done",
                      f"{prompt:,}" if prompt is not None else "—",
                      f"{cached:,}" if cached is not None else "—",
                      f"{output:,}" if output is not None else "—",
                      f"{tok_s:.1f}" if tok_s is not None else "—",
                      dur)
    if kept == 0:
        table.add_row("—", "no requests yet", "—", "—", "—", "—", "—")

    body = Table.grid(expand=True)
    body.add_column()
    body.add_row(quad)
    body.add_row(table)

    title = f"[bold]Activity[/bold] [dim]· Requests {rows} of {kept} kept[/dim]"
    if not connected or not slots:
        return Panel(body, title=title, border_style="dim", expand=True)

    return Panel(body, title=title, border_style="yellow", expand=True)


def make_progress_panel(snapshot: MetricSnapshot, width: int = 80) -> Panel:
    """Full-width Strata-style model-state progress bar, own space above Activity.

    Mimics Strata TUI Overview (`overview.py`): single-tone `█`/`░` bar,
    `n = int(round(clamp(frac, 0, 1) * width))`, `pct = int(round(100 * done / total))`
    clamped 0..100, `done / total tokens · pct%`.  Reading → prompt-read/total
    (`n_prompt_tokens_cache + n_prompt_tokens_processed` / `n_prompt_tokens`);
    Generating → generated/max_tokens (`n_decoded` / `n_predict`).
    One active slot is shown; a *reading* slot is preferred over any *generating*
    slot, so a generating slot is hidden while any slot is reading (single bar);
    idle shows an empty bar.
    """
    reading = next(
        (s for s in snapshot.slots if s.is_processing and s.n_decoded == 0), None
    )
    generating = next(
        (s for s in snapshot.slots if s.is_processing and s.n_decoded > 0), None
    )

    done: Optional[float] = None
    total: Optional[float] = None
    if reading is not None:
        state = "Reading"
        color = "blue"
        total = reading.n_prompt_tokens
        done = reading.n_prompt_tokens_cache + reading.n_prompt_tokens_processed
    elif generating is not None:
        state = "Generating"
        color = "green"
        total = generating.n_predicted
        done = generating.n_decoded
    else:
        state = "Idle"
        color = "dim"

    # Panel border (2) + padding; reserve a full-width bar like Strata's bar_w.
    bar_w = max(20, width - 4)

    label = Text()
    label.append("Model state  ", style="bold cyan")
    label.append(state, style=color if state != "Idle" else "dim")
    if done is not None and total and total > 0:
        pct = max(0, min(100, int(round(100 * done / total))))
        right = f"{done:,.0f} / {total:,.0f} tokens · {pct}%"
        label.append(" " * max(2, bar_w - len(label.plain) - len(right)) + right, style="white")

    frac = 0.0
    if done is not None and total and total > 0:
        frac = max(0.0, min(1.0, done / total))
    n = int(round(frac * bar_w))

    bar = Text(no_wrap=True)
    bar.append("█" * n, style=color)
    bar.append("░" * (bar_w - n), style="dim")

    return Panel(Group(label, bar), border_style="dim", expand=True, padding=(0, 1))


def make_footer(collector: MetricsCollector) -> Panel:
    """Activity log: last N state transitions."""
    state_log = collector.get_state_log()

    if not state_log:
        log_text = Text("Waiting for state transitions…", style="dim")
    else:
        log_text = Text()
        for i, (ts, state) in enumerate(state_log[-5:]):
            if i > 0:
                log_text.append(" → ", style="dim")
            time_str = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
            if state == "READING":
                log_text.append(f"{time_str} READING",   style="magenta")
            elif state == "ACTIVE":
                log_text.append(f"{time_str} ACTIVE", style="green")
            else:
                log_text.append(f"{time_str} IDLE",      style="blue")

    return Panel(log_text, title="[bold]Activity Log[/bold]", border_style="dim")


def make_offline_panel(error: str) -> Panel:
    text = Text()
    text.append("⚠  SERVER OFFLINE\n\n",         style="bold red")
    text.append(f"Error: {error}\n\n",            style="yellow")
    text.append("Ensure llama-server is running with:\n", style="dim")
    text.append("  llama-server --metrics --port 8080\n", style="cyan")
    return Panel(text, title="[bold red]CONNECTION LOST[/bold red]", border_style="red")


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class YALDApplication:
    def __init__(self, server_url: str = "http://127.0.0.1:8080",
                 debug_file: Optional[str] = None):
        # Auto-prepend http:// if the user omitted the scheme
        if not server_url.startswith(("http://", "https://")):
            server_url = "http://" + server_url
        self.collector = MetricsCollector(server_url=server_url, poll_interval=0.5)
        self.layout    = create_layout()
        self.console   = Console()
        self._running  = True
        self._frame    = 0

        # Debug logging path (file handle opened lazily in run(), closed in finally)
        self._debug_path = debug_file
        self._debug_fp: Optional[any] = None  # type: ignore[assignment]

        signal.signal(signal.SIGINT,  self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _log_debug(self, raw_slots: list[dict], metrics_text: str | None) -> None:
        """Append a single JSONL record with raw server responses."""
        if self._debug_fp is None:
            return
        record = {
            "ts": datetime.now().isoformat(),
            "slots": raw_slots,
        }
        if metrics_text:
            record["metrics"] = metrics_text
        self._debug_fp.write(json.dumps(record, default=str) + "\n")

    def _handle_signal(self, signum, frame) -> None:
        self._running = False

    def _start_key_listener(self) -> None:
        """Quit YALD when 'q' is pressed (no-op when stdin is not a TTY).

        Runs in a daemon thread so it never blocks the render loop; Ctrl+C
        and SIGTERM keep working as before. POSIX uses cbreak mode (keeps
        ISIG, so Ctrl+C still interrupts); Windows polls msvcrt for 'q'/'Q'.
        """
        if not sys.stdin.isatty():
            return

        def _listen() -> None:
            try:
                if os.name == "nt":
                    import msvcrt
                    while self._running:
                        if msvcrt.kbhit():
                            ch = msvcrt.getch()
                            if ch in (b"q", b"Q"):
                                self._running = False
                                return
                        time.sleep(0.05)
                else:
                    import termios
                    import tty
                    fd = sys.stdin.fileno()
                    old = termios.tcgetattr(fd)
                    try:
                        tty.setcbreak(fd)
                        while self._running:
                            ch = sys.stdin.read(1)
                            if ch and ch.lower() == "q":
                                self._running = False
                                return
                    finally:
                        termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:
                # Listener is best-effort; Ctrl+C / SIGTERM still quit.
                pass

        threading.Thread(target=_listen, daemon=True).start()

    def _update_layout(self) -> None:
        connected = self.collector.is_connected()
        loading   = self.collector.is_loading()
        error     = self.collector.get_last_error()
        snapshot  = self.collector.get_snapshot()
        raw_slots = self.collector.get_raw_slots()
        height    = self.console.size.height
        self._frame += 1

        # Debug: write raw server responses to JSONL file
        if self._debug_fp is not None:
            self._log_debug(raw_slots, self.collector.get_last_metrics_text())

        self.layout["header"].update(
            make_header(connected, self.collector.server_url, error, loading,
                        is_sleeping=snapshot.is_sleeping)
        )

        # During LOADING (HTTP 503) the server is reachable — keep rendering
        # the last good snapshot instead of the offline panel.
        content = self.layout["content"]
        if connected or loading:
            # Rebuild the content split if a previous offline frame removed it.
            if not content.children:
                _split_content(content)
            self.layout["progress"].visible = True
            self.layout["progress"].update(
                make_progress_panel(snapshot, self.console.size.width)
            )
            self.layout["metrics"].update(make_metrics_panel(snapshot, self._frame))
            self.layout["performance"].update(
                make_performance_panel(snapshot, self.collector)
            )
            self.layout["activity"].update(
                make_activity_panel(connected, snapshot.slots, height,
                                     self.collector.get_slot_kv_high(),
                                     self.collector.get_slot_kv_last(),
                                     self.collector.get_slot_cacheprog_last(),
                                     self.collector.get_request_history(),
                                     self.console.size.width)
            )
        else:
            # Offline: no empty progress strip; replace content with the offline
            # panel (content has children, so reset the split before update).
            self.layout["progress"].visible = False
            content.unsplit()
            content.update(make_offline_panel(error or "Unknown error"))

        self.layout["footer"].update(make_footer(self.collector))

    async def run(self) -> None:
        # Open debug file lazily here so the handle is scoped to run()'s
        # lifecycle — even if run() is never called the file is never
        # opened, and if it is closed abnormally the finally below
        # guarantees cleanup.
        self._debug_fp: Optional[any] = None  # type: ignore[assignment]
        if self._debug_path:
            self._debug_fp = open(self._debug_path, "w", buffering=1)  # line-buffered
            print(f"[YALD] Debug log: {self._debug_path}")

        self._start_key_listener()
        await self.collector.start()
        try:
            with Live(
                self.layout,
                console=self.console,
                refresh_per_second=10,
                screen=True,
                redirect_stdout=False,
                redirect_stderr=False,
            ) as live:
                while self._running:
                    self._update_layout()
                    live.update(self.layout)
                    await asyncio.sleep(0.01)  # yields to event loop → collector runs
        finally:
            await self.collector.stop()
            if self._debug_fp is not None:
                self._debug_fp.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="YALD - Yet Another Llama Dashboard. \u00A9 2026 Antani Technologies BV.")
    parser.add_argument(
        "--server", "-s",
        default="http://127.0.0.1:8080",
        help="llama-server URL (default: http://127.0.0.1:8080)",
    )
    parser.add_argument(
        "--debug",
        help="Path to a JSONL debug log file; writes raw /slots and /metrics responses each frame",
    )
    args = parser.parse_args()

    app = YALDApplication(server_url=args.server, debug_file=args.debug)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()
