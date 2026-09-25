# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Speculative-decoding metrics:** New per-sample counters parsed from the `/metrics` endpoint (`spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `prompt_tokens_cached_total`, `n_busy_slots_per_decode`), supporting both the Prometheus exposition (`llamacpp:`) and llama.cpp internal (`llamacpp_`) label separators
- **Draft acceptance panel:** Metrics panel now shows a "Draft Acc" row reporting accepted/draft speculative-decoding tokens with percentage (e.g. `3/4 (75.0%)`), or an em dash when no speculative decoding is active
- **Cached-token counter:** Metrics panel reports `prompt_tokens_cached_total` (KV-cache prefix reuse) and `n_busy_slots_per_decode` (average concurrent slots per decode step)
- **Speed-sampling tests:** `test_speeds.py` covers uncapped fast prefill, KV-cache-token exclusion, counter-reset rebaselining, glitch rejection via median filter, multi-slot aggregation, decode-phase attribution, transient vs. sustained idle handling, and draft-acceptance parsing/rendering

### Changed

- **Speed calculation rewritten:** Replaced the two 10-sample moving averages (with hard 499/99 tok/s anomaly caps) with a rolling median-based outlier filter (`SPEED_OUTLIER_FACTOR = 5.0×` the running median) feeding an exponential moving average (`SPEED_EMA_ALPHA = 0.3`). Displayed speeds are no longer hard-capped, so fast models legitimately prefilling at >1000 tok/s read true (only a 20,000 tok/s sanity ceiling remains)
- **Per-slot counter rebaselining:** Speed deltas are now computed against persistent per-slot `(n_processed, n_decoded, id_task)` baselines that rebaseline silently on counter resets *or* task changes (new request / server restart), instead of emitting negative deltas that cancelled other slots' work
- **Prefill speed via per-task average:** Prefill speed now uses each task's cumulative `processed / elapsed` average from task start, so quantized token batches (e.g. 512-token chunks) are not divided by a single 500 ms poll interval; Prometheus `prompt_tokens_seconds` still seeds the first sample before local timing is available
- **KV-cache tokens excluded from prefill speed:** The prefill numerator now counts only newly processed tokens (`n_prompt_tokens_processed`), excluding KV-cache prefix reuse (`n_prompt_tokens_cache`), so a cache hit no longer registers as a speed spike
- **Phase-accurate attribution:** Each interval's delta is attributed to the phase the slot was in *during* that interval (prefill vs. decoding), so late prompt chunks are never miscounted as generation
- **Idle clearing buffered:** Speed buffers are now cleared only after `IDLE_CLEAR_TICKS` (3) consecutive idle polls, so transient gaps between back-to-back requests no longer reset smoothing mid-stream
- **`/metrics` always parsed:** The `/metrics` endpoint is now always parsed for its counters, whereas previously a successful `/props` silently skipped `requests_processing`/`requests_deferred` and the token totals
- **Draft-acceptance validity:** The "Draft Acc" row shows "invalid" when accepted tokens exceed drafted tokens, and dark-orange/green bands replace the single percentage when acceptance crosses 50 % / 60 %

### Fixed

- **Lost concurrency/totals when `/props` succeeds:** Previously, `/metrics` parsing was gated on `/props` failing, so a healthy `/props` response dropped `requests_processing`, `requests_deferred`, and the cumulative token totals from the display
- **Model-name metric double-parse:** The `llama_model_name` Prometheus metric is now skipped when `/props` already supplied a model name, avoiding a stale fallback overwriting the correct value
- **Non-finite Prometheus values:** Negative or non-finite metric values are now ignored during parsing, preventing corruption of cumulative counters and speed deltas

## [1.8.0] - 2026-09-25

### Added

- **Speculative-decoding metrics and draft-acceptance panel:** Per-sample draft/accepted token counters, cached-token total, and busy-per-decode stats from `/metrics`, plus a "Draft Acc" panel row with validity and colour bands

### Changed

- **Speed calculation rewritten:** Rolling median-based outlier filter feeding an EMA, no longer hard-capped; per-slot baselines rebaseline on counter resets and task changes; per-task average prefill speed; KV-cache tokens excluded from prefill numerator

### Fixed

- **Lost concurrency/totals when `/props` succeeds** and **non-finite Prometheus values** corrupting counters

## [1.7.0] - 2026-08-21

### Added

- **Speculative-decoding metrics:** New per-sample counters parsed from the `/metrics` endpoint (`spec_decode_num_draft_tokens_total`, `spec_decode_num_accepted_tokens_total`, `prompt_tokens_cached_total`, `n_busy_slots_per_decode`), supporting both the Prometheus exposition (`llamacpp:`) and llama.cpp internal (`llamacpp_`) label separators
- **Draft acceptance panel:** Metrics panel now shows a "Draft Acc" row reporting accepted/draft speculative-decoding tokens with percentage (e.g. `3/4 (75.0%)`), or an em dash when no speculative decoding is active
- **Cached-token counter:** Metrics panel reports `prompt_tokens_cached_total` (KV-cache prefix reuse) and `n_busy_slots_per_decode` (average concurrent slots per decode step)
- **Speed-sampling tests:** `test_speeds.py` covers uncapped fast prefill, KV-cache-token exclusion, counter-reset rebaselining, glitch rejection via median filter, multi-slot aggregation, decode-phase attribution, transient vs. sustained idle handling, and draft-acceptance parsing/rendering

### Changed

- **Speed calculation rewritten:** Replaced the two 10-sample moving averages (with hard 499/99 tok/s anomaly caps) with a rolling median-based outlier filter (`SPEED_OUTLIER_FACTOR = 5.0×` the running median) feeding an exponential moving average (`SPEED_EMA_ALPHA = 0.3`). Displayed speeds are no longer hard-capped, so fast models legitimately prefilling at >1000 tok/s read true (only a 20,000 tok/s sanity ceiling remains)
- **Per-slot counter rebaselining:** Speed deltas are now computed against persistent per-slot `(n_processed, n_decoded)` baselines that rebaseline silently on counter resets (new request / server restart), instead of emitting negative deltas that cancelled other slots' work
- **KV-cache tokens excluded from prefill speed:** The prefill numerator now counts only newly processed tokens (`n_prompt_tokens_processed`), excluding KV-cache prefix reuse (`n_prompt_tokens_cache`), so a cache hit no longer registers as a speed spike
- **Phase-accurate attribution:** Each interval's delta is attributed to the phase the slot was in *during* that interval (prefill vs. decoding), so late prompt chunks are never miscounted as generation
- **Idle clearing buffered:** Speed buffers are now cleared only after `IDLE_CLEAR_TICKS` (3) consecutive idle polls, so transient gaps between back-to-back requests no longer reset smoothing mid-stream
- **`/metrics` always parsed:** The `/metrics` endpoint is now always parsed for its counters, whereas previously a successful `/props` silently skipped `requests_processing`/`requests_deferred` and the token totals

### Fixed

- **Lost concurrency/totals when `/props` succeeds:** Previously, `/metrics` parsing was gated on `/props` failing, so a healthy `/props` response dropped `requests_processing`, `requests_deferred`, and the cumulative token totals from the display
- **Model-name metric double-parse:** The `llama_model_name` Prometheus metric is now skipped when `/props` already supplied a model name, avoiding a stale fallback overwriting the correct value

## [1.7.0] - 2026-08-21

### Added

- **Connection resilience:** `OFFLINE_THRESHOLD` (4 consecutive failures) replaces the previous 2-failure threshold, reducing false OFFLINE reports during transient timeouts or connection resets under load
- **Model-loading detection:** HTTP 503 from llama-server (model loading) is now recognized as a reachable state — the header shows "● LOADING" instead of OFFLINE, and the last good snapshot continues to render
- **Hardened HTTP session:** `_make_session()` creates a session with `limit_per_host=8`, `enable_cleanup_closed=True`, and `ttl_dns_cache=300` to reduce connection churn and handle stale keep-alive sockets
- **Session recreation:** After 2 consecutive connection errors the session is rebuilt from scratch, discarding poisoned pooled sockets that would otherwise keep failing
- **Generous timeouts:** Default timeout raised from 2 s to 6 s total (2 s connect, 4 s socket read) so healthy servers under heavy prefill are not mistakenly marked offline
- **Slot-fetch retry:** `/slots` now retries once on transient failures (reset, truncated body), preventing a single hiccup from wasting the whole poll cycle
- **JSON error resilience:** Malformed / truncated responses no longer flip the connection state — the last good snapshot is preserved and the next cycle retries
- **`Collector.is_loading()`:** New accessor exposing the model-loading (HTTP 503) state

### Changed

- **Header:** Shows "● LOADING" (orange) with optional error detail when the server responds with HTTP 503; falls back to last-good snapshot instead of the offline panel during loading
- **Header `make_header()`:** New `loading` parameter

### Fixed

- **Connection flapping under load:** Combined changes (higher offline threshold, session recreation, longer timeouts, slot retry) dramatically reduce false OFFLINE reports during server restarts, model loads, and heavy prefill workloads

## [1.6.0] - 2026-08-05

### Fixed

- **KV cache display when slot goes Idle:** Fixed stale KV values showing when a slot transitions from Active to Idle. The KV cache now correctly preserves the last-seen value from Active state by tracking `_slot_kv_last` (last active value) separately from `_slot_kv_high` (historical maximum). The Slots panel now displays the correct KV cache occupancy — the last known active value — when slots become idle.

## [1.5.6] - 2026-08-04

### Fixed

- **KV cache display when slot goes Idle:** Fixed stale KV values showing when a slot transitions from Active to Idle. The KV cache high-watermark now correctly preserves the latest value from Active state by only updating during active processing (instead of updating whenever kv_tokens > 0). This ensures the Slots panel displays the correct KV cache occupancy when slots become idle.

## [1.5.5] - 2026-08-02

### Fixed

- **Model name display:** Fixed model label showing incorrect directory path prefix (e.g., `./models`) when llama-server launched with relative paths. Now correctly extracts only the basename from:
  - `/props` endpoint's `model_alias` and `model_path` fields
  - `/metrics` endpoint's `llama_model_name` Prometheus metric
- **Endpoint priority:** Fixed model name extraction order - `/props` is now correctly used as the primary source, with `/metrics` as fallback
- Added support for alternate Prometheus metric name format (`llamacpp:llama_model_name`)

## [1.5.4] - 2026-07-07

### Fixed

- **Slot quadrant state label:** Slot in prefill state (`is_processing=True`, `n_decoded=0`) now correctly displays "PREFILL" with magenta styling instead of incorrectly showing "IDLE" with blue styling, matching the Metrics panel's state detection logic
- **Empty slot fallback:** Removed misleading single-slot `SlotData` creation when no active slots exist — `snapshot.slots` now correctly remains empty, preventing the slots panel from rendering a phantom slot cell
- **Performance panel cleanup:** Removed unused local variables (`total_eval_tokens`, `total_decoded_tokens`) that were computed but never displayed; the panel now cleanly uses the collector's aggregated smoothed speed values

## [1.5.3] - 2026-07-07

### Changed

- **Activity log state label:** Renamed "INFERENCE" to "ACTIVE" for consistency
  with the metrics panel state badge — both now use the same label for the
  `is_processing && n_decoded > 0` state

## [1.5.2] - 2026-07-06

### Fixed

- **KV cache watermark display:** High watermark is now applied whenever a slot is idle
  (`is_processing=False`) instead of only when the computed KV token count is exactly zero,
  fixing a corner case where the KV cache progress bar showed stale values after a slot
  transitioned from active to idle

## [1.5.1] - 2026-07-06

### Fixed

- **KV cache high watermark:** Per-slot KV cache peak is now preserved when slots go idle, so the KV cache progress bar no longer drops to 0 between generations
- **Tokens Max display:** "Tokens Max" now shows the correct value instead of always displaying 0 — the effective `n_prompt` (after safeguard fallbacks) is used for the slot data
- **Model name layout:** Model name is now printed on a separate line to avoid truncation in narrow terminals

## [1.5.0] - 2026-07-06

### Changed

- **Major rewrite:** Replaced `threading.Thread` + `threading.Lock` polling with
  `asyncio` — the event loop is single-threaded, eliminating all lock contention
  and race conditions (`_history.append`, `_state_log` TOCTOU, etc.) entirely
- **Concurrent endpoint fetching:** `/health`, `/slots`, `/metrics`, `/props` are
  now fetched in parallel via `asyncio.gather()` instead of sequentially, cutting
  worst-case poll latency from ~8s to ~2s
- **Connection pooling:** Single `aiohttp.ClientSession` reused across polls
- **Dependency:** Removed `requests`; `aiohttp` (already listed) is now the sole
  HTTP client
- `MetricsCollector.start()` and `stop()` are now `async`
- `YALDApplication.run()` is now `async`; `main()` uses `asyncio.run()`

## [1.4.0] - 2026-06-29

### Changed

- Renamed `yald_v2.py` → `yald.py`
- Slots panel: only paint slots that are actually reported by `llama-server /slots` — any slot index beyond the server-reported count is skipped entirely instead of drawing a placeholder

## [1.3.0] - 2026-06-27

### Changed

- Speed calculation: only add samples to moving average if within threshold
  (<= 499 tok/s prefill, <= 99 tok/s inference) instead of post-hoc freezing
  to the previous frame's value
- Debug file handle: open lazily in `run()` instead of `__init__`, preventing
  handle leaks when the app is instantiated but never executed

## [1.1.2] - 2026-06-26

### Fixed

- Context Usage progress bar no longer shows non-zero values on startup before the first request; added a guard so the high-water fallback only activates when `_last_slot_capacity > 0` (i.e. after the slot has been activated by an actual request)

## [1.1.1] - 2026-06-25

### Fixed

- Context Usage progress bar no longer jumps to unrelated values when llama-server goes idle; safeguard now saves the effective `n_prompt` value (after fallbacks) instead of the raw pre-fallback slot value, preventing stale 0 from being persisted as the "last known good"

## [1.1] - 2026-06-25

### Added

- Model name display via `/props` endpoint with Prometheus `/metrics` fallback
- Server address shown in the header bar

### Changed

- Align endpoint constant spacing in `MetricsCollector`

## [1.0.0] - 2026-06-25

### Added

- Real-time terminal UI for monitoring llama-server instances
- Metrics panel: state detection (IDLE, PREFILL, INFERENCE), context usage bar, token counts, concurrency info
- Performance panel: prompt speed and generation speed display
- Slots panel: 2x2 grid with per-slot generation, prompt, and KV cache progress bars
- Activity log: state transition history in the footer
- Prometheus `/metrics` endpoint parsing
- Debug logging mode with JSONL output
- Remote server support via `--server` flag
- Thread-safe metrics collection with background polling
- Moving-average smoothing for speed metrics
- High-water mark fallbacks to prevent UI values from blinking to 0
- Graceful shutdown on SIGINT / SIGTERM
- MIT License
