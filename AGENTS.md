YALD (Yet Another Llama Dashboard) v1.13.2 is a real-time terminal UI for monitoring llama-server (https://github.com/ggerganov/llama.cpp) instances.

Copyright 2026 Antani Technologies BV — MIT License

## Core function

Spins up an async background poller (single `asyncio` loop, no thread/lock) that polls a llama-server every 500 ms, fetching data from `/health`, `/slots`, `/metrics`, and `/props` endpoints concurrently, then renders the results in a flicker-free full-screen terminal dashboard using the Rich (https://github.com/Textualize/rich) library at 10 FPS.

## Dashboard panels

- **Header** — connection status (ONLINE/OFFLINE), server address (stripped of scheme), and timestamp
- **Model state (full width, above Activity)** — single-tone progress bar for one active slot (reading preferred): reading shows `cached + processed / n_prompt`, generating shows `n_decoded / n_predict`, idle shows an empty bar; percentage clamped to 100%
- **Metrics (left)** — context usage bar with colour-coded thresholds (green ≤ 69.9 %, orange 70–85 %, red > 85 %, blinks > 95 %), token counts (max tokens, processed, generated, prompt total, predicted total, decode calls), concurrency stats (processing, deferred), reasoning format, and model name
- **Performance (right)** — prompt speed and generation speed displayed side-by-side as `X.X tok/s`; when either is idle (would show `0.0`) it instead shows the last completed turn's average with a `last turn` label below the value (prompt speed: processed tokens excluding cached prefix ÷ time spent reading; generation speed: the previous turn's `Tok/s` from the Requests table); no label while active, and `0.0` with no label before any turn has completed
- **Activity (right column)** — 2×2 grid of per-slot quadrants (Slot 0–3), each showing state badge, generation progress `(n/n_predict)`, prompt progress `(cached+processed/total)`, **Cache progress bar** (two-tone `0 → n_prompt_tokens`: cached prefix in orange, freshly processed in magenta, printed % = overall prompt progress `(cached + processed) / n_prompt`, plus a cache hit rate (`hit NN%`, cached / n_prompt) and an ETA based on smoothed per-slot prefill speed (shown only while actively reading)), and optional remaining-token counter. Quadrants print only the lines actually shown (no empty bottom padding). The Cache bar **replaces** the former KV cache bar. During READING→ACTIVE transition the last bar/%/ETA is held; cleared on idle or new task. Full cache hit (`cached == n_prompt`) hides the bar (instant ACTIVE). Below the grid: a **Requests** table (local history of the last 25 finished requests, lost on close; shows up to 12 rows with `N of M kept` in the title) listing time, status, prompt tokens, reused (cache) tokens, output tokens, average tok/s and duration (seconds with one decimal, e.g. 42.2 s).
- **Footer** — activity log of the last 5 state transitions

## Key technical details

- State detection uses `is_processing` (bool, top-level `/slots` field) combined with `n_decoded` nested at `slot["next_token"][0]["n_decoded"]`:
  - `is_processing=False` → IDLE
  - `is_processing=True, n_decoded=0` → READING (evaluating prompt)
  - `is_processing=True, n_decoded>0` → INFERENCE/ACTIVE (generating tokens)
  - Note: `slot["state"]` integer does NOT exist in the `/slots` JSON schema
- Calculates token speeds from cumulative counter deltas (`prompt_tokens_total`, `tokens_predicted_total`) with 10-sample moving-average smoothing
- Clears stale speed samples when the server goes idle to prevent old values from lingering in the graph
- Anomaly filter: prefill speeds > 499 tok/s and inference speeds > 99 tok/s are replaced with the previous value
- Context safeguard: when `n_prompt` drops to 0 (slot just assigned, task not yet started), YALD falls back through three layers — last-seen effective `n_prompt` → historical maximum → `n_ctx` — saving the *effective* (post-fallback) value so stale zeros are never persisted
- Cache progress bar per slot (replaces KV cache bar): two-tone `0 → n_prompt_tokens`; cached `n_prompt_tokens_cache` (orange), processed `n_prompt_tokens_processed` (magenta); printed % = overall prompt progress `(cached + processed) / n_prompt`; hit rate shown separately (cached / n_prompt); ETA = remaining tokens / smoothed per-slot prefill speed (cached excluded, shown only while reading). Held on READING→ACTIVE; cleared on idle/new task. Full cache hit (`cached == n_prompt`) hides bar.
- Prompt progress per slot: `(n_cache + n_processed) / n_prompt` (includes KV-cache prefix reuse, matching `server-context.cpp` logic)
- High-water marks for context capacity, max token counts, and reasoning format across idle periods
- Parses both Prometheus exposition format and llama.cpp internal metric naming conventions (`:` vs `_` separators)
- Model name via `/props` endpoint (prefers `model_alias`, falls back to `model_path` basename), with Prometheus `llama_model_name` as fallback
- Prompt speed via delta method takes precedence; Prometheus `prompt_tokens_seconds` / `predicted_tokens_seconds` metrics act as fallback when delta is zero
- Accepts `--server` / `-s` flag to specify the llama-server URL (default http://127.0.0.1:8080); auto-prepends `http://` if scheme is omitted
- Optional `--debug` flag writes raw `/slots` and `/metrics` responses as JSONL to the specified file
- Runs with Ctrl+C, SIGTERM, or pressing q (the key quits YALD) graceful shutdown
- Runs with `screen=True` for full-screen terminal UI
