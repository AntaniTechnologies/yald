# CLAUDE.md — Project Context for YALD

## Project Overview

**YALD** (Yet Another Llama Dashboard) is a real-time terminal UI for monitoring `llama-server` instances (from llama.cpp). It polls `/health`, `/slots`, `/metrics`, and `/props` endpoints every 500 ms and renders a flicker-free dashboard at 10 FPS using the Rich library.

- **Version:** 1.12.1 (check `pyproject.toml` for current)
- **Language:** Python 3.10+
- **Single file:** `yald.py` (~1200 lines)
- **License:** MIT (Copyright 2026 Antani Technologies BV)

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    YALDApplication                      │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────┐  │
│  │  Collector   │   │    Layout    │   │   Live     │  │
│  │ (async loop) │──▶│  (Rich)      │──▶│  (10 FPS)  │  │
│  └──────────────┘   └──────────────┘   └────────────┘  │
└─────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│                   llama-server                          │
│  /health  /slots  /metrics  /props  (all polled async)  │
└─────────────────────────────────────────────────────────┘
```

### Core Components

| Component | Purpose |
|-----------|---------|
| `MetricsCollector` | Async background poller (500 ms interval). Fetches all 4 endpoints concurrently, parses JSON/Prometheus, calculates speeds, maintains history & high-water marks. |
| `MetricSnapshot` | Immutable dataclass holding all metrics at one point in time. |
| `SlotData` | Per-slot dataclass (context, KV cache, progress, reasoning format). |
| Panel builders (`make_*`) | Pure functions that build Rich `Panel` objects from a snapshot. |
| `YALDApplication` | Orchestrates collector, layout, Live render loop, signals, debug logging. |

## Dashboard Panels

1. **Header** — Connection status (ONLINE/OFFLINE), server address (scheme stripped), timestamp
2. **Metrics (left)** — State badge (IDLE/READING/ACTIVE), context usage bar (color-coded: green ≤69.9%, orange 70–85%, red >85%, blinks >95%), token counts, concurrency, reasoning format, model name
3. **Performance (right)** — Prompt speed & generation speed side-by-side as `X.X tok/s`
4. **Slots (right column)** — 2×2 grid (Slot 0–3), each showing state badge, generation progress `(n/n_predict)`, prompt progress `(processed/total)`, KV cache bar + %, optional remaining tokens
5. **Footer** — Activity log of last 5 state transitions

## Key Technical Details

### State Detection (from `/slots`)
- `is_processing=False` → **IDLE**
- `is_processing=True, n_decoded=0` → **READING** (evaluating prompt)
- `is_processing=True, n_decoded>0` → **ACTIVE/INFERENCE** (generating tokens)
- ⚠️ `slot["state"]` integer **does NOT exist** in `/slots` JSON

### `n_decoded` Location
Nested at: `slot["next_token"][0]["n_decoded"]` — NOT at top level.

### Speed Calculation
- Uses cumulative counter deltas (`prompt_tokens_total`, `tokens_predicted_total`) with 10-sample moving average
- Clears stale speed samples when server goes idle (prevents old values lingering)
- Anomaly filter: prefill > 499 tok/s and inference > 99 tok/s replaced with previous value
- Prometheus direct speed metrics (`prompt_tokens_seconds`, `predicted_tokens_seconds`) used as fallback when delta is zero

### Context Usage
- Uses `slot_capacity` (`n_ctx`, true KV-cache capacity) NOT `n_tokens_max` (max-generation budget, semantic mismatch)
- Context safeguard: when `n_prompt` drops to 0 (slot just assigned, task not started), falls back through 3 layers:
  1. Last-seen effective `n_prompt`
  2. Historical maximum
  3. `n_ctx`
- Saves the **effective** (post-fallback) value so stale zeros never persist

### KV Cache Occupancy (per slot)
`(n_cache + n_processed + n_decoded) / n_ctx`

### Prompt Progress (per slot)
`(n_cache + n_processed) / n_prompt` — includes KV-cache prefix reuse (matches `server-context.cpp` logic)

### High-Water Marks
Preserved across idle periods: context capacity, max token counts, reasoning format, per-slot KV cache

### Model Name Resolution
1. `/props` endpoint → `model_alias` (preferred) → basename of `model_path`
2. Fallback: Prometheus `llama_model_name` metric from `/metrics`

### Prometheus Parsing
Handles both `:` and `_` separators (llama.cpp internal vs exposition format)

## CLI Interface

```bash
yald [--server URL] [--debug FILE]
```
- `-s, --server` — llama-server URL (default: `http://127.0.0.1:8080`); auto-prepends `http://` if scheme omitted
- `--debug` — Path to JSONL debug log; writes raw `/slots` and `/metrics` responses each frame

## Dependencies

- `rich` — Terminal rendering
- `aiohttp` — Async HTTP client
- Python ≥ 3.10

## Development Notes

### Running
```bash
pip install -e .
yald  # or: python yald.py
```

### Key Files
- `yald.py` — Single-file application
- `pyproject.toml` — Package metadata, entry point (`yald = yald:main`)
- `README.md` — User documentation
- `LICENSE` — MIT license

### Debugging
- Use `--debug dump.jsonl` to capture raw server responses
- Collector maintains `_history` (60 snapshots ≈ 30s at 500ms poll)
- `_state_log` tracks last 10 state transitions

### Signal Handling
Graceful shutdown on `Ctrl+C` (SIGINT), SIGTERM, or the q key.

### Common Fixes / Gotchas (from commit history)
- **v1.5.6:** Fixed KV cache stale values when slot goes Idle (only update high-watermark when `is_processing=True`)
- **v1.5.5:** Fixed model name showing directory path prefix (use `os.path.basename()`)
- **v1.5.4:** Fixed slot state labels, removed empty slot fallback, cleaned up performance panel
- **v1.5.3:** Activity log state label consistency

## Testing llama-server locally

```bash
# From llama.cpp build directory
./llama-server -m model.gguf --metrics --port 8080 --n-gpu-layers 99
```

## Extending / Modifying

| To change... | Look in... |
|--------------|------------|
| Poll interval | `MetricsCollector.__init__` (`poll_interval=0.5`) |
| History length | `_history_max = 60` |
| State log size | `_log_max = 10` |
| Color thresholds | `make_metrics_panel` (context bar), `_build_slot_cell` (KV bar) |
| Panel layout | `create_layout()`, panel builder functions |
| Speed anomaly thresholds | `_calculate_speeds` (499/99 tok/s) |
| Endpoints | `MetricsCollector` class constants (`HEALTH_ENDPOINT`, etc.) |