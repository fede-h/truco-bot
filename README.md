# Truco Bot

A high-performance Argentine Truco (1v1) simulation engine, game-theoretic equilibrium solver (CFR / MCCFR+ / Deep CFR), and interactive WebSocket match server.

---

## Quickstart

### Prerequisites
- Python 3.12+ with [`uv`](https://docs.astral.sh/uv/)
- Rust 1.80+ with `cargo`

### Build Native Engine
```bash
uv sync
uv run maturin develop
```

---

## Running Matches & Benchmarks

### 15 / 30 Point Match Showdown
Play full matches between any combination of agents (`Random`, `Heuristic`, `Equity`, native CFR checkpoints, or Deep CFR):

```bash
# Heuristic vs Random (15-point match, 50 matches)
uv run python scripts/run_match_showdown.py --agent0 Heuristic --agent1 Random --matches 50 --target-score 15

# Native MCCFR+ checkpoint vs Heuristic (30-point match)
uv run python scripts/run_match_showdown.py --agent0 models/mccfr_plus_1000M.bin --agent1 Heuristic --matches 20 --target-score 30
```

---

## LLM Agents & Tournaments

Run full-visibility, mirrored 1v1 or round-robin LLM tournaments with live JSONL tracing, budget caps, and safe `STOP` / resume support:

```bash
uv run python scripts/run_llm_tournament.py \
  --agents ocgo-beam-contributor ocgo-subq-savant-1.4-free \
  --matches-per-pair 4 \
  --target-score 15 \
  --workers 2 \
  --output-dir logs/ocgo_1v1_15pt
```

- **Agent Presets**: [`configs/llm_agents.yaml`](configs/llm_agents.yaml)
- **Tournament CLI**: [`scripts/run_llm_tournament.py`](scripts/run_llm_tournament.py)
- **Operator & Provider Guide**: [`docs/llm-tournaments.md`](docs/llm-tournaments.md)
- **Experiment Reports**:
  - [50X Triangular 15-Point Benchmark (2026-12-13)](docs/experiments/2026-12-13-50x-triangular-15pt.md)
  - [OpenCode Go 1v1 Validation Audit (2026-12-14)](docs/experiments/2026-12-14-ocgo-validation-1v1.md)

---

## Interactive WebSocket Server & Retro Console UI

Run the FastAPI real-time gameplay server with retro web console UI:

```bash
uv run uvicorn truco_bot.server.app:app --reload
```

Open `http://localhost:8000/` in your browser to play against heuristic or CFR agents.
Card graphics credit: "Spanish Deck – Pixel Art by jcanabal".

Connect to `ws://localhost:8000/play` with JSON frames:

```json
// Start a 15-point match vs MCCFR bot with simulated human thinking delay
{
  "type": "start",
  "mode": "human_vs_bot",
  "bot": "mccfr_1000m",
  "target_score": 15,
  "simulate_delay": true
}

// Play an action
{
  "type": "action",
  "action": "PLAY_CARD_0"
}
```

---

## Testing

```bash
# Run Rust bitboard engine tests
cargo test --manifest-path crates/truco_engine/Cargo.toml

# Run Python match & invariant tests
uv run pytest tests/test_match_engine.py tests/test_ticket_9_invariants.py tests/test_server.py

# Run LLM agent, preset, and tournament harness tests
uv run pytest tests/test_opencode_go_presets.py tests/test_50x_presets.py tests/test_eval_arena.py tests/test_equity_lazy_load.py tests/test_llm_*.py tests/test_match_tournament.py
```
