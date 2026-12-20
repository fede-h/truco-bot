# LLM Agents & Tournament Guide

Guide for configuring API providers, running mirrored 1v1 or round-robin Truco tournaments, inspecting JSONL traces, and executing the 50X triangular benchmark.

---

## 1. Quick Path

### Load API Keys Securely

Store provider keys outside the repository with owner-only permissions (`chmod 600`) and export them into your shell session. Never commit `.env` files (already ignored by [`.gitignore`](../.gitignore)).

```bash
# One-time setup (replace placeholders with your actual keys)
mkdir -p ~/.config
cat <<'EOF' > ~/.config/50x.env
FIFTYX_API_KEY="your-50x-api-key"
EOF
cat <<'EOF' > ~/.config/opencode.env
OPENCODE_API_KEY="your-opencode-api-key"
EOF
chmod 600 ~/.config/50x.env ~/.config/opencode.env

# Load into current bash/zsh session
set -a
source ~/.config/50x.env
source ~/.config/opencode.env
set +a
```

### Run a Tournament

Use [`scripts/run_llm_tournament.py`](../scripts/run_llm_tournament.py) with preset names from [`configs/llm_agents.yaml`](../configs/llm_agents.yaml), `llm:<provider>/<model>` specs, or baseline names (`Random`, `Heuristic`, `Equity`):

```bash
# 1v1 mirrored match (15-point target, 4 matches = 2 mirrored pairs)
uv run python scripts/run_llm_tournament.py \
  --agents ocgo-beam-contributor ocgo-subq-savant-1.4-free \
  --matches-per-pair 4 \
  --target-score 15 \
  --workers 2 \
  --output-dir logs/ocgo_1v1_15pt

# Triangular 30-point tournament with USD budget cap and reasoning override
uv run python scripts/run_llm_tournament.py \
  --agents 50x-qwen3.8-27b-bf16 50x-deepseek-v4.1-flash 50x-glm-5.3 \
  --matches-per-pair 10 \
  --target-score 30 \
  --workers 6 \
  --max-usd 5.0 \
  --reasoning-effort medium \
  --output-dir logs/triangular_50x_30pt
```

### CLI Flags Reference

| Flag | Default | Purpose |
|---|---:|---|
| `--agents` | *(required)* | Two or more unique preset names, `llm:<provider>/<model>`, or baseline agents |
| `--output-dir` | *(required)* | Directory for `turns.jsonl`, `hands.jsonl`, `matches.jsonl`, and `status.json` |
| `--matches-per-pair` | `20` | Matches per unordered pair (even numbers yield full mirrored pairs) |
| `--target-score` | `15` | Match point target (`15` or `30`) |
| `--seed` | `42` | Master RNG seed for deterministic mirrored deal generation |
| `--workers` | `3` | Parallel match worker threads |
| `--max-usd` | `None` | Stop scheduling new matches once `total_estimated_cost_usd >= max_usd` |
| `--reasoning-effort` | `None` | Override `reasoning_effort` across all LLM presets that support it |
| `--max-calls-per-match` | `None` | Per-match API call limit per agent |

### Safe Stop, Spend Cap & Resume

- **Graceful stop:** Create a `STOP` sentinel file in the run directory (`touch <output-dir>/STOP`). Workers check `<output-dir>/STOP` before starting new matches and between turns, setting `status.json` `"state"` to `"stopped_by_user"` without corrupting JSONL traces.
- **Spend cap:** Setting `--max-usd` stops scheduling new matches as soon as cumulative logged spend reaches the limit (`"state": "stopped_by_budget"`). Note that in-flight matches finish before workers exit.
- **Resume an interrupted run:** Remove `<output-dir>/STOP` (if present) and re-run the **exact same command** (`--agents`, `--matches-per-pair`, `--target-score`, `--seed`, `--output-dir`). The harness loads completed `match_id`s from `matches.jsonl` and `turns.jsonl` and resumes only pending matches.

---

## 2. Providers & Presets (`configs/llm_agents.yaml`)

### 50X AI (`https://api.ai.50x.energy/v1`, `FIFTYX_API_KEY`)

All 50X presets use `provider: openai_compat`, `temperature: 0.2`, `timeout_s: 120.0`, and default `reasoning_effort: medium`.

| Preset Name | Model ID | Input / Cached / Output ($/1M tok) | Verified `reasoning_effort` | Notes |
|---|---|---:|---|---|
| `50x-qwen3.8-27b-bf16` | `qwen3.8-27b-bf16` | `$0.04 / $0.01 / $0.30` | `low`, `medium`, `xhigh` *(rejects `high`)* | Recommended Qwen preset; 0% prefix caching observed on 50X |
| `50x-qwen3.8-27b` | `qwen3.8-27b` | `$0.04 / $0.01 / $0.30` | `low`, `medium`, `xhigh` *(rejects `high`)* | Standard quantization variant |
| `50x-deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | `$0.076 / $0.0015 / $0.285` | `none`, `low`, `medium`, `high` | **2× peak pricing** Mon–Fri `01:00–04:00` & `06:00–10:00` UTC; ~72% cache hit rate |
| `50x-glm-5.3` | `zai-org/GLM-5.3` | `$0.18 / $0.162 / $1.62` | `low`, `medium` *(reasoning required)* | Highest per-token cost; fast (`p50 ~7.4s`), ~66% cache hit rate |
| `50x-glm-5.3-flash` | `zai-org/GLM-5.3-Flash` | `$0.08 / $0.016 / $0.27` | `low`, `medium` *(reasoning required)* | Lower-cost GLM variant |

Pricing above reflects off-peak rates tracked in `PRICING_TABLE` inside [`truco_bot/eval/match_tournament.py`](../truco_bot/eval/match_tournament.py).

### OpenCode Go (`https://opencode.ai/inference/go/openai/v1`, `OPENCODE_API_KEY`)

OpenCode Go presets are priced at `$0.00 / $0.00 / $0.00` in `PRICING_TABLE` and require enabling contributor model access in **Settings › Privacy** on OpenCode when using contributor-hosted models.

| Preset Name | Model ID | Temp | `reasoning_effort` | Live Status & Caveats |
|---|---|---:|---|---|
| `ocgo-beam-contributor` | `beam-contributor` | `0.2` | `medium` | Reliable (`0` errors across 116 live turns, ~70% prompt cache hit rate) |
| `ocgo-subq-savant-1.4-free` | `subq-savant-1.4-free` | `null` | `low` | Clean accuracy (`71/71`), ~46% cache hit rate; slow-replica tail latency (`p95 ~95.9s`, occasional >120s timeout) |
| `ocgo-muse-ember-1.1-free` | `muse-ember-1.1-free` | `0.2` | `medium` | Frequent HTTP 503 (`Endpoint is unavailable`) under 4-worker concurrency; limit to `workers=1–2` |
| `ocgo-iceman-contributor-free` | `iceman-contributor-free` | `0.2` | `None` | Blocked by HTTP 400 (`text.format.type 'json_object' is not supported`); `LLMAgent` currently hardcodes `json_mode=True` |

**OpenCode Go adapter behavior** ([`truco_bot/agents/llm/providers/openai_compat.py`](../truco_bot/agents/llm/providers/openai_compat.py)):
- Sends `User-Agent: truco-bot/1.0`.
- Injects a stable per-provider-instance UUID in `x-opencode-session: truco-bot-<hex>` whenever `base_url` matches `opencode.ai/inference/go` or `opencode.ai/zen/go` to enable prefix caching.
- Omits `"temperature"` from the request JSON when `temperature: null` is configured in YAML (required by `subq-savant-1.4-free`).
- Extracts reasoning text from `message.reasoning_content` or falls back to `message.reasoning_details`.

---

## 3. Harness Resilience & Data Tracing

### Trace Files (`<output-dir>/`)

| File | Granularity | Contents |
|---|---|---|
| `turns.jsonl` | 1 line / decision | `match_id`, `hand_number`, `turn_in_hand`, `agent_name`, `action`, `legal_actions`, `envido_value`, token counts (`input`, `cached`, `output`, `reasoning`), `latency_ms`, `attempts`, `retries`, `fallback_used`, `reasoning_effort`, `finish_reason`, `parsed_reasoning`, `estimated_cost_usd` |
| `hands.jsonl` | 1 line / hand | Dealt cards, `mano`, `envido_chain`, `truco_level`, `mazo_player`, `total_pts_p0/p1`, running `score_after_p0/p1`, `tricks_played` |
| `matches.jsonl` | 1 line / match | `match_id`, `seed`, `mirror_slot`, `agent_p0`, `agent_p1`, `winner`, final score, `agent_stats`, `total_cost_usd` |
| `status.json` | Atomic overwrite | Live tournament `state`, `completed_matches`, `total_estimated_cost_usd`, `standings`, and per-agent `health` (`mean_latency_ms` is per completed decision/turn, including retry time) |

### Mirrored Scheduling & Resilience Mechanics

- **Mirrored deal seeds:** `_build_schedule()` pairs every deal seed across two consecutive matches (`mirror_slot=0` and `mirror_slot=1`) with `agent_p0` and `agent_p1` swapped, neutralizing deal luck and the strong Hand-1 `Pie` (`P1`) positional advantage observed in Truco.
- **Rate-limit & fatal-429 handling (`#35`):** [`_http.py`](../truco_bot/agents/llm/providers/_http.py) honors numeric `Retry-After` headers (bounded to `<= 60s` on backoff) and raises `FatalProviderError` immediately on non-retryable `429` error codes (`spend_limit_exceeded`, `account_paused`, `daily_free_tokens_used`, `insufficient_quota`).
- **Reasoning-budget truncation downgrade (`#39`):** When `finish_reason="length"` produces empty `content`, `OpenAICompatAdapter` raises `ReasoningTruncationError` and [`LLMAgent`](../truco_bot/agents/llm/agent.py) retries along the step-down ladder `xhigh -> high -> medium -> low -> none` (enabled by default via `downgrade_reasoning_on_truncation: true`).
- **`FALTA_ENVIDO` prompt clarity (`#40`):** [`PromptBuilder`](../truco_bot/agents/llm/prompt.py) explicitly defines `FALTA_ENVIDO` as an all-in escalation (never a fold), documents exact declined-payout rules (`1 pt` for direct `FALTA_ENVIDO`; sum of prior calls if escalated), and injects dynamic accepted stakes from public scores (`malas` vs `buenas`).
- **Truncated usage preservation (`#41`):** `OpenAICompatAdapter` attaches `partial_response` (input/cached/output/reasoning tokens, `served_model`, `latency_ms`) to `ReasoningTruncationError`, ensuring billed tokens on failed truncation calls are recorded in `turns.jsonl` and `status.json`.

---

## 4. Final 50X Triangular Experiment Runbook

Re-run of the 60-match, 15-point triangular benchmark with fixes `#39`, `#40`, and `#41` active.

### Pre-Flight Checklist

- [ ] Load `FIFTYX_API_KEY` from `~/.config/50x.env` and verify `get_balance` / 50X account balance has sufficient headroom above `$5.50`.
- [ ] Schedule outside DeepSeek 2× peak UTC windows (avoid Mon–Fri `01:00–04:00` and `06:00–10:00` UTC).
- [ ] Pick seed strategy: pass `--seed 2026` for a paired A/B comparison against the [2026-12-13 baseline](experiments/2026-12-13-50x-triangular-15pt.md), or omit `--seed` (default `42`) / choose a fresh integer for out-of-sample validation.
- [ ] Ensure `logs/triangular_50x_15pt_v2` does not contain a stale `STOP` file or partial run from a different config.

### Launch Command

```bash
uv run python scripts/run_llm_tournament.py \
  --agents 50x-qwen3.8-27b-bf16 50x-deepseek-v4.1-flash 50x-glm-5.3 \
  --matches-per-pair 20 \
  --target-score 15 \
  --workers 12 \
  --max-usd 5.5 \
  --output-dir logs/triangular_50x_15pt_v2
```
