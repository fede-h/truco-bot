# 50X Triangular Truco Showdown — Analytical Report (2026-12-13)

> [!IMPORTANT]
> **Experiment Scope**: 60 full 15-point Argentine Truco matches (**20 mirrored matches/pair × 3 pairs**), **583 hands**, **3,354 decisions** (**3,380 API calls**) in **2h 01m 29s** (`--workers 12`, `seed=2026`), all models equiparated at `reasoning_effort="medium"` via 50X (`https://api.ai.50x.energy/v1`).
> **Raw Traces**: `logs/triangular_50x_15pt_medium/` (`status.json`, `matches.jsonl`, `hands.jsonl`, `turns.jsonl` — gitignored local archive).
> **Post-Run Resolution Note**: Issues `#40` (`FALTA_ENVIDO` prompt clarity), `#41` (preserved billed usage on truncated calls), and `#39` (truncation downgrade retry) discovered during this run have since been fixed and merged to `main` in PRs `#43`, `#44`, and `#45`.

---

## 1. Executive Summary & Final Standings

The tournament produced a **strict transitive hierarchy** where every head-to-head matchup finished **12–8 (60% / 40%)**:

| Rank | Model (50X ID) | W–L | Win % (95% Wilson CI) | BT-Elo | Net Margin | Mean / Median Score | Logged Cost | Cost / Win |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| **1** | **DeepSeek V4.1 Flash** (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) | **24–16** | **60.0%** `[44.6%, 73.7%]` | **1547** | +33 | 12.88 / 15.0 | $1.087 | $0.0453 |
| **2** | **GLM-5.3** (`zai-org/GLM-5.3`) | **20–20** | **50.0%** `[35.2%, 64.8%]` | **1500** | **+34** | 11.38 / 14.5 | $1.473 | $0.0737 |
| **3** | **Qwen 3.8 27B BF16** (`qwen3.8-27b-bf16`) | **16–24** | **40.0%** `[26.4%, 55.4%]` | **1453** | -67 | 11.28 / 13.5 | **$0.590** | **$0.0369** |

### Head-to-Head & Mirrored Deal-Seed Sweeps

Each pair played **10 shared deal seeds twice** with swapped starting seats (20 matches/pair), neutralizing both card-deal luck and starting-seat bias:

| Matchup (A vs B) | Record (A–B) | Net Margin (A) | Avg Score (A – B) | 2–0 Sweeps (A) | 1–1 Splits | 2–0 Sweeps (B) |
|---|---|---:|---|---:|---:|---:|
| **DeepSeek** vs GLM-5.3 | **12–8** (60%) | +16 | 11.70 – 10.90 | **2** | 8 | 0 |
| **DeepSeek** vs Qwen-27B | **12–8** (60%) | +17 | 14.05 – 13.20 | **3** | 6 | 1 |
| **GLM-5.3** vs Qwen-27B | **12–8** (60%) | **+50** | 11.85 – 9.35 | **3** | 6 | 1 |

> [!TIP]
> **Without the 16k truncation bug (`#39`), DeepSeek's lead is even stronger:** In `p00_m0009` Hand 11 at **14–14** (deciding hand as Mano), DeepSeek exhausted 16,384 reasoning tokens, fell back to a random legal action, rolled `IR_AL_MAZO`, and immediately handed Qwen the match (`14–15`).

---

## 2. Structural Discovery: Massive Pie / Seat-1 Advantage

Across all 60 matches and 548 decided Truco hands, **playing second (`Pie` on Hand 1 / `P1`) produced a statistically significant win-rate edge across every model**:

| Scope | P0 (Hand-1 Mano) | P1 (Hand-1 Pie) | Delta |
|---|---:|---:|---:|
| **All 60 matches** | **22–38 (36.7%)** `[25.6%, 49.3%]` | **38–22 (63.3%)** `[50.7%, 74.4%]` | **+26.7 pp** |
| **DeepSeek V4.1 Flash** | 10–10 (50.0%) | 14–6 (70.0%) | +20.0 pp |
| **GLM-5.3** | 7–13 (35.0%) | 13–7 (65.0%) | +30.0 pp |
| **Qwen 3.8 27B BF16** | 5–15 (25.0%) | 11–9 (55.0%) | +30.0 pp |
| **Hand-level (548 decided hands)** | Mano: 235 (42.9%) | Pie: 313 (**57.1%**) | **+14.2 pp** |

**Why this matters:** Pie sees Mano's Trick-1 card before deciding whether to open Envido/Truco or how cheaply to win Trick 1. In addition, 20 of 30 mirrored seed pairs ended in 1–1 splits dominated by seat/deal structure — proving that mirrored paired-seat scheduling is mandatory for valid Truco evaluation.

---

## 3. Truco Strategy DNA: Three Distinct Archetypes

```mermaid
flowchart LR
    DS["DeepSeek V4.1 Flash (60% W)"] -->|"Truco +29 | 100% Math | 12.9% Mazo"| Win1["Best All-Around Strategist"]
    GLM["GLM-5.3 (50% W)"] -->|"Envido +50 | 59.4% Showdown | 11 Math Errors"| Win2["Envido Specialist, Weak Truco"]
    QW["Qwen 3.8 27B (40% W)"] -->|"0% Mazo | 73.9% Bluff Win | -51 Falta Envido"| Win3["Budget Contender, Falta Leaks"]
```

### Point-Source Decomposition & Gameplay Metrics

| Metric | DeepSeek V4.1 Flash | GLM-5.3 | Qwen 3.8 27B BF16 |
|---|---:|---:|---:|
| **Net Envido Points** (per match) | +4 (+0.10) | **+50 (+1.25)** | -54 (-1.35) |
| **Net Truco Points** (per match) | **+29 (+0.73)** | -16 (-0.40) | -13 (-0.33) |
| **Net Falta Envido Hand Points** | +1 (41–13 self) | **+50 (33–6 self)** | -51 (13–6 self, 12–42 opp) |
| **Envido Open Call %** (opportunity hands) | **48.6%** | 45.0% | 44.8% |
| **Envido Self-Accept %** (when faced) | 31.4% | **22.1%** *(tightest)* | **40.1%** *(loosest)* |
| **Envido Accepted Showdown Win %** | 44.4% | **59.4%** | 49.5% |
| **Envido Bluff Rate (`<=20`)** | 9.4% (13) | **0.0%** (0) | 4.1% (5) |
| **Envido Math Accuracy** (`parsed_reasoning`) | **100.0% (208/208)** | 96.7% (318/329; **11 errors**) | 99.7% (317/318; 1 error) |
| **Truco Call Rate / Hand** | **48.2%** (198) | 45.2% (161) | 44.1% (176) |
| **Truco Bluff Rate (`max_rank < 10`)** | **47.5%** (94) | 39.1% (63) | 36.9% (65) |
| **Truco Bluff Overall Win %** | 69.2% (54.3% fold) | 71.4% (60.3% fold) | **73.9%** (**64.6%** fold) |
| **`IR_AL_MAZO` Rate / Hand** | **12.9%** (53; 52 deliberate) | 2.0% (7) | **0.0%** (0) |
| **Trick 1 Win % (Mano / Pie)** | **46.2%** / **55.7%** | **46.2%** / 54.1% | **29.3%** / 51.2% |
| **Hand Win % after Trick 1 Loss** | **43.3%** | 20.4% | 34.7% |

### Qualitative Highlights from `turns.jsonl`

1. **DeepSeek's Pro-Level "1-Point Falta Envido" Exploit**: Repeatedly at `14–X` (needing 1 pt to win), DeepSeek intentionally called `FALTA_ENVIDO` even with Envido `4–7`, explicitly reasoning: *"At 14-12, any point wins the match. Calling Falta Envido forces opponent to either decline (we win 1 and match) or accept; if accepted, only 1 point is at stake due to both players being in buenas, so even a loss cannot let opponent win immediately."*
2. **GLM-5.3's Fatal Envido Arithmetic Blunders (11 errors)**: Despite dominating Envido overall via disciplined folding (`68.9%`), GLM's short reasoning chains (`343` tokens on Envido responses) caused severe card-reading failures:
   - `p02_m0009 h4 t2`: Held `['2 de Bastos', '4 de Espadas', '7 de Espadas']` (**true 31**), wrote `"My Envido is only 7 (all different suits)"` and **folded** to DeepSeek's 21.
   - `p01_m0004 h11 t2`: Held `['11 de Espadas', '1 de Espadas', '10 de Espadas']` (**true 21**), wrote `"My three Espadas give 27 envido (20+7+0)"`, called `FALTA_ENVIDO` at 10–10, and **lost the match immediately** to Qwen's 25 (`10–15`).
3. **Qwen's Falta Envido Rule Hallucination & Weak Mano Leads**: Qwen led weakly as Mano (`29.3%` Trick-1 win rate vs `46.2%` for both rivals) and in `p01_m0002 h10` (down 6–12 with Envido 23) hallucinated that `FALTA_ENVIDO` meant folding Envido (*"FALTA avoids the envido risk entirely, letting me play just for 1 point"*), immediately losing the match.

---

## 4. Operational Telemetry, Latency & 50X Billing Reconciliation

### Per-Model Operational Profile

| Metric | DeepSeek V4.1 Flash | GLM-5.3 | Qwen 3.8 27B BF16 |
|---|---:|---:|---:|
| Decisions / API Calls | 1,184 / 1,199 | 1,013 / 1,015 | 1,157 / 1,166 |
| Input Tokens / Cached % | 2.24M / **72.4%** | 1.82M / **65.5%** | 2.19M / **0.0%** |
| Output Tokens (Reasoning %) | 3.64M (**98.1%**) | 0.72M (69.3%) | 1.68M (92.9%) |
| Mean Reasoning Tokens / Turn | **3,057** | **493** | 1,346 |
| Latency p50 / Mean / p95 (s) | 14.2s / 21.5s / 64.8s | **7.4s / 10.7s / 29.6s** | 27.0s / 32.1s / 65.0s |
| Aggregate Output Throughput | **142.9 tok/s** | 66.7 tok/s | 45.1 tok/s |
| Retries / Parse Err / Provider Err | 15 / 0 / 31 | 2 / 1 / 1 | 9 / 0 / 9 |
| Fallbacks (Rate) | 16 (1.35% — all 16k trunc.) | **0 (0.0%)** | **0 (0.0%)** |
| Logged Cost USD (per Match / per Win) | $1.087 ($0.027 / $0.045) | $1.473 ($0.037 / $0.074) | **$0.590 ($0.015 / $0.037)** |

### Ground-Truth 50X Billing Reconciliation

- **Starting 50X balance** (pre-tournament): `$9.800500`
- **Ending 50X balance** (post-tournament): `$6.495969`
- **Actual 50X billed spend**: **`$3.304531`**
- **Harness logged spend** (`status.json` == `matches.jsonl` == `turns.jsonl`): **`$3.150870`** (0.000000 internal drift across all 4 files)
- **Unlogged delta**: **`+$0.153661` (+4.9%)**, accounted for by:
  1. **`~$0.077`** from DeepSeek's **16 truncated calls (`finish_reason="length"`)** — `OpenAICompatAdapter` raised `LLMProviderError` *before* parsing `data["usage"]`, dropping `16 × 16,384 = 262,144` billed output tokens + ~25k input tokens. *(Fixed in `#41` / PR `#44`.)*
  2. **`~$0.077`** from **26 retried/timed-out calls** (`Qwen: 9`, `DeepSeek: 15`, `GLM: 2`) where 50X still billed partial tokens generated before the 120s client timeout.

---

## 5. Issues Fixed Pre-Run & Follow-Up Tracking

### Fixed & Verified Before Experiment

- **#33**: Fixed [`arena.py`](../../truco_bot/eval/arena.py) dropping Truco `points_won`.
- **#34**: Added `reasoning_effort` config/provider wiring plus `cached_tokens`, `reasoning_tokens`, `finish_reason`, `served_model`, and `on_turn` / `last_turn_trace` tracing.
- **#35**: Honored `Retry-After` headers and stopped retrying fatal 429 codes in [`_http.py`](../../truco_bot/agents/llm/providers/_http.py).
- **#36**: Upgraded 50X presets (`qwen3.8-27b-bf16`, `zai-org/GLM-5.3`, 120s timeout, `medium`) and added `.env` to [`.gitignore`](../../.gitignore).
- **#37**: Built full-visibility tournament harness ([`match_tournament.py`](../../truco_bot/eval/match_tournament.py) + [`run_llm_tournament.py`](../../scripts/run_llm_tournament.py)).
- **#38**: Fixed [`equity.py`](../../truco_bot/agents/baselines/equity.py) import-time crash on missing `equity.pkl`.

### Discovered During Run & Resolution Status

1. **Fixed (PR `#45` / `#39`) — Reasoning-budget truncation retry:** Retry `finish_reason="length"` empty-content responses along a downgraded `reasoning_effort` ladder (`xhigh -> high -> medium -> low -> none`).
2. **Fixed (PR `#44` / `#41`) — Truncated responses drop billed token usage in [`openai_compat.py`](../../truco_bot/agents/llm/providers/openai_compat.py):** Attach `partial_response` usage (`input_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens`, `served_model`) to `ReasoningTruncationError` so `LLMAgent` records exact spend even on failed/truncated calls.
3. **Fixed (PR `#43` / `#40`) — `FALTA_ENVIDO` clarity in [`prompt.py`](../../truco_bot/agents/llm/prompt.py):** Clarified `FALTA_ENVIDO` as an all-in escalation (never a fold), documented declined-payout rules, and injected dynamic public-score `FALTA_ENVIDO` stakes.
4. **Open — Unsafe random fallback picks `IR_AL_MAZO` and redundant `PLAY_CARD_DOWN_*` ([`agent.py`](../../truco_bot/agents/llm/agent.py)):** `self._rng.choice(legal_actions)` rolled `PLAY_CARD_DOWN_*` in 5/16 fallbacks and rolled `IR_AL_MAZO` at `14–14` in `p00_m0009 h11` (instantly losing the match). Filter `IR_AL_MAZO` and `PLAY_CARD_DOWN_*` out of fallback candidates whenever non-concession legal actions exist.
5. **Open — Remove/gate mechanically equivalent `PLAY_CARD_DOWN_*` from prompts ([`prompt.py`](../../truco_bot/agents/llm/prompt.py)):** Across 3,354 turns, `PLAY_CARD_DOWN_*` had **0 legitimate uses** (all 5 were random fallbacks), while adding ~25–35 redundant prompt tokens + 3 extra legal-action distractors on every card turn.
6. **Open — `qwen3.8-27b-bf16` 0% prompt caching & `max_tokens` tuning:** Verify whether 50X's vLLM endpoint for `qwen3.8-27b-bf16` disables prefix caching (0 / 2.19M cached vs 72.4% DeepSeek / 65.5% GLM), and evaluate higher `max_tokens` (`24576–32768`) for `50x-deepseek-v4.1-flash` alongside `#39`.
