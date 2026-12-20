# OpenCode Go 1v1 Showdown Audit Report (2026-12-14)

**Audit scope:** Post-fix verification and strategic/operational analysis of the completed 4-match mirrored 1v1 showdown between `ocgo-beam-contributor` and `ocgo-subq-savant-1.4-free` (`logs/ocgo_beam_vs_subq_15pt_4m/` — gitignored local archive), contextualized against the aborted 4-worker run with `ocgo-muse-ember-1.1-free` (`logs/ocgo_1v1_15pt_4m/`) and the `ocgo-iceman-contributor-free` smoke-test HTTP 400 failure.

All counts, token sums, latencies, and reasoning audits below are directly reconciled against `status.json`, `matches.jsonl`, `hands.jsonl`, and `turns.jsonl`.

---

## 1. Executive Summary & Fix Audit Verdict

The 4-match showdown finished cleanly at `2026-12-14T19:22:21Z` with a **2–2 match tie** (`ocgo-beam-contributor` +3 net margin, avg score `10.25`; `ocgo-subq-savant-1.4-free` -3 net margin, avg score `9.50`), **0 fallbacks**, **0 parse errors**, and **100% (44/44) Envido self-arithmetic accuracy**. Seat 0 (`P0`, Mano in odd hands) won all 4 matches—driven by Envido deal asymmetry in Seed `403661602` and aggressive `FALTA_ENVIDO` openings/accepts.

| Fix / Feature | Audit Verdict | Live Evidence Summary |
| :--- | :--- | :--- |
| **#40 — `FALTA_ENVIDO` prompt & dynamic stake clarity** | **Verified live (PASS)** | **7 `FALTA_ENVIDO` hands** (3 accepted, 4 declined) + 13 decision turns. **0** Falta-as-fold hallucinations; **0** declined-Falta-pays-Falta-stake hallucinations. Both models explicitly quoted dynamic `malas`, `buenas (>= 7) -> 8 pts`, and exact `NO_QUIERO_ENVIDO` decline costs (`1 pt` / `2 pts`). |
| **#39 — Truncation downgrade retry** | **Not triggered live (unit-tested only)** | **0/140** turns hit `finish_reason="length"`. Peak `reasoning_tokens` were **4,744** (`beam`, 29.0% of 16,384 `max_tokens`) and **5,806** (`subq`, 35.4% of 16,384). The sole retry (`p00_m0002` h5 t2) was a 120s HTTP timeout, not a truncation downgrade (`reasoning_effort` remained `"low"`). |
| **#41 — Preserved billed usage on truncated/failed calls** | **Not exercised on truncation live (unit-tested only)** | **0/140** turns had `0` input or output tokens. On `p00_m0002` h5 t2, Attempt 1 timed out at 120s (`partial_response=None`), and Attempt 2 succeeded (`2,006` in / `4,132` out / `4,067` reasoning), with summed latency `213.21s`. In `ocgo_1v1_15pt_4m`, `muse`'s 29 zero-token turns were HTTP 503s with no usage payload. |
| **OpenCode Go — `x-opencode-session` prompt caching** | **Verified live (PASS)** | `beam-contributor`: **69.99%** (`93,632 / 133,784` cached, 66/69 turns > 0). `subq-savant-1.4-free`: **46.17%** (`64,256 / 139,179` cached; warmed from `0%` on global Turn 1 to **46.75%** post-Turn 1, 46/71 turns > 0). |
| **OpenCode Go — `temperature: null` compatibility** | **Verified live (PASS)** | `ocgo-subq-savant-1.4-free` completed **71/71** turns (72 API calls) with `0` HTTP 400s and `0` parse errors. |
| **OpenCode Go — `reasoning_details` extraction** | **Partially verified live** | Non-empty `reasoning_content_chars` on **69/69** (`100%`) `beam` turns (plus **47/47** in `ocgo_1v1_15pt_4m`), **32/71** (`45.1%`) `subq` turns (`32/32` in `m0000`/`m0002`, `0/39` in `m0001`/`m0003` despite non-zero `reasoning_tokens`), and **0/20** successful `muse` turns. |
| **OpenCode Go — Free-tier reliability & `json_mode`** | **Mixed / Action needed** | `beam-contributor`: **116/116** valid turns, `0` errors across both runs. `subq-savant-1.4-free`: **71/71** valid, `1` timeout retry, high tail latency (`p95 = 95.9s`, `max = 213.2s`). `muse-ember-1.1-free`: **89** HTTP 503s (`59.18%` fallback) under 4-way concurrency. `iceman-contributor-free`: blocked by hardcoded `json_mode=True`. |

---

## 2. Cross-File Data Integrity Reconciliation

All records across `status.json`, `matches.jsonl`, `hands.jsonl`, and `turns.jsonl` reconcile **100%** with zero missing rows or arithmetic drift.

| Check | Expected / Source A | Observed / Source B | Status |
| :--- | :--- | :--- | :--- |
| Completed matches | `status.completed_matches = 4` | `len(matches.jsonl) = 4` | PASS |
| Total hands | `status.total_hands = 23` | `len(hands.jsonl) = 23` (`3 + 1 + 8 + 11`) | PASS |
| Total turns | `status.total_turns = 140` | `len(turns.jsonl) = 140` (`14 + 2 + 49 + 75`) | PASS |
| Per-match hand point sums | `matches.score_p0 / p1` | `sum(hands.total_pts_p0 / p1)` & final `score_after` | PASS (4/4) |
| Turn attempts vs API calls | `sum(turns.attempts)`: `beam=69`, `subq=72` | `status.health.calls`: `beam=69`, `subq=72` | PASS |
| Turn tokens vs match stats | `sum(turns.*_tokens)` per match/agent | `matches.agent_stats.*_tokens` | PASS (8/8) |
| Mirrored seed `403661602` (`m0000`, `m0001`) | Seats swapped (`beam`/`subq`), 1 common hand | Identical `dealt_cards_p0/p1` & `envido_value_p0/p1` | PASS |
| Mirrored seed `817264955` (`m0002`, `m0003`) | Seats swapped (`beam`/`subq`), 8 common hands | Identical `dealt_cards_p0/p1` & `envido_value_p0/p1` | PASS |

*Note on latency metric definition:* `status.health.<agent>.mean_latency_ms` divides total accumulated turn latency by **completed decisions/turns** (`sum(turns.latency_ms) / 71 = 24,310.986 ms` for `subq`), matching `_finalize_match_agent_stats` in [`truco_bot/eval/match_tournament.py`](../../truco_bot/eval/match_tournament.py), whereas per-API-call mean latency across `72` HTTP attempts is `23,973.333 ms`.

---

## 3. Match-by-Match & Strategic Breakdown

### 3.1 Match Results & Mirrored-Pair Analysis

| Match ID | Seed | P0 (Mano H1) | P1 (Pie H1) | Winner (Seat) | Score | Hands | Turns | Duration |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `p00_m0000` | `403661602` | `ocgo-beam-contributor` | `ocgo-subq-savant-1.4-free` | `beam` (P0) | **15–1** | 3 | 14 | 329.0s |
| `p00_m0001` | `403661602` | `ocgo-subq-savant-1.4-free` | `ocgo-beam-contributor` | `subq` (P0) | **15–0** | 1 | 2 | 50.3s |
| `p00_m0002` | `817264955` | `ocgo-beam-contributor` | `ocgo-subq-savant-1.4-free` | `beam` (P0) | **15–6** | 8 | 49 | 1,454.5s |
| `p00_m0003` | `817264955` | `ocgo-subq-savant-1.4-free` | `ocgo-beam-contributor` | `subq` (P0) | **16–11** | 11 | 75 | 1,044.1s |

**Why did P0 win all 4 matches?**
1. **Seed `403661602` deal skew + Hand 1 `FALTA_ENVIDO` (`p00_m0001`):** Across all 3 hands dealt in Seed `403661602`, P0 held strictly higher Envido every hand (**26 vs 23**, **27 vs 24**, **33 vs 29**). In `p00_m0000`, `beam` (P0) played conservatively on Hand 1 (opening `ENVIDO` with 26, winning +2) and closed the match in Hand 3 via `FALTA_ENVIDO` (33 vs 29, +10 pts). In the mirrored `p00_m0001`, `subq` (P0) opened **`FALTA_ENVIDO` directly on Turn 1 at 0–0** with 26 (`"At 0-0, Falta Envido pressures the opponent: if accepted I likely win the match"`), and `beam` (P1, holding 23) accepted—ending the match in **1 hand / 2 turns (15–0)**.
2. **Seed `817264955` Hand 8 divergence (`31 vs 23`):** In both `m0002` and `m0003`, P0 held `31` vs P1's `23` in Hand 8 after P1 opened `ENVIDO` and P0 raised to `FALTA_ENVIDO`. In `p00_m0002`, `subq` (P1, trailing 6–9) accepted (`QUIERO_ENVIDO`) and lost **6 pts** immediately (`15–6`). In `p00_m0003`, `beam` (P1, trailing 8–10) correctly declined (`NO_QUIERO_ENVIDO`, conceding only **2 pts**) and extended the match to Hand 11 (`16–11`), accounting for `beam`'s **+3 net margin** across the 2–2 tie.

### 3.2 Mano vs Pie Dynamics (All 23 Hands)

| Role | Envido Pts | Truco Hand Wins | Truco Pts | Total Pts | Hands Outscoring Opponent |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mano** | **38** | 4 / 20 | 5 | **43** | 7 / 23 (4 tied) |
| **Pie** | **16** | **16 / 20** | **20** | **36** | 12 / 23 (4 tied) |

*(3 hands ended immediately in accepted `FALTA_ENVIDO` with `hand_winner_agent = null`.)* Mano dominated Envido scoring (**38 vs 16 pts**), largely because P0—Mano in odd hands—drew superior Envido cards in `403661602` and in Hands 7 & 11 of `817264955`, while Pie dominated Trick play (**16/20** non-Falta hands, **20 vs 5** Truco pts).

### 3.3 Agent Strategy Comparison

| Metric | `ocgo-beam-contributor` | `ocgo-subq-savant-1.4-free` |
| :--- | :---: | :---: |
| **Total turns** | 69 | 71 |
| **Envido open rate** (eligible Trick-1 opens) | **76.92%** (10 / 13: 8 `ENVIDO`, 2 `FALTA_ENVIDO`) | **71.43%** (10 / 14: 7 `ENVIDO`, 3 `FALTA_ENVIDO`) |
| **Envido accept rate** (when facing pending Envido) | **27.27%** (3 / 11; 7 `NO_QUIERO`, 1 raise to `FALTA`) | **45.45%** (5 / 11; 5 `NO_QUIERO`, 1 raise to `FALTA`) |
| **Envido pts (Won / Lost / Net)** | 29 / 25 / **+4** | 25 / 29 / **-4** |
| **Truco calls made** (`TRUCO` / `RETRUCO`) | **3** (2 `TRUCO`, 1 `RETRUCO`) | **8** (7 `TRUCO`, 1 `RETRUCO`) |
| **Bluff Truco calls (`is_bluff_truco=True`)** | **0** | **6** (all 6 `TRUCO`) |
| **Truco accept rate** (when facing pending Truco) | **37.50%** (3 / 8; 4 `NO_QUIERO`, 1 `RETRUCO`) | **33.33%** (1 / 3; 2 `NO_QUIERO`, 0 raises) |
| **Truco pts (Won / Lost / Net)** | 12 / 13 / **-1** | 13 / 12 / **+1** |
| **Mazo rate (`IR_AL_MAZO` / eligible)** | **5.17%** (3 / 58) | **3.33%** (2 / 60) |
| **Hidden card plays (`PLAY_CARD_DOWN_*`)** | **0** | **0** |
| **Envido self-arithmetic accuracy** | **22 / 22 (100.0%)** | **22 / 22 (100.0%)** |

- **Bluff & aggression profile:** `subq-savant-1.4-free` was notably more aggressive on both axes—opening `FALTA_ENVIDO` at 0–0 (`p00_m0001`), calling `TRUCO` 7 times vs `beam`'s 2, and logging all **6** `is_bluff_truco=True` calls (e.g., `p00_m0002` h2 t8 with a losing `11 de Oros` explicitly citing `"Truco is a bluff with fold equity to steal the point"`).
- **Envido self-arithmetic:** Across all **44 turns** where a model stated its own Envido score in `parsed_reasoning` (`22` `beam`, `22` `subq`, spanning values `3` to `33`), **every single statement matched the true `envido_value` in `turns.jsonl` (44/44, 100.0%)**. Zero arithmetic blunders occurred.

---

## 4. Bug-Fix Verification Audit

### 4.1 Issue #40 — `FALTA_ENVIDO` Prompt & Dynamic Stake Clarity (`VERIFIED LIVE`)

`FALTA_ENVIDO` occurred in **7 of 23 hands** (5 direct opens, 2 raises after `ENVIDO`; 3 accepted, 4 declined):

| Match & Hand | Score (Self–Opp, Caller) | Mano | Chain | Caller Env / Opp Env | Outcome |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `p00_m0000` H3 | 5–1 (`beam`) | `beam` | `FALTA_ENVIDO -> QUIERO_ENVIDO` | 33 / 29 | `beam` **+10** (wins 15–1) |
| `p00_m0001` H1 | 0–0 (`subq`) | `subq` | `FALTA_ENVIDO -> QUIERO_ENVIDO` | 26 / 23 | `subq` **+15** (wins 15–0) |
| `p00_m0002` H6 | 5–6 (`subq`) | `subq` | `FALTA_ENVIDO -> NO_QUIERO_ENVIDO` | 31 / 26 | `subq` **+1** (declined) |
| `p00_m0002` H7 | 7–6 (`beam`) | `beam` | `FALTA_ENVIDO -> NO_QUIERO_ENVIDO` | 27 / 6 | `beam` **+1** (declined) |
| `p00_m0002` H8 | 9–6 (`beam` raise) | `subq` | `ENVIDO -> FALTA_ENVIDO -> QUIERO_ENVIDO` | 31 / 23 | `beam` **+6** (wins 15–6) |
| `p00_m0003` H7 | 8–8 (`subq`) | `subq` | `FALTA_ENVIDO -> NO_QUIERO_ENVIDO` | 27 / 6 | `subq` **+1** (declined) |
| `p00_m0003` H8 | 10–8 (`subq` raise) | `beam` | `ENVIDO -> FALTA_ENVIDO -> NO_QUIERO_ENVIDO` | 31 / 23 | `subq` **+2** (declined) |

**Audit findings from inspecting all 13 `FALTA_ENVIDO` decision turns and related Envido reasoning:**
- **Zero Falta-as-fold hallucinations:** Every `FALTA_ENVIDO` call was intentionally used as an all-in opening or maximum escalation raise.
- **Zero declined-Falta payout hallucinations:** Both models consistently recognized that `NO_QUIERO_ENVIDO` concedes `1 pt` after a direct `FALTA_ENVIDO` and `2 pts` after `ENVIDO -> FALTA_ENVIDO`.
- **Direct quotes demonstrating dynamic prompt uptake (`malas` vs `buenas` & exact decline costs):**
  - *Direct `malas` match-win + 1-pt decline (`p00_m0000` H3 T1, `beam`, 5–1):* `"I have the maximum possible Envido (33), and both players are in malas, so an accepted Falta Envido wins the match immediately; if declined, I still gain 1 point."`
  - *`buenas (>= 7) -> 8 pts` dynamic annotation echoed verbatim (`p00_m0002` H7 T2, `subq`, 6–7):* `"My Envido is only 6 with three different suits; accepting Falta Envido risks 8 points against an opponent already in buenas. Declining concedes just 1 point."`
  - *Escalated `ENVIDO -> FALTA_ENVIDO` 2-pt decline rule (`p00_m0002` H8 T2, `beam`, 9–6):* `"My Envido is 31 (5+6 of Espadas), very strong; raising to Falta can win the match if accepted and I win, while a decline still earns the prior 2 points."`
  - *Matching 2-pt decline defense (`p00_m0003` H8 T3, `beam`, 8–10):* `"My Envido is 23, which is decent but not strong enough to risk an all-in Falta Envido; declining concedes only 2 points and avoids an immediate match loss."`
  - *Proactive escalation planning (`p00_m0003` H10 T1, `beam`, 10–12):* `"Opening with ENVIDO keeps the risk lower than FALTA_ENVIDO while still allowing points; if the opponent escalates to FALTA, we can decline and avoid giving them a match-winning 3 points."`

### 4.2 Issue #39 — Truncation Downgrade Retry (`NOT TRIGGERED LIVE — UNIT-TESTED ONLY`)

- **Finish reasons:** `stop` on **69/69** (`beam-contributor`) and **71/71** (`subq-savant-1.4-free`); **0** `finish_reason="length"` truncations.
- **Token headroom vs `DEFAULT_MAX_TOKENS = 16,384`:**
  - `ocgo-beam-contributor` (`reasoning_effort="medium"`): `reasoning_tokens` min `268`, median `1,272`, mean `1,433.0`, p95 `2,885.2`, max **`4,744`** (29.0% of 16,384; max `output_tokens = 4,786`).
  - `ocgo-subq-savant-1.4-free` (`reasoning_effort="low"`): `reasoning_tokens` min `136`, median `735`, mean `1,313.1`, p95 `4,037.5`, max **`5,806`** (35.4% of 16,384; max `output_tokens = 5,864`).
- **Inspection of the single live retry (`p00_m0002` H5 T2):** `ocgo-subq-savant-1.4-free` recorded `attempts=2`, `retries=1`, `provider_errors=1`, `parse_errors=0`, `fallback_used=false`, `finish_reason="stop"`, `reasoning_effort="low"`, `latency_ms=213,209.431`. Because [`configs/llm_agents.yaml`](../../configs/llm_agents.yaml) configures `timeout_s: 120.0`, Attempt 1 raised `TransientProviderError` via `httpx.TimeoutException` at ~120s, slept exponential backoff (~0.5–0.75s), and Attempt 2 completed in ~92s (`2,006` input / `4,132` output / `4,067` reasoning tokens). Thus `#39` (`ReasoningTruncationError` step-down) was **never exercised in-flight**.

### 4.3 Issue #41 — Preserved Billed Usage on Truncated/Failed Calls (`NOT EXERCISED ON TRUNCATION LIVE`)

- **Zero-token audit (`ocgo_beam_vs_subq_15pt_4m`):** **0/140** turns logged `0` input tokens or `0` output tokens.
- **Retry record (`p00_m0002` H5 T2):** Attempt 1 failed client-side on HTTP timeout (`partial_response=None`, so no provider usage JSON existed), and Attempt 2's full billed usage (`2,006` input, `0` cached, `4,132` output, `4,067` reasoning) plus cumulative latency (`213,209.431 ms`) were accurately recorded.
- **Aborted run comparison (`ocgo_1v1_15pt_4m`):** `ocgo-muse-ember-1.1-free` logged `0` tokens on **29/49** turns, all of which were terminal HTTP 503 `TransientProviderError` fallbacks (no response `usage` JSON returned by the server), while all **20/20** successful `muse` turns and **47/47** `beam` turns logged complete token usage.

### 4.4 OpenCode Go Provider Wiring (`feat/opencode-go-provider`)

| Model / Agent | Run | Turns (Calls) | Errors / Fallbacks | Cache Hit Rate (`cached/in`) | Latency (`mean / p95 / max`) | `reasoning_content_chars > 0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ocgo-beam-contributor` | Completed | 69 (69) | 0 / 0 | **69.99%** (`93,632 / 133,784`) | 16.67s / 31.59s / 40.55s | **69 / 69 (100%)** |
| `ocgo-subq-savant-1.4-free` | Completed | 71 (72) | 1 timeout / 0 | **46.17%** (`64,256 / 139,179`) | 24.31s / 95.86s / 213.21s | **32 / 71 (45.1%)** |
| `ocgo-beam-contributor` | Aborted | 47 (47) | 0 / 0 | **59.54%** (pre-warmed cache) | 15.59s / 30.25s / — | **47 / 47 (100%)** |
| `ocgo-muse-ember-1.1-free` | Aborted | 49 (109) | 89 (503) / 29 (59.2%) | **22.27%** (`7,736 / 34,734` on 20 ok) | 10.38s / 29.70s / — | **0 / 20 (0%)** |

Key wiring observations:
1. **`x-opencode-session` prompt caching:** Effective in live play. `subq-savant-1.4-free` started cold (`0 / 1,735` cached on global Turn 1 `p00_m0001`, and `0` on its next 2 turns), then warmed to `1,408` cached tokens on Turn 4 (`83.31%`), finishing at **46.75%** across all turns after Turn 1 (`46/71` turns > 0). `beam-contributor` started already warm at **81.67%** (`1,408 / 1,724`) on Turn 1 of `p00_m0000`—because the identical static system prompt had been cached during `ocgo_1v1_15pt_4m` 43 seconds earlier (where `beam`'s first 4 turns had `cached_tokens = 0`)—and sustained **69.99%** (`66/69` turns > 0).
2. **`temperature: null` compatibility:** `ocgo-subq-savant-1.4-free` omitted `temperature` cleanly (`71/71` valid turns, `0` HTTP 400s).
3. **Heterogeneous backend routing / `reasoning_details` behavior on `subq-savant-1.4-free`:** A bimodal split appeared across matches for `subq`:
   - `p00_m0000` & `p00_m0002` (`32` turns): `reasoning_content_chars > 0` on **32/32 (100%)**, slower generation (`42.9–50.5` output tok/s), mean latency **39.73s** (median `20.08s`, max `213.21s`, including all 7 turns > 50s).
   - `p00_m0001` & `p00_m0003` (`39` turns): `reasoning_content_chars == 0` on **0/39 (0%)** despite non-zero `reasoning_tokens` (mean `996.9`, max `3,649`), ~2x faster generation (`72.2–91.0` output tok/s), mean latency **11.66s** (median `7.78s`, max `38.46s`), and higher cache hit rate (`52.9%` in `m0003` vs `34.4–40.0%` in `m0000`/`m0002`). This indicates `subq-savant-1.4-free` routes sessions across two distinct upstream endpoints/modes (one returning plaintext reasoning slowly, one returning encrypted or omitted `reasoning_details` at ~2x speed).
4. **Concurrency & reliability:** `beam-contributor` was rock-solid across **116/116** combined live turns (`0` errors, `0` retries, `p95 ~ 31s`). `muse-ember-1.1-free` collapsed under 4-worker concurrency with **89 HTTP 503s** (`Endpoint is unavailable`).

---

## 5. Follow-Up Observations

1. **Configurable `json_mode` in [`LLMAgentConfig`](../../truco_bot/agents/llm/config.py) (unblocks `ocgo-iceman-contributor-free`):**
   - `LLMRequest` ([`port.py`](../../truco_bot/agents/llm/port.py)), `OpenAICompatAdapter` ([`openai_compat.py`](../../truco_bot/agents/llm/providers/openai_compat.py)), `GeminiAdapter` ([`gemini.py`](../../truco_bot/agents/llm/providers/gemini.py)), and the code-fence-stripping `parse_and_validate` ([`parser.py`](../../truco_bot/agents/llm/parser.py)) already support `json_mode=False`, but `LLMAgentConfig` lacks `json_mode: bool = True` and [`LLMAgent.act_from_state`](../../truco_bot/agents/llm/agent.py#L286) hardcodes `json_mode=True`.
2. **Tail latency & `timeout_s` tuning for `ocgo-subq-savant-1.4-free`:**
   - Even at `reasoning_effort: "low"`, `subq` reached `5,806` reasoning tokens (`107.2s` at ~50 tok/s) and breached `timeout_s: 120.0` once (`p00_m0002` h5 t2). Raising `timeout_s` to `150.0–180.0` for `ocgo-subq-savant-1.4-free` avoids unnecessary 120s timeout retries.
3. **Per-turn vs per-call `mean_latency_ms` clarity:**
   - [`match_tournament.py`](../../truco_bot/eval/match_tournament.py) divides `total_latency_ms` by `decisions` (`71`) rather than `calls` (`72`), so `mean_latency_ms` (`24,310.986 ms`) reflects **mean turn latency** (including retry time) while `calls` counts HTTP attempts.
4. **Concurrency throttling for free-tier endpoints:**
   - `ocgo-muse-ember-1.1-free` failed `59.18%` of turns with HTTP 503 under 4-way concurrency; free OpenCode Go endpoints should be run with `workers: 1–2`.
