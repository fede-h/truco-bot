# LLM Agents — Kickstarter Design Plan & Spec

Add multi-provider Large Language Model (LLM) agents to `truco-bot` so any cloud or local model (OpenAI, Anthropic, Gemini, OpenRouter, Ollama/vLLM) can be benchmarked apples-to-apples in the evaluation harness and played against interactively in the web UI.

---

## 1. Settled Design Decisions

| Area | Decision | Rationale |
|---|---|---|
| **Target Surfaces** | Eval harness (`ShowdownRunner`) + Web UI (`FastAPI` / `WS /play`) | Enables both quantitative benchmarking vs CFR/baselines and human playtesting. |
| **Providers** | OpenAI, Anthropic, Gemini + OpenAI-compatible (OpenRouter, Ollama, vLLM) | Covers frontier cloud models and free local models. |
| **Client Layer** | Thin custom `LLMProvider` port + `httpx` adapters | Zero new heavy dependencies (`httpx` is already installed); trivial to unit-test with `httpx.MockTransport`. |
| **System Prompt** | Strictly fixed, rules-only prompt across all models | Keeps benchmarks apples-to-apples; tests innate Truco reasoning without prompt engineering bias. |
| **Envido Calculation** | Model calculates its own Envido from its 3 dealt cards | Tests genuine rule comprehension rather than spoon-feeding totals. |
| **Context & Memory** | Stateless per decision: current hand snapshot + match score + public previous-hands summary | Predictable token cost; works identically in single-hand eval and 30-point matches; zero private-card leakage. |
| **Output Schema** | Structured JSON `{"action": "...", "reasoning": "..."}` | Machine-parseable moves plus auditable rationale; reasoning is logged and optionally revealed **post-hand only** in the UI. |
| **Error & Retry Policy** | Bounded retries (corrective prompt on illegal/malformed output; exponential backoff on 429/5xx/timeout) | Recovers cleanly from transient API and formatting errors without hiding model quality. |
| **Fallback Policy** | Seeded random legal action after retries exhausted + tracked in telemetry | Prevents artificially inflating a failing model's win rate (unlike an Equity fallback). |
| **Config & Discovery** | `configs/llm_agents.yaml` presets + env var API keys + ad-hoc `llm:<provider>/<model>` specs | Clean separation of config and secrets; seamless discovery in `GET /agents` and `ShowdownConfig`. |
| **Eval Execution** | Sequential loop + LLM telemetry (tokens, latency, retries, fallback rate) + optional `max_calls` cap | Avoids thread-safety complexity while preventing runaway API spend. |

---

## 2. Architecture Diagrams

### 2.1 Hexagonal Component Overview

```mermaid
flowchart LR
    subgraph Callers["Execution Surfaces"]
        EVAL["ShowdownRunner (eval/showdown.py)"]
        SRV["MatchSession (server/controller.py)"]
    end

    subgraph LLMAgentPkg["truco_bot/agents/llm/"]
        REG["AgentRegistry (YAML + llm: specs)"]
        AGENT["LLMAgent (implements Agent)"]
        PROMPT["PromptBuilder (leak-free serializer)"]
        PARSER["ResponseParser (JSON + mask validator)"]
        TELEM["TelemetryTracker (tokens, latency, fallbacks)"]
        PORT["LLMProvider (Protocol)"]
    end

    subgraph Adapters["HTTP Adapters (httpx)"]
        OAI["OpenAICompatAdapter (OpenAI / OpenRouter / Ollama)"]
        ANT["AnthropicAdapter (Messages API)"]
        GEM["GeminiAdapter (generateContent API)"]
    end

    EVAL --> REG
    SRV --> REG
    REG --> AGENT
    AGENT --> PROMPT
    AGENT --> PARSER
    AGENT --> TELEM
    AGENT --> PORT
    PORT --> OAI
    PORT --> ANT
    PORT --> GEM
```

### 2.2 Per-Turn Decision & Retry Flow

```mermaid
sequenceDiagram
    participant Caller as MatchSession / ShowdownRunner
    participant Agent as LLMAgent
    participant Prompt as PromptBuilder
    participant Port as LLMProvider (httpx)
    participant Parser as ResponseParser

    Caller->>Agent: act_from_state(state, match_context?)
    Agent->>Prompt: build_messages(state, player, match_context)
    Note over Prompt: Filters to active player's hand only.<br/>No precomputed Envido. Public history only.
    Prompt-->>Agent: [system_msg, user_msg]

    loop Up to max_retries + 1 attempts
        Agent->>Port: complete(request)
        alt HTTP 429 / 5xx / Timeout
            Port-->>Agent: TransientProviderError
            Note over Agent: Exponential backoff + jitter
        else HTTP 200 OK
            Port-->>Agent: LLMResponse(text, tokens_in, tokens_out, latency_ms)
            Agent->>Parser: parse_and_validate(text, legal_actions)
            alt Valid JSON & Legal Action
                Parser-->>Agent: ParsedDecision(action, reasoning)
                Agent->>Caller: Action
            else Malformed JSON or Illegal Action
                Parser-->>Agent: ValidationError(reason)
                Note over Agent: Append short corrective user message<br/>with exact legal actions list
            end
        end
    end

    Note over Agent: Retries exhausted -> seeded RNG picks legal action.<br/>Increment fallback_count in TelemetryTracker.
    Agent-->>Caller: Fallback Action
```

---

## 3. Package Layout & Module Specs

```text
configs/
  llm_agents.yaml                  # Named LLM presets (committed, no secrets)
truco_bot/
  agents/
    llm/
      __init__.py
      config.py                    # LLMAgentConfig, HandSummary, MatchContext dataclasses
      port.py                      # LLMProvider protocol, LLMRequest, LLMResponse, ProviderError hierarchy
      prompt.py                    # Fixed SYSTEM_PROMPT + leak-free PromptBuilder
      parser.py                    # JSON extraction, schema check, legal-action validation
      telemetry.py                 # LLMTelemetry counters (calls, tokens, latency, retries, fallbacks)
      agent.py                     # LLMAgent (Agent subclass with act, act_from_state, reset, seed)
      registry.py                  # Load configs/llm_agents.yaml + parse llm:<provider>/<model> specs
      providers/
        __init__.py
        openai_compat.py           # OpenAI, OpenRouter, Ollama, vLLM (/v1/chat/completions)
        anthropic.py               # Anthropic (/v1/messages)
        gemini.py                  # Google Gemini (v1beta/models/{model}:generateContent)
tests/
  test_llm_prompt.py               # Zero-leakage, Envido omission, match history, legal card mapping
  test_llm_parser.py               # Valid JSON, fenced JSON, illegal action, malformed output
  test_llm_providers.py            # httpx.MockTransport tests for all 3 adapters + error mapping
  test_llm_agent.py                # Retry loop, backoff, seeded random fallback, telemetry, max_calls
  test_llm_registry.py             # YAML loading, env-var availability check, ad-hoc spec parsing
```

### 3.1 Core Data Contracts

```python
@dataclass(frozen=True, slots=True)
class LLMAgentConfig:
    name: str
    provider: Literal["openai", "anthropic", "gemini", "openai_compat"]
    model: str
    api_key_env: str | None = None      # None allowed for local servers (e.g. Ollama)
    base_url: str | None = None         # Required for openai_compat / custom endpoints
    temperature: float = 0.2
    max_tokens: int = 256
    timeout_s: float = 30.0
    max_retries: int = 2
    max_calls: int | None = None        # Optional hard call cap for budget safety

@dataclass(frozen=True, slots=True)
class HandSummary:
    hand_number: int
    mano: int                           # 0 or 1
    envido_summary: str                 # e.g. "Opp ENVIDO -> You QUIERO -> Opp won (+2)" or "Not called"
    truco_summary: str                  # e.g. "You TRUCO -> Opp NO_QUIERO -> You won (+1)"
    winner: int                         # 0 or 1
    points_delta_p0: int
    points_delta_p1: int
    score_after_p0: int
    score_after_p1: int

@dataclass(frozen=True, slots=True)
class MatchContext:
    target_score: int
    match_score_p0: int
    match_score_p1: int
    hand_number: int
    history: tuple[HandSummary, ...]    # Public outcomes only, capped to last N hands (e.g. 15)
```

### 3.2 `LLMProvider` Port

```python
class LLMProvider(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...
```

- `LLMRequest`: `model`, `messages: tuple[LLMMessage, ...]`, `temperature`, `max_tokens`, `timeout_s`, `json_mode: bool = True`.
- `LLMResponse`: `content: str`, `input_tokens: int | None`, `output_tokens: int | None`, `latency_ms: float`, `raw_model: str | None`.
- Error hierarchy:
  - `LLMProviderError` (base)
  - `TransientProviderError` (HTTP 429, 500, 502, 503, 504, network/read timeouts — retryable with backoff)
  - `FatalProviderError` (HTTP 400, 401, 403, 404 — do not retry; fail fast or fallback per policy)
  - `BudgetExceededError` (raised when `max_calls` guardrail is hit in eval)

### 3.3 YAML Registry Format (`configs/llm_agents.yaml`)

```yaml
agents:
  gpt-4o-mini:
    provider: openai
    model: gpt-4o-mini
    api_key_env: OPENAI_API_KEY
    temperature: 0.2

  claude-sonnet:
    provider: anthropic
    model: claude-sonnet-4-20250514
    api_key_env: ANTHROPIC_API_KEY
    temperature: 0.2

  gemini-flash:
    provider: gemini
    model: gemini-2.5-flash
    api_key_env: GEMINI_API_KEY
    temperature: 0.2

  ollama-qwen:
    provider: openai_compat
    model: qwen2.5:14b
    base_url: http://localhost:11434/v1
    temperature: 0.2
```

Ad-hoc eval spec syntax: `llm:<provider>/<model>` (e.g., `llm:openai/gpt-4o-mini`, `llm:gemini/gemini-2.5-flash`, `llm:anthropic/claude-sonnet-4-20250514`), resolving default `api_key_env` per provider.

---

## 4. Prompt & Information-Leakage Invariants

1. **Zero Private-Card Leakage**: `PromptBuilder` MUST only read `state.hands[player]`. `state.hands[1 - player]` is never accessed.
2. **No Precomputed Envido**: Prompt includes the player's cards (number + suit + truco rank) and Envido rules, never the computed Envido integer.
3. **Exact Card-Index Annotation**: Legal card actions always print their bound card (`PLAY_CARD_0 (7 de Espadas)`) so index shifts after trick 1/2 cannot cause misplays.
4. **Public-Only Match History**: `HandSummary` only records public calls, fold/accept outcomes, and point deltas — never unplayed or unrevealed opponent cards.
5. **Post-Hand Reasoning Reveal Only**: `LLMAgent` stores its per-turn `(trick, action, reasoning)` buffer for the current hand. The Web UI receives reasoning entries only after `is_hand_done == True` (and clears on next hand).
6. **Rules Parity**: System prompt matches `truco_bot/core/rules.py` and `truco_bot/core/state.py` exactly (no Flor; exact parda rules; exact `malas`/`buenas` Falta Envido formula; exact Envido chaining limits; `PLAY_CARD_DOWN_i` equivalence).

---

## 5. Integration Specs

### 5.1 Evaluation Harness (`truco_bot/eval/`)
- `eval/config.py`: add optional `max_calls: int | None = None` to `ShowdownConfig`.
- `eval/benchmark.py`: extend `load_agent(spec)` to resolve YAML preset names and `llm:<provider>/<model>` specs via `truco_bot.agents.llm.registry`.
- `eval/showdown.py`:
  - Keep execution sequential.
  - Propagate `max_calls` to `LLMAgent` when set.
  - Aggregate `agent.telemetry.snapshot()` into `MatchupResult` / showdown summary output (calls, input/output tokens, mean latency, retry count, fallback rate).

### 5.2 Web Server & UI (`truco_bot/server/`)
- `server/controller.py`:
  - `discover_agents()` appends available LLM presets from `configs/llm_agents.yaml` (presets whose `api_key_env` is set in `os.environ`, or local presets where `api_key_env is None`).
  - `instantiate_agent(name)` instantiates `LLMAgent` via registry.
  - `MatchSession` tracks `HandSummary` list across hands, passes `MatchContext` to agents that accept it (`act_from_state(state, match_context=...)`), calls `agent.reset()` between hands, and exposes `last_hand_reasoning` once `hand.is_hand_done` is true.
- `server/app.py`:
  - Run bot turns via `await asyncio.to_thread(session.step_bot)` so slow LLM HTTP calls never block the FastAPI event loop.
  - Emit a lightweight `{"type": "bot_thinking", "thinking": true/false}` WebSocket event around bot steps.
  - Include `bot_reasoning: list[dict]` in the post-hand state payload only when `is_hand_done` is true.
- `server/static/`:
  - Show a subtle "Bot is thinking..." indicator during `bot_thinking`.
  - Add a collapsible "Bot Reasoning (Last Hand)" panel on the hand-over screen.

---

## 6. Phased Implementation Plan (TDD Slices)

| Phase | Slice | Key Files | Verification Criteria |
|---|---|---|---|
| **1** | Core port, config, telemetry & parser | `llm/config.py`, `llm/port.py`, `llm/parser.py`, `llm/telemetry.py` | Unit tests for strict JSON parsing, fenced-JSON recovery, illegal action rejection, telemetry aggregation. |
| **2** | Fixed rules prompt & leak-free `PromptBuilder` | `llm/prompt.py` | Unit tests asserting opponent hand never appears in prompt, Envido score is never precomputed, card indices match remaining hand, and `MatchContext.history` renders cleanly. |
| **3** | `httpx` provider adapters | `llm/providers/{openai_compat,anthropic,gemini}.py` | `httpx.MockTransport` tests for request payloads, auth headers, token extraction, and 429/5xx/401 error mapping. |
| **4** | `LLMAgent` & YAML/spec registry | `llm/agent.py`, `llm/registry.py`, `configs/llm_agents.yaml` | Unit tests for corrective retries, exponential backoff, seeded random fallback, `max_calls` cap, and YAML + `llm:` resolution. |
| **5** | Eval harness integration | `eval/config.py`, `eval/benchmark.py`, `eval/showdown.py`, `eval/runner.py` | End-to-end mocked showdown test verifying duplicate-hand scoring, telemetry output, and `max_calls` guardrail. |
| **6** | Web server & UI integration | `server/controller.py`, `server/app.py`, `server/static/*` | Server tests verifying `/agents` discovery, non-blocking `WS /play`, `HandSummary` propagation, and zero mid-hand reasoning leakage. |

---

## 7. Explicitly Out of Scope (v1)

- Parallel/concurrent LLM evaluation workers (eval remains sequential).
- Mid-hand table-talk / banter generation.
- Per-preset system prompt or persona overrides (strictly fixed rules-only prompt).
- Multi-turn in-hand chat history or persistent cross-match memory.
- Native Rust engine bindings for LLM agents.
- Live paid API calls in CI (all automated tests use mocked HTTP transports).

---

## 8. Readiness Checklist

- [ ] Review and approve this kickstarter doc.
- [ ] Decide whether to split Phases 1–6 into GitHub Issues on Project #1 (`/to-tickets` / `issue-creation`) or implement directly on `feat/llm-agents`.
- [ ] Begin Phase 1 with TDD (`pytest tests/test_llm_*.py`).
