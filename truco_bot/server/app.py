import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from truco_bot.server.controller import MatchSession, discover_agents

app = FastAPI(title="Truco Bot API")
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


def _build_state_payload(session: MatchSession) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "state",
        "state": session.get_view(player=0),
        "events": session.pop_events(),
    }
    if session.is_hand_done:
        payload["bot_reasoning"] = session.last_hand_reasoning
    return payload


def _build_match_over_payload(session: MatchSession) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "match_over",
        "winner": session.match_winner,
        "final_score": [
            session.match.state.match_score_p0,
            session.match.state.match_score_p1,
        ],
        "events": session.pop_events(),
    }
    if session.is_hand_done:
        payload["bot_reasoning"] = session.last_hand_reasoning
    return payload


async def _run_bot_turn(
    websocket: WebSocket,
    session: MatchSession,
    fn: Callable[[], Any],
) -> None:
    emit_thinking = session.has_llm_agent
    if emit_thinking:
        await websocket.send_json({"type": "bot_thinking", "thinking": True})
    try:
        await asyncio.to_thread(fn)
    finally:
        if emit_thinking:
            await websocket.send_json({"type": "bot_thinking", "thinking": False})


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.endswith((".js", ".css", ".html")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


@app.get("/")
def get_index():
    return FileResponse(static_dir / "index.html")


@app.get("/agents")
def get_agents():
    return {"agents": discover_agents()}


@app.websocket("/play")
async def websocket_play(websocket: WebSocket) -> None:
    await websocket.accept()
    session: MatchSession | None = None

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "start":
                mode = data.get("mode", "human_vs_bot")
                bot = data.get("bot", data.get("bot_name", "heuristic"))
                bot_1 = data.get("bot_1")
                target_score = data.get("target_score", 30)
                simulate_delay = data.get("simulate_delay", True)
                seed = data.get("seed")

                session = await asyncio.to_thread(
                    MatchSession,
                    mode=mode,
                    bot_name=bot,
                    bot_1=bot_1,
                    target_score=target_score,
                    simulate_delay=simulate_delay,
                    seed=seed,
                )

                await websocket.send_json(_build_state_payload(session))

            elif msg_type == "action":
                if session is None:
                    await websocket.send_json({"type": "error", "message": "Session not started"})
                    continue

                if session.mode == "human_vs_bot":
                    session.apply_human_action(data["action"])
                    if session.needs_bot_turn:
                        await _run_bot_turn(websocket, session, session.advance_bot)
                else:
                    await asyncio.to_thread(session.step_action, data["action"])

                if session.is_match_done:
                    await websocket.send_json(_build_match_over_payload(session))
                else:
                    await websocket.send_json(_build_state_payload(session))

            elif msg_type == "next_hand":
                if session is None:
                    await websocket.send_json({"type": "error", "message": "Session not started"})
                    continue

                if session.mode == "human_vs_bot":
                    session.deal_next_hand()
                    if session.needs_bot_turn:
                        await _run_bot_turn(websocket, session, session.advance_bot)
                else:
                    await asyncio.to_thread(session.next_hand)

                await websocket.send_json(_build_state_payload(session))

            elif msg_type == "step_bot":
                if session is None:
                    await websocket.send_json({"type": "error", "message": "Session not started"})
                    continue

                await _run_bot_turn(websocket, session, session.step_bot)
                if session.is_match_done:
                    await websocket.send_json(_build_match_over_payload(session))
                else:
                    await websocket.send_json(_build_state_payload(session))

            else:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": f"Unknown message type: {msg_type}",
                    }
                )

    except WebSocketDisconnect:
        pass
    except Exception as e:  # noqa: BLE001
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:  # noqa: BLE001, S110
            pass
