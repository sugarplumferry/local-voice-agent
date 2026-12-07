"""
POST /chat — one text turn through the same graph as the voice UI, streamed
as Server-Sent Events: token*, feedback?, audio* (one per sentence), done.
On failure the stream ends with an `error` event instead of `done`.
"""

import asyncio
import json
import logging

from fastapi import APIRouter
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from graph.pipeline import pipeline
from graph.runtime import TURN_KEY, TurnIO
from graph.state import new_turn_state
from services.redis_memory import RedisMemory
from services.speaches import SpeachesService

logger = logging.getLogger(__name__)
router = APIRouter()
_memory = RedisMemory()
_speaches = SpeachesService()


class ChatRequest(BaseModel):
    text: str
    session_id: str = "default"


@router.post("/chat")
async def chat(request: ChatRequest):
    async def event_generator():
        # Nodes emit protocol messages ({"type": "token", ...}) into this queue;
        # each becomes one SSE event. None marks the end of the graph run.
        events: asyncio.Queue[dict | None] = asyncio.Queue()
        turn = TurnIO(emit=events.put, tts=_speaches, memory=_memory)
        # No user_id in this API: long-term facts are scoped to the session.
        state = new_turn_state(request.session_id, request.session_id, current_input=request.text)

        async def run():
            try:
                return await pipeline.ainvoke(state, config={"configurable": {TURN_KEY: turn}, "run_name": "chat_turn"})
            finally:
                await events.put(None)

        task = asyncio.create_task(run())
        try:
            while (msg := await events.get()) is not None:
                kind = msg.pop("type")
                yield {"event": kind, "data": json.dumps(msg)}
            final = await task
        except Exception as exc:
            logger.exception("Chat turn failed")
            yield {"event": "error", "data": json.dumps({"message": str(exc)})}
            return
        finally:
            task.cancel()  # client went away mid-stream: stop the graph

        yield {"event": "done", "data": json.dumps({"node_timings": final.get("node_timings", {})})}

    return EventSourceResponse(event_generator())
