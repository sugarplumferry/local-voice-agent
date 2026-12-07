"""
POST /chat — one text turn through the same graph as the voice UI, streamed
as Server-Sent Events: token*, feedback?, audio* (one per sentence), done.
On failure the stream ends with an `error` event instead of `done`.
"""

import json
import logging
import time

from fastapi import APIRouter
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from graph.pipeline import pipeline
from graph.runtime import TurnIO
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
        turn = TurnIO(tts=_speaches, memory=_memory, started_at=time.perf_counter())
        # No user_id in this API: long-term facts are scoped to the session.
        state = new_turn_state(request.session_id, request.session_id, current_input=request.text)
        final: dict = {}
        # Each protocol message a node writes ({"type": "token", ...}) becomes one
        # SSE event. If the client goes away, closing this generator stops the graph.
        try:
            async for mode, chunk in pipeline.astream(
                state, config={"run_name": "chat_turn"}, context=turn, stream_mode=["custom", "values"]
            ):
                if mode == "custom":
                    msg = dict(chunk)
                    kind = msg.pop("type")
                    yield {"event": kind, "data": json.dumps(msg)}
                else:
                    final = chunk
        except Exception as exc:
            logger.exception("Chat turn failed")
            yield {"event": "error", "data": json.dumps({"message": str(exc)})}
            return

        yield {
            "event": "done",
            "data": json.dumps({"node_timings": final.get("node_timings", {}), "timeline": final.get("timeline", {})}),
        }

    return EventSourceResponse(event_generator())
