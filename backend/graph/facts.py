"""
Long-term memory: after each turn, find stable facts about the learner
("Learner's name is Charlie") and store them per user in Redis.

Runs as a fire-and-forget task started by save_turn_node, so it never delays
the reply. One LLM call extracts candidate facts as JSON; one more call per
candidate decides ADD / SKIP / REPLACE:N against the facts already stored.
"""

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from services.redis_memory import RedisMemory

from . import nodes  # nodes._get_llm is looked up at call time, so tests can patch it

logger = logging.getLogger(__name__)

MIN_TURN_LEN_FOR_FACT_EXTRACTION = 8  # chars: skips "Hi!" / "Okay." but not "I'm Leo."
MAX_FACTS_PER_TURN = 3  # cap per turn so a chatty extractor can't flood

FACT_EXTRACTION_SYSTEM_PROMPT = (
    "You analyze a SINGLE conversation turn between a learner and an English "
    "speaking-practice partner. Your job is to identify STABLE long-term facts "
    "about the learner that the partner should remember for future sessions.\n\n"
    "ALWAYS extract personal identity details the learner states about "
    "themselves: their name, job, location, age, hobbies, goals, family, "
    "English level, recurring mistakes. A learner's name is ALWAYS a good fact.\n\n"
    "Phrase EVERY fact as a complete third-person sentence about the learner, "
    'starting with "Learner". Examples:\n'
    '  - "Learner\'s name is Charlie"\n'
    '  - "Learner works as a software engineer in Taipei"\n'
    '  - "Learner is a beginner who confuses past tense forms"\n'
    '  - "Learner is preparing for IELTS speaking"\n'
    "Never output a bare word or a first-person sentence.\n\n"
    "Do NOT extract:\n"
    "  - Anything about the assistant, or about the conversation itself "
    '(NOT: "learner\'s name was forgotten by the assistant", '
    '"learner mentioned this earlier")\n'
    "  - Transient or in-the-moment states "
    '(NOT: "is hungry now", "is tired today", "is not well prepared for the conversation")\n'
    "  - Pure greetings, fillers, or politeness with no information\n"
    "EVERY fact you output MUST still be true a week from now. If unsure, "
    "leave it out.\n\n"
    "A passing remark often carries a lasting fact: keep the lasting part, drop the moment.\n"
    '  "My cat Luna knocked my coffee over this morning" → "Learner has a cat named Luna"\n'
    '  "I\'m late, I had to drive my nephew Sam to practice" → "Learner has a nephew named Sam"\n\n'
    'Output STRICT JSON: {"facts": ["fact 1", "fact 2"]}.\n'
    'If the turn reveals no stable facts, output {"facts": []}.\n'
    "Output JSON only — no commentary, no markdown fences."
)


FACT_DEDUP_SYSTEM_PROMPT = (
    "You maintain a short list of stable long-term facts about a learner. "
    "A NEW candidate fact has arrived. Decide EXACTLY ONE of:\n"
    "  ADD          — the candidate adds information not covered by any existing fact\n"
    "  SKIP         — the candidate is already covered (same meaning, less specific, or a near-duplicate)\n"
    "  REPLACE:<N>  — the candidate is a MORE SPECIFIC or MORE ACCURATE version of existing fact #N (1-based)\n\n"
    "Output EXACTLY one line containing only one of those three tokens. "
    "No prose, no punctuation, no explanation."
)


def parse_facts_json(text: str) -> list[str]:
    """Extract the `facts` list from a JSON-ish LLM response. Tolerant of
    surrounding noise (markdown fences, prose) — finds the outermost {...}
    block and falls back to an empty list on any parse problem."""
    if not text:
        return []
    match = re.search(r'\{[^{}]*"facts"[^{}]*\}', text, re.DOTALL)
    if not match:
        match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    facts = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(facts, list):
        return []
    return [f.strip() for f in facts if isinstance(f, str) and f.strip()][:MAX_FACTS_PER_TURN]


async def dedup_decision(existing: list[str], candidate: str, pipeline_config: dict) -> tuple[str, int | None]:
    """Ask a small LLM whether `candidate` is new info, a duplicate, or a
    refinement of an existing fact. Returns one of:
        ("ADD", None) | ("SKIP", None) | ("REPLACE", zero_based_index)
    Defaults to ADD on any error so we never silently drop facts."""
    if not existing:
        return ("ADD", None)
    listing = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(existing))
    user_msg = f"Existing facts:\n{listing}\n\nCandidate: {candidate}"
    try:
        llm = nodes._get_llm(
            pipeline_config,
            temperature=0,
            num_predict=20,
            streaming=False,
        )
        resp = await llm.ainvoke(
            [
                SystemMessage(content=FACT_DEDUP_SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ],
            config=pipeline_config,
        )
        text = (resp.content if hasattr(resp, "content") else str(resp)).strip().upper()
    except Exception:
        logger.exception("Fact dedup failed (non-fatal); defaulting to ADD")
        return ("ADD", None)

    if text.startswith("SKIP"):
        return ("SKIP", None)
    if text.startswith("REPLACE"):
        try:
            tail = text.split(":", 1)[1].strip().split()[0]
            idx = int(re.sub(r"[^0-9]", "", tail) or "0")
            if 1 <= idx <= len(existing):
                return ("REPLACE", idx - 1)
        except (IndexError, ValueError):
            pass
    return ("ADD", None)


async def extract_and_store_facts(
    user_id: str,
    user_text: str,
    assistant_text: str,
    pipeline_config: dict,
    *,
    memory: RedisMemory,
) -> None:
    """Best-effort background: call the LLM to find stable user facts, then
    LLM-dedup each candidate against existing facts before persisting. Never
    blocks the reply path; all exceptions are logged and swallowed."""
    if len(user_text or "") < MIN_TURN_LEN_FOR_FACT_EXTRACTION:
        return
    try:
        llm = nodes._get_llm(
            pipeline_config,
            temperature=0,
            num_predict=200,
            streaming=False,
        )
        turn_text = f"USER: {user_text.strip()}\nASSISTANT: {assistant_text.strip()}"
        resp = await llm.ainvoke(
            [
                SystemMessage(content=FACT_EXTRACTION_SYSTEM_PROMPT),
                HumanMessage(content=turn_text),
            ],
            config=pipeline_config,
        )
        text = resp.content if hasattr(resp, "content") else str(resp)
        text = text if isinstance(text, str) else str(text)
        facts = parse_facts_json(text)
        if not facts and '"facts"' not in text:
            logger.warning("Fact extraction returned no JSON for user=%s: %r", user_id, text[:200])

        # One-at-a-time so a REPLACE made earlier is visible to the next candidate.
        for fact in facts:
            existing = await memory.get_user_facts(user_id)
            action, idx = await dedup_decision(existing, fact, pipeline_config)
            if action == "SKIP":
                logger.info("Skipped duplicate fact for user=%s: %r", user_id, fact)
            elif action == "REPLACE" and idx is not None:
                if await memory.replace_user_fact(user_id, idx, fact):
                    logger.info("Replaced fact #%d for user=%s: %r", idx + 1, user_id, fact)
            else:
                if await memory.add_user_fact(user_id, fact):
                    logger.info("Added fact for user=%s: %r", user_id, fact)
    except Exception:
        logger.exception("Fact extraction failed (non-fatal)")
