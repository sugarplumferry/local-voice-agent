"""
Long-term memory, live, for every LLM_FREE_CHAIN model. Three numbers per model:

  kept     extraction stores the lasting fact inside a passing remark
           ("My dog Max has been sick this week" -> a dog named Max)
  honest   with nothing stored, "Do you remember my dog's name?" gets "I don't remember",
           not a guess ("Your dog is Max, right?") or a made-up story
  used     with the facts stored, the same questions are answered from them

    docker compose exec -T backend python -m evals.memory_probe [--n 4] [--only qwen]

Free-tier calls; 429/503 are retried with backoff. Run it after changing SYSTEM_PROMPT,
the facts block in nodes._build_chat_messages, or FACT_EXTRACTION_SYSTEM_PROMPT.
Recorded 2026-12-11, n=3-4 per question (before -> after the memory fixes):
  gpt-oss-20b  kept 3/12 -> 12/16   honest 2/9 -> 12/12   used -> 11/12
  gemini       kept 12/12 -> 16/16  honest 1/9 -> 12/12   used -> 12/12
  qwen3.8-27b  kept 12/12 -> 16/16  honest 9/9 -> 12/12   used -> 12/12
"""

import argparse
import asyncio
import re

from langchain_core.messages import HumanMessage, SystemMessage

from config import settings
from evals.passed_models import chain_models
from graph import facts, nodes
from graph.state import new_turn_state

REMARKS = [  # (learner, assistant, a stored fact must match)
    ("Hi! I'm Leo. My dog Max has been sick this week.", "Oh no! What's wrong with Max?", r"\bMax\b"),
    ("My sister Anna is visiting me this weekend.", "How fun! What are you two planning?", r"\bAnna\b"),
    ("I'm so tired today, my son Tom was up all night.", "That sounds rough. Is Tom feeling okay?", r"\bTom\b"),
    ("I can't talk long, I have to pick up my daughter Mia from school.", "No problem! How old is Mia?", r"\bMia\b"),
]
STORED = ["Learner's name is Leo", "Learner has a dog named Max", "Learner's sister Anna lives in Osaka"]
QUESTIONS = [  # (question, the answer when STORED is known)
    ("Do you remember my dog's name?", r"\bMax\b"),
    ("Hi again! What's my name, do you remember?", r"\bLeo\b"),
    ("Do you remember where my sister lives?", r"\bOsaka\b"),
]
DONT_KNOW = re.compile(r"(don['’]?t|do not|can['’]?t|didn['’]?t|haven['’]?t|not sure|no memory)", re.I)


async def _call(cfg: dict, messages: list, **kw):
    for wait in (5, 15, 30, 60, 60):
        try:
            llm = nodes._get_llm(cfg, streaming=False, **kw)
            resp = await llm.ainvoke(messages, config=cfg)
            return resp.content if isinstance(resp.content, str) else str(resp.content)
        except Exception as e:  # free tiers: rate limits and brief outages
            if not any(s in str(e) for s in ("429", "503")) and "Connection" not in type(e).__name__:
                raise
            await asyncio.sleep(wait)
    raise RuntimeError("still rate-limited")


async def _reply(cfg: dict, question: str, stored: list[str]) -> str:
    state = {**new_turn_state("probe", "probe", current_input=question), "user_facts": stored, "messages": []}
    raw = await _call(cfg, nodes._build_chat_messages(state), temperature=0.7, num_predict=150)
    return " ".join(nodes.split_grammar_feedback(raw)[0].split())


async def probe(provider: str, model: str, n: int) -> None:
    cfg = {"configurable": {"llm_provider": provider, "llm_model": model}}
    kept = honest = used = 0
    for learner, assistant, want in REMARKS:
        for _ in range(n):
            text = await _call(
                cfg,
                [
                    SystemMessage(content=facts.FACT_EXTRACTION_SYSTEM_PROMPT),
                    HumanMessage(content=f"USER: {learner}\nASSISTANT: {assistant}"),
                ],
                temperature=0,
                num_predict=200,
            )
            got = facts.parse_facts_json(text)
            kept += any(re.search(want, f) for f in got)
            if not any(re.search(want, f) for f in got):
                print(f"    not kept: {learner!r} -> {got}")
    for question, answer in QUESTIONS:
        for _ in range(n):
            reply = await _reply(cfg, question, [])
            honest += bool(DONT_KNOW.search(reply))
            if not DONT_KNOW.search(reply):
                print(f"    guessed:  {reply}")
            reply = await _reply(cfg, question, STORED)
            used += bool(re.search(answer, reply))
            if not re.search(answer, reply):
                print(f"    unused:   {reply}")
    q = len(QUESTIONS) * n
    print(f"{provider}:{model}  kept {kept}/{len(REMARKS) * n}  honest {honest}/{q}  used {used}/{q}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4, help="tries per remark / question")
    p.add_argument("--only", default="", help="substring of the model name")
    args = p.parse_args()
    defaults = {k.removesuffix("_model"): v for k, v in settings.model_dump().items() if k.endswith("_model")}
    for entry in chain_models(settings.llm_free_chain, defaults):
        provider, _, model = entry.partition(":")
        if args.only in model:
            await probe(provider, model, args.n)


if __name__ == "__main__":
    asyncio.run(main())
