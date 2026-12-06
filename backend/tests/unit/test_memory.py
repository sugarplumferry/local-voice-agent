"""
Unit tests for RedisMemory — uses fakeredis so no live Redis is needed.

What these protect:
  - Session history: ordering, trimming, isolation between sessions.
  - Context window: the last N turns are always kept, and older turns are only
    added when they share keywords with what the user just said.
  - Long-term facts: no duplicates, capped size, safe replace/remove.
"""

from services.redis_memory import MAX_TURNS, USER_FACTS_MAX, _keywords

# ─── Session history ─────────────────────────────────────────────────────────


class TestSessionHistory:
    async def test_empty_session_returns_empty_list(self, memory):
        assert await memory.get_messages("brand-new-session") == []

    async def test_add_turn_stores_both_messages(self, memory):
        await memory.add_turn("s1", "Hello!", "Hi there!")

        assert await memory.get_messages("s1") == [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]

    async def test_trims_to_max_turns_keeping_newest(self, memory):
        for i in range(MAX_TURNS + 3):
            await memory.add_turn("s3", f"user {i}", f"bot {i}")

        msgs = await memory.get_messages("s3")

        assert len(msgs) == MAX_TURNS * 2
        assert msgs[0]["content"] == "user 3"
        assert msgs[-1]["content"] == f"bot {MAX_TURNS + 2}"

    async def test_clear_only_affects_target_session(self, memory):
        await memory.add_turn("keep", "Keep me", "Kept!")
        await memory.add_turn("drop", "Drop me", "Dropped!")

        await memory.clear("drop")

        assert await memory.get_messages("keep") != []
        assert await memory.get_messages("drop") == []

    async def test_sessions_are_isolated(self, memory):
        await memory.add_turn("a", "A says hi", "Bot A")
        await memory.add_turn("b", "B says hi", "Bot B")

        assert (await memory.get_messages("a"))[0]["content"] == "A says hi"
        assert (await memory.get_messages("b"))[0]["content"] == "B says hi"

    async def test_history_expires(self, memory):
        await memory.add_turn("s1", "Hello", "Hi")

        assert await memory._redis.ttl("session:s1:messages") > 0

    async def test_health_returns_true(self, memory):
        assert await memory.health() is True


# ─── Context window (recency + keyword relevance) ────────────────────────────


class TestRelevantMessages:
    async def _seed(self, memory, turns: list[tuple[str, str]]) -> None:
        for user, bot in turns:
            await memory.add_turn("s", user, bot)

    async def test_small_history_is_returned_whole(self, memory):
        await self._seed(memory, [("u1", "b1"), ("u2", "b2")])

        msgs = await memory.get_relevant_messages("s", "anything")

        assert [m["content"] for m in msgs] == ["u1", "b1", "u2", "b2"]

    async def test_keeps_last_four_turns_and_adds_relevant_older_turn(self, memory):
        await self._seed(
            memory,
            [
                ("I love playing basketball", "Basketball is great!"),  # relevant, old
                ("The weather is cold", "Stay warm!"),  # irrelevant, old
                ("r1", "r1"),
                ("r2", "r2"),
                ("r3", "r3"),
                ("r4", "r4"),
            ],
        )

        msgs = await memory.get_relevant_messages("s", "Do you watch basketball?")
        contents = [m["content"] for m in msgs]

        assert contents[:2] == ["I love playing basketball", "Basketball is great!"]
        assert contents[2:] == ["r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4"]
        assert "The weather is cold" not in contents

    async def test_no_keyword_overlap_returns_only_recent(self, memory):
        await self._seed(memory, [(f"old topic {i}", "ok") for i in range(3)] + [(f"r{i}", "r") for i in range(4)])

        msgs = await memory.get_relevant_messages("s", "zebra")

        assert len(msgs) == 8

    def test_keywords_ignore_stop_words_and_short_words(self):
        assert _keywords("I want to go to the BASKETBALL game") == {"want", "basketball", "game"}


# ─── Long-term user facts ────────────────────────────────────────────────────


class TestUserFacts:
    async def test_add_and_get(self, memory):
        assert await memory.add_user_fact("u", "Learner's name is Charlie") is True

        assert await memory.get_user_facts("u") == ["Learner's name is Charlie"]

    async def test_duplicates_are_ignored_case_insensitively(self, memory):
        await memory.add_user_fact("u", "Learner likes jazz")

        assert await memory.add_user_fact("u", "  learner LIKES jazz ") is False
        assert len(await memory.get_user_facts("u")) == 1

    async def test_blank_fact_is_rejected(self, memory):
        assert await memory.add_user_fact("u", "   ") is False

    async def test_capped_dropping_oldest(self, memory):
        for i in range(USER_FACTS_MAX + 2):
            await memory.add_user_fact("u", f"fact {i}")

        facts = await memory.get_user_facts("u")

        assert len(facts) == USER_FACTS_MAX
        assert facts[0] == "fact 2"

    async def test_replace_keeps_position(self, memory):
        for f in ("a", "b", "c"):
            await memory.add_user_fact("u", f)

        assert await memory.replace_user_fact("u", 1, "B!") is True
        assert await memory.get_user_facts("u") == ["a", "B!", "c"]

    async def test_replace_with_bad_index_does_nothing(self, memory):
        await memory.add_user_fact("u", "a")

        assert await memory.replace_user_fact("u", 5, "x") is False
        assert await memory.replace_user_fact("u", -1, "x") is False
        assert await memory.get_user_facts("u") == ["a"]

    async def test_remove(self, memory):
        await memory.add_user_fact("u", "Learner likes jazz")

        assert await memory.remove_user_fact("u", "LEARNER LIKES JAZZ") is True
        assert await memory.get_user_facts("u") == []
        assert await memory.remove_user_fact("u", "missing") is False

    async def test_facts_are_per_user(self, memory):
        await memory.add_user_fact("alice", "Learner is Alice")

        assert await memory.get_user_facts("bob") == []
