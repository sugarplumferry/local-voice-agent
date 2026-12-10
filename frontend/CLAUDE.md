# Frontend

UI decisions (is this the learner or the agent's echo; does an utterance continue the turn; which server messages are stale) go in `turn-policy.js`, which has no DOM and is unit-tested with `node --test`, not in `app.js`.
