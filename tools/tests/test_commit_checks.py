"""python -m unittest discover -s tools/tests   (standard library only; dev.ps1 test and CI run it)"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from commit_checks import eval_problem, model_changes, subject_problem  # noqa: E402

PROMPT = '''_MARKER = GRAMMAR_MARKER.strip()
SYSTEM_PROMPT = (
    "You are a partner. "
    f"{_MARKER} By the way"
)
'''
NUMBERS = "recall 0.97 -> 0.98, false-positive 0 -> 0, correction accuracy 0.98, TTFT p50 0.52 s"


class Subject(unittest.TestCase):
    def test_conventional_subjects_pass(self):
        for s in ("fix(graph): x", "feat: x", "test: x", "docs(claude): x", "refactor(evals)!: x", "ci: x"):
            self.assertIsNone(subject_problem(s + "\n\nbody"), s)

    def test_git_generated_subjects_pass(self):
        for s in ('Revert "fix: x"', "Merge branch 'a'", "fixup! fix: x"):
            self.assertIsNone(subject_problem(s), s)

    def test_other_subjects_fail_and_name_the_format(self):
        for s in ("Update demo link in README", "fixed the bug", "Fix: x", "feature(ui): x", "fix:x", "fix(): x"):
            problem = subject_problem(s)
            self.assertIsNotNone(problem, s)
            self.assertIn("<type>(<scope>): <summary>", problem)

    def test_comment_lines_are_ignored(self):
        self.assertIsNone(subject_problem("# Please enter the commit message\nfix: x\n"))
        self.assertIsNotNone(subject_problem("# only comments\n"))


class ModelChanges(unittest.TestCase):
    def test_prompt_text_change_is_a_model_change(self):
        old = {"backend/graph/nodes.py": "x = 1\n" + PROMPT}
        new = {"backend/graph/nodes.py": "x = 1\n" + PROMPT.replace("a partner", "a friendly partner")}
        self.assertEqual(model_changes(old, new), ["backend/graph/nodes.py"])

    def test_other_edits_in_nodes_py_are_not(self):
        old = {"backend/graph/nodes.py": "x = 1\n" + PROMPT}
        new = {"backend/graph/nodes.py": "x = 2\n" + PROMPT}
        self.assertEqual(model_changes(old, new), [])

    def test_model_default_and_chain_changes(self):
        cfg = 'ollama_model: str = "a"\nllm_free_chain: str = "groq,gemini"\nredis_url: str = "r"\n'
        cases = {
            'ollama_model: str = "b"': True,
            'llm_free_chain: str = "gemini,groq"': True,
            'redis_url: str = "s"': False,
        }
        for line, expected in cases.items():
            key = line.split(":")[0]
            new_cfg = "\n".join(line if ln.startswith(key) else ln for ln in cfg.splitlines()) + "\n"
            changed = model_changes({"backend/config.py": cfg}, {"backend/config.py": new_cfg})
            self.assertEqual(changed == ["backend/config.py"], expected, line)

    def test_marker_and_env_example(self):
        self.assertEqual(
            model_changes(
                {"backend/graph/reply_stream.py": 'GRAMMAR_MARKER = "\\nGRAMMAR:"\n', ".env.example": "LLM_FREE_CHAIN=a\n"},
                {"backend/graph/reply_stream.py": 'GRAMMAR_MARKER = "\\nFIX:"\n', ".env.example": "LLM_FREE_CHAIN=b\n"},
            ),
            ["backend/graph/reply_stream.py", ".env.example"],
        )


class EvalNumbers(unittest.TestCase):
    changed = ["backend/graph/nodes.py"]

    def test_model_change_without_numbers_fails(self):
        problem = eval_problem("feat(graph): better prompt\n", self.changed)
        self.assertIn("recall", problem)
        self.assertIn("Eval: n/a", problem)

    def test_partial_numbers_fail(self):
        self.assertIn("ttft", eval_problem("feat: x\n\nrecall 0.9, false-positive 0, correction accuracy 1", self.changed))

    def test_numbers_or_opt_out_pass(self):
        self.assertIsNone(eval_problem(f"feat: x\n\n{NUMBERS}\n", self.changed))
        self.assertIsNone(eval_problem("refactor: x\n\nEval: n/a prompt text byte-identical\n", self.changed))

    def test_bare_opt_out_without_reason_fails(self):
        self.assertIsNotNone(eval_problem("refactor: x\n\nEval: n/a\n", self.changed))

    def test_no_model_change_needs_nothing(self):
        self.assertIsNone(eval_problem("docs: x\n", []))


if __name__ == "__main__":
    unittest.main()
