"""
Git hooks for this repo (installed by dev.ps1: `git config core.hooksPath tools/githooks`).

    python tools/commit_checks.py pre-commit          # staged files intact, ruff, unit tests
    python tools/commit_checks.py commit-msg FILE     # Conventional Commits; eval numbers for prompt/model changes

Commits go straight to master, so these run before the commit exists rather than in CI.
Standard library only: the hook runs with whatever `python` is on PATH.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"

TYPES = ("feat", "fix", "test", "docs", "ci", "style", "refactor", "perf", "chore", "build", "revert")
SUBJECT = re.compile(rf"^({'|'.join(TYPES)})(\([\w./-]+\))?!?: \S")
GIT_GENERATED = re.compile(r'^(Merge |Revert "|fixup! |squash! |amend! )')

# The headline eval numbers (CLAUDE.md, "Prompt or model changes"), or an explicit opt-out.
EVAL_NUMBERS = ("recall", "false-positive", "correction accuracy", "ttft")
EVAL_OPT_OUT = re.compile(r"^Eval: n/a\b.*\S", re.M | re.I)


# --- commit-msg ---------------------------------------------------------------


def subject_problem(message: str) -> str | None:
    lines = [ln for ln in message.splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return "empty commit message"
    subject = lines[0]
    if GIT_GENERATED.match(subject) or SUBJECT.match(subject):
        return None
    return (
        f"subject is not a Conventional Commit: {subject!r}\n"
        f"  use `<type>(<scope>): <summary>` with type one of {', '.join(TYPES)}, e.g. `fix(graph): ...`"
    )


def _prompt_source(nodes_py: str) -> str:
    """Source text that determines SYSTEM_PROMPT: the assignment and the lines feeding it."""
    m = re.search(r"^_MARKER = .*$\n(?:.*\n)*?^SYSTEM_PROMPT = \((?:.*\n)*?^\)$", nodes_py, re.M)
    if m is None:
        m = re.search(r"^SYSTEM_PROMPT = \((?:.*\n)*?^\)$", nodes_py, re.M)
    return m.group(0) if m else nodes_py  # can't find it: treat any change as a prompt change


def _matching_lines(text: str, pattern: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if re.match(pattern, ln)]


MODEL_INPUTS = {
    # path: function(file text) -> the part that decides which prompt / model production uses
    "backend/graph/nodes.py": _prompt_source,
    "backend/graph/reply_stream.py": lambda t: _matching_lines(t, r"^GRAMMAR_MARKER\s*="),
    "backend/config.py": lambda t: _matching_lines(t, r"^\s*(\w+_model|llm_free_chain)\s*:"),
    ".env.example": lambda t: _matching_lines(t, r"^\s*(\w+_MODEL|LLM_FREE_CHAIN)\s*="),
}


def model_changes(old: dict[str, str | None], new: dict[str, str | None]) -> list[str]:
    """Paths whose prompt/model-deciding part differs between two versions of the tree."""
    changed = []
    for path, extract in MODEL_INPUTS.items():
        before, after = old.get(path), new.get(path)
        if before == after:
            continue
        if before is None or after is None or extract(before) != extract(after):
            changed.append(path)
    return changed


def eval_problem(message: str, changed: list[str]) -> str | None:
    if not changed or EVAL_OPT_OUT.search(message):
        return None
    missing = [w for w in EVAL_NUMBERS if w not in message.lower()]
    if not missing:
        return None
    return (
        f"this commit changes the prompt or a model ({', '.join(changed)}) but the message lacks: {', '.join(missing)}\n"
        "  run `python -m evals.run_eval` before and after and put recall, false-positive rate, correction\n"
        "  accuracy and TTFT p50 in the message, or add a line `Eval: n/a <why the model's input is unchanged>`"
    )


def _git_show(spec: str) -> str | None:
    res = subprocess.run(["git", "show", spec], cwd=ROOT, capture_output=True)
    return res.stdout.decode("utf-8", "replace").replace("\r\n", "\n") if res.returncode == 0 else None


def commit_msg(path: str) -> int:
    message = Path(path).read_text(encoding="utf-8", errors="replace")
    old = {p: _git_show(f"HEAD:{p}") for p in MODEL_INPUTS}
    new = {p: _git_show(f":{p}") for p in MODEL_INPUTS}
    problems = [p for p in (subject_problem(message), eval_problem(message, model_changes(old, new))) if p]
    for p in problems:
        print(f"commit-msg: {p}", file=sys.stderr)
    return 1 if problems else 0


# --- pre-commit ---------------------------------------------------------------


def venv_python() -> Path | None:
    for rel in ("Scripts/python.exe", "bin/python"):
        p = BACKEND / ".venv" / rel
        if p.exists():
            return p
    return None


def pre_commit() -> int:
    steps = [("staged files intact", [sys.executable, str(ROOT / "tools/check_files.py"), "--staged"], ROOT)]
    py = venv_python()
    if py is None:
        print(
            "pre-commit: backend/.venv not found, so ruff and the unit tests can't run. Create it once:\n"
            "  py -3.11 -m venv backend/.venv; backend/.venv/Scripts/pip install -r backend/requirements-test.txt",
            file=sys.stderr,
        )
        return 1
    steps += [
        ("ruff check", [str(py), "-m", "ruff", "check", "--quiet", "."], BACKEND),
        ("ruff format", [str(py), "-m", "ruff", "format", "--check", "--quiet", "."], BACKEND),
        ("unit tests", [str(py), "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header", "tests/unit"], BACKEND),
    ]
    for name, cmd, cwd in steps:
        res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode:
            print(f"pre-commit: {name} failed\n{(res.stdout + res.stderr)[-3000:]}", file=sys.stderr)
            return 1
    return 0


def main(argv: list[str]) -> int:
    if argv[:1] == ["pre-commit"]:
        return pre_commit()
    if argv[:1] == ["commit-msg"] and len(argv) == 2:
        return commit_msg(argv[1])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
