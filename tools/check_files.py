"""
Catch source files that were cut off while being written.

Edits in this repo have been silently truncated before (commits 69ddb02, 2465f5c:
nodes.py, ws.py, redis_memory.py and app.js lost their endings and were
committed that way). Two of those four files still compiled, but none of them
ended with a newline, so that is checked first; Python and JS files are also
syntax-checked.

    python tools/check_files.py FILE...      # check these files (CI: every tracked file)
    python tools/check_files.py --staged     # check what `git commit` would record
    python tools/check_files.py --hook       # Claude Code hook: reads the tool call on stdin

Exit code 1 (2 in --hook mode, so Claude Code shows the message to the agent and
blocks a commit) when a file fails.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEXT_SUFFIXES = {
    ".py", ".js", ".html", ".css", ".md", ".ps1", ".bat", ".yml", ".yaml",
    ".toml", ".ini", ".cfg", ".conf", ".json", ".jsonl", ".txt", ".example", ".coveragerc", ".gitignore",
}  # fmt: skip
FIX = "Restore the missing end of the file (compare with `git diff`/`git show HEAD:<path>`), then check again."


def problems(path: Path) -> list[str]:
    if path.suffix not in TEXT_SUFFIXES and path.name not in TEXT_SUFFIXES:
        return []
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []  # deleted or renamed: nothing to check
    if not data:
        return []
    found = []
    if not data.endswith(b"\n"):
        found.append(f"does not end with a newline; last bytes: {data[-60:]!r}")
    if path.suffix == ".py" and sys.version_info >= (3, 11):  # repo code is 3.11; older parsers false-alarm
        try:
            compile(data, str(path), "exec", dont_inherit=True)
        except SyntaxError as exc:
            found.append(f"Python syntax error line {exc.lineno}: {exc.msg}")
    if path.suffix == ".js":
        node = shutil.which("node")
        if node is None:
            found.append("node not found, so the JS syntax was NOT checked")
        else:
            res = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
            if res.returncode:
                errors = [ln for ln in res.stderr.splitlines() if ln.startswith("SyntaxError")]
                found.append(errors[0] if errors else "JS syntax error (node --check)")
    return found


def _git_paths(*args: str) -> list[Path]:
    out = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [ROOT / line for line in out.splitlines() if line]


def changed_files(against: str) -> list[Path]:
    return _git_paths("diff", against, "--name-only", "--diff-filter=ACMR")


def files_from_hook(payload: dict) -> list[Path]:
    tool, args = payload.get("tool_name", ""), payload.get("tool_input") or {}
    if tool in ("Edit", "Write", "MultiEdit") and args.get("file_path"):
        path = Path(args["file_path"]).resolve()
        return [path] if path.is_relative_to(ROOT) else []  # scratch files elsewhere are not ours
    if tool in ("Bash", "PowerShell") and "git commit" in (args.get("command") or ""):
        # Runs before the command, so `git add x && git commit` hasn't staged x yet:
        # check everything that differs from HEAD, staged or not, and new files.
        return changed_files("HEAD") + _git_paths("ls-files", "--others", "--exclude-standard")
    return []


def report(paths: list[Path]) -> bool:
    ok = True
    for path in paths:
        for msg in problems(path):
            ok = False
            print(f"{path}: {msg}", file=sys.stderr)
    if not ok:
        print(FIX, file=sys.stderr)
    return ok


def main(argv: list[str]) -> int:
    if argv == ["--hook"]:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8-sig") or "{}")  # PowerShell pipes add a BOM
        return 0 if report(files_from_hook(payload)) else 2
    paths = changed_files("--cached") if argv == ["--staged"] else [Path(a) for a in argv]
    return 0 if report(paths) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
