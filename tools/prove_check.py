"""
Prove a check catches the mistake it is for: apply a deliberate violation, run the
check, expect it to FAIL, then restore the file byte for byte.

    python tools/prove_check.py FILE OLD NEW -- COMMAND...

OLD must occur exactly once in FILE (use NEW="" to delete). Exit code 0 means the
check failed as it should; 1 means the violation slipped through. The file is
restored even if the command crashes, from memory, so uncommitted edits survive.
Used for the "fails without it" proof that comes with every new check.
"""

import subprocess
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if "--" not in argv or len(argv[: argv.index("--")]) != 3:
        print(__doc__)
        return 2
    sep = argv.index("--")
    path, old, new = Path(argv[0]), argv[1], argv[2]  # literal text, no escape processing
    command = argv[sep + 1 :]
    original = path.read_bytes()
    text = original.decode("utf-8")
    if "\r\n" in text:  # Windows checkout (autocrlf): match the file's line endings
        old, new = (s.replace("\r\n", "\n").replace("\n", "\r\n") for s in (old, new))
    if text.count(old) != 1:
        print(f"OLD occurs {text.count(old)} times in {path}, need exactly 1: {old!r}")
        return 2
    try:
        path.write_bytes(text.replace(old, new).encode("utf-8"))
        print(f"violation: {path}: {old!r} -> {new!r}")
        result = subprocess.run(command)
    finally:
        path.write_bytes(original)
    if result.returncode != 0:
        print(f"PROVEN: check failed on the violation (exit {result.returncode}); {path} restored")
        return 0
    print(f"NOT PROVEN: check passed despite the violation; {path} restored")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
