"""
mlj/provenance.py — content-addressed CODE_VERSION (audit M01). Standard library only, so remote_sync.sh can run it
with any python3 before pushing, and every mlj process can recompute it at run time.

CODE_VERSION = "src-sha256:<hex>" over the PUSHED SOURCE FILES:
  poc, direction0..direction4, src  (recursive *.py; skipping results/, __pycache__/, outdated*/ — the rsync excludes)
  direction5/*.py                   (top level only)
  direction5/mlj/*.py               (the harness)
digest = sha256 of "relpath\\0sha256(content)\\n" lines in sorted relpath order. A file present only on one side (e.g.
a stale file left on the remote, since push does not --delete) changes the hash: the hash identifies the code that is
actually importable there.

EXEC_CONFIG = "exec-sha256:<hex>" over the execution configuration (daemon, shared state module, wrapper, start/watchdog/sync scripts, queue,
slots, load_max), with the local/remote file-name mapping of remote_sync.sh push (R2-N04).

CLI:  python3 direction5/mlj/provenance.py [--side local|remote]      # print source hash + exec hash
      python3 direction5/mlj/provenance.py --write FILE               # CODE_VERSION.txt: src hash, exec hash, git, UTC
      (remote_sync.sh verify recomputes both on the server with --side remote and compares)
"""
from __future__ import annotations

import hashlib, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT_DIRS = ["poc", "direction0", "direction1", "direction2", "direction3", "direction4", "src"]
SKIP = ("results", "__pycache__")


def source_files(repo=REPO):
    out = []
    for d in ROOT_DIRS:
        base = repo / d
        if not base.exists():
            continue
        for p in base.rglob("*.py"):
            parts = p.relative_to(repo).parts[:-1]
            if any(x in SKIP or x.startswith("outdated") for x in parts):
                continue
            out.append(p)
    out += sorted((repo / "direction5").glob("*.py"))
    out += sorted((repo / "direction5" / "mlj").glob("*.py"))
    return sorted(set(out), key=lambda p: p.relative_to(repo).as_posix())


def source_hash(repo=REPO):
    h = hashlib.sha256()
    files = source_files(repo)
    for p in files:
        h.update(f"{p.relative_to(repo).as_posix()}\0{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
    return "src-sha256:" + h.hexdigest(), len(files)


# audit R2-N04: execution-configuration hash, separate from the source hash. Logical name -> (local path, remote path):
# push renames queue_rtx.json -> queue.json, rtx_slots.txt -> slots.txt, rtx_load_max.txt -> load_max.txt.
_O = "direction5/orchestrator_rtx"
EXEC_FILES = {
    "orchestrate.py": (f"{_O}/orchestrate.py", f"{_O}/orchestrate.py"),
    "jobwrap.py": (f"{_O}/jobwrap.py", f"{_O}/jobwrap.py"),
    "orchstate.py": (f"{_O}/orchstate.py", f"{_O}/orchstate.py"),
    "start.sh": (f"{_O}/start.sh", f"{_O}/start.sh"),
    "watchdog_rtx.sh": (f"{_O}/watchdog_rtx.sh", f"{_O}/watchdog_rtx.sh"),
    "remote_sync.sh": (f"{_O}/remote_sync.sh", f"{_O}/remote_sync.sh"),
    "queue": (f"{_O}/queue_rtx.json", f"{_O}/queue.json"),
    "slots": (f"{_O}/rtx_slots.txt", f"{_O}/slots.txt"),
    "load_max": (f"{_O}/rtx_load_max.txt", f"{_O}/load_max.txt"),
}


def exec_hash(repo=REPO, side="local"):
    """sha256 over (logical name, sha256(content) or MISSING) of the execution configuration files."""
    h = hashlib.sha256(); k = 0 if side == "local" else 1
    for name in sorted(EXEC_FILES):
        p = repo / EXEC_FILES[name][k]
        d = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "MISSING"
        h.update(f"{name}\0{d}\n".encode())
    return "exec-sha256:" + h.hexdigest()


def git_head(repo=REPO):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo), stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def main():
    args = sys.argv[1:]
    side = "remote" if "--side" in args and args[args.index("--side") + 1] == "remote" else "local"
    hv, n = source_hash(); ev = exec_hash(side=side)
    if "--write" in args:
        Path(args[args.index("--write") + 1]).write_text(
            f"{hv}\n{ev}\nfiles: {n}\ngit: {git_head()}\n{time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC\n")
    print(hv); print(ev)


if __name__ == "__main__":
    main()
