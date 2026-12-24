"""Keeps answer files out of reach of the code a lesson runs.

A lesson ends with an honest question: was his answer right? The files that could tell him
beforehand (the ten published answers, our scored runs, the showcase write-ups) are on the same
disk as his Python session. ``install`` runs inside that session and refuses:

* opening or listing anything in the repo except the chat's own folder, the question's data
  files and the installed code;
* the network and other programs, which could reach the same answers.

It is a Python audit hook, so it also covers pandas and pathlib, and it can't be removed once
set. It is a guard against looking something up, not a sandbox: native code that opens a file
without Python (pyarrow's own reader, for one) isn't seen.
"""

from __future__ import annotations

import os
import sys

FILE_EVENTS = {"open", "os.listdir", "os.scandir"}
BLOCKED_EVENTS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty",
                  "socket.getaddrinfo", "socket.gethostbyname", "urllib.Request"}


def install(blocked: list[str], allowed: list[str]) -> None:
    """Refuse paths under ``blocked`` unless they are also under ``allowed``."""
    closed = [os.path.realpath(p) for p in blocked]
    opened = [os.path.realpath(p) for p in allowed]
    realpath, fsdecode, sep = os.path.realpath, os.fsdecode, os.sep

    def under(path: str, roots: list[str]) -> bool:
        return any(path == root or path.startswith(root + sep) for root in roots)

    def hook(event: str, args: tuple) -> None:
        if event in FILE_EVENTS:
            target = args[0] if args else None
            if target is None:
                target = "."
            if isinstance(target, int):  # an already open file descriptor
                return
            path = realpath(fsdecode(target))
            if under(path, closed) and not under(path, opened):
                raise PermissionError(f"{path} is off limits in a lesson: use the files in datasets/")
        elif event in BLOCKED_EVENTS or (event == "socket.connect" and isinstance(args[1], tuple)):
            raise PermissionError("Lessons run without the network and without other programs")

    sys.addaudithook(hook)
