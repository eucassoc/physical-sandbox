"""Where the running stage is, for psbx's MCP server (``psbx mcp``, another process started by the agent's host).

``psbx stage`` writes ``stage.json`` in the cache folder (``PS_CACHE_DIR``, default ``~/.cache/physical-sandbox``):
its address (``url``, without the page's token), the agent key (``agentKey``: it opens only the calls the agent's
tools make, never the person's switch 「エージェントに映像を渡す」 or the sign-in; see ``server.py``), its pid and its
work folder. The key lets a caller in, so the file is readable by this user only (0600), and it is taken away when the
stage ends. One stage at a time is found: the last one started.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .. import catalog


def stage_file() -> Path:
    return catalog.cache_root() / "stage.json"


def write(url: str, work, agent_key: str, pid: int | None = None) -> Path:
    """Write where this stage is, for this user only (created 0600, then renamed over any earlier one)."""
    file = stage_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps({"url": url, "agentKey": agent_key, "pid": pid if pid is not None else os.getpid(), "work": str(work),
                       "startedAt": int(time.time() * 1000)}) + "\n"
    tmp = file.with_name(f".{file.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.chmod(tmp, 0o600)  # whatever the umask or an earlier file of that name
        os.replace(tmp, file)
    finally:
        tmp.unlink(missing_ok=True)
    return file


def _alive(pid) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # there, though not this user's
        return True
    except OSError:
        return False
    return True


def read() -> dict | None:
    """``{url, agentKey, pid, work}`` of the running stage, or None: no file, one that cannot be read, or its process is gone."""
    try:
        kept = json.loads(stage_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(kept, dict) or not isinstance(kept.get("url"), str) or not kept["url"].startswith("http://127.0.0.1:") \
            or not isinstance(kept.get("agentKey"), str) or not kept["agentKey"]:
        return None
    return kept if _alive(kept.get("pid")) else None


def remove(pid: int | None = None) -> None:
    """Take the file away when it is this stage's (another stage started since keeps its own)."""
    file = stage_file()
    try:
        kept = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(kept, dict) and kept.get("pid") == (pid if pid is not None else os.getpid()):
        file.unlink(missing_ok=True)
