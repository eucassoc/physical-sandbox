"""The episodes of the trials run into the work folder (``trials/<name>/``, by ``psbx sim trial run``), offered on
the stage: each by its trial, its number and how it ended, and opened as a record of its own."""
from __future__ import annotations

import json
from pathlib import Path

_RESULTS = ("success", "fail", "unknown")


def _lines(trial: Path) -> list:
    """The lines of a trial's ``episodes.jsonl`` that name an episode whose recording is in the trial's own folder."""
    try:
        text = (trial / "episodes.jsonl").read_text(encoding="utf-8")
    except OSError:
        return []
    out, root = [], trial.resolve()
    for raw in text.splitlines():
        try:
            line = json.loads(raw)
            episode, result, record = line["episode"], line["result"], line["record"]
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(episode, bool) or not isinstance(episode, int) or result not in _RESULTS or not isinstance(record, str):
            continue
        path = (trial / record).resolve()
        if path.is_relative_to(root) and path.is_file():
            out.append((line, path))
    return out


def list_episodes(work) -> list:
    """``[{trial, episode, result, reason?}]``, by trial then number (``reason``: why one did not succeed)."""
    out = []
    for folder in sorted(p.parent for p in (Path(work) / "trials").glob("*/episodes.jsonl")):
        for line, _ in sorted(_lines(folder), key=lambda found: found[0]["episode"]):
            row = {"trial": folder.name, "episode": line["episode"], "result": line["result"]}
            if isinstance(line.get("reason"), str) and line["reason"] and line["result"] != "success":
                row["reason"] = line["reason"]
            out.append(row)
    return out


def episode_record(work, trial, episode) -> dict:
    """One episode's recording as a record of its own (named ``<trial> #<n>``, with where it came from);
    LookupError when there is no such episode. The trial's own file is not changed."""
    if not isinstance(trial, str) or not trial or "/" in trial or "\\" in trial or trial in (".", "..") \
            or isinstance(episode, bool) or not isinstance(episode, int):
        raise LookupError("no such episode")
    folder = Path(work) / "trials" / trial
    found = next(((line, path) for line, path in _lines(folder) if line["episode"] == episode), None)
    if not found:
        raise LookupError(f"{trial} has no episode {episode}")
    line, path = found
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LookupError(f"{trial} #{episode}: {e}") from e
    if not isinstance(record, dict):
        raise LookupError(f"{trial} #{episode} is not a record")
    return {**record, "name": f"{trial} #{episode}", "source": {"trial": trial, "episode": episode, "seed": line.get("seed"), "result": line["result"]}}
