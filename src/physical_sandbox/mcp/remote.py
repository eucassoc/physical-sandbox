"""The MCP server for remote use: only tools that take numbers and JSON and answer numbers, served over HTTP.

``server.py`` is the MCP server a person runs on their own computer (``psbx mcp``, on stdio): its tools open photos,
cut objects out with SAM, read and write site folders, pull catalog items into the cache and work on the running
stage. This one is the same code started another way, for a server that other people's agents reach over the
network (``psbx mcp --remote``): what it is given must not be a picture of somebody's room, and a path must not be
read on the server. So it serves only these tools, each built from the same functions the local tools use:

- ``ps_floor_solve``: the camera from a floor's four corners in pixels and its two edge lengths (the local
  screen's own floor solve, ``fit_screen.floor_grid``), with the floor grid in pixels.
- ``ps_floor_points``: where pixels on the floor stand in metres, on that same solved floor (``Camera.floor_point``,
  as ``site.locate_objects`` places an object from its ground points). The agent finds the pixels on its own device.
- ``ps_task_check``: task rules checked against a recording, both given as JSON (``task.check``): reach, inside,
  distance, speed, joint, yaw and noHit between robots, with their sizes given.
- ``ps_catalog_search``: the PS.com catalog's public items (never with a token kept on the server).

It keeps nothing: no file is opened or written, the photo cache and the site folder's ``.work`` are not used, and
it runs stateless (no session is kept between requests). A refused input is answered in the result, not raised,
so the MCP SDK does not log its message (which may quote the input), and the server logs at WARNING only.

Not here, and why: every tool that takes a photo, a video or a file path (``ps_fit_floor``, ``ps_objects_propose``,
``ps_site_decide``, ``ps_compare``, ``ps_site_place``, ``ps_site_status``, ``ps_machine_check``, ``ps_catalog_push``,
``ps_catalog_pull``), the screens' part tools, the PS.com list tools (they use the token kept on the computer) and
the stage tools (they call ``psbx stage`` on the person's own computer). ``docs/remote-mcp.md`` lists them.
"""
from __future__ import annotations

import argparse
import functools
import inspect
import json
import logging
import math

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.transport_security import TransportSecuritySettings
except ImportError as e:  # pragma: no cover
    raise ImportError("The MCP server needs the [mcp] extra: pip install 'physical-sandbox[mcp]'") from e

from .. import __version__

NAME = "physical-sandbox-remote"
MAX_POINTS = 200  # points per ps_floor_points call
MAX_SIDE = 20000  # pixels: a picture's width or height, as numbers only

# The names the tools' inputs must never have here: what would make the server open a file or take a picture
PATHLIKE = ("path", "dir", "image", "video", "urdf", "file")

log = logging.getLogger(__name__)


def _json(d) -> str:
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"))


def _refused(reason: str) -> str:
    return _json({"ok": False, "reason": reason})


def _size(width, height) -> tuple[int, int]:
    """A picture's size as two whole numbers of pixels (the picture itself never comes here)."""
    out = []
    for name, v in (("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a number of pixels")
        n = int(round(v))
        if not 0 < n <= MAX_SIDE:
            raise ValueError(f"{name} must be 1 to {MAX_SIDE} pixels")
        out.append(n)
    return out[0], out[1]


# ---- the tools ----

def ps_floor_solve(width: float, height: float, corners: list[dict], edgesM: list[float]) -> str:
    from ..fit_screen import floor_grid

    try:
        w, h = _size(width, height)
    except ValueError as e:
        return _refused(f"bad-input: {e}")
    return _json(floor_grid(w, h, corners, edgesM))


def ps_floor_points(width: float, height: float, corners: list[dict], edgesM: list[float],
                    points: list[dict]) -> str:
    from ..fit_screen import check_corners, check_edges
    from ..floor import solve_floor

    try:
        w, h = _size(width, height)
        px, edges = check_corners(corners), check_edges(edgesM)
        if not isinstance(points, list) or not points or len(points) > MAX_POINTS:
            raise ValueError(f"points must be 1 to {MAX_POINTS} {{name, u, v}}")
        asked = []
        for i, p in enumerate(points):
            if not isinstance(p, dict):
                raise ValueError(f"points[{i}] must be {{name, u, v}}")
            name = p.get("name", str(i))
            u, v = p.get("u"), p.get("v")
            if not isinstance(name, str) or not name or len(name) > 64:
                raise ValueError(f"points[{i}].name must be a short name")
            if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in (u, v)):
                raise ValueError(f"points[{i}] needs u and v in pixels")
            asked.append((name, float(u), float(v)))
    except ValueError as e:
        return _refused(f"bad-input: {e}")
    sol = solve_floor(w, h, px, edges)
    if sol.camera is None:
        return _refused(sol.reason)
    out = []
    for name, u, v in asked:
        p = sol.camera.floor_point(u, v)
        out.append({"name": name, "u": u, "v": v,
                    "xyM": None if p is None else [round(float(p[0]), 4), round(float(p[1]), 4)]})
    return _json({"ok": True, "points": out, "residualPx": round(float(sol.residual_px), 2),
                  "mirrored": bool(sol.mirrored),
                  "cornersM": [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in sol.corners_m]})


def ps_task_check(rules: dict, record: dict | None = None, sizes: dict | None = None) -> str:
    from ..errors import InputError
    from ..task import RESULT_FORMAT, TaskError, check, load_task

    # Only JSON here: a string would be read as a file path by load_task and load_tracks
    if not isinstance(rules, dict):
        return _json({"error": {"pointer": "/", "reason": "noRules"}})
    if record is not None and not isinstance(record, dict):
        return _json({"error": {"pointer": "/record", "reason": "wrongFormat"}})
    if sizes is not None and not isinstance(sizes, dict):
        return _json({"error": {"pointer": "/sizes", "reason": "wrongFormat"}})
    try:
        task = load_task(rules)
        if record is None:
            return _json({"format": RESULT_FORMAT, "verdict": "valid", "rules": task.ids})
        return _json(check(task, record, sizes=sizes or {}))
    except TaskError as e:
        return _json({"error": {"pointer": e.pointer, "reason": e.reason}})
    except (InputError, ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        # a recording that is not one: the reason by its kind only (the message may quote the input)
        return _json({"error": {"pointer": "/record", "reason": "unreadable", "kind": type(e).__name__}})


def ps_catalog_search(q: str = "", category: str | None = None, kind: str | None = None) -> str:
    from .. import catalog
    from ..errors import CatalogError

    try:
        # token=None: the public catalog only, whatever account the server's computer is signed in to
        return _json({"items": catalog.search(q, category=category, kind=kind, token=None)})
    except CatalogError:
        return _refused("catalog-unreachable")


TOOLS = [
    (ps_floor_solve, "Solve the camera of a picture from the floor's four corners in pixels and the floor's two edge "
                     "lengths, and give a floor grid in the picture's pixels (1 m, or 10 cm on a floor under 2 m). "
                     "No picture is sent: width and height are its size in pixels, corners four {u, v} going round "
                     "(1->2 is edgesM[0] metres long, 2->3 edgesM[1]). Answers ok, lines (each a list of [u, v] or "
                     "null for a point behind the camera), stepM, residualPx (how far the solved corners land from "
                     "the given ones), fovDeg and mirrored (the corners went round the other way); or ok false and "
                     "reason ('flat' when the floor is seen square-on, 'bad-input: ...')."),
    (ps_floor_points, "Where points of a picture stand on its floor, in metres: the camera is solved from the floor's "
                      "four corners as ps_floor_solve does, and each point's ray meets the floor (z = 0). The floor "
                      "frame has corner 1 at (0, 0), corner 2 on +x (edgesM[0] metres away) and corner 3 at "
                      "(edgesM[0], edgesM[1]) (or with y negative when mirrored). Give a thing's point where it "
                      "touches the floor (the middle of its bottom edge, say), found on the person's own device: no "
                      "picture is sent. points: up to 200 {name, u, v}. Answers ok, points ({name, u, v, xyM: [x, y] "
                      "or null when the ray never meets the floor in front of the camera}), residualPx, mirrored and "
                      "cornersM; or ok false and reason."),
    (ps_task_check, "Check a recording against task rules (physical-sandbox.task/1: places, and rules under goal, "
                    "always, never and order; conditions inside, reach, distance, speed, joint, yaw, noHit, all, any, "
                    "not), both given as JSON: rules the task itself, record a version 3 recording (its devices, "
                    "names and traces of position, yaw and joints over time). It answers, rule by rule, pass, fail "
                    "(the first frame, a reason key and the numbers then) or unknown (why it cannot be told); the "
                    "whole fails when any rule fails. Without record only the rules' shape is checked. Rules that "
                    "cannot be used come back as error {pointer, reason}. It checks what the recording replays, "
                    "with no physics. noHit between robots needs sizes {name: {lengthM, widthM, heightM}} (here "
                    "only the sizes given are used; a robot without one is unknown); buildings and street furniture "
                    "cannot be told here (solidsNotGiven). Say what is unknown as unknown, not as passed."),
    (ps_catalog_search, "Search the PS.com catalog's public machines and other items by text, category or kind "
                        "(machine, object, record). Each item has its ref (handle/name), what it is and its size "
                        "when known."),
]


def _quiet(fn):
    """A tool that answers any failure in its result by the error's kind only: the SDK would log the message (and
    the traceback), and a message may quote what the caller sent."""
    @functools.wraps(fn)
    def run(*args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - nothing of the input may reach a log
            log.warning("%s failed: %s", fn.__name__, type(e).__name__)
            return _refused(f"failed: {type(e).__name__}")
    run.__signature__ = inspect.signature(fn)
    return run


def build(log_level: str = "WARNING") -> MCPServer:
    """A server with the remote tools only (no screens: an MCP Apps screen would need the photo)."""
    mcp_server = MCPServer(NAME, version=__version__, log_level=log_level)
    for fn, description in TOOLS:
        mcp_server.tool(description=description)(_quiet(fn))
    return mcp_server


server = build()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="psbx mcp --remote", description="Serve the remote MCP tools over HTTP.")
    p.add_argument("--host", default="127.0.0.1", help="the address to listen on (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="the port (default 8000)")
    p.add_argument("--path", default="/mcp", help="the MCP endpoint's path (default /mcp)")
    p.add_argument("--allowed-host", action="append", default=[], metavar="HOST[:PORT]",
                   help="a Host header to accept (repeatable; e.g. mcp.example.com). Given, others are refused")
    p.add_argument("--stdio", action="store_true", help="serve the same tools on stdio instead (for trying it)")
    args = p.parse_args(argv)
    if args.stdio:
        server.run("stdio")
        return
    security = None
    if args.allowed_host:
        security = TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=args.allowed_host,
                                             allowed_origins=[f"https://{h}" for h in args.allowed_host])
    # stateless with JSON answers: no session is kept, so any number of copies can stand behind a load balancer
    server.run("streamable-http", host=args.host, port=args.port, streamable_http_path=args.path,
               stateless_http=True, json_response=True, transport_security=security)


if __name__ == "__main__":
    main()
