"""The ``psbx`` command: compare two motions on a site in one go, fit a site, fetch weights, serve MCP."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .errors import InputError


def _spec_error(spec: str, why: str) -> InputError:
    return InputError(f"{spec!r}: {why}")


def _reading(what: str, fn, *args):
    """Run a step that reads the user's own file; a file that is missing or not what it should be is bad input
    (named by ``what``), not a fault of the tool."""
    try:
        return fn(*args)
    except InputError:
        raise
    except FileNotFoundError as e:
        raise InputError(f"{what}: no such file {e.filename or ''}".rstrip()) from e
    except (ValueError, KeyError, TypeError, AttributeError) as e:  # JSON that is not the expected shape, etc.
        raise InputError(f"{what}: {_one_line(e)}") from e


def _split_label(spec: str) -> tuple[str, str | None]:
    """``path#label``; a path that exists as written (a ``#`` in its name) is taken whole."""
    if Path(spec).expanduser().is_file() or "#" not in spec:
        return spec, None
    path, label = spec.rsplit("#", 1)
    return path, label


def _load_motion(spec: str, scene, notes: list[str] | None = None):
    """One motion from a ``--a``/``--b`` spec. Returns (motion, lerobot) with lerobot = (dir, episode) or None.

    With ``notes`` (a list the caller wants told what was assumed), a record whose only motion drives a machine
    that the scene does not place is read over onto the scene's only machine (a record made for another stand of
    the same robot) and ``notes`` gets a line saying so; without it the motion stays as the record has it and
    ``_check_motions`` refuses it. A record with several motions is never guessed at: the names are listed."""
    import dataclasses

    from .motion import load_record, motion_from_lerobot

    if spec.startswith("lerobot:"):
        body = spec[len("lerobot:"):]
        directory, sep, episode = body.rpartition("#")
        if not sep or not episode.strip().lstrip("-").isdigit():
            raise _spec_error(spec, "use lerobot:<dataset_dir>#<episode number>")
        if len(scene.machines) != 1:
            names = ", ".join(sorted(scene.machines)) or "none"
            raise _spec_error(spec, f"a LeRobot motion needs a scene with exactly one placed machine; "
                                    f"this scene has {len(scene.machines)} ({names})")
        if not (Path(directory).expanduser() / "meta" / "info.json").is_file():
            raise _spec_error(spec, f"{directory!r} is not a LeRobot dataset folder (no meta/info.json)")
        (mid, placed), = scene.machines.items()
        motion = motion_from_lerobot(directory, int(episode), machine=placed.machine, machine_name=mid)
        return motion, (directory, int(episode))
    path, label = _split_label(spec)
    motions = _reading(f"--a/--b {path!r}", load_record, path)
    if not motions:
        raise _spec_error(spec, "the recording has no motion with joint angles")
    chosen = motions[0]
    if label is not None:
        for m in motions:
            if m.label == label:
                chosen = m
                break
        else:
            raise _spec_error(spec, f"no motion labelled {label!r} (it has: {', '.join(repr(m.label) for m in motions)})")
    if chosen.machine not in scene.machines and len(scene.machines) == 1:
        (mid, _), = scene.machines.items()
        if len(motions) > 1:
            products = ", ".join(repr(m.machine) for m in motions)
            raise _spec_error(spec, f"the recording drives {products}, not the scene's machine {mid!r}: "
                                    f"it has more than one motion, so none is taken for {mid!r}")
        if notes is not None:
            notes.append(f"記録の機器 '{chosen.machine}' をシーンの機器 '{mid}' として読み込みました")
            chosen = dataclasses.replace(chosen, machine=mid)
    return chosen, None


def _check_motion(scene, m) -> None:
    """One motion must fit the scene: its machine is placed and its joints are that machine's (bad input
    otherwise, with the names to fix it)."""
    placed = scene.machines.get(m.machine)
    if placed is None:
        raise InputError(f"the motion {m.label!r} drives machine {m.machine!r}, which is not placed in the "
                         f"scene (placed: {', '.join(sorted(scene.machines)) or 'none'})")
    if list(m.joint_names) != list(placed.machine.joint_names):
        raise InputError(f"the motion {m.label!r} has joints {list(m.joint_names)}, the machine {m.machine!r} "
                         f"has {list(placed.machine.joint_names)}")


def _check_motions(scene, a, b) -> None:
    """The motions must fit the scene and each other: bad input otherwise (with the names to fix it)."""
    for m in (a, b):
        _check_motion(scene, m)
    if a.machine != b.machine:
        raise InputError(f"the motions drive different machines: {a.machine!r} and {b.machine!r}")
    if list(a.joint_names) != list(b.joint_names):
        raise InputError(f"the motions have different joints: {list(a.joint_names)} and {list(b.joint_names)}")


def _lerobot_picture(a_lerobot, camera: str, flag: str, given: bool) -> tuple:
    """(mp4, start_s, cap_s) of A's own recording through the dataset camera ``camera``. ``flag`` names the option
    that picks the dataset camera, for the message when the dataset has no camera of that name (``given`` says
    whether the caller named it, or it fell back to the site camera's name)."""
    from .errors import InputKeyError
    from .lerobot import lerobot_video

    try:
        video, start_s, to_s = lerobot_video(*a_lerobot, camera)
    except InputKeyError as e:
        hint = "" if given else f" (the site camera's name was used: name the dataset's camera with {flag})"
        raise InputKeyError(f"{e}{hint}") from e
    return video, start_s, to_s - start_s  # the file goes on into the next episode: stop where A's episode ends


def _own_episode_span(a_lerobot, video, camera: str | None):
    """When an explicit picture is A's own episode file: (start_s, cap_s) of that episode in it, else None.
    ``camera`` names the dataset camera when given; otherwise each of the dataset's cameras is tried."""
    from .lerobot import lerobot_cameras, lerobot_video

    given = Path(str(video)).expanduser()
    if not given.is_file():
        return None
    try:
        for name in [camera] if camera else lerobot_cameras(a_lerobot[0]):
            path, start_s, to_s = lerobot_video(*a_lerobot, name)
            if Path(path).resolve() == given.resolve():
                return start_s, to_s - start_s
    except (InputError, KeyError, OSError, ValueError):  # not a dataset this can read: just the picture
        return None
    return None


def _cmd_compare(args) -> int:
    from .comparison import compare
    from .render import render_overlay
    from .report import write_report
    from .scene import load_scene
    from .site import load_site
    from .sources import camera_for, open_source

    site = _reading(f"--site {args.site!r}", load_site, args.site)
    if args.camera not in site.cameras:
        raise InputError(f"the site has no camera {args.camera!r} (it has {', '.join(sorted(site.cameras))})")
    scene = _reading(f"--scene {args.scene!r}", load_scene, args.scene, site)
    a, a_lerobot = _load_motion(args.a, scene)
    b, _ = _load_motion(args.b, scene)
    _check_motions(scene, a, b)
    start_s, cap_s = 0.0, None
    if args.video:
        video = args.video
        if a_lerobot is not None:  # A's own episode file given by name: still only A's episode of it
            start_s, cap_s = _own_episode_span(a_lerobot, video, args.lerobot_camera) or (0.0, None)
    elif a_lerobot is not None:
        video, start_s, cap_s = _lerobot_picture(a_lerobot, args.lerobot_camera or args.camera,
                                                 "--lerobot-camera", bool(args.lerobot_camera))
    else:
        raise InputError("give --video: the site file keeps no picture, and A is not a LeRobot episode "
                         "whose recording could be used")
    out = Path(args.out)
    # open the picture first, so a bad --video leaves no half a report
    source = _reading(f"--video {str(video)!r}", open_source, video)
    with source:
        try:
            camera_for(source, site.cameras[args.camera])
        except ValueError as e:
            raise InputError(f"--video {str(video)!r}: {_one_line(e)}") from e
        result = compare(scene, a, b, grip_threshold=args.grip_threshold)
        paths = write_report(result, out, site=site)
        paths["replay.mp4"] = render_overlay(scene, args.camera, source, [a, b], out / "replay.mp4",
                                             start_s=start_s, duration=cap_s)
    t = result.tool_deviation_m
    print(f"tool gap: max {t['max'] * 1000:.1f} mm at {t['at_s']:.2f} s, mean {t['mean'] * 1000:.1f} mm; "
          f"path shape {result.shape_deviation_m * 1000:.1f} mm")
    for name, c in result.chains.items():  # a machine with two or more arms: each arm's own tip
        print(f"tool gap of {name}: max {c['max'] * 1000:.1f} mm at {c['at_s']:.2f} s, mean {c['mean'] * 1000:.1f} mm")
    longest = max(float(a.t[-1]), float(b.t[-1]))
    if cap_s is not None and longest > cap_s + 1e-6:
        longer = "B" if b.t[-1] >= a.t[-1] else "A"
        print(f"replay cut at {cap_s:.2f} s: the recording of A's episode ends there ({longer} runs "
              f"{longest:.2f} s); the numbers cover the whole of both motions")
    if result.grip_threshold is not None and "grasps" not in result.unknown:
        print(f"grasps: A {result.grasp_counts['a']}, B {result.grasp_counts['b']} "
              f"(gripper closing through {result.grip_threshold:.3g})")
    if site.dimensions == "estimated":
        print("note: 寸法は推定（未確認）")
    if result.unknown:
        print("not told yet: " + ", ".join(result.unknown))
    for name in ("gaps.json", "gaps.csv", "gaps.png", "replay.mp4"):
        print(paths[name])
    return 0


def _finite(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{text!r} is not a finite number")
    return value


def _corner(text: str) -> tuple[float, float]:
    try:
        u, v = (float(x) for x in text.split(","))
    except ValueError:
        raise InputError(f"corner {text!r} must be u,v in pixels (for example 120.5,300)") from None
    if not (math.isfinite(u) and math.isfinite(v)):
        raise InputError(f"corner {text!r} must be finite numbers")
    return u, v


def _corners(text: str) -> list[tuple[float, float]]:
    """Four corners from ``u,v;u,v;u,v;u,v`` (``_glue_corners`` makes that from four separate words)."""
    parts = [p for p in text.replace(";", " ").split() if p]
    if len(parts) != 4:
        raise InputError(f"--corners needs four corners u,v going round, got {len(parts)}: {text!r}")
    return [_corner(p) for p in parts]


def _glue_corners(argv: list[str]) -> list[str]:
    """``--corners A B C D`` -> ``--corners=A;B;C;D``, so that a corner left of the picture (``-12,340``, a
    negative u) is not taken for an option. Up to four words are taken, stopping at one that starts with --."""
    out, i = [], 0
    while i < len(argv):
        word = argv[i]
        if word == "--corners":
            taken = []
            while i + 1 < len(argv) and len(taken) < 4 and not argv[i + 1].startswith("--"):
                i += 1
                taken.append(argv[i])
            out.append("--corners=" + ";".join(taken))
        else:
            out.append(word)
        i += 1
    return out


def _edges_m(args) -> tuple[float, float] | None:
    if args.edges is None:
        return None
    edges = (float(args.edges[0]), float(args.edges[1]))
    if not (math.isfinite(edges[0]) and math.isfinite(edges[1]) and edges[0] > 0 and edges[1] > 0):
        raise InputError(f"--edges must be finite, positive lengths in metres, got {edges[0]} {edges[1]}")
    return edges


def _cmd_site_fit(args) -> int:
    if args.corners is None:
        return _fit_in_browser(args)
    if args.edges is None:
        raise InputError("--corners needs --edges too (the lengths of edge 1-2 and edge 2-3 in metres); "
                         "without --corners the floor is fitted in the browser")
    from .floor import solve_floor
    from .site import Floor, Site, save_site
    from .sources import open_source

    corners = _corners(args.corners)
    edges = _edges_m(args)
    with _reading(f"image {args.image!r}", open_source, args.image) as source:
        if source.kind != "still":
            raise InputError(f"{args.image!r} is not a still image (.jpg .jpeg .png)")
        width, height = source.size
    sol = solve_floor(width, height, corners, edges)
    if sol.camera is None:
        raise InputError(f"no camera fits these corners ({sol.reason}): the floor may be seen square-on, "
                         f"the corners may not be a rectangle in perspective, or they are in the wrong order")
    out = Path(args.out)
    site = Site(
        id=out.stem, cameras={args.camera: sol.camera},
        floor=Floor(args.camera, corners, edges, sol.corners_m),
        residual_px={args.camera: float(sol.residual_px)},
        confirmed_by_person=False, dimensions="measured" if args.measured else "estimated",
        history=[{"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "what": "fitted from four floor corners by psbx site fit; not confirmed by a person"
                          + ("; floor mirrored across edge 1-2" if sol.mirrored else "")}])
    out.parent.mkdir(parents=True, exist_ok=True)
    save_site(site, out)
    print(f"wrote {out}: camera {args.camera!r}, residual {sol.residual_px:.2f} px, "
          f"dimensions {site.dimensions}, not confirmed by a person")
    return 0


def _fit_in_browser(args) -> int:
    """The screen in the person's own browser: they drag the four corners and type the lengths there, and 決定
    writes the site file; the command runs until Ctrl-C."""
    import webbrowser
    from .fit_screen import FitServer

    def wrote(site, path):
        print(f"wrote {path}: camera {args.camera!r}, residual {site.residual_px[args.camera]:.2f} px, "
              f"dimensions {site.dimensions}, confirmed by a person (決定 again overwrites it; Ctrl-C to finish)",
              flush=True)

    server = _reading(f"image {args.image!r}", FitServer, args.image, args.out, args.camera, _edges_m(args),
                      args.measured, args.port, wrote)
    print(f"Fit the floor at {server.url}: drag the four corners onto a rectangle on the ground, type its "
          f"two edge lengths, press 決定. Ctrl-C here when done.", flush=True)  # flushed: the command then waits
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.close()
    return 0


def _cmd_stage(args) -> int:
    """The stage in the person's own browser, over a work folder; the command runs until Ctrl-C."""
    import webbrowser

    if args.classic:
        if args.broker or args.site or args.username:
            raise InputError("--broker, --site and --username belong to the new stage: leave out --classic")
        return _cmd_stage_classic(args)
    if args.camera or args.lerobot:
        raise InputError("--camera and --lerobot belong to the earlier stage: add --classic")
    from .hub.app import open_stage

    bridge = None
    if args.broker is None:
        if args.site is not None or args.username is not None:
            raise InputError("--site and --username go with --broker")
    else:
        import getpass

        from .hub import mqtt
        from .hub.core import is_topic_name
        from .sim.link import broker_address

        _reading("--broker", broker_address, args.broker)
        if args.site is not None and not is_topic_name(args.site):
            raise InputError(f"--site {args.site!r}: a site is one name with no / + # in it")
        # Asked in the terminal (nothing shown) or read from the environment: never written down or printed
        password = mqtt.password_for(args.username, os.environ, getpass.getpass)
    from .hub import whereabouts

    app = open_stage(args.target, work=Path(args.dir) if args.dir else None, machine_dirs=args.machine, port=args.port)
    try:
        # Where it is (its address, and the agent key: never the page's token), for psbx's MCP server: readable by
        # this user only, gone when it ends
        whereabouts.write(f"{app.server.origin}/", app.hub.work, app.server.agent_key)
        if args.broker is not None:
            bridge = mqtt.MqttBridge(app.hub, args.broker, site=args.site, username=args.username, password=password,
                                     make_client=mqtt.paho_client, say=lambda text: print(f"psbx stage: {text}", flush=True))
            bridge.start()
            print(f"Connecting to the broker {args.broker} (site '{bridge.site}').", flush=True)
        print(f"Stage at {app.url}: choose a background, decide the floor, place robots and send them by a click. "
              f"Work folder {app.hub.work}. Ctrl-C here when done.", flush=True)  # flushed: the command then waits
        if not args.no_browser:
            webbrowser.open(app.url)
        app.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        whereabouts.remove()
        if bridge is not None:
            bridge.stop()
        app.close()
    return 0


def _cmd_stage_classic(args) -> int:
    """The earlier stage: one picture, one machine, a motion over it and two motions compared."""
    import webbrowser
    from . import stage

    if not args.target:
        raise InputError("the earlier stage needs a picture or a work folder")
    target = Path(args.target).expanduser()
    if target.is_dir():
        if args.dir:
            raise InputError("give a picture with --dir, or a work folder alone, not both")
        made = stage.Stage(work=target, camera=args.camera, machine_dirs=args.machine, lerobot_dirs=args.lerobot)
    else:
        made = stage.Stage(picture=target, work=Path(args.dir) if args.dir else None, camera=args.camera,
                           machine_dirs=args.machine, lerobot_dirs=args.lerobot)

    def wrote(site, path):
        print(f"wrote {path}: camera {made.camera!r}, residual {site.residual_px[made.camera]:.2f} px, "
              f"dimensions {site.dimensions}, confirmed by a person (決定 again overwrites it; Ctrl-C to finish)",
              flush=True)

    server = stage.StageServer(made, args.port, wrote)
    print(f"Stage at {server.url}: fix the floor on the picture, place a machine, play a motion. "
          f"Work folder {made.work}. Ctrl-C here when done.", flush=True)  # flushed: the command then waits
    if not args.no_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.close()
    return 0


def _cmd_fetch_sam(args) -> int:
    from . import objects

    print(objects.fetch_sam_weights(Path(args.dest) if args.dest else None))
    return 0


def _cmd_pull(args) -> int:
    from . import catalog
    from .push import kept_token

    print(catalog.pull(args.ref, force=args.force, token=kept_token(catalog._base())))
    return 0


def _cmd_push(args) -> int:
    from .errors import CatalogError
    from .push import push

    over = args.over is not False
    try:
        result = push(args.ref, Path(args.path), private=not args.public, category=args.category, tags=args.tag or [],
                      machine_dir=Path(args.machine_dir) if args.machine_dir else None, log=print, over=over,
                      over_base=args.over if isinstance(args.over, str) else None)
    except CatalogError as e:
        if getattr(e, "code", None) == "taken":
            raise CatalogError(f"taken: {e.note or 'そのバージョンはもうあります。バージョンを変えてください'}") from e
        raise
    for ref in result.companions:
        print(f"uploaded {ref} ({result.companion_visibility.get(ref, 'private')})")
    if result.unchanged:
        print(f"{result.ref} is unchanged: the same as the latest version, so nothing was uploaded")
    else:
        print(f"uploaded {result.ref} ({result.visibility}, {result.bytes} bytes)")
    return 0


def _cmd_login(args) -> int:
    from . import catalog
    from .push import _signed_in, token_file

    _, handle = _signed_in(catalog._base(), log=print)
    print(f"signed in as {handle}; the token is kept in {token_file()}")
    return 0


def _list_target(args):
    from . import catalog, lists

    base = catalog._base()
    token = lists.signed_in_token(base)
    return base, token, lists.find_list(lists.all_lists(base, token), args.list)


def _cmd_lists(args) -> int:
    from . import catalog, lists

    base = catalog._base()
    found = lists.all_lists(base, lists.signed_in_token(base))
    if args.json:
        print(json.dumps({"lists": found}, ensure_ascii=False))
        return 0
    for l in found:
        mark = "*" if l.get("default") else " "
        kind = f" ({lists.label(l)}, automatic)" if l.get("auto") else f" ({l['id']})"
        print(f"{mark} {lists.label(l)}  {l.get('count', 0)} items{kind}")
    return 0


def _cmd_list_show(args) -> int:
    from . import lists

    base, token, target = _list_target(args)
    opened = lists.show(base, token, target["id"])
    if args.json:
        print(json.dumps(opened, ensure_ascii=False))
        return 0
    print(f"{lists.label(target)}: {len(opened.get('items') or [])} items")
    for line in lists.show_lines(opened):
        print(f"  {line}")
    return 0


def _cmd_list_add(args) -> int:
    from . import lists

    base, token, target = _list_target(args)
    lists.add(base, token, target["id"], args.ref)
    print(f"put {args.ref} in {lists.label(target)}")
    return 0


def _cmd_list_remove(args) -> int:
    from . import lists

    base, token, target = _list_target(args)
    lists.remove(base, token, target["id"], args.item)
    print(f"took {args.item} out of {lists.label(target)}")
    return 0


def _cmd_list_pull(args) -> int:
    from . import lists

    base, token, target = _list_target(args)
    done = lists.pull_list(base, token, target["id"], force=args.force)
    for path in done["pulled"]:
        print(path)
    for item in done["skipped"]:
        print(f"skipped {item}: not found or private")
    return 0


def _cmd_catalog_search(args) -> int:
    from . import catalog
    from .push import kept_token

    items = catalog.search(args.q, category=args.category, tag=args.tag, kind=args.kind,
                           token=kept_token(catalog._base()))
    if args.json:
        print(json.dumps({"items": items}, ensure_ascii=False))
        return 0
    for i in items:
        print(f"{i['handle']}/{i['name']}  {i.get('latest_version') or '-'}  {i.get('category') or '-'}  "
              f"{(i.get('display') or {}).get('en', '')}")
    return 0


def _cmd_machine_check(args) -> int:
    from .machine_tools import check

    result = check(Path(args.path))
    for ok, text in result.items:
        print(f"{'ok ' if ok else 'NG '} {text}")
    for text in result.warnings:
        print(f"warn {text}")
    print("ready to push" if result.ok else "not ready: fix the NG lines")
    return 0 if result.ok else 1


def task_sizes(record: dict, overrides=()) -> dict:
    """Outside name → ``{lengthM, widthM, heightM}`` for the robots of a recording: from the ``bundle.json`` of a
    machine already pulled (no network), then ``NAME=L,W,H`` overrides. A machine never pulled, and one named
    without a handle (a local one), has none."""
    from . import catalog
    from .task import size_of

    devices = {d.get("id"): d for d in ((record.get("equipment") or {}).get("devices") or []) if isinstance(d, dict)}
    outside = {i: i for i in devices}
    for name, did in (record.get("names") or {}).items():
        if did in devices:
            outside[did] = name
    sizes = {}
    for did, dev in devices.items():
        product = dev.get("product")
        if not isinstance(product, str) or "/" not in product:
            continue
        try:
            folder = catalog.cached(product)
            size = size_of(json.loads((folder / "bundle.json").read_text()).get("dimensions")) if folder else None
        except (InputError, OSError, ValueError, AttributeError):
            size = None
        if size:
            sizes[outside[did]] = size
    for item in overrides:
        name, sep, numbers = item.partition("=")
        try:
            length, width, height = (float(v) for v in numbers.split(","))
        except ValueError:
            length = width = height = float("nan")
        size = size_of({"lengthM": length, "widthM": width, "heightM": height})
        if not sep or not name or size is None:
            raise InputError(f"--size {item!r}: use NAME=LENGTH,WIDTH,HEIGHT in metres, each above 0")
        sizes[name] = size
    return sizes


def _cmd_task_check(args) -> int:
    from .task import check, load_task

    task = load_task(args.rules)
    if args.record is None:
        ids = task.ids
        if args.json:
            print(json.dumps({"format": "physical-sandbox.task-result/1", "verdict": "valid", "rules": ids}))
        else:
            print(f"valid  {len(ids)} rule{'' if len(ids) == 1 else 's'}: {', '.join(ids)}")
        return 0
    record = _reading(f"the recording {args.record!r}", lambda p: json.loads(Path(p).read_text()), args.record)
    if not isinstance(record, dict):
        raise InputError(f"{args.record!r} is not a recording")
    result = check(task, record, sizes=task_sizes(record, args.size or ()))
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        word = {"pass": "pass", "fail": "FAIL", "unknown": "unknown"}
        print(f"{word[result['verdict']]}  {result['frames']} frames, {result['durationS']} s")
        for rule in result["rules"]:
            parts = [word[rule["verdict"]], rule["id"]]
            if "robot" in rule:
                parts.append(f"[{rule['robot']}]")
            if "t" in rule:
                parts.append(f"t={rule['t']}")
            if "reason" in rule:
                parts += [rule["reason"], json.dumps(rule.get("values") or {}, ensure_ascii=False)]
            print("  ".join(parts))
        for note in result.get("notes", ()):
            print(f"note  {note}")
    return 1 if result["verdict"] == "fail" else 0


def _cmd_sim_fields(args) -> int:
    from .sim.field import load_fields

    for spec in load_fields(args.fields).values():
        print(f"{spec.id}  {spec.title}  {spec.engine}  commands: {', '.join(spec.commands)}")
    return 0


def _cmd_sim_check(args) -> int:
    from .sim.check import check

    rows = check(args.field, args.policy, args.broker, args.fields, say=lambda text: print(text, file=sys.stderr))
    for ok, what, text in rows:
        print(json.dumps({"ok": ok, "what": what, "text": text}) if args.json else f"{'ok ' if ok else 'NG '} {text}")
    return 0 if all(ok for ok, _, _ in rows) else 1


def _cmd_sim_doctor(args) -> int:
    from .sim.check import doctor

    rows = doctor()
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"{name.ljust(width)}  {value}")
    return 0


def _cmd_sim_run(args) -> int:
    import time

    from .sim import check as checks
    from .sim.link import Link, parse_broker

    _reading("--broker", parse_broker, args.broker)
    if not checks._has("paho"):
        print("psbx sim run needs the [sim] extra: pip install 'physical-sandbox[sim]'", file=sys.stderr)
        return 1
    from .sim.engines import make_field
    from .sim.events import make_judge
    from .sim.field import field_named
    from .sim.heads import make_head
    from .sim.record import RecordWriter, item_sizes
    from .sim.run import Loop, run_over_mqtt

    say = lambda text: print(text, flush=True)  # noqa: E731
    spec = field_named(args.field, args.fields)
    field = _reading(f"the field {spec.id!r}", make_field, spec, say)
    head = _reading(f"the policy {args.policy!r}", make_head, args.policy, field, args.device)
    writer = RecordWriter(spec, args.site, item_sizes(field)) if args.record else None
    loop = Loop(field, head, make_judge(spec.judge or "tray"), Link(None, args.site), lambda: int(time.time() * 1000),
                log=say, writer=writer)
    print("ready " + json.dumps({"field": spec.id, "engine": spec.engine, "policy": args.policy}), flush=True)
    try:
        run_over_mqtt(loop, args.broker, args.site, seconds=args.seconds, say=say)
    finally:
        if writer is not None:
            from ._atomic import write_text_atomic
            write_text_atomic(args.record, json.dumps(writer.record(Path(args.record).name.split(".")[0]), ensure_ascii=False) + "\n")
            print(f"recorded {args.record}", flush=True)
    return 0


def _cmd_sim_trial_run(args) -> int:
    from .sim.trial import run_trial

    try:
        vary = json.loads(args.vary) if args.vary else {}
        if not isinstance(vary, dict) or not all(isinstance(v, dict) for v in vary.values()):
            raise ValueError("not an object of objects")
    except ValueError as e:
        raise InputError(f"--vary {args.vary!r}: use JSON such as "
                         '\'{"box-1": {"dx": {"uniform": [-0.03, 0.03]}, "dy": [0, 0.02]}}\' (' + str(e) + ")") from None

    def said(line: dict) -> None:
        if args.json:  # the line as episodes.jsonl has it, without the rules' own result (it is in the file)
            print(json.dumps({k: v for k, v in line.items() if k != "task"}, ensure_ascii=False), flush=True)
            return
        why = "" if line["reason"] is None else f"  {line['reason']}"
        print(f"episode {line['episode']}  {line['result']}{why}  {line['durationS']} s", flush=True)

    dataset = None
    if args.dataset:
        from .sim.demos import DatasetWriter
        dataset = DatasetWriter(args.dataset, args.field, args.fields, backdrop=args.backdrop)
    try:
        summary = _reading("the trial", lambda: run_trial(
            args.field, args.policy, episodes=args.episodes, seed=args.seed, vary=vary, seconds=args.seconds, out=args.out,
            task=args.task, fields_dir=args.fields, device=args.device, say=lambda text: print(text, file=sys.stderr),
            on_episode=said, dataset=dataset))
    finally:
        if dataset is not None:
            dataset.close()
    n = summary["episodes"]
    if args.json:
        print(json.dumps({"summary": summary}, ensure_ascii=False), flush=True)
    else:
        print(f"{n} episode{'' if n == 1 else 's'}: {summary['success']} success, {summary['fail']} fail, "
              f"{summary['unknown']} unknown  ({summary['out']})")
    if dataset is not None and not args.json:
        print(f"dataset: {dataset.kept} episode{'' if dataset.kept == 1 else 's'} written to {args.dataset}")
    if args.fail_under is not None and summary["success"] / n < args.fail_under:
        return 1
    return 0


def _cmd_sim_trial_list(args) -> int:
    from .sim.trial import trial_episodes

    for line in _reading("the trial", trial_episodes, args.folder):
        if args.json:
            print(json.dumps(line, ensure_ascii=False))
        else:
            print(f"{line['episode']}  {line['result']}  {line['reason'] or '-'}  {line['durationS']} s  {line['record']}")
    return 0


def _cmd_sim_trial_record(args) -> int:
    from .sim.trial import episode_record, trial_episodes

    folder = Path(args.folder)
    dest = Path(args.out) if args.out else Path(f"{folder.name}-{args.episode}.record.json")
    print(_reading("the trial", episode_record, folder, args.episode, dest))
    line = next(e for e in trial_episodes(folder) if e["episode"] == args.episode)
    if not line.get("durationS"):  # it ended before a frame was stepped: a record of one still frame
        print(f"note: episode {args.episode} has no motion ({line.get('reason') or line['result']}): it ended before "
              "the machine moved, so a replay of this record shows nothing moving", file=sys.stderr)
    return 0


def _cmd_machine_init(args) -> int:
    from .machine_tools import init

    written = init(Path(args.path))
    for path in written:
        print(f"wrote {path}: fill in every \"<fill>\"")
    if not written:
        print("nothing written: the templates are there already")
    return 0


def _cmd_machine_bundle(args) -> int:
    from .machine_tools import bundle_machine

    result, folder = bundle_machine(Path(args.path), Path(args.out) if args.out else None, args.name)
    for w in result.warnings:
        print(f"warning: {w}")
    print(f"wrote the display bundle to {folder}")
    return 0


def _simready_done(results) -> int:
    count = {s: sum(r.status == s for r in results) for s in ("done", "skipped", "failed")}
    print(f"{count['done']} converted, {count['skipped']} already there, {count['failed']} failed")
    return 1 if count["failed"] else 0


def _simready_options(args) -> dict:
    return {"category": args.category, "max_faces": args.faces, "pixels": args.pixels, "jobs": args.jobs,
            "again": args.again, "log": lambda text: print(text, flush=True)}  # a long run is often sent to a file


def _cmd_simready_convert(args) -> int:
    from .simready import import_items, read_list

    folders = {}
    for given in args.path:
        given = Path(given).expanduser().resolve()
        if not given.is_dir():
            raise InputError(f"{given}: no such folder")
        # one item, or a folder of items
        one = (given / "com.nvidia.simready.packaging.json").is_file() or (given / "simready_usd").is_dir()
        for folder in [given] if one else sorted(p for p in given.iterdir() if p.is_dir() and not p.name.startswith(".")):
            folders[folder.name] = folder
    names = read_list(Path(args.list)) if args.list else {}
    if not folders:
        raise InputError("no item folder there")
    return _simready_done(import_items({i: names.get(i, {}) for i in folders}, Path(args.out), folders=folders,
                                       revision=args.revision, **_simready_options(args)))


def _cmd_simready_get(args) -> int:
    from .simready import import_items, read_list

    items = read_list(Path(args.list)) if args.list else {}
    items.update({name: items.get(name, {}) for name in args.item})
    if not items:
        raise InputError("name the items, or give --list FILE")
    return _simready_done(import_items(items, Path(args.out), revision=args.revision,
                                       keep=Path(args.keep).expanduser().resolve() if args.keep else None,
                                       **_simready_options(args)))


def _cmd_mcp(args) -> int:
    try:
        if args.remote:  # numbers and JSON only, over HTTP: no photo, no path, nothing kept (docs/remote-mcp.md)
            from .mcp.remote import main as serve_remote
        else:
            from .mcp.server import main as serve
    except ImportError as e:
        print(f"psbx: the MCP server needs the [mcp] extra (pip install 'physical-sandbox[mcp]'): {e}",
              file=sys.stderr)
        return 1
    if args.remote:
        argv = ["--host", args.host, "--port", str(args.port), "--path", args.path]
        for h in args.allowed_host or []:
            argv += ["--allowed-host", h]
        serve_remote(argv)
    else:
        serve()
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="psbx", description="Compare two robot motions on a real site.")
    try:
        from importlib.metadata import PackageNotFoundError, version
        installed = version("physical-sandbox")
    except PackageNotFoundError:  # a source tree not installed
        installed = "unknown"
    p.add_argument("--version", action="version", version=f"psbx {installed}")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("compare", help="gap numbers, a graph and a replay video for two motions")
    c.add_argument("--site", required=True, help="the site file")
    c.add_argument("--scene", required=True, help="the scene file (where each machine stands)")
    c.add_argument("--camera", required=True, help="the site camera's name")
    c.add_argument("--lerobot-camera", help="the camera of A's LeRobot dataset whose recording is drawn on "
                                            "(default: the same name as --camera)")
    c.add_argument("--a", required=True, help="motion A: a recording file[#label] or lerobot:<dir>#<episode>")
    c.add_argument("--b", required=True, help="motion B: a recording file[#label] or lerobot:<dir>#<episode>")
    c.add_argument("--out", required=True, help="the output folder")
    c.add_argument("--video", help="the picture to draw on (default: A's own recording when A is LeRobot)")
    c.add_argument("--grip-threshold", type=_finite, metavar="VALUE",
                   help="the gripper joint value (radians) a grasp closes through (default: the middle of the "
                        "range the gripper went through in the two motions)")
    c.set_defaults(run=_cmd_compare)

    s = sub.add_parser("site", help="site tools")
    ssub = s.add_subparsers(dest="site_command", required=True)
    f = ssub.add_parser("fit", help="fix a site from four floor corners in a still: in the browser, or from "
                                    "--corners and --edges given here (then no person confirms it)")
    f.add_argument("image")
    f.add_argument("--edges", nargs=2, type=float, metavar=("A", "B"),
                   help="lengths in metres of edge 1-2 and edge 2-3 (in the browser: the lengths to start from, "
                        "default an A4 sheet)")
    f.add_argument("--corners", metavar="u,v",
                   help="the four corners in pixels, going round: four words u,v (a negative u is fine), or one "
                        "u,v;u,v;u,v;u,v; without it the screen opens in the browser")
    f.add_argument("--out", default="site.json", help="the site file to write (default: site.json)")
    f.add_argument("--camera", default="camera", help="the camera's name in the site (default: camera)")
    f.add_argument("--measured", action="store_true", help="the edge lengths were measured, not estimated")
    f.add_argument("--port", type=int, default=0, help="the browser screen's port on 127.0.0.1 (default: any free)")
    f.add_argument("--no-browser", action="store_true", help="print the screen's address instead of opening it")
    f.set_defaults(run=_cmd_site_fit)

    st = sub.add_parser("stage", help="the stage in the browser, the same one as PS.com's and the Node-RED pane's: a "
                                      "background (a picture, a video, a 3DGS, a USD, a place on the map), the "
                                      "floor, robots placed and sent by a click")
    st.add_argument("target", nargs="?", default=None,
                    help="a file to show as the background (a picture, a video, .ply .spz, .usd .usda .usdc .usdz), or a "
                         "work folder (default: the folder you are in)")
    st.add_argument("--dir", help="the work folder (default: next to the file, named after it)")
    st.add_argument("--classic", action="store_true",
                    help="the earlier stage: one picture and one machine, a motion over it, two motions compared")
    st.add_argument("--camera", default=None, help="with --classic: the camera's name in the site (default: the one "
                                                   "the work folder's floor was decided with, else camera)")
    st.add_argument("--machine", action="append", default=[], metavar="DIR",
                    help="a machine folder to offer on the stage (repeatable)")
    st.add_argument("--lerobot", action="append", default=[], metavar="DIR",
                    help="with --classic: a LeRobot dataset folder to offer as a motion (repeatable)")
    st.add_argument("--port", type=int, default=0, help="the stage's port on 127.0.0.1 (default: any free)")
    st.add_argument("--no-browser", action="store_true", help="print the stage's address instead of opening it")
    st.add_argument("--broker", default=None, metavar="URL",
                    help="an MQTT broker, mqtt://host[:port] or mqtts://host[:port]: the stage takes the site's states and "
                         "events from it and sends out what is moved by hand and what a record plays")
    st.add_argument("--site", default=None, help="with --broker: the site (ps/<site>/...; default: the stage's own)")
    st.add_argument("--username", default=None, help="with --broker: the user name; the password is read from "
                                                     "PSBX_MQTT_PASSWORD, else asked in the terminal")
    st.set_defaults(run=_cmd_stage)

    w = sub.add_parser("fetch-sam", help="download the SAM weights ahead of time")
    w.add_argument("--dest", help="where to put the weights file")
    w.set_defaults(run=_cmd_fetch_sam)

    pl = sub.add_parser("pull", help="download a catalog item (handle/name[:version]) into the cache")
    pl.add_argument("ref")
    pl.add_argument("--force", action="store_true", help="download again even if it is cached")
    pl.set_defaults(run=_cmd_pull)

    pu = sub.add_parser("push", help="upload a machine folder, an object (mesh + object.json) or a record to the "
                                     "catalog as handle/name[:version]")
    pu.add_argument("ref", help="handle/name[:version]; without a version: 1, or one more than the highest (a "
                                "record without a version is a new one, or with --over the next version)")
    pu.add_argument("path", help="the machine folder (or its URDF), the object's folder or mesh, or a record .json")
    pu.add_argument("--public", action="store_true", help="publish it: anyone can see it (default: private, only you)")
    pu.add_argument("--private", action="store_true", help=argparse.SUPPRESS)  # the default; kept as a no-op
    pu.add_argument("--category", help="arm, mobile, humanoid, quadruped, drone, end-effector, vehicle, fixture or "
                                       "figure (default: the one in product.json / object.json)")
    pu.add_argument("--tag", nargs="+", action="extend", metavar="T", help="tags to add")
    pu.add_argument("--machine-dir", help="for a record: where the machines it names are (DIR/<product>/), when "
                                          "the catalog does not have them (default: "
                                          "~/.cache/physical-sandbox/machines/)")
    pu.add_argument("--over", nargs="?", const=True, default=False, metavar="BASE",
                    help="for a record that is there already: save it over, as the next version (the versions "
                         "before stay). BASE, the version the record was made from, stops the save when someone "
                         "saved over it meanwhile. Put it after REF and PATH")
    pu.set_defaults(run=_cmd_push)

    lg = sub.add_parser("login", help="sign in to PS.com with a code entered in the PS.com app (push does this when needed)")
    lg.set_defaults(run=_cmd_login)

    li = sub.add_parser("lists", help="your PS.com lists of catalog items (the stage's Place opens the default one)")
    li.add_argument("--json", action="store_true", help="print the lists as received")
    li.set_defaults(run=_cmd_lists)
    lt = sub.add_parser("list", help="one PS.com list: show it, put an item in, take one out, pull its items")
    lsub = lt.add_subparsers(dest="list_command", required=True)
    _LIST_HELP = "a list: its id, its name, default or records"
    lsh = lsub.add_parser("show", help="the list's items: reference, name, size")
    lsh.add_argument("list", help=_LIST_HELP)
    lsh.add_argument("--json", action="store_true", help="print the list as received")
    lsh.set_defaults(run=_cmd_list_show)
    lad = lsub.add_parser("add", help="put handle/name[:version] in the list (no version: the latest now; "
                                      ":latest: always the newest)")
    lad.add_argument("list", help=_LIST_HELP)
    lad.add_argument("ref")
    lad.set_defaults(run=_cmd_list_add)
    lrm = lsub.add_parser("remove", help="take handle/name out of the list (it stays in the catalog)")
    lrm.add_argument("list", help=_LIST_HELP)
    lrm.add_argument("item")
    lrm.set_defaults(run=_cmd_list_remove)
    lpl = lsub.add_parser("pull", help="download every item of the list into the cache, at the versions it holds")
    lpl.add_argument("list", help=_LIST_HELP)
    lpl.add_argument("--force", action="store_true", help="download again even if cached")
    lpl.set_defaults(run=_cmd_list_pull)

    cg = sub.add_parser("catalog", help="catalog tools")
    csub = cg.add_subparsers(dest="catalog_command", required=True)
    cs = csub.add_parser("search", help="search the PS.com catalog")
    cs.add_argument("q", nargs="?", default="")
    cs.add_argument("--category")
    cs.add_argument("--tag")
    cs.add_argument("--kind")
    cs.add_argument("--json", action="store_true", help="print the items as received")
    cs.set_defaults(run=_cmd_catalog_search)

    mc = sub.add_parser("machine", help="get a machine (URDF folder) or an object (one mesh) ready for the catalog")
    msub = mc.add_subparsers(dest="machine_command", required=True)
    mk = msub.add_parser("check", help="say line by line whether the folder can be pushed (exit 1 when not)")
    mk.add_argument("path", help="the machine folder (or its URDF), or an object's folder or mesh file")
    mk.set_defaults(run=_cmd_machine_check)
    mi = msub.add_parser("init", help="write product.json and profile.json (or object.json) templates")
    mi.add_argument("path", help="the machine folder (or its URDF), or an object's mesh file")
    mi.set_defaults(run=_cmd_machine_init)
    mb = msub.add_parser("bundle", help="write the machine's display bundle (bundle.json and assets/) to a folder")
    mb.add_argument("path", help="the machine folder (or its URDF)")
    mb.add_argument("--out", help="the folder to write (default: ./<name>-bundle); an earlier bundle there is replaced")
    mb.add_argument("--name", help="the bundle's name, as a catalog name (default: the folder's name)")
    mb.set_defaults(run=_cmd_machine_bundle)

    sr = sub.add_parser("simready", help="make objects of NVIDIA's SimReady assets (USD; needs the [usd] extra)")
    srs = sr.add_subparsers(dest="simready_command", required=True)
    sg = srs.add_parser("get", help="download items of nvidia/simready-assets and convert them, one after another")
    sg.add_argument("item", nargs="*", help="an item's name (its folder in the dataset)")
    sg.add_argument("--revision", help="the dataset's commit or branch (default: the latest now)")
    sg.add_argument("--keep", metavar="DIR", help="keep the downloads here (default: thrown away once converted)")
    sg.set_defaults(run=_cmd_simready_get)
    sc = srs.add_parser("convert", help="convert items already on this computer")
    sc.add_argument("path", nargs="+", help="an item's folder, or a folder of them")
    sc.add_argument("--revision", help="the dataset's commit they were downloaded at, to record with each")
    sc.set_defaults(run=_cmd_simready_convert)
    for q in (sg, sc):
        q.add_argument("--list", metavar="FILE", help="a CSV with the columns item, ja, en, category (or a name a line)")
        q.add_argument("--out", required=True, metavar="DIR", help="each item becomes DIR/<item>/, with report.csv beside")
        q.add_argument("--category", help="the catalog category when the list gives none (default: fixture)")
        q.add_argument("--faces", type=int, default=60_000, help="triangles an object may have (default 60000)")
        q.add_argument("--pixels", type=int, default=1024, help="the longer side of a picture (default 1024)")
        q.add_argument("--jobs", type=int, default=1, help="how many at the same time (default 1)")
        q.add_argument("--again", action="store_true", help="convert also what is already there")

    sm = sub.add_parser("sim", help="a simulated field (MuJoCo): run trials of it and keep every episode as a recording")
    ssm = sm.add_subparsers(dest="sim_command", required=True)
    sf = ssm.add_parser("fields", help="list the fields there are")
    sf.add_argument("--fields", help="a folder of field files of your own")
    sf.set_defaults(run=_cmd_sim_fields)
    for name, helps, run in (("check", "say line by line what the field needs to run here (exit 1 when something is missing)", _cmd_sim_check),
                             ("run", "run the field live over MQTT: commands in, states and events out", _cmd_sim_run)):
        q = ssm.add_parser(name, help=helps)
        q.add_argument("--field", default="cell", help="the field (default: cell)")
        q.add_argument("--policy", default="pose", help="pose (fixed poses, no policy), or a LeRobot policy "
                                                        "(a Hub id or a folder; needs the [lerobot] extra)")
        q.add_argument("--broker", default="mqtt://localhost:1883" if name == "run" else None,
                       help="the MQTT broker, mqtt://host[:port]" + ("" if name == "run" else " (checked only when given)"))
        q.add_argument("--fields", help="a folder of field files of your own")
        if name == "check":
            q.add_argument("--json", action="store_true", help="one JSON object per line")
        else:
            q.add_argument("--site", default="local", help="the site of the topics, ps/<site>/... (default: local)")
            q.add_argument("--device", default="auto", help="where a LeRobot policy runs (auto, cpu, cuda, mps)")
            q.add_argument("--record", metavar="OUT.json", help="write what was told as a recording when the run ends")
            q.add_argument("--seconds", type=float, help="stop after this long (default: until interrupted)")
        q.set_defaults(run=run)
    dr = ssm.add_parser("doctor", help="what this computer has for psbx sim (always exit 0)")
    dr.set_defaults(run=_cmd_sim_doctor)
    tr = ssm.add_parser("trial", help="run a field episode after episode, or look at a trial that was run")
    trs = tr.add_subparsers(dest="trial_command", required=True)
    rn = trs.add_parser("run", help="run episodes from starts that differ; each is judged and written as a recording")
    rn.add_argument("--field", default="cell", help="the field (default: cell)")
    rn.add_argument("--policy", default="pose", help="what moves the machine: pose (fixed poses, no policy), or a "
                                                     "LeRobot policy (a Hub id or a folder; needs the [lerobot] extra)")
    rn.add_argument("--episodes", type=int, default=10)
    rn.add_argument("--seed", type=int, default=0, help="episode n uses seed + n: the same seed is the same start")
    rn.add_argument("--vary", help="where the items start, as JSON: {item: {dx|dy|yaw_deg: a number, a list (a grid) "
                                   "or {\"uniform\": [lo, hi]}}}, in metres and degrees from the item's home")
    rn.add_argument("--seconds", type=float, help="the longest an episode may take (default: the field's, else 30)")
    rn.add_argument("--task", help="task rules (physical-sandbox.task/1) that decide each episode's result")
    rn.add_argument("--out", required=True, help="the trial's folder (new or empty)")
    rn.add_argument("--fail-under", type=float, metavar="SHARE",
                    help="exit 1 when the share of successful episodes is under this (0..1)")
    rn.add_argument("--dataset", metavar="DIR", help="also write the successful episodes, with the field's cameras, "
                                                     "as a LeRobotDataset there (needs the [lerobot] extra)")
    rn.add_argument("--backdrop", help="with --dataset: a backdrop file; adds the camera 'site', the machine and the "
                                       "items drawn on a picture of a real place")
    rn.add_argument("--fields", help="a folder of field files of your own")
    rn.add_argument("--device", default="auto", help="where a LeRobot policy runs (auto, cpu, cuda, mps)")
    rn.add_argument("--json", action="store_true", help="print each episode's line as JSON as it ends, then "
                                                        "{\"summary\": ...} (for a program that starts the trial)")
    rn.set_defaults(run=_cmd_sim_trial_run)
    ls = trs.add_parser("list", help="the episodes of a trial: number, result, reason, seconds, recording")
    ls.add_argument("folder")
    ls.add_argument("--json", action="store_true", help="print the lines of episodes.jsonl")
    ls.set_defaults(run=_cmd_sim_trial_list)
    rc = trs.add_parser("record", help="copy one episode as a record of its own (to open on a stage, or to push)")
    rc.add_argument("folder")
    rc.add_argument("--episode", type=int, required=True)
    rc.add_argument("-o", "--out", help="the record file (default: <trial>-<episode>.record.json here)")
    rc.set_defaults(run=_cmd_sim_trial_record)

    tk = sub.add_parser("task", help="task rules: goals and constraints a recorded motion is checked against")
    tsub = tk.add_subparsers(dest="task_command", required=True)
    tc = tsub.add_parser("check", help="check a recording against a task file, rule by rule (exit 1 when a rule "
                                       "fails); without a recording, only the task file's shape")
    tc.add_argument("rules", help="the task file (physical-sandbox.task/1, see docs/task-rules.md)")
    tc.add_argument("record", nargs="?", help="the recording (version 3)")
    tc.add_argument("--json", action="store_true", help="print the result JSON only")
    tc.add_argument("--size", action="append", metavar="NAME=L,W,H",
                    help="a robot's size in metres for noHit (repeatable; else from a pulled machine's bundle.json)")
    tc.set_defaults(run=_cmd_task_check)

    m = sub.add_parser("mcp", help="serve the MCP tools on stdio (--remote: the remote tools over HTTP)")
    m.add_argument("--remote", action="store_true",
                   help="serve only the tools that take numbers and JSON (no photo, no file path) over HTTP, for a "
                        "server other people's agents reach (docs/remote-mcp.md)")
    m.add_argument("--host", default="127.0.0.1", help="with --remote: the address to listen on (default 127.0.0.1)")
    m.add_argument("--port", type=int, default=8000, help="with --remote: the port (default 8000)")
    m.add_argument("--path", default="/mcp", help="with --remote: the endpoint's path (default /mcp)")
    m.add_argument("--allowed-host", action="append", metavar="HOST[:PORT]",
                   help="with --remote: a Host header to accept (repeatable); given, others are refused")
    m.set_defaults(run=_cmd_mcp)
    return p


def _one_line(e: BaseException) -> str:
    text = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
    return " ".join(str(text).split()) or type(e).__name__


def main(argv=None) -> int:
    try:
        args = _parser().parse_args(_glue_corners(list(sys.argv[1:] if argv is None else argv)))
    except SystemExit as e:  # argparse: --help is 0, bad usage is 2
        return e.code if isinstance(e.code, int) else 2
    try:
        return args.run(args)
    except InputError as e:  # the only exit 2: something the caller gave cannot be used
        return _fail(e, f"psbx: {_one_line(e)}", 2)
    except Exception as e:  # noqa: BLE001 - whatever else went wrong while running: exit 1, with its type
        return _fail(e, f"psbx: {type(e).__name__}: {_one_line(e)}", 1)


def _fail(e: BaseException, line: str, code: int) -> int:
    print(line, file=sys.stderr)
    if os.environ.get("PSBX_DEBUG") == "1":
        traceback.print_exception(type(e), e, e.__traceback__)
    return code


if __name__ == "__main__":
    sys.exit(main())
