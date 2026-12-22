# The remote MCP

`psbx mcp` is the MCP server you run on your own computer: its tools open your photos, cut objects out with SAM,
read and write site folders and work on the running stage. `psbx mcp --remote` starts the same code another way,
for a server that other people's agents reach over the network. It serves only the tools that take numbers and JSON
and answer numbers, so that no picture of anybody's room and no file path ever reaches the server.

```sh
pip install 'physical-sandbox[mcp]'
psbx mcp --remote --host 0.0.0.0 --port 8000 --allowed-host mcp.example.com
# or: python -m physical_sandbox.mcp.remote --port 8000
```

It speaks MCP over Streamable HTTP at `/mcp` (`--path` moves it), stateless and with JSON answers: no session is
kept between requests, so copies can stand behind a load balancer. `--allowed-host` (repeatable) turns on the
Host header check for the names given; without it the check is on only when listening on 127.0.0.1. Put TLS and
any sign-in in front of it (a reverse proxy, or the hosting's own); the server itself has none.
`--stdio` serves the same tools on stdio, for trying them in a desktop client.

## What it serves

| Tool | Takes | Answers |
| --- | --- | --- |
| `ps_floor_solve` | a picture's size in pixels, the floor's four corners in pixels, its two edge lengths | the solved camera's floor grid in pixels, residual, field of view, mirrored |
| `ps_floor_points` | the same, and up to 200 named pixels | where each pixel meets the floor, in metres (`null` above the horizon) |
| `ps_task_check` | task rules and a version 3 recording, both as JSON; robot sizes | pass, fail or unknown, rule by rule (reach, inside, distance, speed, joint, yaw, noHit) |
| `ps_catalog_search` | text, category, kind | the PS.com catalog's public items |

They are built from the functions the local tools use: `fit_screen.floor_grid` (the fix-a-site screen's floor),
`Camera.floor_point` (as `site.locate_objects` places an object), `task.check` (as `ps_task_check` and
`psbx task check`) and `catalog.search`. The pixels are found on the person's own device (its camera, its own
segmenter); only their numbers are sent.

Differences from the local tools of the same name:

- `ps_task_check` takes `rules` and `record` as JSON only; `rulesPath` and `recordPath` are not there, and a
  string given in their place is refused, never read as a file. `noHit` between robots uses only the `sizes`
  given: the local tool also reads the sizes of machines already pulled to the computer.
- `ps_catalog_search` never sends a PS.com token, even when the server's computer is signed in: it lists the
  public catalog only.
- `ps_floor_solve` is a tool the agent calls (locally it is the screen's own).

## What it keeps

Nothing. No file is opened or written: the photo cache (`PS_CACHE_DIR`) and a site folder's `.work` are not used,
and the PS.com token file is never read. A refused or failing call is answered in the result (`ok: false` with a
reason, or `error`) by the kind of the error only, so the MCP SDK does not log its message, which could quote what
was sent; the server logs at WARNING, and its own warnings name the tool and the error's kind only. The HTTP
server's access log (at INFO) is off at that level.

## What it does not serve, and why

| Local tools | Why not here |
| --- | --- |
| `ps_fit_floor`, `ps_objects_propose`, `ps_site_decide`, `ps_compare`, and the screens' part tools (`ps_spike_image`, `ps_objects_part`, `ps_compare_part`, `ps_model_part`) | they open a photo or a video, cut it out with SAM, or send its picture to a screen |
| `ps_site_status`, `ps_site_place`, `ps_machine_check`, `ps_catalog_push`, `ps_catalog_pull` | they read or write files at a path on the computer they run on |
| `ps_lists`, `ps_list_show`, `ps_list_add`, `ps_list_remove`, `ps_list_pull` | they use the PS.com account signed in on the computer they run on |
| the stage tools (`ps_status`, `ps_scene_*`, `ps_collisions`, `ps_machines_list`, `ps_machine_joints`, `ps_ik`, `ps_stream_*`, `ps_record_*`, `ps_pane_frames`) | they call `psbx stage` on the person's own computer; `ps_pane_frames` returns its picture |

`tests/test_mcp_remote.py` checks that only the four tools are served, that no input is named like a path or a
picture, that the remote server never loads the local server, SAM or the stage, and that a call over HTTP leaves
no file and nothing of what was sent in the server's output.
