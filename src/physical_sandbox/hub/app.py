"""The stage: the server, the hub and the calls the page makes, put together.

Each call has the name and the shape the Node-RED pane's server gives it (its ``plugin/routes.ts``), since the page
is the same one.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import threading
from pathlib import Path

from .. import catalog, push, record_send, unsent
from ..errors import InputError
from . import backgrounds as bg
from . import floor_solve, machines, pscom, site_checks, stream, trials
from .agent import AgentCalls
from .link import PaneLink
from .saves import Saves
from .core import Hub, finite, is_file_background, parse_anchor, refuse
from .server import Answer, FileAnswer, HubServer, Request

# What the person is told, in both languages (the Node-RED pane's words, so the same page says the same)
WORDS = {
    "not-picture": {"ja": "背景には画像（PNG・JPEG・WebP）か動画（MP4・WebM・QuickTime）を選択してください",
                    "en": "Choose an image (PNG, JPEG, WebP) or a video (MP4, WebM, QuickTime) for the background"},
    "not-splat": {"ja": "3DGS には .ply か .spz のファイルを選択してください", "en": "Choose a .ply or .spz file for a 3DGS"},
    "not-usd": {"ja": "USD には .usd・.usda・.usdc・.usdz のファイルを選択してください", "en": "Choose a .usd, .usda, .usdc or .usdz file for a USD"},
    "background-too-large": {"ja": "背景のファイルが大きすぎます（50 MB まで）", "en": "The background file is too large (50 MB at most)"},
    "scene-file-too-large": {"ja": "3DGS と USD のファイルは 1 GB までです", "en": "A 3DGS or a USD file can be 1 GB at most"},
    "usd-refs": {"ja": "この USD は、ほかのファイル（{files}）を参照しているので開けません。1 つのファイルにまとめて書き出してください",
                 "en": "This USD refers to other files ({files}), so it cannot be opened. Export it as one file"},
    "bad-floor": {"ja": "床の角 4 つ（映像の上の位置と映像の大きさ）と、角 1→2・角 2→3 の長さ（m）を指定してください",
                  "en": "Give the 4 corners of the floor (positions on the picture, and the size of the picture) and the lengths of edges 1→2 and 2→3 (m)"},
    "reversed": {"ja": "角の順番が逆です。角 1 から、同じ回り方でもう一度指定してください", "en": "The corners are in the wrong order. Start from corner 1 and give them again in the same direction"},
    "new-reversed": {"ja": "床の角の順番が逆回りです。映像の上で、角 1 から時計回りにもう一度指定してください",
                     "en": "The floor corners go the wrong way round. Click them again on the picture, clockwise from corner 1"},
    "flat": {"ja": "床の遠近が足りず画角を求められません。カメラをもっと見下ろす位置に置いて、角をもう一度指定してください",
             "en": "The floor has too little perspective to work out the view. Place the camera higher, looking down, and give the corners again"},
    "not-plane": {"ja": "床の角 4 つが同じ面に乗っていません。床の上の角を、角 1 から時計回りにもう一度指定してください",
                  "en": "The 4 floor corners are not on one plane. Click corners on the floor again, clockwise from corner 1"},
    "bad-camera": {"ja": "カメラは intr（fx・fy・cx・cy・width・height・dist）と extr（回転 R の 9 つの数と t の 3 つの数）で指定してください",
                   "en": "Give the camera as intr (fx, fy, cx, cy, width, height, dist) and extr (the 9 numbers of the rotation R and the 3 numbers of t)"},
    "camera-needs-picture": {"ja": "カメラを合わせるのは、背景が映像（画像・動画・カメラ）のときだけです", "en": "A camera is lined up only on a picture background (a still, a video or a camera)"},
    "bad-fixed-site": {"ja": "基準点の場所の情報が正しくありません（映像の画素は含められません）", "en": "The fixed points' place is not in the expected form (it cannot carry pixels of the picture)"},
    "no-record": {"ja": "記録のファイルを指定してください", "en": "Give a record file"},
    "nothing-sent": {"ja": "「位置」か「動き」を選んでください", "en": "Choose Position or Motion"},
    "no-background": {"ja": "背景は選択されていません", "en": "No background is chosen"},
    "collision-needs-splat": {"ja": "先に 3DGS の背景を開いてください", "en": "Open a 3DGS background first"},
    "not-collision-mesh": {"ja": ".collision.glb（glTF のバイナリ）を選んでください", "en": "Choose a .collision.glb (binary glTF)"},
    "collision-too-large": {"ja": "当たりの形のファイルは 200 MB までです", "en": "A collision mesh file can be 200 MB at most"},
    "bad-camera-background": {"ja": "カメラの背景は {\"on\": true} か {\"off\": true} で指定してください", "en": "Give the camera background as {\"on\": true} or {\"off\": true}"},
    "bad-collision-mode": {"ja": "当たったときの動きは off（調べない）・notify（知らせるだけ）・stopRobot（当たったロボットを止める）・stopAll（全体を止める）のどれかで指定してください",
                           "en": "Give what happens on a hit as off (no checking), notify (only tell), stopRobot (stop the robot that hit) or stopAll (stop everything)"},
    "bad-geo-place": {"ja": "緯度と経度を「42.65132, 143.18545」の形で指定してください", "en": "Give the latitude and longitude as \"42.65132, 143.18545\""},
}
_uploads = itertools.count(1)


def parse_lat_lon(text) -> dict | None:
    """``"42.65132, 143.18545"`` (a comma or any space between) → ``{lat, lon}``, or None."""
    import re
    parts = [p for p in re.split(r"[\s,、，]+", str(text or "").strip()) if p]
    if len(parts) != 2 or not all(re.fullmatch(r"[-+]?\d+(\.\d+)?", p) for p in parts):
        return None
    lat, lon = float(parts[0]), float(parts[1])
    return None if abs(lat) > 90 or abs(lon) > 180 else {"lat": lat, "lon": lon}


class StageApp:
    def __init__(self, work: str, machine_dirs: list | None = None, port: int = 0, clock=None):
        self.base = catalog._base()
        self.roots = machines.Roots(str(catalog.cache_root()), local_dirs(machine_dirs or [], os.path.join(str(work), "stage", "bundles")))
        self.files = machines.CatalogFiles(self.base)
        self.server = HubServer(port)
        self.hub = Hub(work, publish=self.server.comms.publish, clock=clock, bundle_of=self._bundle_of,
                       login_status=lambda: push.login_status(self.base), threaded=True)
        self.saves = Saves(self.hub, self.base)
        self.login = pscom.Login(self.base)
        self.hub.unsent_shown = self.saves.shown
        self.link = PaneLink(self.server.comms.publish)  # asks the open page for its picture
        self.hub.publish_status()
        self._played = None  # the record played last: {record, file}
        self.limits = {"media": bg.BACKGROUND_LIMIT, "scene": bg.SCENE_FILE_LIMIT, "collision": bg.COLLISION_FILE_LIMIT}
        self._routes()

    @property
    def url(self) -> str:
        return self.server.url

    def serve_forever(self) -> None:
        self.server.serve_forever()

    def shutdown(self) -> None:
        self.server.shutdown()

    def close(self) -> None:
        self.server.close()

    def _token(self):
        return push.kept_token(self.base)

    def _bundle_of(self, product: str):
        return machines.read_bundle_json(product, self.roots, self.files, self._token())

    def kinematic_bundle(self, product: str) -> dict:
        """A product's bundle.json with its joints, and its catalog profile when the bundle names no chains. A
        LookupError when there is no such robot, a ValueError when its bundle has no joints."""
        bundle = self._bundle_of(product)
        if not isinstance(bundle, dict) or not isinstance(bundle.get("rootLink"), str) or not isinstance(bundle.get("joints"), list):
            raise ValueError("no bundle.json")
        if not (isinstance(bundle.get("chains"), list) and bundle["chains"]):
            profile = machines.read_profile(product, self.roots, self.files, self._token())
            if profile:
                bundle = {**bundle, "profile": profile}
        return bundle

    # ---- the calls ----

    def _routes(self) -> None:
        s, hub = self.server, self.hub
        s.get("scene", lambda req: hub.scene())
        s.get("pane/status", lambda req: {"site": hub.scene()["site"], "status": hub.status()})
        s.post("scene/site", self._site)
        s.post("scene/place", lambda req: hub.place(req.json or {}))
        s.post("scene/remove", lambda req: hub.remove(req.json or {}))
        s.post("scene/render", lambda req: hub.render(req.json or {}))
        s.post("scene/goto", lambda req: hub.goto(req.json or {}))
        s.post("scene/solid-hit", lambda req: hub.solid_hit(req.json or {}))
        s.get("machines", self._machines)
        s.get("bundles/resolve", self._resolve)
        s.get_under("bundles/", self._bundle_file)
        s.get("trials", lambda req: {"episodes": trials.list_episodes(hub.work)})
        s.get("records/mine", lambda req: pscom.own_records(self.base))
        s.get("records/search", lambda req: pscom.public_records(req.query.get("q", ""), self.base))
        s.get("lists", lambda req: pscom.account_lists(self.base))
        s.get_under("lists/", lambda req, rest: pscom.open_list(rest, self.base))
        s.get("record/opened", self._opened)
        s.get("trials/record", self._trial_record)
        s.get("records/get", lambda req: pscom.open_record(req.query.get("ref", ""), self.base))
        s.post("stream/play", self._play)
        s.post("stream/stop", lambda req: (hub.stop(), {"status": hub.status()})[1])
        s.post("stream/resume", lambda req: (hub.resume(), {"status": hub.status()})[1])  # go on after a stopAll pause
        s.post("collision/mode", self._collision_mode)
        s.post("stream/clear", lambda req: (hub.clear_stream(), {"status": hub.status()})[1])
        s.post("record/export", lambda req: hub.export(req.json or {}))
        s.post("record/save", lambda req: self.saves.save(req.json or {}))
        s.post("unsent/send", lambda req: self.saves.send_pending())
        s.post("unsent/remove", lambda req: self.saves.remove(req.json or {}))
        s.get("unsent/record", lambda req: self.saves.copy(req.query.get("name")))
        s.post("scene/floor", lambda req: self.decide_floor(req.json or {}))
        s.post("scene/camera", self._camera)
        s.post("scene/fixed-site", self._fixed_site)
        s.post_raw("scene/background", self._background_in)
        s.get("scene/background", self._background_out)
        s.get("scene/background-frame", self._background_frame)
        s.post_raw("scene/background-collision", self._collision_in)
        s.get("scene/background-collision", self._collision_out)
        s.post("scene/background-geo", self._background_geo)
        s.post("scene/background-camera", self._background_camera)
        s.post("scene/background-off", self._background_off)
        # Signing in to PS.com from the page (the pane's 「PS.com ログイン」)
        s.post("login/start", lambda req: self.login.start())
        s.get("login/poll", self._login_poll)
        s.get("login/status", lambda req: self.login.status())
        s.post("login/logout", self._logout)
        # What the agent asks for (psbx's MCP), and the page's button and answers for it (agent.py)
        AgentCalls(self).register(s)

    def _login_poll(self, req: Request) -> dict:
        """``{status: pending | approved | expired, login}``. A GET that keeps a token when the login is approved: it
        only finishes a login started from the page with a POST, and nothing answers without the address's token."""
        before = self.login.status()["signedIn"]
        status = self.login.poll()
        if status != "pending":
            self.hub.publish_status()
        if status == "approved" and not before and unsent.pending(self.hub.work):
            threading.Thread(target=self._send_after_login, daemon=True).start()
        return {"status": status, "login": self.login.status()}

    def _send_after_login(self) -> None:
        """The copies kept while signed out go, now that someone is signed in (as the pane does)."""
        try:
            self.saves.send_pending()
        except Exception as e:  # noqa: BLE001 - they stay kept, to be sent again by hand
            print(f"psbx stage: the records kept on this computer were not sent ({e})", file=sys.stderr)

    def _logout(self, req: Request) -> dict:
        self.login.logout()
        self.hub.publish_status()
        return {"login": self.login.status()}

    def _collision_mode(self, req: Request) -> dict:
        """What the hub does on a hit (off, notify, stopRobot, stopAll), kept in ``collision.json``."""
        body = req.json if isinstance(req.json, dict) else {}
        try:
            self.hub.set_collision_mode(body.get("mode"))
        except ValueError as e:
            raise Answer(400, "bad-mode", WORDS["bad-collision-mode"]) from e
        return {"status": self.hub.status()}

    def _site(self, req: Request) -> dict:
        scene = self.hub.set_site((req.json or {}).get("site"))
        return {"site": scene["site"], "status": self.hub.status()}

    def _machines(self, req: Request) -> dict:
        rows, offline = machines.list_machines(self.roots, self.base, self._token())
        self.hub.note_listed(rows)
        return {"offline": offline, "machines": [{**row, "bundle": machines.resolve_listed(row, self.roots)} for row in rows]}

    def _resolve(self, req: Request) -> dict:
        try:
            return machines.resolve_bundle(req.query.get("product", ""), self.roots, self.base, self._token(), self.files)
        except LookupError as e:
            raise refuse(404, "no-product", {"detail": str(e)}) from e

    def _bundle_file(self, req: Request, rest: str):
        source, _, path = rest.partition("/")
        if source == "catalog":
            parts = path.split("/")
            got = self.files.get("/".join(parts[:3]), "/".join(parts[3:]), self._token()) if len(parts) >= 4 else None
            if not got:
                raise refuse(404, "no-product")
            return 200, got[1], got[0], {"Cache-Control": "private, max-age=86400"}  # a catalog version never changes
        file = machines.serve_bundle_file(source, path, self.roots)
        if not file:
            raise refuse(404, "no-product")
        with open(file, "rb") as f:
            # The type of what it is (bundle.json, a picture, a mesh's bytes), never guessed by the browser
            return 200, machines.content_type_of(file), f.read(), {"Cache-Control": "no-cache"}

    # ---- backgrounds: the files stay on this computer, in the work folder ----

    def use_background(self, path) -> None:
        """A file of this computer as the background (the command's own). The same file as the one shown is left
        as it is, with what was decided on it."""
        path = Path(path)
        try:
            with open(path, "rb") as f:
                kind = bg.background_kind(f.read(bg.KIND_HEAD_BYTES))
                if not kind:
                    raise InputError(f"{str(path)!r} is not a picture, a video, a 3DGS (.ply .spz) or a USD")
                folder = self.hub.dirs["backgrounds"]
                os.makedirs(folder, exist_ok=True)
                tmp = os.path.join(folder, f".{os.getpid()}-{next(_uploads)}.upload")
                digest, size = hashlib.sha256(), 0
                f.seek(0)
                with open(tmp, "wb") as out:
                    while chunk := f.read(1 << 20):
                        digest.update(chunk)
                        size += len(chunk)
                        out.write(chunk)
        except OSError as e:
            raise InputError(f"{str(path)!r}: no such file" if not path.is_file() else f"{str(path)!r}: {e}") from e
        name = bg.safe_name(path.name)
        shown = self.hub.scene()["background"]
        kept = os.path.join(folder, name)
        if is_file_background(shown) and shown["name"] == name and os.path.isfile(kept) and os.path.getsize(kept) == size and _sha256_of(kept) == digest.hexdigest():
            os.remove(tmp)
            return
        try:
            self._adopt_background({"kind": kind, "tmp": tmp, "bytes": size, "sha256": digest.hexdigest()}, name)
        except Answer as refused:
            raise InputError(f"{str(path)!r}: {refused.words.get('en') or refused.reason}") from refused

    def _receive(self, req: Request, classify) -> dict:
        """A file as it comes, written to a temporary file in backgrounds/ (never held whole). Its first bytes say
        what it is, and that decides its limit. ``{ok, kind, tmp, bytes, sha256}``, or ``{ok: False, status, kind}``
        (415 for what is not taken, 413 past the limit), the temporary file gone."""
        folder = self.hub.dirs["backgrounds"]
        head = b""
        while len(head) < bg.KIND_HEAD_BYTES:
            chunk = req.stream.read(bg.KIND_HEAD_BYTES - len(head))
            if not chunk:
                break
            head += chunk
        what = classify(head)
        if not what:
            return {"ok": False, "status": 415, "kind": None}
        kind, limit = what
        if max(len(head), req.length) > limit:
            return {"ok": False, "status": 413, "kind": kind}
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, f".{os.getpid()}-{next(_uploads)}.upload")
        digest, size = hashlib.sha256(head), len(head)
        try:
            with open(tmp, "wb") as out:
                out.write(head)
                while True:
                    chunk = req.stream.read(1 << 20)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > limit:
                        raise OverflowError
                    digest.update(chunk)
                    out.write(chunk)
            if size < req.length:
                raise ConnectionError("the file stopped coming")
        except OverflowError:
            os.remove(tmp)
            return {"ok": False, "status": 413, "kind": kind}
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return {"ok": True, "kind": kind, "tmp": tmp, "bytes": size, "sha256": digest.hexdigest()}

    @staticmethod
    def _is_parsed_kind(req: Request) -> bool:
        kind = (req.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        return kind in ("application/json", "application/x-www-form-urlencoded", "multipart/form-data")

    def _background_in(self, req: Request) -> dict:
        # What the page asked for (X-PS-Want) picks the words of a refusal and the limit a Content-Length is held
        # to before anything is read; what the file is, its bytes say
        want = req.headers.get("X-PS-Want") or ""
        wants_scene = want in ("splat", "usd")
        not_it = WORDS["not-splat"] if want == "splat" else WORDS["not-usd"] if want == "usd" else WORDS["not-picture"]
        too_large = lambda media: WORDS["background-too-large"] if media else WORDS["scene-file-too-large"]  # noqa: E731
        if self._is_parsed_kind(req):
            raise Answer(415, "not-picture", not_it)  # a form or JSON is not a background
        if req.length > (self.limits["scene"] if wants_scene else self.limits["media"]):
            raise Answer(413, "too-large", too_large(not wants_scene))

        def classify(head: bytes):
            kind = bg.background_kind(head)
            return (kind, self.limits["media"] if kind["kind"] in ("still", "video") else self.limits["scene"]) if kind else None

        got = self._receive(req, classify)
        if not got["ok"]:
            if got["status"] == 415:
                raise Answer(415, "not-picture", not_it)
            raise Answer(413, "too-large", too_large(got["kind"]["kind"] in ("still", "video")))
        from urllib.parse import unquote
        return {"background": self._adopt_background(got, bg.safe_name(unquote(req.headers.get("X-PS-Name") or "")))}

    def _adopt_background(self, got: dict, name: str):
        """A file received (``_receive``) becomes the background, kept under ``name``: the scene's new background."""
        kind = got["kind"]["kind"]
        folder = self.hub.dirs["backgrounds"]
        # A USD must be one file: one naming files outside it is refused, naming them, and goes
        if kind == "usd":
            try:
                files = bg.usd_outside_refs_of_file(got["tmp"])
            except (OSError, ValueError):
                files = []
            if files:
                os.remove(got["tmp"])
                shown, more = files[:3], len(files) - 3
                ja = "、".join(shown) + (f" ほか {more} つ" if more > 0 else "")
                en = ", ".join(shown) + (f" and {more} more" if more > 0 else "")
                raise Answer(422, "usd-refs", {"ja": WORDS["usd-refs"]["ja"].replace("{files}", ja), "en": WORDS["usd-refs"]["en"].replace("{files}", en)}, {"files": files})
        os.replace(got["tmp"], os.path.join(folder, name))
        with self.hub.lock:
            if kind in ("splat", "usd"):
                # A 3DGS or a USD is no picture: a camera solved on one does not look into it, and a floor decided
                # on one does not stand in it. Its own floor is its frame's (this very file's, decided before);
                # with none, an opened record's floor stays
                fingerprint = {"sha256": got["sha256"], "bytes": got["bytes"]}
                frame = bg.read_frame(folder, name, fingerprint)
                floor = bg.floor_of_frame(frame) if frame else self.hub.scene()["floor"] if self.hub.floor_is_known() else None
                scene = self.hub.set_scene({"background": {"kind": kind, "name": name, **fingerprint}, "camera": None, "floor": floor,
                                            **({"siteFrameId": None} if frame else {})})
            else:
                scene = self.hub.set_scene({"background": {"kind": kind, "name": name}})
            # Only the background in use is kept (an upload still coming in is left to its own request; the frames
            # and the collision meshes stay)
            for other in os.listdir(folder):
                if other != name and not other.endswith(".upload") and not bg.is_frame_file(other) and not bg.is_collision_file(other):
                    try:
                        os.remove(os.path.join(folder, other))
                    except OSError:
                        pass
        return scene["background"]

    def _background_out(self, req: Request):
        background = self.hub.scene()["background"]
        # A place on the map is drawn by the page from its place: there is no file to send
        file = os.path.join(self.hub.dirs["backgrounds"], background["name"]) if is_file_background(background) else None
        if not file or not os.path.isfile(file):
            raise Answer(404, "no-background", WORDS["no-background"])
        with open(file, "rb") as f:
            media = bg.media_kind(f.read(16))
        return FileAnswer(file, media["type"] if media else "application/octet-stream", {"Cache-Control": "no-store"})

    def _background_frame(self, req: Request):
        """Where the 3D background stands on the site (its .frame.json), when its floor was decided on it."""
        background = self.hub.scene()["background"]
        frame = None
        if background and background.get("kind") in ("splat", "usd") and background.get("sha256") and finite(background.get("bytes")):
            frame = bg.read_frame(self.hub.dirs["backgrounds"], background["name"], background)
        # None is no fault (a floor not decided yet): nothing, so the browser logs no failed load
        return frame if frame else (204, None, b"", {"Cache-Control": "no-store"})

    def _splat_shown(self):
        background = self.hub.scene()["background"]
        return background["sha256"] if background and background.get("kind") == "splat" and isinstance(background.get("sha256"), str) else None

    def _collision_in(self, req: Request) -> dict:
        """A 3DGS's collision mesh: what a robot hits in it and the surfaces it can be put on. Kept beside the
        backgrounds by the 3DGS's own sha256, kept when the background changes, never in a record."""
        sha = self._splat_shown()
        if not sha:
            raise Answer(409, "not-splat", WORDS["collision-needs-splat"])
        if self._is_parsed_kind(req):
            raise Answer(415, "not-collision-mesh", WORDS["not-collision-mesh"])
        if req.length > self.limits["collision"]:
            raise Answer(413, "too-large", WORDS["collision-too-large"])
        got = self._receive(req, lambda head: ({"kind": "collision"}, self.limits["collision"]) if bg.is_glb(head) else None)
        if not got["ok"]:
            raise Answer(415, "not-collision-mesh", WORDS["not-collision-mesh"]) if got["status"] == 415 else Answer(413, "too-large", WORDS["collision-too-large"])
        os.replace(got["tmp"], os.path.join(self.hub.dirs["backgrounds"], bg.collision_file_name(sha)))
        return {"bytes": got["bytes"]}

    def _collision_out(self, req: Request):
        sha = self._splat_shown()
        file = os.path.join(self.hub.dirs["backgrounds"], bg.collision_file_name(sha)) if sha else None
        if not file or not os.path.isfile(file):
            return 204, None, b"", {}
        return FileAnswer(file, "model/gltf-binary", {"Cache-Control": "no-store"})

    def _background_geo(self, req: Request) -> dict:
        """A place on the map: ``{text: "lat, lon"}`` or ``{lat, lon}``, drawn by the page round the site's origin
        with +x to the east; ``{off: true}`` takes it away. A camera solved on a picture does not look at a town."""
        body = req.json or {}
        with self.hub.lock:
            if body.get("off") is True:
                if (self.hub.scene()["background"] or {}).get("kind") == "geo":
                    self.hub.set_scene({"background": None})
                return {"background": self.hub.scene()["background"]}
            place = parse_lat_lon(body["text"]) if isinstance(body.get("text"), str) else parse_anchor({"lat": body.get("lat"), "lon": body.get("lon")})
            if not place:
                raise Answer(400, "bad-place", WORDS["bad-geo-place"])
            scene = self.hub.set_scene({"background": {"kind": "geo", "lat": place["lat"], "lon": place["lon"], "bearingDeg": 90}, "camera": None})
            return {"background": scene["background"]}

    def _background_off(self, req: Request) -> dict:
        """「背景を外す」: whatever the background is (a picture, a video, a 3D file, a town, the camera), it is
        taken away. The floor stays; a camera solved on a picture or a video goes with it (it has nothing to look
        at). The file stays in the work folder until another takes its place."""
        with self.hub.lock:
            shown = self.hub.scene()["background"]
            if shown:
                self.hub.set_scene({"background": None, **({"camera": None} if shown.get("kind") in ("still", "video") else {})})
            return {"background": self.hub.scene()["background"]}

    def _background_camera(self, req: Request) -> dict:
        """This computer's camera as the background: ``{on: true}`` or ``{off: true}``. Nothing of the camera
        comes here: the page opens the camera itself. The floor and the camera solved stay."""
        body = req.json or {}
        with self.hub.lock:
            if body.get("off") is True:
                if (self.hub.scene()["background"] or {}).get("kind") == "camera":
                    self.hub.set_scene({"background": None})
            elif body.get("on") is True:
                self.hub.set_scene({"background": {"kind": "camera"}})
            else:
                raise Answer(400, "bad-camera", WORDS["bad-camera-background"])
            return {"background": self.hub.scene()["background"]}

    # ---- records ----

    def _opened(self, req: Request):
        """The opened record itself, for the page to compare another with (its numbers are worked out in the
        page): ``{record, source}``; nothing (204) when none is opened."""
        opened = self.hub.opened_record()
        if not opened:
            return 204, None, b"", {"Cache-Control": "no-store"}
        return {"record": opened["record"], "source": {k: v for k, v in opened.items() if k in ("file", "ref", "version", "own")}}

    def _trial_record(self, req: Request) -> dict:
        """One episode of a trial as a record, for the page to compare (``?trial=<name>&episode=<n>``):
        ``{record, file}``. Nothing is opened or played."""
        trial = req.query.get("trial", "")
        try:
            episode = int(req.query.get("episode", ""))
            return {"record": trials.episode_record(self.hub.work, trial, episode), "file": f"{trial} #{episode}"}
        except (ValueError, LookupError) as e:
            raise Answer(404, "no-record", WORDS["no-record"], {"detail": str(e)}) from e

    def _play(self, req: Request) -> dict:
        """「記録を開く」 and 「もう一度再生」: ``{record, file?, position?, motion?}``, or ``{trial, episode, …}`` for an episode of a
        trial, ``{ref: "handle/name[:version]", …}`` for a record of PS.com, or ``{replay: true, position?, motion?}`` for the record played last. The two boxes are PS.com's (``record_send``): with its position the
        stage is stood as the record; with its motion alone what stands stays, and each robot of the record moves
        the one of the same product standing. ``{source, count, duration, unmatched, status}``."""
        body = req.json or {}
        position, motion = body.get("position", True) is not False, body.get("motion", True) is not False
        hub = self.hub
        fetched = None
        if isinstance(body.get("ref"), str) and body["ref"].strip():  # asked of PS.com before the stage is touched: nothing waits in between
            fetched = pscom.open_record(body["ref"], self.base)
        with hub.lock:
            if fetched:
                source_of = {k: fetched[k] for k in ("ref", "version", "latest", "own")}
                played = {"record": fetched["record"], "file": f"{fetched['ref']}:{fetched['version']}", "source": source_of}
                same = False
            elif body.get("replay") is True:
                played = self._played
                if not played:
                    opened = hub.opened_record()
                    played = {"record": opened["record"], "file": opened.get("file") or f"{opened.get('ref')}:{opened.get('version')}",
                              **({"source": {k: opened[k] for k in ("ref", "version", "latest", "own")}} if "ref" in opened else {})} if opened else None
                if not played:
                    raise Answer(400, "no-record", WORDS["no-record"])
                opened = hub.opened_record()
                same = bool(opened and opened.get("record") is played["record"])
            elif "trial" in body:  # an episode of a trial run into the work folder
                try:
                    played = {"record": trials.episode_record(hub.work, body.get("trial"), body.get("episode")), "file": f"{body['trial']} #{body['episode']}"}
                except LookupError as e:
                    raise Answer(400, "no-record", WORDS["no-record"], {"detail": str(e)}) from e
                same = False
            elif isinstance(body.get("record"), dict):
                played = {"record": body["record"], "file": body["file"] if isinstance(body.get("file"), str) and body["file"] else "record"}
                same = False
            else:
                raise Answer(400, "no-record", WORDS["no-record"])
            if not position and not motion:
                raise Answer(400, "nothing", WORDS["nothing-sent"])
            record, source = played["record"], played["file"]
            # A dataset's episode says no place: with a robot of its product standing, its motion alone (case A, 2026-12-15)
            standing = [d for d in hub.scene()["devices"] if d.get("type") != "item"]
            boxes = record_send.boxes_for(record, standing, position=position, motion=motion)
            steps = record_send.send_steps(position=boxes["position"], motion=boxes["motion"], same=same)
            unmatched, result = [], {"count": 0, "duration": 0}
            try:
                if steps["stand"]:
                    hub.open(record, played.get("source") or {"file": source})
                if steps["replay"] == "record":
                    result = hub.play(record, loop=body.get("loop") is True, speed=body.get("speed"), source=source)
                elif steps["replay"] == "standing":
                    scene = hub.scene()
                    placed = [{**d, "name": hub.name_of_device(d["id"]) or d["id"]} for d in scene["devices"] if d.get("type") != "item"]
                    from .stream import as_version3
                    plan = record_send.send_plan(as_version3(record), placed, position=False, motion=True)
                    unmatched = plan["unmatched"]
                    # The record laid is the opened one (2026-12-16, the owner: 記録 ▾ named the one stood before, 比べる
                    # took it as A, and a save wrote it and not the motion played): what stands, as the stage would
                    # write it, with the motion laid on it and the record's name
                    try:
                        stage = stream.messages_to_record(scene, [])["record"]
                    except InputError:
                        # The stage cannot be written as a record (its floor is smaller than a record's may be: a
                        # strip of tape; a save says so itself): the record laid is the plan, on what stands
                        stage = plan["record"]
                    laid = {**stage,
                            **({"name": record["name"]} if isinstance(record.get("name"), str) and record["name"] else {}),
                            "routes": plan["record"].get("routes", []), "traces": plan["record"].get("traces", [])}
                    # The states are the plan's (read as before): the stage's floor in `laid` is not read back as a record's
                    hub.lay(laid, played.get("source") or {"file": source}, motion=plan["record"])
                    result = hub.play(plan["record"], loop=body.get("loop") is True, speed=body.get("speed"), source=source)
            except (TypeError, KeyError, AttributeError, InputError) as e:
                raise Answer(400, "no-record", WORDS["no-record"], {"detail": str(e)}) from e
            self._played = played
            return {"source": source, **result, "unmatched": unmatched, "status": hub.status()}

    # ---- the floor, the camera, the fixed points ----

    def _drop_fixed_site(self) -> dict:
        """The fixed points decided on the camera before are not this camera's: they go, and the site they named."""
        scene = self.hub.scene()
        if not scene.get("fixedSite"):
            return {}
        return {"fixedSite": None, **({"siteFrameId": None} if scene["siteFrameId"] == scene["fixedSite"]["id"] else {})}

    def _on_picture(self) -> bool:
        return (self.hub.scene()["background"] or {}).get("kind") in ("still", "video", "camera")

    def decide_floor(self, body: dict) -> dict:
        """「床を決定」 on a picture: ``{pixels: [{u, v}×4], edgesM: [a, b], width, height}``, the 4 corners clicked
        and the 2 lengths; the lens and the depth come from the clicks, then the camera. On a 3DGS or a USD:
        ``{points, edgesM, eye}`` (see ``_floor_on_points``)."""
        if "points" in body:
            return self._floor_on_points(body)
        pixels, edges, width, height = (body.get(k) for k in ("pixels", "edgesM", "width", "height"))
        if not (isinstance(pixels, list) and len(pixels) == 4 and all(isinstance(p, dict) and finite(p.get("u")) and finite(p.get("v")) for p in pixels)) \
                or not (finite(width) and width > 0 and finite(height) and height > 0):
            raise Answer(400, "bad-floor", WORDS["bad-floor"])
        clicks = [{"u": p["u"], "v": p["v"]} for p in pixels]
        size = {"width": width, "height": height}

        def refused(reason, mirrored="reversed"):
            return Answer(422, "mirrored", WORDS[mirrored]) if reason == "mirrored" else Answer(422, "flat", WORDS["flat"])

        with self.hub.lock:
            scene = self.hub.scene()
            # An opened record's floor: its corners, in its order (clicked the other way round is refused)
            if self.hub.floor_is_known() and scene["floor"]:
                solved = floor_solve.pose_from_floor_quad(clicks, scene["floor"]["corners"], {**size, "allowMirror": False})
                if not solved or not solved.get("extr"):
                    raise refused((solved or {}).get("reason"))
                camera = {"intr": solved["intr"], "extr": solved["extr"]}
                self.hub.set_scene({"camera": camera, **self._drop_fixed_site()})
                return {"residualPx": solved["residualPx"], "residualM": solved.get("residualM"), "mirrored": False, "edgesM": scene["floor"]["edgesM"],
                        "derived": False, "camera": camera, "floor": self.hub.scene()["floor"]}
            # A new floor. Clicked the other way round (anticlockwise on the picture: the camera would be under
            # the floor) it is refused, so corner 1→2 always runs along +x with the floor on its +y side
            if not (isinstance(edges, list) and len(edges) == 2 and all(finite(e) and e > 0 for e in edges)):
                raise Answer(400, "bad-floor", WORDS["bad-floor"])
            edge12, typed23 = edges
            found = floor_solve.floor_from_clicks(clicks, edge12, {**size, "edge23M": typed23})
            if not found or not found.get("intr"):
                raise refused(None)
            solved = floor_solve.pose_from_floor_quad(clicks, floor_solve.floor_scale_from_edge(clicks, edge12, found["edge23M"]),
                                                      {**size, "intr": found["intr"], "allowMirror": False})
            if not solved or not solved.get("extr"):
                raise refused((solved or {}).get("reason"), "new-reversed")
            edge23 = floor_solve.mm(found["edge23M"])
            camera = {"intr": solved["intr"], "extr": solved["extr"]}
            self.hub.set_scene({"camera": camera, "floor": {"corners": [{k: c[k] for k in "xyz"} for c in solved["siteCorners"]], "edgesM": [edge12, edge23]},
                                "siteFrameId": None, "fixedSite": None})
            return {"residualPx": solved["residualPx"], "residualM": solved.get("residualM"), "mirrored": solved["mirrored"], "edgesM": [edge12, edge23],
                    "derived": found["derived"], "camera": camera, "floor": self.hub.scene()["floor"]}

    def _floor_on_points(self, body: dict) -> dict:
        """「床を決定」 on a 3DGS or a USD: the 4 corners clicked as points of the file and the eye they were clicked
        from. The frame (where the file stands on the site) is written beside the file."""
        with self.hub.lock:
            scene = self.hub.scene()
            background = scene["background"]
            if not background or background.get("kind") not in ("splat", "usd") or not background.get("sha256") or not finite(background.get("bytes")):
                raise Answer(400, "bad-floor", WORDS["bad-floor"])
            known = {"corners": scene["floor"]["corners"], "edgesM": scene["floor"]["edgesM"]} if self.hub.floor_is_known() and scene["floor"] else None
            found = floor_solve.floor_from_points(body.get("points"), body.get("edgesM"), {"eye": body.get("eye"), **({"known": known} if known else {})})
            if "refused" in found:
                if found["refused"] == "bad":
                    raise Answer(400, "bad-floor", WORDS["bad-floor"])
                if found["refused"] == "notPlane":
                    raise Answer(422, "not-plane", WORDS["not-plane"])
                raise Answer(422, "mirrored", WORDS["reversed" if found["refused"] == "reversed" or known else "new-reversed"])
            bg.write_frame(self.hub.dirs["backgrounds"], background["name"],
                           {"v": 1, "matrix": found["matrix"], "points": [{k: p[k] for k in "xyz"} for p in body["points"]], "edgesM": found["edgesM"],
                            "sha256": background["sha256"], "bytes": background["bytes"]})
            self.hub.set_scene({"camera": None} if known else {"camera": None, "floor": {"corners": found["corners"], "edgesM": found["edgesM"]}, "siteFrameId": None})
            return {"edgesM": found["edgesM"], "derived": not known}

    def _camera(self, req: Request) -> dict:
        """A camera solved in the page (lined up by eye), taken as it is: ``{camera: {intr, extr}, floor?}``, on a
        picture background only. The fixed points decided on the camera before go with it."""
        body = req.json or {}
        camera = site_checks.check_camera(body.get("camera"))
        if not camera:
            raise Answer(400, "bad-camera", WORDS["bad-camera"])
        floor = None
        if body.get("floor") is not None:
            f = body["floor"]
            if not (isinstance(f, dict) and isinstance(f.get("corners"), list) and len(f["corners"]) == 4
                    and all(isinstance(c, dict) and all(finite(c.get(k)) for k in "xyz") for c in f["corners"])
                    and isinstance(f.get("edgesM"), list) and len(f["edgesM"]) == 2 and all(finite(e) and e > 0 for e in f["edgesM"])):
                raise Answer(400, "bad-camera", WORDS["bad-camera"])
            floor = {"corners": [{k: c[k] for k in "xyz"} for c in f["corners"]], "edgesM": list(f["edgesM"])}
        with self.hub.lock:
            if not self._on_picture():
                raise Answer(409, "not-picture", WORDS["camera-needs-picture"])
            scene = self.hub.set_scene({"camera": camera, **({"floor": floor, "siteFrameId": None, "fixedSite": None} if floor else self._drop_fixed_site())})
            return {"camera": scene["camera"], "floor": scene["floor"]}

    def _fixed_site(self, req: Request) -> dict:
        """The fixed points (基準点) decided in the page on the scene's camera: ``{site}``, refused when it carries a
        pixel; the scene's siteFrameId names it from then on. ``{off: true}`` takes it away."""
        body = req.json or {}
        with self.hub.lock:
            if body.get("off") is True:
                self.hub.set_scene(self._drop_fixed_site())
                return {"fixedSite": None}
            site = site_checks.check_fixed_site(body.get("site"))
            if not site:
                raise Answer(400, "bad-site", WORDS["bad-fixed-site"])
            if not self._on_picture() or not self.hub.scene()["camera"]:
                raise Answer(409, "not-picture", WORDS["camera-needs-picture"])
            return {"fixedSite": self.hub.set_scene({"fixedSite": site, "siteFrameId": site["id"]}).get("fixedSite")}


def _sha256_of(file: str) -> str:
    digest = hashlib.sha256()
    with open(file, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def local_dirs(machine_dirs: list, made_in: str) -> list:
    """The folders the stage lists local robots from: each ``--machine`` folder (one that holds ``bundle.json``,
    or folders that do), and, for a machine folder that holds a URDF instead, its drawing made from it in the work
    folder (``made_in``): nothing is written into the person's own folder."""
    out, made = [], False
    for given in machine_dirs:
        folder = Path(given).expanduser()
        out.append(str(folder))
        for candidate in [folder, *sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))] if folder.is_dir() else []:
            urdfs = sorted(candidate.glob("*.urdf"))
            if (candidate / "bundle.json").is_file() or not urdfs:
                continue
            name = candidate.name
            target = Path(made_in) / name
            try:
                from ..bundle import make_bundle
                profile = _read_json(candidate / "profile.json")
                make_bundle(urdfs[0], product=_read_json(candidate / "product.json") or {}, profile=profile if isinstance(profile, dict) else None,
                            name=name, out_dir=target)
                made = True
            except Exception as e:  # noqa: BLE001 - a folder that cannot be drawn is said and left out; the stage opens
                print(f"psbx stage: {candidate}: its drawing could not be made ({e})", file=sys.stderr)
    return out + ([made_in] if made else [])


def _earlier_picture(work: Path) -> Path | None:
    """The picture a work folder of the earlier stage names (``stage.json``, else ``scene.json``: ``"picture"``)."""
    for name in ("stage.json", "scene.json"):
        d = _read_json(work / name)
        given = d.get("picture") if isinstance(d, dict) else None
        if isinstance(given, str) and given:
            p = Path(given)
            return (p if p.is_absolute() else work / p).resolve()
    return None


def _earlier_floor(work: Path) -> dict | None:
    """The floor a work folder of the earlier stage was decided with (``site.json``): the 4 corners clicked on the
    picture, the 2 lengths and the picture's size, as ``decide_floor`` takes them; None when there is none."""
    site = _read_json(work / "site.json")
    try:
        floor = site["floor"]
        camera = site["cameras"][floor["camera"]]
        pixels = [{"u": float(u), "v": float(v)} for u, v in floor["corners_px"]]
        edges = [float(floor["edges_m"][0]), float(floor["edges_m"][1])]
        width, height = float(camera["width"]), float(camera["height"])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return {"pixels": pixels, "edgesM": edges, "width": width, "height": height} if len(pixels) == 4 else None


def _fitted_camera(work: Path) -> dict | None:
    """The camera and the floor of a site whose camera was solved already (``psbx site fit``, the earlier stage: its
    K, R and t), in the stage's frame, as ``set_scene`` takes them (2026-12-15): the stage's world is three's, y up,
    and the site's x, y, z is three's x, z, -y (the ROS frame the stage places robots in is the site's). None when the
    site has no such camera."""
    site = _read_json(work / "site.json")
    try:
        floor = site["floor"]
        camera = site["cameras"][floor["camera"]]
        K = [[float(v) for v in row] for row in camera["K"]]
        R = [[float(v) for v in row] for row in camera["R"]]
        t = [float(v) for v in camera["t"]]
        dist = [float(v) for v in camera.get("dist") or [0, 0, 0, 0, 0]]
        corners = [[float(v) for v in c] for c in floor["corners_m"]]
        edges = [float(floor["edges_m"][0]), float(floor["edges_m"][1])]
        width, height = float(camera["width"]), float(camera["height"])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    if len(K) != 3 or len(R) != 3 or any(len(r) != 3 for r in K + R) or len(t) != 3 or len(corners) != 4 \
            or any(len(c) != 3 for c in corners) or not all(math.isfinite(v) for v in [*sum(K + R, []), *t, *dist, width, height]):
        return None
    # site -> three: (x, y, z) -> (x, z, -y); a point p_three is the site's M^T p_three, so R_three = R M^T
    r3 = [[row[0], row[2], -row[1]] for row in R]
    return {
        "camera": {"intr": {"fx": K[0][0], "fy": K[1][1], "cx": K[0][2], "cy": K[1][2], "width": width, "height": height, "dist": dist},
                   "extr": {"R": [v for row in r3 for v in row], "t": t}},
        "floor": {"corners": [{"x": c[0], "y": c[2], "z": -c[1]} for c in corners], "edgesM": edges},
    }


def open_stage(target=None, work=None, machine_dirs=(), port: int = 0) -> StageApp:
    """The stage of the ``psbx stage`` command. ``target``: a file to show as the background (a picture, a video, a
    3DGS, a USD; its work folder is next to it, named after it, unless ``work`` says), a work folder, or nothing
    (the folder one is in). What the stage keeps is under ``stage/`` in the work folder."""
    target = Path(target).expanduser() if target is not None else None
    background, carried = None, None
    if target is None:
        folder = Path(work) if work is not None else Path.cwd()
    elif target.is_dir():
        if work is not None:
            raise InputError("give a file with --dir, or a work folder alone, not both")
        folder = target
    else:
        if not target.is_file():
            raise InputError(f"{str(target)!r}: no such file")
        with open(target, "rb") as f:
            if not bg.background_kind(f.read(bg.KIND_HEAD_BYTES)):
                raise InputError(f"{str(target)!r} is not a picture, a video, a 3DGS (.ply .spz) or a USD")
        folder = Path(work) if work is not None else target.parent / target.stem
        background = target
    app = StageApp(str(folder), machine_dirs=[str(d) for d in machine_dirs], port=port)
    try:
        fresh = not os.path.isfile(app.hub._scene_file)
        if background is None and app.hub.scene()["background"] is None and fresh:
            earlier = _earlier_picture(folder)  # a work folder of the earlier stage: its picture, to begin with
            background = earlier if earlier and earlier.is_file() else None
            carried = _earlier_floor(folder) if background else None
        elif background is not None and fresh:
            # A picture whose work folder has a site fitted on it (`psbx site fit photo.jpg --out photo/site.json`,
            # 2026-12-15): its floor, the first time the stage opens there
            carried = _earlier_floor(folder)
        if background is not None:
            app.use_background(background)
        fitted = _fitted_camera(folder) if carried else None
        if fitted and app.hub.scene()["background"] and app.hub.scene()["floor"] is None:
            # The camera the site was fitted with, as it is (solving again from the corners can give another lens)
            app.hub.set_scene({**fitted, "siteFrameId": None, "fixedSite": None})
        elif carried and app.hub.scene()["background"] and app.hub.scene()["floor"] is None:
            # Its floor, decided again here from the corners it was decided with (the other way round when this
            # stage would have them the other way); one that cannot be decided is left for the person
            for pixels in (carried["pixels"], carried["pixels"][::-1]):
                try:
                    app.decide_floor({**carried, "pixels": pixels})
                    break
                except Answer:
                    continue
    except BaseException:
        app.close()
        raise
    return app
