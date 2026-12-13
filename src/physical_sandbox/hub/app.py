"""The stage: the server, the hub and the calls the page makes, put together.

Each call has the name and the shape the Node-RED pane's server gives it (its ``plugin/routes.ts``), since the page
is the same one.
"""
from __future__ import annotations

from .. import catalog, push
from . import machines
from .core import Hub, refuse
from .server import HubServer, Request


class StageApp:
    def __init__(self, work: str, machine_dirs: list | None = None, port: int = 0, clock=None):
        self.base = catalog._base()
        self.roots = machines.Roots(str(catalog.cache_root()), [str(d) for d in machine_dirs or []])
        self.files = machines.CatalogFiles(self.base)
        self.server = HubServer(port)
        self.hub = Hub(work, publish=self.server.comms.publish, clock=clock, bundle_of=self._bundle_of,
                       login_status=lambda: push.login_status(self.base))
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

    # ---- the calls ----

    def _routes(self) -> None:
        s, hub = self.server, self.hub
        s.get("scene", lambda req: hub.scene())
        s.get("pane/status", lambda req: {"site": hub.scene()["site"], "status": hub.status()})
        s.post("scene/site", self._site)
        s.post("scene/place", lambda req: hub.place(req.json or {}))
        s.post("scene/remove", lambda req: hub.remove(req.json or {}))
        s.get("machines", self._machines)
        s.get("bundles/resolve", self._resolve)
        s.get_under("bundles/", self._bundle_file)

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
