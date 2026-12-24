"""psbx simready: a SimReady USD folder to an object. The USD files are made here; no asset is downloaded."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pxr", reason="needs the [usd] extra")

from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt  # noqa: E402

from physical_sandbox import simready  # noqa: E402
from physical_sandbox.bundle import make_bundle, read_meshes  # noqa: E402
from physical_sandbox.cli import main  # noqa: E402
from physical_sandbox.errors import InputError  # noqa: E402
from physical_sandbox.machine_tools import check, wrap_object  # noqa: E402

BY = "Attribution 4.0 International\n\n====\n\nCreative Commons Corporation"
CUBE = simready._CUBE


def quiet(*_):
    pass


def _mesh(stage, path, points, faces, *, uv=None, collide=True, mass=None, at=None, double=False):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(double)
    if at is not None:
        UsdGeom.XformCommonAPI(mesh).SetTranslate(Gf.Vec3d(*at))
    if uv is not None:
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(
            Vt.Vec2fArray([Gf.Vec2f(*map(float, c)) for c in uv]))
    if collide:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    if mass is not None:
        UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateMassAttr(mass)
    return mesh


def _material(stage, name, *, colour=None, picture=None, mdl_colour=None):
    material = UsdShade.Material.Define(stage, f"/RootNode/Looks/{name}")
    shader = UsdShade.Shader.Define(stage, f"/RootNode/Looks/{name}/Preview")
    shader.CreateIdAttr("UsdPreviewSurface")
    if colour:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    if picture:
        tex = UsdShade.Shader.Define(stage, f"/RootNode/Looks/{name}/Albedo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(picture)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    if mdl_colour:
        mdl = UsdShade.Shader.Define(stage, f"/RootNode/Looks/{name}/Mdl")
        mdl.SetSourceAsset("../OmniPBR.mdl", "mdl")
        mdl.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        mdl.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*mdl_colour))
        material.CreateSurfaceOutput("mdl").ConnectToSource(mdl.CreateOutput("out", Sdf.ValueTypeNames.Token))
    return material


def _rub(stage, name, static, dynamic, restitution=0.2, density=None):
    material = UsdShade.Material.Define(stage, f"/RootNode/PhysicsMaterials/{name}")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(restitution)
    if density:
        api.CreateDensityAttr(density)
    return material


def item(root: Path, name: str, build, *, licence="CC-BY-4.0", text=BY, up="Z", metres=1.0) -> Path:
    """A folder laid out as the dataset's: simready_usd/, its package file and its licence."""
    folder = root / name
    usd = folder / "simready_usd"
    (usd / "Textures").mkdir(parents=True)
    (folder / ".metadata").mkdir()
    (folder / ".metadata" / "LICENSE.txt").write_text(text)
    (folder / ".metadata" / "com.nvidia.simready.root_usds.json").write_text(
        json.dumps({"entries": [f"simready_usd/sm_{name}.usda"]}))
    stage = Usd.Stage.CreateNew(str(usd / f"sm_{name}.usda"))
    UsdGeom.SetStageUpAxis(stage, up)
    UsdGeom.SetStageMetersPerUnit(stage, metres)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/RootNode").GetPrim())
    build(stage, usd)
    stage.Save()
    (folder / "com.nvidia.simready.packaging.json").write_text(json.dumps(
        {"license": licence, "package_id": f"test.{name}", "content_hash": {"sha256": name.ljust(64, "0")}}))
    return folder


def table(stage, usd):
    """A top and four legs, 1.2 x 0.6 x 0.7 m: five boxes of one mesh, red, 12 kg."""
    boxes = [((1.2, 0.6, 0.05), (0, 0, 0.675))]
    boxes += [((0.05, 0.05, 0.65), (x, y, 0.325)) for x in (-.55, .55) for y in (-.25, .25)]
    points = np.vstack([CUBE[0] * size + at for size, at in boxes])
    faces = np.vstack([CUBE[1] + 8 * i for i in range(5)])
    mesh = _mesh(stage, "/RootNode/Geometry/table", points, faces, mass=12.0)
    mesh.GetPrim().CreateAttribute("physics:centerOfMass", Sdf.ValueTypeNames.Point3f).Set(Gf.Vec3f(0, 0, 0.5))
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(_material(stage, "paint", colour=(1, 0, 0)))
    binding.Bind(_rub(stage, "wood", 0.5, 0.4), materialPurpose="physics")


def _object(folder: Path) -> dict:
    return json.loads((folder / "object.json").read_text())


def _extent(glb: Path):
    points = np.vstack([m.positions for m in read_meshes(glb)])
    return points.min(axis=0), points.max(axis=0)


def test_a_table_keeps_its_size_colour_mass_friction_and_legs(tmp_path):
    done = simready.convert(item(tmp_path, "table_a01", table), tmp_path / "out" / "table_a01", names={"ja": "机"})
    obj = _object(done.folder)
    lo, hi = _extent(done.folder / "table-a01.glb")
    assert hi - lo == pytest.approx([1.2, 0.6, 0.7], abs=1e-4)
    assert [m.colour for m in read_meshes(done.folder / "table-a01.glb")] == [{"colorHex": "#ff0000"}]
    assert obj["massKg"] == 12 and obj["centerOfMassM"] == [0, 0, 0.5]
    assert obj["friction"] == {"static": 0.5, "dynamic": 0.4} and obj["restitution"] == 0.2
    assert len(obj["collision"]) == 5  # the top and each leg, not one block with no room under it
    assert obj["display"] == {"ja": "机", "en": "Table a01"}
    result = check(done.folder)
    assert result.ok and result.warnings == [], result.items


def test_the_attribution_says_who_what_where_under_which_licence_and_what_was_changed(tmp_path):
    commit = "c" * 40
    done = simready.convert(item(tmp_path, "table_a01", table), tmp_path / "out" / "table_a01", names={"ja": "机"},
                            revision=commit)
    (work,) = _object(done.folder)["attribution"]
    assert work["title"] == "table_a01" and work["author"] == "NVIDIA" and work["licenseId"] == "CC-BY-4.0"
    assert work["licenseUrl"] == "https://creativecommons.org/licenses/by/4.0/" and work["revision"] == commit
    assert work["sourceUrl"] == f"https://huggingface.co/datasets/nvidia/simready-assets/tree/{commit}/table_a01"
    assert set(work["changes"]) == {"ja", "en"}
    glb = (done.folder / "table-a01.glb").read_bytes()
    assert b'"copyright"' in glb and b"by NVIDIA" in glb
    assert (done.folder / "LICENSE.txt").read_text() == BY
    note = (done.folder / "SOURCE.md").read_text()
    for said in ("table_a01", "NVIDIA", work["sourceUrl"], work["licenseUrl"], *work["changes"].values()):
        assert said in note


def test_the_urdf_a_push_makes_loads_with_the_mass_and_the_pieces(tmp_path):
    import mujoco

    done = simready.convert(item(tmp_path, "table_a01", table), tmp_path / "out" / "table_a01")
    urdf = wrap_object(done.folder / "table-a01.glb", unit="m", out_dir=tmp_path / "w", physics=_object(done.folder))
    model = mujoco.MjModel.from_xml_path(str(urdf))  # as MuJoCo reads any URDF: what is only drawn is left out
    assert model.ngeom == 5
    text = urdf.read_text()
    assert '<mass value="12" />' in text and '<origin xyz="0 0 0.5" rpy="0 0 0" />' in text
    bundle = make_bundle(urdf, product={}, profile=None, name="table-a01", out_dir=tmp_path / "b")
    assert json.loads(bundle.bundle_path.read_text())["dimensions"] == pytest.approx(
        {"lengthM": 1.2, "widthM": 0.6, "heightM": 0.7}, abs=0.0015)  # it rounds up to the next millimetre


def test_y_up_and_centimetres_become_z_up_and_metres(tmp_path):
    def box(stage, usd):
        _mesh(stage, "/RootNode/box", CUBE[0] * (20, 60, 40), CUBE[1], at=(0, 30, 0))

    done = simready.convert(item(tmp_path, "box_a01", box, up="Y", metres=0.01), tmp_path / "out" / "box_a01")
    lo, hi = _extent(done.folder / "box-a01.glb")
    assert lo == pytest.approx([-0.1, -0.2, 0], abs=1e-5) and hi == pytest.approx([0.1, 0.2, 0.6], abs=1e-5)


def test_the_mdl_colour_wins_over_the_preview_one(tmp_path):
    def box(stage, usd):
        mesh = _mesh(stage, "/RootNode/box", CUBE[0], CUBE[1])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            _material(stage, "blue", colour=(0.8, 0.18, 0), mdl_colour=(0, 0, 1)))

    done = simready.convert(item(tmp_path, "box_a01", box), tmp_path / "out" / "box_a01")
    assert read_meshes(done.folder / "box-a01.glb")[0].colour == {"colorHex": "#0000ff"}


def test_face_subsets_are_parts_and_a_udim_set_is_one_picture_a_tile(tmp_path):
    def box(stage, usd):
        for tile, colour in ((1001, (255, 0, 0)), (1002, (0, 255, 0))):
            Image.new("RGB", (8, 8), colour).save(usd / "Textures" / f"T.{tile}.png")
        corners = [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9)]
        uv = [(u + (1 if f >= 6 else 0), v) for f in range(12) for u, v in corners]
        mesh = _mesh(stage, "/RootNode/box", CUBE[0], CUBE[1], uv=uv)
        api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        api.Bind(_material(stage, "tiles", picture="./Textures/T.<UDIM>.png"))
        lid = UsdGeom.Subset.CreateGeomSubset(mesh, "lid", "face", Vt.IntArray([0, 1]), "materialBind")
        UsdShade.MaterialBindingAPI.Apply(lid.GetPrim()).Bind(_material(stage, "grey", colour=(0.2, 0.2, 0.2)))

    done = simready.convert(item(tmp_path, "box_a01", box), tmp_path / "out" / "box_a01")
    parts = read_meshes(done.folder / "box-a01.glb")
    assert sorted(len(p.faces) for p in parts) == [2, 4, 6]
    pictured = [p for p in parts if p.image]
    assert len(pictured) == 2 and all(p.uvs.min() >= 0 and p.uvs.max() <= 1 for p in pictured)


def test_a_thinned_surface_keeps_its_picture_in_place(tmp_path):
    n = 180  # 64,800 triangles over a square whose picture is its own coordinates, in two halves with a seam
    grid = np.linspace(0, 1, n + 1)
    points = np.array([(x, y, 0.02 * np.sin(9 * x) * np.cos(7 * y)) for y in grid for x in grid])
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    a = (j * (n + 1) + i).reshape(-1)
    faces = np.vstack([np.column_stack([a, a + 1, a + n + 2]), np.column_stack([a, a + n + 2, a + n + 1])])
    right = points[faces][:, :, 0].mean(axis=1) > 0.5
    coords = points[faces][:, :, :2] + np.where(right, 3.0, 0.0)[:, None, None]  # the right half: three pictures on

    def sheet(stage, usd):
        Image.new("RGB", (8, 8), (9, 9, 9)).save(usd / "Textures" / "T.png")
        mesh = _mesh(stage, "/RootNode/sheet", points, faces, uv=coords.reshape(-1, 2), double=True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, "p", picture="./Textures/T.png"))

    done = simready.convert(item(tmp_path, "sheet_a01", sheet), tmp_path / "out" / "sheet_a01", max_faces=4000)
    (part,) = read_meshes(done.folder / "sheet-a01.glb")
    assert len(part.faces) <= 4000 and any("thinned from 64800" in n for n in done.notes)
    where = part.positions[part.faces][:, :, :2]
    assert np.abs((part.uvs[part.faces] - where + 0.5) % 1 - 0.5).max() < 0.03
    normal = np.cross(*(np.moveaxis(part.positions[part.faces][:, 1:] - part.positions[part.faces][:, :1], 1, 0)))
    assert (normal[:, 2] > 0).any() and (normal[:, 2] < 0).any()  # an open sheet is drawn from both sides


def test_a_fine_net_does_not_take_the_triangles_of_the_plain_wall_beside_it():
    counts, areas = np.array([200_000, 800, 40]), np.array([1.0, 9.0, 0.1])
    shares = simready._shares(counts, areas, 10_000, 20_000)
    assert shares.tolist()[1:] == [800, 40] and 9_000 < shares.sum() <= 10_000
    assert simready._shares(np.array([900, 800]), np.array([1.0, 1.0]), 10_000, 20_000).tolist() == [900, 800]


def test_a_coarse_sheet_keeps_every_triangle_and_gets_its_back(tmp_path):
    turn = np.linspace(0, 2 * np.pi, 61)  # an open tube of 120 long thin triangles
    points = np.array([(np.cos(a), np.sin(a), z) for z in (0.0, 5.0) for a in turn])
    faces = [f for i in range(60) for f in ((i, i + 1, i + 62), (i, i + 62, i + 61))]
    done = simready.convert(item(tmp_path, "tube_a01", lambda s, u: _mesh(s, "/RootNode/t", points, faces, double=True)),
                            tmp_path / "out" / "tube_a01")
    assert done.facts["triangles"] == 240 and not any("thinned" in n for n in done.notes)


def test_an_inside_out_shell_is_turned(tmp_path):
    done = simready.convert(item(tmp_path, "box_a01", lambda s, u: _mesh(s, "/RootNode/b", CUBE[0], CUBE[1][:, ::-1])),
                            tmp_path / "out" / "box_a01")
    (part,) = read_meshes(done.folder / "box-a01.glb")
    assert simready._volume(part.positions, part.faces) == pytest.approx(1.0)


def test_a_body_s_own_mass_wins_and_joints_are_said_to_be_lost(tmp_path):
    def cart(stage, usd):
        for name, at in (("base", (0, 0, 0)), ("wheel", (0, 0, 2))):
            body = UsdGeom.Xform.Define(stage, f"/RootNode/{name}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            _mesh(stage, f"/RootNode/{name}/mesh", CUBE[0], CUBE[1], mass=200.0 if name == "base" else 10.0, at=at)
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath("/RootNode/base")).CreateMassAttr(30.0)
        UsdPhysics.RevoluteJoint.Define(stage, "/RootNode/hinge")
        UsdPhysics.FixedJoint.Define(stage, "/RootNode/weld")

    done = simready.convert(item(tmp_path, "cart_a01", cart), tmp_path / "out" / "cart_a01")
    obj = _object(done.folder)
    assert obj["massKg"] == 40 and obj["centerOfMassM"] == [0, 0, 0.5]
    assert any("1 moving joints are lost" in n for n in obj["notes"])


def test_a_density_gives_the_mass_and_none_gives_none(tmp_path):
    def dense(stage, usd):
        mesh = _mesh(stage, "/RootNode/b", CUBE[0], CUBE[1])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_rub(stage, "m", 0.3, 0.3, density=600.0),
                                                               materialPurpose="physics")

    done = simready.convert(item(tmp_path, "dense_a01", dense), tmp_path / "out" / "dense_a01")
    assert _object(done.folder)["massKg"] == pytest.approx(600) and any("density x volume" in n for n in done.notes)
    bare = simready.convert(item(tmp_path, "bare_a01", lambda s, u: _mesh(s, "/RootNode/b", CUBE[0], CUBE[1], collide=False)),
                            tmp_path / "out" / "bare_a01")
    obj = _object(bare.folder)
    assert not {"massKg", "friction", "collision"} & set(obj)
    assert {"mass: none given", "friction: none given", "collision: nothing in it collides"} <= set(obj["notes"])


@pytest.mark.parametrize("points", [
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],  # flat
    [(0, 0, 0), (1, 1, 1), (2, 2, 2)],  # on a line
    [(0, 0, 0)],
])
def test_what_has_no_volume_collides_as_a_thin_plate(points):
    corners, faces = simready.convex_hull(np.array(points, float))
    assert simready._volume(corners, faces) > 0
    assert (np.ptp(corners, axis=0) >= 0).all() and np.isfinite(corners).all()


def test_the_hull_of_a_box_is_the_box_facing_out():
    corners, faces = simready.convex_hull(CUBE[0] * (2, 0.01, 0.3) + 5)
    assert simready._volume(corners, faces) == pytest.approx(0.006, rel=1e-3)


def test_too_many_loose_bits_become_one_piece_a_mesh():
    rng = np.random.default_rng(0)
    points = np.vstack([CUBE[0] * 0.3 + c for c in rng.random((100, 3)) * 1.2])
    faces = np.vstack([CUBE[1] + 8 * i for i in range(100)])
    notes: list = []
    apart = [("m", np.vstack([CUBE[0] * 0.3 + (x, y, 0) for x in range(10) for y in range(10)]), faces)]
    assert len(simready.convex_pieces(apart, notes)) == 1 and "one convex piece for each of 1 meshes" in notes[0]
    assert len(simready.convex_pieces([("m", points, faces)], [])) <= simready.MAX_PIECES


@pytest.mark.parametrize("change, why", [
    ({"licence": "CC-BY-NC-4.0"}, "CC-BY-NC-4.0"), ({"licence": None}, "None"), ({"text": "All rights reserved"}, "All rights")])
def test_a_licence_that_is_not_cc_by_is_not_converted(tmp_path, change, why):
    with pytest.raises(InputError, match=why):
        simready.convert(item(tmp_path, "table_a01", table, **change), tmp_path / "out" / "table_a01")
    assert not (tmp_path / "out" / "table_a01").exists()


def test_a_picture_outside_the_item_is_refused(tmp_path):
    Image.new("RGB", (4, 4)).save(tmp_path / "private.png")

    def box(stage, usd):
        mesh = _mesh(stage, "/RootNode/box", CUBE[0], CUBE[1], uv=[(0, 0)] * 36)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, "p", picture="../../private.png"))

    with pytest.raises(InputError):
        simready.convert(item(tmp_path, "box_a01", box), tmp_path / "out" / "box_a01")


def test_pictures_not_downloaded_yet_are_named(tmp_path):
    def box(stage, usd):
        mesh = _mesh(stage, "/RootNode/box", CUBE[0], CUBE[1], uv=[(0, 0)] * 36)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, "p", picture="./Textures/T.<UDIM>.png"))

    folder = item(tmp_path, "box_a01", box)
    assert simready.missing_pictures(folder) == ["simready_usd/Textures/T.<UDIM>.png"]
    done = simready.convert(folder, tmp_path / "out" / "box_a01")
    assert any("1 pictures are not in the folder" in n for n in done.notes)


def _batch(tmp_path):
    source = tmp_path / "in"
    item(source, "table_a01", table)
    item(source, "table_a02", table)
    bad = item(source, "broken_a01", table)
    (bad / "simready_usd" / "sm_broken_a01.usda").write_text("#usda 1.0\nthis is no USD")
    item(source, "closed_a01", table, licence="LicenseRef-Own")
    return source


def test_a_batch_goes_past_what_fails_and_picks_up_where_it_stopped(tmp_path, capfd):
    source, out = _batch(tmp_path), tmp_path / "out"
    names = tmp_path / "names.csv"
    names.write_text("# the names\nitem,ja,en,category\ntable_a01,机,Desk,fixture\n")
    assert main(["simready", "convert", str(source), "--out", str(out), "--list", str(names), "--jobs", "2"]) == 1
    assert "2 converted, 0 already there, 2 failed" in capfd.readouterr().out
    rows = {r["item"]: r for r in csv.DictReader((out / "report.csv").open(encoding="utf-8"))}
    assert rows["table_a01"]["status"] == "done" and rows["table_a01"]["ja"] == "机" and rows["table_a01"]["massKg"] == "12.0"
    assert rows["closed_a01"]["status"] == "failed" and "licence" in rows["closed_a01"]["reason"]
    assert rows["broken_a01"]["status"] == "failed" and not (out / "broken_a01").exists()

    before = (out / "table_a01" / "table-a01.glb").stat().st_mtime_ns
    names.write_text("item,ja,en\ntable_a01,作業机,Desk\n")
    assert main(["simready", "convert", str(source), "--out", str(out), "--list", str(names)]) == 1
    assert "0 converted, 2 already there, 2 failed" in capfd.readouterr().out
    assert (out / "table_a01" / "table-a01.glb").stat().st_mtime_ns == before
    assert _object(out / "table_a01")["display"]["ja"] == "作業机"  # a new name needs no new conversion
    rows = {r["item"]: r for r in csv.DictReader((out / "report.csv").open(encoding="utf-8"))}
    assert rows["table_a02"]["status"] == "done" and rows["table_a02"]["massKg"] == "12.0"


def test_the_commit_a_download_came_from_can_be_recorded(tmp_path):
    source, commit = item(tmp_path / "in", "table_a01", table), "d" * 40
    assert main(["simready", "convert", str(source), "--out", str(tmp_path / "out"), "--revision", commit]) == 0
    obj = _object(tmp_path / "out" / "table_a01")
    assert obj["source"]["revision"] == commit and f"/tree/{commit}/" in obj["sourceUrl"]


def test_other_settings_or_another_source_are_converted_again_and_names_are_kept(tmp_path):
    folder, out = item(tmp_path / "in", "table_a01", table), tmp_path / "out"
    run = lambda **more: simready.import_items({"table_a01": {}}, out, folders={"table_a01": folder}, log=quiet, **more)  # noqa: E731
    assert run()[0].status == "done" and run()[0].status == "skipped"
    obj = _object(out / "table_a01")
    obj["display"]["ja"] = "手で書いた名前"
    (out / "table_a01" / "object.json").write_text(json.dumps(obj))
    assert run(max_faces=30_000)[0].status == "done"
    assert _object(out / "table_a01")["display"]["ja"] == "手で書いた名前"
    package = json.loads((folder / "com.nvidia.simready.packaging.json").read_text())
    package["content_hash"]["sha256"] = "f" * 64
    (folder / "com.nvidia.simready.packaging.json").write_text(json.dumps(package))
    assert run(max_faces=30_000)[0].status == "done"


def test_a_folder_that_is_not_a_converted_item_is_left_alone(tmp_path):
    mine = tmp_path / "out" / "table_a01"
    mine.mkdir(parents=True)
    (mine / "notes.txt").write_text("mine")
    with pytest.raises(InputError, match="left alone"):
        simready.convert(item(tmp_path, "table_a01", table), mine)
    assert [p.name for p in mine.iterdir()] == ["notes.txt"]


def test_the_download_leaves_out_what_the_conversion_does_not_read(tmp_path, monkeypatch):
    def box(stage, usd):
        Image.new("RGB", (4, 4)).save(usd / "Textures" / "T_Albedo.png")
        Image.new("RGB", (4, 4)).save(usd / "Textures" / "T_Normal.png")
        mesh = _mesh(stage, "/RootNode/box", CUBE[0], CUBE[1], uv=[(0, 0)] * 36)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, "p", picture="./Textures/T_Albedo.png"))

    hub = item(tmp_path / "hub", "box_a01", box).parent
    got = []

    class Api:
        def dataset_info(self, *_a, **_k):
            return type("Info", (), {"sha": "a" * 40})

        def list_repo_tree(self, _repo, name, **_k):
            return [type("F", (), {"path": p.relative_to(hub).as_posix(), "size": 1})
                    for p in sorted((hub / name).rglob("*")) if p.is_file()]

    def download(_repo, path, *, local_dir, revision, **_k):
        assert revision == "a" * 40
        got.append(path)
        (Path(local_dir) / path).parent.mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / path).write_bytes((hub / path).read_bytes())

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    out = tmp_path / "out"
    (done,) = simready.import_items({"box_a01": {"ja": "箱"}}, out, log=quiet)
    assert done.status == "done", done.reason
    assert any(p.endswith("T_Albedo.png") for p in got) and not any(p.endswith("T_Normal.png") for p in got)
    got.clear()
    (again,) = simready.import_items({"box_a01": {}}, out, log=quiet)
    assert again.status == "skipped" and got == []  # the same commit: nothing is downloaded


def test_long_names_stay_apart_and_two_items_with_one_name_are_refused(tmp_path):
    a, b = "vehicleSupport_frame_straightening_machine_b01", "vehicleSupport_frame_straightening_machine_b02"
    assert simready.catalog_name(a) != simready.catalog_name(b) and len(simready.catalog_name(a)) <= 39
    assert simready.catalog_name("vehicle_forklift_blue_a01") == "vehicle-forklift-blue-a01"
    with pytest.raises(InputError, match="one catalog name"):
        simready.import_items({"box_a01": {}, "box-a01": {}}, tmp_path / "out", folders={}, log=quiet)


def test_the_first_set_reads_and_has_both_names():
    first = simready.read_list(Path(__file__).parent.parent / "examples" / "simready" / "first-set.csv")
    from physical_sandbox.push import CATEGORIES

    assert len(first) > 30 and all(n["ja"] and n["en"] and n["category"] in CATEGORIES for n in first.values())
    assert len({simready.catalog_name(i) for i in first}) == len(first)
