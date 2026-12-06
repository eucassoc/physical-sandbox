import json

import cv2
import mujoco
import numpy as np
import pytest

from physical_sandbox.backdrop import Backdrop, Overlay, load_backdrop
from physical_sandbox.camera import Camera
from physical_sandbox.render import _camera_xml

URDF = """<?xml version="1.0"?>
<robot name="blocks">
  <link name="base">
    <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.15"/><geometry><box size="0.3 0.3 0.3"/></geometry></visual>
  </link>
  <link name="arm">
    <inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0.2 0 0"/><geometry><box size="0.4 0.1 0.1"/></geometry></visual>
  </link>
  <joint name="turn" type="revolute">
    <parent link="base"/><child link="arm"/><origin xyz="0 0 0.4"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="1" velocity="1"/>
  </joint>
</robot>
"""
# What a simulator would hand over: a ball, a box and a mesh (a wedge), each its own free body, and a table that
# must not be drawn.
ITEMS = """<mujoco>
  <asset><mesh name="wedge" vertex="0 0 0  0.2 0 0  0 0.2 0  0 0 0.2  0.2 0 0.2  0 0.2 0.2"
               face="0 2 1  3 4 5  0 1 4  0 4 3  1 2 5  1 5 4  2 0 3  2 3 5"/></asset>
  <worldbody>
    <geom name="table" type="box" size="2 2 0.01" pos="0 0 -0.01" rgba="0 1 0 1"/>
    <body name="ball"><freejoint/><geom type="sphere" size="0.012" rgba="1 0 0 1"/></body>
    <body name="crate" pos="0 0 0.1"><freejoint/><geom type="box" size="0.1 0.06 0.1" pos="0.02 0 0" rgba="1 0.4 0 1"/></body>
    <body name="wedge" pos="0.4 0.3 0"><freejoint/><geom type="mesh" mesh="wedge" rgba="0.1 0.2 0.9 1"/></body>
  </worldbody>
</mujoco>"""
W, H = 320, 240
FAR = (0.0, 0.0, -50.0, 1, 0, 0, 0)  # an item parked out of the picture


def look_at(eye, target=(0, 0, 0.2), size=(W, H), f=300.0, dist=None, pp=None):
    eye, target = np.array(eye, float), np.array(target, float)
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.array([right, down, fwd])
    cx, cy = pp if pp is not None else (size[0] / 2, size[1] / 2)
    K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
    return Camera(size[0], size[1], K, dist if dist is not None else np.zeros(5), R, -R @ eye)


def noise(w=W, h=H):
    return np.random.default_rng(7).integers(0, 255, (h, w, 3), dtype=np.uint8)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("PS_CACHE_DIR", str(tmp_path / "cache"))
    urdf = tmp_path / "blocks.urdf"
    urdf.write_text(URDF)
    items = mujoco.MjModel.from_xml_string(ITEMS)

    def make(cam=None, *, machine=(0.0, 0.0, 0.0, 0.0), frame=(0.0, 0.0, 0.0, 0.0), outline=None, bodies=("ball",),
             picture=None):
        cam = cam or look_at((-2.5, 0.8, 1.2))
        picture = noise(cam.width, cam.height) if picture is None else picture
        backdrop = Backdrop(camera=cam, urdf=urdf, machine_pose=machine, items_pose=frame, outline_px=outline)
        return Overlay(backdrop, picture=picture, items=items, item_bodies=bodies), picture, cam
    return make, tmp_path, urdf


def changed(img, picture):
    return (img != picture[..., ::-1]).any(axis=2)


def centre(mask):
    v, u = np.nonzero(mask)
    assert len(u), "nothing was drawn"
    return np.array([u.mean(), v.mean()])


POINTS = [(-0.6, 0.5, 0.0), (-0.9, -0.4, 0.0), (0.3, 0.9, 0.0), (-0.2, -0.7, 0.3)]


@pytest.mark.parametrize("dist", [None, np.array([-0.25, 0.08, 0, 0, 0.0])])
def test_an_item_lands_on_the_pixel_the_site_camera_gives(world, dist):
    make, _, _ = world
    ov, picture, cam = make(look_at((-2.5, 0.8, 1.2), dist=dist), machine=(0, 0, -50, 0))
    with ov:
        for p in POINTS:
            img = ov.frame(items={"ball": (*p, 1, 0, 0, 0)})
            assert img.shape == (H, W, 3) and img.dtype == np.uint8
            assert np.linalg.norm(centre(changed(img, picture)) - cam.project(np.array([p]))[0]) < 1.5


def test_a_cropped_camera_draws_the_same_pixels_as_the_crop_of_the_full_picture(world):
    make, _, _ = world
    full_cam = look_at((-2.5, 0.8, 1.2), size=(640, 480), f=600.0)
    x0, y0 = 200, 150
    K = full_cam.K.copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    crop_cam = Camera(W, H, K, full_cam.dist, full_cam.R, full_cam.t)
    full_picture = noise(640, 480)
    crop_picture = np.ascontiguousarray(full_picture[y0:y0 + H, x0:x0 + W])
    pose = {"ball": (-0.3, 0.2, 0.05, 1, 0, 0, 0)}
    ov, _, _ = make(full_cam, picture=full_picture)
    with ov:
        full = ov.frame({"turn": 0.4}, pose)
    ov, _, _ = make(crop_cam, picture=crop_picture)
    with ov:
        crop = ov.frame({"turn": 0.4}, pose)
    assert changed(crop, crop_picture).mean() > 0.05
    diff = np.abs(crop.astype(int) - full[y0:y0 + H, x0:x0 + W].astype(int)).max(axis=2)
    assert (diff > 2).mean() < 0.005  # the same drawing, but for the antialiasing of a few edge pixels
    assert np.linalg.norm(centre(changed(crop, crop_picture)) - centre(changed(full, full_picture)[y0:y0 + H, x0:x0 + W])) < 1.5


def test_joints_are_matched_by_name_and_only_what_hangs_from_them_moves(world):
    make, _, _ = world
    ov, picture, cam = make(bodies=())
    with ov:
        assert ov.joint_names == ["turn"]
        rest = ov.frame({"turn": 0.0})
        assert np.array_equal(rest, ov.frame())  # a joint that is not named keeps the value it had
        turned = ov.frame({"turn": 1.2})
        moved = (rest != turned).any(axis=2)
        assert moved.any()
        # the base (a 0.3 m box on the floor) is the same in both; the arm is above it
        corners = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (-0.15, 0.15) for z in (0.0, 0.3)])
        base_bottom = cam.project(corners)[:, 1].max()
        arm_bottom = cam.project(np.array([[0.4, 0.0, 0.35]]))[0, 1]
        vs = np.nonzero(moved)[0]
        assert vs.max() < base_bottom - 20 and vs.min() < arm_bottom
        with pytest.raises(ValueError, match="elbow"):
            ov.frame({"elbow": 0.1})


def test_an_unknown_item_is_named(world):
    make, _, _ = world
    ov, _, _ = make()
    with ov, pytest.raises(ValueError, match="crate"):
        ov.frame(items={"crate": FAR})


def test_what_is_nearer_to_the_camera_is_drawn_on_top(world):
    make, _, _ = world
    grey = np.full((H, W, 3), 128, np.uint8)  # no orange in the picture itself
    ov, picture, cam = make(look_at((-2.5, 0.0, 0.5), target=(0, 0, 0.2)), bodies=("crate",), picture=grey)

    def is_orange(img):  # by hue: the light makes the crate darker or brighter, the grey machine never orange
        r, g, b = (img[..., i].astype(int) for i in range(3))
        return (r > 20) & (r > 1.8 * g) & (b < 0.3 * r)

    with ov:
        alone = is_orange(ov.frame(items={"crate": FAR}))
        assert not alone.any()
        front = is_orange(ov.frame(items={"crate": (-0.6, 0.0, 0.1, 1, 0, 0, 0)}))
        behind = is_orange(ov.frame(items={"crate": (0.6, 0.15, 0.1, 1, 0, 0, 0)}))  # half of it past the base
    u, v = np.round(cam.project(np.array([[0.0, 0.0, 0.12]]))[0]).astype(int)  # on the machine's base
    assert front[v, u] and not behind[v, u]
    assert front.sum() > 500 and 0 < behind.sum() < front.sum()  # behind: only what sticks out past the machine


def test_what_is_below_the_surface_is_hidden_inside_the_outline_only(world):
    make, _, _ = world
    cam = look_at((-2.5, 0.0, 1.0), target=(0, 0, 0.0))
    left = [[0, 0], [W // 2, 0], [W // 2, H], [0, H]]
    ov, picture, _ = make(cam, machine=(0, 0, -0.3, 0), outline=left, bodies=())
    with ov:
        img = ov.frame({"turn": 1.57})  # the arm points along +y: to the left of the picture
    drawn = changed(img, picture)
    base = np.zeros((H, W), bool)  # the pixels of the base: a 0.3 m box whose top is on the surface
    corners = np.array([[x, y, z] for x in (-0.15, 0.15) for y in (-0.15, 0.15) for z in (-0.3, -0.01)])
    hull = cv2.convexHull(np.round(cam.project(corners)).astype(np.int32))
    cv2.fillConvexPoly(base.view(np.uint8), hull, 1)
    side = base & ~cv2.dilate(~base.view(np.uint8) & 1, np.ones((5, 5), np.uint8)).astype(bool)  # away from its rim
    in_left = np.zeros((H, W), bool)
    in_left[:, :W // 2 - 3] = True
    in_right = np.zeros((H, W), bool)
    in_right[:, W // 2 + 3:] = True
    below_rim = np.zeros((H, W), bool)
    below_rim[int(cam.project(np.array([[-0.15, 0, 0.0]]))[0, 1]) + 4:] = True  # under the near top edge: its side face
    assert not drawn[side & in_left & below_rim].any()
    assert drawn[side & in_right & below_rim].all()
    u, v = np.round(cam.project(np.array([[0.0, 0.3, 0.1]]))[0]).astype(int)  # the arm, above the surface, on the left
    assert u < W // 2 and drawn[v, u]


def test_pixels_nothing_covers_are_the_picture(world):
    make, _, _ = world
    ov, picture, _ = make()
    with ov:
        img = ov.frame({"turn": 0.3}, {"ball": (-0.5, 0.3, 0.02, 1, 0, 0, 0)})
        assert img is not ov.frame()  # each frame is its own array
    drawn = changed(img, picture)
    assert 0.02 < drawn.mean() < 0.5
    grown = cv2.dilate(drawn.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert np.array_equal(img[~grown], picture[..., ::-1][~grown])


def test_copied_items_look_as_they_do_in_their_own_model(world):
    make, _, _ = world
    cam = look_at((-1.6, 0.9, 1.0), target=(0.1, 0.1, 0.1))
    black = np.zeros((H, W, 3), np.uint8)
    ov, _, _ = make(cam, machine=(0, 0, -50, 0), bodies=("crate", "wedge"), picture=black)
    quat = np.array([0.9238795, 0, 0, 0.3826834])  # 45 degrees about z
    with ov:
        img = ov.frame(items={"crate": (0.0, -0.2, 0.1, *quat), "wedge": (0.3, 0.3, 0.0, 1, 0, 0, 0)})
    # the same two bodies in their own model, through the same camera, without the table
    xml = ITEMS.replace("<worldbody>", f'<visual><global offwidth="{W}" offheight="{H}"/></visual><worldbody>{_camera_xml(cam)}')
    m = mujoco.MjModel.from_xml_string(xml.replace('rgba="0 1 0 1"', 'rgba="0 1 0 0"'))
    d = mujoco.MjData(m)
    for name, q in (("ball", FAR), ("crate", (0.0, -0.2, 0.1, *quat)), ("wedge", (0.3, 0.3, 0.0, 1, 0, 0, 0))):
        a = m.jnt_qposadr[m.body_jntadr[m.body(name).id]]
        d.qpos[a:a + 7] = q
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, H, W) as r:
        r.update_scene(d, camera="photo")
        r.render()
        want = r.render().copy()
    assert (want.sum(axis=2) > 0).mean() > 0.02
    diff = np.abs(img.astype(int) - want.astype(int)).max(axis=2)
    assert (diff > 6).mean() < 0.01, f"{(diff > 6).mean():.4f} of the pixels differ by more than 6 levels"


def test_the_picture_must_fit_the_camera(world):
    make, _, _ = world
    with pytest.raises(ValueError, match="320x240"):
        make(picture=np.zeros((100, 100, 3), np.uint8))


def test_a_backdrop_file_names_the_picture_the_camera_the_machine_and_the_surface(world):
    make, tmp_path, urdf = world
    cam = look_at((-2.5, 0.8, 1.2))
    picture = noise()
    cv2.imwrite(str(tmp_path / "desk.png"), picture)
    doc = {"format": "physical-sandbox-backdrop/1", "picture": "desk.png", "camera": cam.to_dict(),
           "machine": {"urdf": "blocks.urdf", "x": 0.1, "y": 0.2, "z": -0.3, "yaw_deg": -90},
           "items": {"x": 0.5, "y": 0.0, "z": -1.0, "yaw_deg": -90},
           "surface": {"outline_px": [[0, 100], [319, 100], [319, 239], [0, 239]]}}
    path = tmp_path / "backdrop.json"
    path.write_text(json.dumps(doc))
    b = load_backdrop(path)
    assert b.picture == tmp_path / "desk.png" and b.urdf == urdf
    assert b.machine_pose == (0.1, 0.2, -0.3, -90.0) and b.items_pose == (0.5, 0.0, -1.0, -90.0)
    assert np.allclose(b.camera.K, cam.K) and np.asarray(b.outline_px).shape == (4, 2)
    with Overlay(b) as ov:  # the picture comes from the file
        img = ov.frame()
    assert img.shape == (H, W, 3) and changed(img, picture).any()

    doc["format"] = "something-else/9"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="something-else/9"):
        load_backdrop(path)
    doc["format"] = "physical-sandbox-backdrop/1"
    doc["machine"] = {"x": 0, "y": 0, "z": 0, "yaw_deg": 0}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="ref.*urdf|urdf.*ref"):
        load_backdrop(path)


def test_the_machine_and_the_items_turn_with_their_yaw(world):
    make, _, _ = world
    cam = look_at((0.0, 0.0, 4.0), target=(0, 0.001, 0))  # from above
    # the items' frame turned a quarter: the items' +x is the site's -y
    ov, picture, _ = make(cam, machine=(50, 50, 0, 0), frame=(0.2, 0.1, 0.0, -90.0))
    with ov:
        img = ov.frame(items={"ball": (0.5, 0.0, 0.0, 1, 0, 0, 0)})
    assert np.linalg.norm(centre(changed(img, picture)) - cam.project(np.array([[0.2, 0.1 - 0.5, 0.0]]))[0]) < 1.5
    ov, picture, _ = make(cam, machine=(0.3, -0.2, 0.0, 90.0), bodies=())
    with ov:
        img = ov.frame({"turn": 0.0})  # the arm's far end: the machine's +x, 0.4 m out, is the site's +y
    v, u = np.nonzero(changed(img, picture))
    tip = cam.project(np.array([[0.3, -0.2 + 0.4, 0.45]]))[0]
    far = np.array([u, v]).T[np.argmax(np.hypot(u - cam.project(np.array([[0.3, -0.2, 0.45]]))[0, 0],
                                                v - cam.project(np.array([[0.3, -0.2, 0.45]]))[0, 1]))]
    assert np.linalg.norm(far - tip) < 6
