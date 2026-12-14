"""The MuJoCo field: the cell read and written by the names its field file gives."""
import numpy as np
import pytest

from physical_sandbox.sim.field import FieldError, load_fields
from sim_helpers import make_cell

pytestmark = pytest.mark.sim_assets


@pytest.fixture(scope="module")
def cell():
    return make_cell()


@pytest.fixture
def field(cell):
    cell.restore()   # every test starts from the settled start
    return cell


def test_the_cell_starts_at_its_rest_pose_with_the_cube_resting_on_the_table(field):
    spec = field.spec
    assert np.allclose(field.joints(), spec.rest, atol=0.05) and len(field.joint_names) == 16
    cube, (table, size) = field.item_xyz("box-1"), field.item_box("table-1")
    top = table[2] + size[2] / 2
    assert abs(cube[2] - (top + 0.02)) < 0.005 and field.item_speed("box-1") < 0.01   # a 4 cm cube on the top
    assert field.dt == pytest.approx(1 / 30)


def test_an_items_size_is_its_own_box_in_metres_whatever_way_it_faces(field):
    assert np.allclose(field.item_size("box-1"), [0.04, 0.04, 0.04])     # a 4 cm cube
    assert np.allclose(field.item_size("tray-1"), [0.14, 0.14, 0.04])    # the tray's floor and its four walls
    _, table = field.item_box("table-1")
    assert np.allclose(field.item_size("table-1"), table)
    field.place_item("box-1", 0.0, 0.0, 45.0)
    assert np.allclose(field.item_size("box-1"), [0.04, 0.04, 0.04])     # turned, it is no bigger
    assert all(v > 0 for v in field.item_size("table-1"))


def test_targets_move_the_arm_and_only_the_arm(field):
    cube = field.item_xyz("box-1").copy()
    q = field.joints()
    q[0] += 0.3
    field.set_targets(q)
    for _ in range(60):
        field.step()
    assert abs(field.joints()[0] - q[0]) < 0.05 and np.allclose(field.item_xyz("box-1"), cube, atol=1e-3)


def test_a_moved_item_rests_where_it_was_put_and_a_placed_one_is_moved_from_its_home(field):
    home = field.item_xyz("box-1").copy()
    field.move_item("box-1", home + [0.05, 0.03, 0.0])
    field.settle(300)
    assert np.allclose(field.item_xyz("box-1"), home + [0.05, 0.03, 0.0], atol=3e-3)
    field.place_item("box-1", -0.04, 0.02, 30.0)
    field.settle(300)
    assert np.allclose(field.item_xyz("box-1")[:2], home[:2] + [-0.04, 0.02], atol=3e-3)
    with pytest.raises(ValueError):
        field.move_item("tray-1", home)   # a fixed item has no free joint


def test_an_item_without_contacts_is_held_up_where_it_is_put_and_touches_nothing(field):
    # (the fingers closing on the cube are counted in the pose head's pick: tests/test_sim_pose_head.py)
    assert field.touching("box-1") == 0
    tcp, _ = field.fk(field.joints())
    field.set_item_collides("box-1", False)
    field.move_item("box-1", tcp)
    for _ in range(10):
        field.step()
    assert field.touching("box-1") == 0 and np.allclose(field.item_xyz("box-1"), tcp, atol=2e-3)   # in the hand, not falling
    field.set_item_collides("box-1", True)
    for _ in range(30):
        field.step()
    assert field.item_xyz("box-1")[2] < tcp[2] - 0.01   # with its contacts and weight back, it falls


def test_the_joint_values_name_every_joint_and_the_fingers_that_follow(field):
    values = field.joint_values()
    assert len(values) == 18 and list(values)[:8] == field.joint_names[:8]
    assert values["openarm_right_finger_joint2"] == values["openarm_right_finger_joint1"]


def test_the_tool_point_follows_the_joints_without_moving_the_field(field):
    q = field.joints()
    tcp, approach = field.fk(q)
    assert tcp.shape == (3,) and abs(np.linalg.norm(approach) - 1) < 1e-9
    moved = q.copy()
    moved[3] += 0.2
    assert np.linalg.norm(field.fk(moved)[0] - tcp) > 0.01 and np.allclose(field.joints(), q)


def test_an_item_or_a_camera_the_field_does_not_have_is_refused_by_name(field):
    with pytest.raises(FieldError, match="nothing-1"):
        field.item_xyz("nothing-1")
    with pytest.raises(FieldError, match="front"):
        field.render("front", (48, 64))


def test_a_camera_renders_an_image_of_the_asked_size(field):
    try:
        image = field.render("ceiling", (48, 64))
    except Exception as e:  # noqa: BLE001 - no way to draw here (no display, no EGL): the physics is still tested
        pytest.skip(f"cannot render here: {type(e).__name__}")
    assert image.shape == (48, 64, 3)
