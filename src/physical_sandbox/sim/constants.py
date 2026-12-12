"""The loop's numbers that depend on neither the scene nor the machine."""

FPS = 30  # the control rate: one row of joint targets per frame
DT = 1.0 / FPS

STATE_HZ = 30  # how often the arm's joints are told
MOVED_M = 0.001  # an item's state is told when it has moved this far
HOLD_S = 0.5  # how long picked or in the tray must last to count
BEHIND_WARN_S = 0.5  # warn once when the physics is this far behind the clock
CHUNK_STEPS = 100  # a head whose plan has run out is asked again after this many steps
PICK_MAX_STEPS = 300  # a pick that has not placed the item by then has failed
RESET_S = 2.0  # how long the arm takes back to the rest pose
AT_REST_RAD = 0.05  # the arm is at rest when no joint is farther off than this
SLIDE_MPS = 0.05  # how fast a slide moves an item over the table
SETTLE_STEPS = 200  # physics substeps a scene is left to come to rest, after it is built and after an item is put
