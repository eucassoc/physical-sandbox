"""Which engines a field can run on."""
import dataclasses

import pytest

from physical_sandbox.sim.engines import make_field
from physical_sandbox.sim.field import FieldError, load_fields


@pytest.mark.parametrize("engine", ["newton", "isaac", "genesis"])
def test_an_engine_other_than_mujoco_is_refused_as_not_included(engine):
    spec = dataclasses.replace(load_fields()["cell"], engine=engine)
    with pytest.raises(FieldError, match="not included"):
        make_field(spec)
