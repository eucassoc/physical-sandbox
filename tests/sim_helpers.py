"""Shared by the sim tests: the cell, when its assets are here."""
import os

import pytest


def cell_assets():
    """The folder of the cell's assets, or skip: they are downloaded on first use (set PSBX_SIM_FETCH=1 to let a
    test run do it), never shipped."""
    from physical_sandbox.sim import assets
    folder = assets.kept("openarm")
    if folder is None:
        if os.environ.get("PSBX_SIM_FETCH") != "1":
            pytest.skip("the cell's assets are not here (set PSBX_SIM_FETCH=1 to download them, about 21 MB)")
        folder = assets.ensure_assets("openarm")
    return folder


def make_cell():
    from physical_sandbox.sim.engines import make_field
    from physical_sandbox.sim.field import load_fields
    cell_assets()
    return make_field(load_fields()["cell"])
