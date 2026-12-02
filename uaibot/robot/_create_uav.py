"""Named UAV factories backed by the bundled JSON definitions."""

from pathlib import Path

from ._model_io import asset_url, directory_url


def _create_uav(preset, htm, name, dt, visual, asset_base, twist):
    from .vehicles import UAV

    root = Path(__file__).with_name("models") if asset_base is None else asset_base
    source = asset_url(f"{preset}/preset.json", directory_url(root))
    return UAV.from_json(source, htm=htm, name=name, dt=dt, visual=visual, twist=twist)


def create_crazyflie(
    htm=None, name="", *, dt=None, visual=True, asset_base=None, twist=None
):
    """Create a Crazyflie 2.x in X configuration from its bundled definition."""
    return _create_uav("crazyflie", htm, name, dt, visual, asset_base, twist)


def create_x500(
    htm=None, name="", *, dt=None, visual=True, asset_base=None, twist=None
):
    """Create a PX4 Gazebo X500 from its bundled definition."""
    return _create_uav("x500", htm, name, dt, visual, asset_base, twist)


def create_omnicopter(
    htm=None, name="", *, dt=None, visual=True, asset_base=None, twist=None
):
    """Create the eight-rotor PX4 Omnicopter simulation model."""
    return _create_uav("omnicopter", htm, name, dt, visual, asset_base, twist)
