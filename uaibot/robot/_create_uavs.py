"""Uaibot UAV presets with separate body and rotor meshes and source materials."""

import json
from urllib.parse import urljoin

import numpy as np

from ._render import PresetOBJ, PresetUAV, model_root, read_asset

__all__ = ["create_crazyflie", "create_x500", "create_omnicopter"]
_MODELS_BASE = (
    "https://raw.githubusercontent.com/fbartelt/robotics-experiments/"
    "refs/heads/main/models/uav_presets/models"
)


def _create(preset, htm, name, dt, visual, asset_base):
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    # Import lazily so a missing native binding produces a clear import error.
    import uaibot_cpp_bind as cpp

    folder = urljoin(model_root(asset_base), preset + "/")
    data = json.loads(read_asset(urljoin(folder, "preset.json")))
    material_url = urljoin(folder, data["material"]) if visual else None

    p = cpp.UAVParameters()
    p.dt = dt
    p.mass = data["mass"]
    p.inertia_at_cg_body = data["inertia"]
    p.velocity_control = getattr(cpp.UAVVelocityControl, data["control"])
    # Source rotor-speed-dependent aerodynamics have no direct equivalent in
    # Uaibot's lumped body drag. Avoid carrying over the generic UAV defaults.
    p.linear_drag_body_at_reference_density = np.zeros(6)
    p.quadratic_drag_body_at_reference_density = np.zeros(6)

    rotors, lower, upper, lag = [], [], [], []
    visuals = (
        [PresetOBJ(urljoin(folder, "body.obj"), material_url, "body")] if visual else []
    )
    for i, spec in enumerate(data["rotors"]):
        rotor = cpp.UAVRotor()
        rotor.position_body = spec["position_body"]
        rotor.thrust_axis_body = spec["thrust_axis_body"]
        rotor.reaction_moment_per_newton = spec["reaction_moment_per_newton"]
        rotors.append(rotor)
        lower.append(spec["thrust_min"])
        upper.append(spec["thrust_max"])
        lag.append(spec["time_constant"])
        if visual:
            visuals.append(
                PresetOBJ(
                    urljoin(folder, spec["mesh"]),
                    material_url,
                    f"rotor_{i}",
                    spec["mesh_pose"],
                )
            )

    p.actuation_matrix_body = cpp.uav_rotor_allocation_matrix(rotors)
    p.actuator_min = lower
    p.actuator_max = upper
    p.actuator_time_constants = lag
    return PresetUAV(name=name, htm=htm, list_model_3d=visuals, parameters=p)


def create_crazyflie(htm=None, name="", *, dt=0.01, visual=True, asset_base=_MODELS_BASE):
    """Create a Crazyflie 2.x in X configuration with the Gym-PyBullet physics."""
    return _create("crazyflie", htm, name, dt, visual, asset_base)


def create_x500(htm=None, name="", *, dt=0.01, visual=True, asset_base=_MODELS_BASE):
    """Create the four-rotor PX4 Gazebo x500 simulation model."""
    return _create("x500", htm, name, dt, visual, asset_base)


def create_omnicopter(htm=None, name="", *, dt=0.01, visual=True, asset_base=_MODELS_BASE):
    """Create the PX4 Gazebo Classic Omnicopter with reversible thrust."""
    return _create("omnicopter", htm, name, dt, visual, asset_base)
