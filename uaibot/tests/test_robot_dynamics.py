"""Regression tests for the public Python robot APIs and the native state."""
import inspect

import numpy as np
import pytest
from numpy.testing import assert_allclose

import uaibot as ub

cpp = pytest.importorskip('uaibot_cpp_bind')
pytestmark = pytest.mark.skipif(
    not hasattr(cpp, 'ManipulatorDynamics'), reason='requires the dynamics bindings',
)


def arm_with_dynamics():
    link = ub.Link(0, 0., 0., 0., .25, 0, [])
    arm = ub.Manipulator('arm', [link], eef_frame_visible=True)
    arm.configure_dynamics([2.], [[.2, 0., 0.]], [np.diag([.05, .1, .13])])
    return arm


def test_legacy_factories_and_scene_dispatch():
    uav_factories = {'create_crazyflie', 'create_x500', 'create_omnicopter'}
    for name, factory in inspect.getmembers(ub.Robot, inspect.isfunction):
        if not name.startswith('create_'):
            continue
        result = factory()
        if isinstance(result, ub.Group):
            arms = [obj for obj in result.list_of_objects if isinstance(obj, ub.Robot)]
            assert arms and all(isinstance(arm, ub.Manipulator) for arm in arms)
        elif name in uav_factories:
            assert isinstance(result, ub.UAV), name
        else:
            assert isinstance(result, ub.Manipulator), name

    arm = ub.Robot('legacy', [ub.Link(0, 0., 0., 0., 0., 0, [])])
    assert isinstance(arm, ub.Manipulator)
    assert isinstance(arm.cpp_robot, cpp.CPP_Manipulator)
    auv, uav = ub.AUV('blue'), ub.UAV('air')
    assert isinstance(auv, ub.Robot) and isinstance(uav, ub.Robot)
    scene = ub.Simulation([ub.Group([arm, uav], name='group'), auv])
    assert arm._eef_frame in scene.list_of_objects
    assert auv in scene.list_of_objects
    assert 'new RigidObject' in uav.gen_code(port=None)


def test_kinova_mass_matrix_matches_dh_com_jacobians():
    arm = ub.Robot.create_kinova_gen3()
    assert arm.has_dynamics
    assert_allclose(arm.cpp_robot.state.q, arm.q0.A1)
    q = arm.q.A1 + np.linspace(-.1, .15, 7)
    jacobians, com_poses = arm.jac_geo(q, axis='com', mode='python')
    link_data = arm.dynamics_parameters.links
    native_poses = cpp.manipulator_forward_kinematics(q, arm.dynamics_parameters)
    expected_m, expected_g = np.zeros((7, 7)), np.zeros(7)
    for jac, com, link, pose in zip(jacobians, com_poses, link_data, native_poses):
        jac = np.asarray(jac)
        r = pose[:3, :3]
        assert_allclose(r @ link.center_of_mass_body + pose[:3, 3], np.asarray(com)[:3, 3], atol=1e-12)
        expected_m += (link.mass * jac[:3].T @ jac[:3]
                       + jac[3:].T @ r @ link.inertia_at_com_body @ r.T @ jac[3:])
        expected_g -= jac[:3].T @ (link.mass * np.array([0., 0., -9.81]))
    assert_allclose(arm.mass_matrix(q), expected_m, atol=1e-12)
    assert_allclose(arm.bias_forces(q, np.zeros(7)), expected_g, atol=1e-12)
    np.linalg.cholesky(arm.mass_matrix(q))
    target_acceleration = np.linspace(-.3, .3, 7)
    arm.set_state(q=q, qd=np.linspace(-.02, .02, 7))
    torque = arm.inverse_dynamics(arm.q, arm.qd, target_acceleration)
    assert_allclose(arm.forward_dynamics(torque), target_acceleration, atol=1e-11)


def test_kinova_com_jacobian_derivative_matches_finite_differences():
    arm = ub.Robot.create_kinova_gen3(eef_frame_visible=False)
    q = arm.q.A1 + np.linspace(.02, .09, 7)
    derivatives, _, _ = arm.jac_jac_geo(q, axis='com')
    direction = np.linspace(-.1, .2, 7)
    dx = 1e-6
    plus, _ = arm.jac_geo(q + dx * direction, axis='com')
    minus, _ = arm.jac_geo(q - dx * direction, axis='com')
    for partials, a, b in zip(derivatives, plus, minus):
        expected = (a - b) / (2 * dx)
        actual = np.column_stack([np.asarray(d @ direction).ravel() for d in partials])
        assert_allclose(actual, expected[:, :len(partials)], atol=1e-8)


def test_manipulator_pose_tool_collision_and_limits_stay_in_sync():
    arm = arm_with_dynamics()
    cpp_robot = arm.cpp_robot
    arm.joint_limit = [[-.5, .5]]
    rotation = ub.Utils.rotx(np.pi / 2)
    arm.qd = [.2]
    arm.add_ani_frame(.25, q=[.8], htm=rotation, enforce_joint_limits=True)
    assert_allclose(arm.q.A1, [.5])
    assert_allclose(cpp_robot.state.q, [.5])
    assert_allclose(cpp_robot.state.qd, [.2])
    assert_allclose(cpp_robot.parameters.gravity_base, [0., -9.81, 0.], atol=1e-12)
    assert_allclose(arm._frames[-1][-1], [.5])
    assert cpp_robot.state.time == .25
    arm.htm_base_0 = ub.Utils.trn([.1, 0., 0.])
    arm.set_htm_to_eef(ub.Utils.rotz(.25) @ ub.Utils.trn([0., 0., .2]))
    native_fk = cpp_robot.fk(arm.q, arm.htm, False)
    assert_allclose(native_fk.htm_ee, arm.fkm(mode='python'), atol=1e-7)
    assert_allclose(cpp_robot.parameters.links[0].parent_to_joint, arm.htm_base_0)
    arm.set_ani_frame(q=[0.], htm=np.eye(4))
    obstacle = ub.Ball(name='obstacle', radius=.03, htm=ub.Utils.trn([.38, 0., 0.]))
    before = arm.compute_dist(obstacle, mode='c++')
    ball = ub.Ball(name='link_ball', radius=.03)
    arm.links[0].attach_col_object(ball, np.eye(4))
    after = arm.compute_dist(obstacle, mode='c++')
    assert after.no_items == before.no_items + 1
    assert arm.cpp_robot is cpp_robot
    assert cpp_robot.state.time == 0.
    assert_allclose(cpp_robot.state.qd, 0.)
    assert arm._eef_frame._max_time == 0.


def test_manipulator_dynamics_advances_truth_and_preserves_sensor_state():
    arm = arm_with_dynamics()
    p = arm.dynamics_parameters
    p.dt = .013
    p.measurement_noise.enabled = True
    p.measurement_noise.sample_period = .007
    p.measurement_noise.white_variances = [1e-5, 1e-5]
    arm.configure_actuators([[1.]], [-2.], [2.], .04)
    before = arm.dynamics_state
    result = arm.step_open_loop([1.])
    assert_allclose(arm.q.A1, result.q)
    assert_allclose(arm.qd.A1, result.qd)
    assert_allclose(arm.cpp_robot.state.actuator_outputs, [1 - np.exp(-.013 / .04)])
    assert before.time == 0. and result.time == .013
    assert result.measurement.valid
    assert result.measurement.sample_time == .007
    native_next = cpp.manipulator_step_effort([.4], result, arm.dynamics_parameters)
    next_result = arm.step_effort([.4], record=False)
    assert_allclose(next_result.measurement.q, native_next.measurement.q, atol=0.)
    assert next_result.measurement.sample_time == .021
    assert len(arm._frames) == 2
    with pytest.raises(ValueError):
        arm.step_open_loop([1., 2.])
    assert arm.cpp_robot.state.time == next_result.time


@pytest.mark.parametrize('vehicle_type, native_type, channels', [
    (ub.UAV, cpp.UAVDynamics, 6), (ub.AUV, cpp.AUVDynamics, 8),
])
def test_vehicle_pose_twist_animation_and_native_step(vehicle_type, native_type, channels):
    vehicle = vehicle_type()
    if vehicle_type is ub.AUV:
        assert vehicle.htm[2, 3] == -2.
    assert isinstance(vehicle.cpp_robot, native_type)
    pose = ub.Utils.rotz(.3) @ ub.Utils.trn([.2, -.3, .4])
    vehicle.htm = pose
    vehicle.twist = [0., .1, 0., 0., 0., .2]
    vehicle.add_ani_frame(.2)
    assert_allclose(vehicle.cpp_robot.state.pose, pose)
    assert_allclose(vehicle.cpp_robot.state.twist, vehicle.twist)
    assert vehicle.cpp_robot.state.time == .2
    params = vehicle.dynamics_parameters
    params.dt = .013
    params.measurement_noise.enabled = True
    params.measurement_noise.sample_period = .007
    command = np.linspace(.1, .3, channels)
    native_open_loop = cpp.uav_step_open_loop if vehicle_type is ub.UAV else cpp.auv_step_open_loop
    expected = native_open_loop(command, vehicle.dynamics_state, params)
    out = vehicle.step_open_loop(command)
    assert_allclose(out.pose, expected.pose)
    assert_allclose(out.measurement.twist, expected.measurement.twist)
    assert_allclose(vehicle.htm, out.pose)
    assert_allclose(vehicle.twist, out.twist)
    assert_allclose(vehicle._frames[-1][1:], out.pose.ravel())
    assert vehicle._frames[-1][0] == out.time
    assert vehicle.allocation_matrix().shape == (6, channels)
    assert vehicle.total_mass_matrix().shape == (6, 6)
    assert vehicle.inertial_acceleration(np.zeros(channels)).shape == (6,)
    vehicle.set_ani_frame()
    assert vehicle.cpp_robot.state.time == 0.
    assert_allclose(vehicle.twist, 0.)
    assert not vehicle.dynamics_state.measurement.valid


def test_uav_wrench_and_actuator_reconfiguration():
    uav = ub.UAV()
    p = uav.dynamics_parameters
    p.gravity = p.air_density = 0.
    rotor = cpp.UAVRotor()
    matrix = uav.rotor_allocation_matrix([rotor])
    uav.configure_actuators(matrix, [0.], [4.], .1)
    assert_allclose(uav.cpp_robot.state.actuator_outputs, [0.])
    assert_allclose(uav.cpp_robot.parameters.actuation_matrix_body, matrix)
    result = uav.step_wrench([0., 0., 2., 0., 0., 0.])
    assert result.twist[2] > 0.
    assert len(result.actuator_outputs) == 1
    with pytest.raises(ValueError):
        uav.configure_actuators(matrix, [1.], [0.])
    assert_allclose(uav.cpp_robot.parameters.actuator_max, [4.])
