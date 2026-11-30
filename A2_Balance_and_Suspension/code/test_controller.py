"""Small interface checks for the A2 controller used by A3 and simulations."""

import unittest

import numpy as np

from controller import BalanceController, CascadePID, VerticalVelocityEstimator
from leg_controller import LegController, stroke_guard_force


class FakeSim:
    def wip_state(self, obs):
        return np.asarray(obs["s"])

    def leg_O(self, obs):
        return np.array([[0.0, obs["z"]], [0.0, obs["z"]]])


class FakeLegSim:
    dt_ctrl = 0.002
    poses = {"stand": {"O": np.array([0.0, -0.28])}}

    def pose_q(self, target):
        if target == "stand":
            return np.zeros(4)
        return np.repeat(float(target[1]) + 0.28, 4)

    def leg_O(self, obs):
        q = obs["joint_q"]
        return np.array([[0.0, -0.28 + q[0]], [0.0, -0.28 + q[2]]])


class ControllerTests(unittest.TestCase):
    def test_schedule_interpolates_and_clamps(self):
        ctrl = BalanceController(FakeSim())
        lo, hi = ctrl.nodes[0], ctrl.nodes[1]
        mid = ctrl.gain_at((lo["leg_z_m"] + hi["leg_z_m"]) / 2)[0]
        np.testing.assert_allclose(mid, (np.asarray(lo["K"]) + hi["K"]) / 2)
        np.testing.assert_allclose(ctrl.gain_at(lo["leg_z_m"] - 1)[0], lo["K"])

    def test_balance_ctrl_accepts_observation_and_saturates(self):
        ctrl = BalanceController(FakeSim())
        obs = {"s": [0.0, 0.0, 0.0, 0.0], "z": -0.2818171263}
        assert ctrl.balance_ctrl(obs, [0, 0, 0, 0], "stand") == 0.0
        assert abs(ctrl.balance_ctrl({**obs, "s": [0, 2, 0, 0]}, [0, 0, 0, 0], "stand")) == 18.0

    def test_pid_baseline_has_speed_integral_and_zero_equilibrium(self):
        ctrl = CascadePID(FakeSim())
        obs = {"s": [0.0, 0.0, 0.0, 0.0], "z": -0.2818171263}
        assert ctrl.step(obs, 0.0, 0.0, 0.002) == 0.0
        first = ctrl.step(obs, 0.2, 0.0, 0.002)
        second = ctrl.step(obs, 0.2, 0.0, 0.002)
        assert second != first

    def test_vertical_estimator_needs_only_imu(self):
        estimate = VerticalVelocityEstimator()
        obs = {"t": 0.0, "imu_quat": [1, 0, 0, 0], "imu_acc": [0, 0, 9.81]}
        assert estimate.update(obs) == 0.0
        assert estimate.update({**obs, "t": 0.01, "imu_acc": [0, 0, 10.81]}) > 0.0

    def test_vertical_estimator_rotates_body_acceleration(self):
        estimate = VerticalVelocityEstimator()
        q = [np.sqrt(0.5), 0, np.sqrt(0.5), 0]
        estimate.update({"t": 0.0, "imu_quat": q, "imu_acc": [-9.81, 0, 0]})
        assert abs(estimate.update({"t": 0.01, "imu_quat": q, "imu_acc": [-9.81, 0, 0]})) < 1e-10

    def test_leg_controller_uses_measured_fields_and_roll_difference(self):
        sim = FakeLegSim()
        ctrl = LegController(sim, mode="velocity_target")
        obs = {"t": 0.0, "imu_quat": [np.cos(0.05), np.sin(0.05), 0, 0],
               "imu_gyro": [0, 0, 0], "imu_acc": [0, 0, 9.81],
               "joint_q": np.zeros(4), "joint_qd": np.zeros(4)}
        left, right = ctrl.targets(obs, 0.0)
        assert left > right
        assert np.isfinite(ctrl.step(obs)).all()

    def test_stroke_guard_only_resists_outward_motion_near_limit(self):
        assert stroke_guard_force(0.02, 0.5) == 0.0
        assert stroke_guard_force(0.055, 0.2) < 0.0
        assert stroke_guard_force(-0.055, -0.2) > 0.0
        assert stroke_guard_force(0.055, -0.2) < 0.0


if __name__ == "__main__":
    unittest.main()
