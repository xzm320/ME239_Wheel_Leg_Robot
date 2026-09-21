"""Cascaded speed PI + body-pitch PD, with a small heading/lane loop.

Wheel-legged balance is an inverted pendulum: the outer loop asks for a
lean (pitch reference) from the speed error, the inner loop turns that
lean into a common wheel torque. A second, weaker loop adds a
differential heading torque so the robot stays in the lane. Both robots
use the same common-mode wheel mapping (both wheel axes are +Y).

The pitch convention matches MuJoCo's w-x-y-z quaternion: positive pitch
is nose-down (rotation about +Y).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BalanceGains:
    """Outer speed PI feeding a rate-limited inner pitch PD."""

    pitch_kp: float
    pitch_kd: float
    speed_kp: float
    speed_ki: float
    pitch_reference_limit_rad: float = 0.14
    pitch_reference_rate_rad_s: float = 0.45
    speed_integral_limit: float = 2.5
    wheel_torque_limit_nm: float = 1.7


@dataclass(frozen=True)
class HeadingGains:
    """Keep yaw, lateral offset, and roll from walking off the strip."""

    yaw_kp: float
    yaw_kd: float
    lateral_kp: float
    lateral_kd: float
    roll_kp: float
    roll_kd: float
    torque_limit_nm: float = 0.55


@dataclass(frozen=True)
class ControlOutput:
    wheel_torque_nm: float
    pitch_reference_rad: float
    speed_integral: float


@dataclass(frozen=True)
class LegPose:
    """Independent left/right leg actuator targets."""

    values: dict[str, float]
    roll_height_correction_m: float


@dataclass(frozen=True)
class LegRollGains:
    """Shared body-roll feedback expressed as a differential leg command."""

    roll_kp: float
    roll_kd: float
    correction_limit_m: float
    correction_rate_m_s: float


def balance_gains(robot: str, mode: str) -> BalanceGains:
    """Same controller structure, independently tuned for each plant.

    The vehicles have different total masses and leg inertias, so forcing
    identical numerical gains would give neither one an equally tuned
    controller.  Limits, feedback signals, and controller order remain equal.
    """

    if robot not in {"control", "4-bar"}:
        raise ValueError(f"unknown robot: {robot}")
    if mode not in {"stand", "rough"}:
        raise ValueError(f"unknown mode: {mode}")
    if robot == "control":
        if mode == "stand":
            return BalanceGains(
                pitch_kp=180.0,
                pitch_kd=15.0,
                speed_kp=0.25,
                speed_ki=0.06,
                pitch_reference_limit_rad=0.12,
                pitch_reference_rate_rad_s=0.30,
                wheel_torque_limit_nm=40.0,
            )
        return BalanceGains(
            pitch_kp=180.0,
            pitch_kd=15.0,
            speed_kp=0.25,
            speed_ki=0.06,
            pitch_reference_limit_rad=0.45,
            pitch_reference_rate_rad_s=0.30,
            wheel_torque_limit_nm=40.0,
        )
    if mode == "rough":
        return BalanceGains(
            pitch_kp=320.0,
            pitch_kd=65.0,
            speed_kp=0.065,
            speed_ki=0.003,
            pitch_reference_limit_rad=0.30,
            pitch_reference_rate_rad_s=0.24,
            wheel_torque_limit_nm=40.0,
        )
    return BalanceGains(
        pitch_kp=340.0,
        pitch_kd=76.0,
        speed_kp=0.065,
        speed_ki=0.003,
        pitch_reference_limit_rad=0.105,
        pitch_reference_rate_rad_s=0.24,
        wheel_torque_limit_nm=40.0,
    )


def configure_leg_servos(model, robot: str, mode: str) -> None:
    """Apply mode-specific velocity feedback to the leg position servos.

    MuJoCo position actuators store the velocity gain as negative bias[2].
    Position gain and actuator force limits remain unchanged.
    """
    if robot == "control":
        damping = 15.0
        for name in ("left_hip", "left_knee", "right_hip", "right_knee"):
            model.actuator_biasprm[model.actuator(name).id, 2] = -damping
    elif robot == "4-bar":
        damping = 10.0 if mode == "rough" else 2.0
        for name in ("left_hip", "right_hip"):
            model.actuator_biasprm[model.actuator(name).id, 2] = -damping


def shared_heading_gains() -> HeadingGains:
    return HeadingGains(
        yaw_kp=0.90,
        yaw_kd=0.34,
        lateral_kp=0.30,
        lateral_kd=0.17,
        # Roll belongs exclusively to the independent leg loop.  Keeping it
        # out of wheel differential torque avoids two controllers fighting.
        roll_kp=0.0,
        roll_kd=0.0,
        torque_limit_nm=0.70,
    )


def heading_gains(robot: str, mode: str) -> HeadingGains:
    if robot not in {"control", "4-bar"}:
        raise ValueError(f"unknown robot: {robot}")
    if mode not in {"stand", "rough"}:
        raise ValueError(f"unknown mode: {mode}")
    if robot == "control":
        return HeadingGains(
            yaw_kp=1.0,
            yaw_kd=0.35,
            lateral_kp=0.35,
            lateral_kd=0.20,
            roll_kp=0.0,
            roll_kd=0.0,
            torque_limit_nm=0.8,
        )
    return shared_heading_gains()


def leg_roll_gains(robot: str) -> LegRollGains:
    """Calibrated gains in each mechanism's actuator coordinate."""

    if robot == "control":
        return LegRollGains(0.25, 0.040, 0.035, 0.15)
    if robot == "4-bar":
        return LegRollGains(0.16, 0.040, 0.030, 0.14)
    raise ValueError(f"unknown robot: {robot}")


class BalanceSpeedController:
    """Outer speed PI feeding a rate-limited inner pitch PD loop."""

    def __init__(self, timestep: float, gains: BalanceGains, initial_pitch_reference: float = 0.0) -> None:
        self.timestep = timestep
        self.gains = gains
        self.initial_pitch_reference = initial_pitch_reference
        self.reset()

    def reset(self) -> None:
        self.speed_integral = 0.0
        self.pitch_reference = self.initial_pitch_reference

    def update(
        self,
        *,
        target_speed_m_s: float,
        forward_speed_m_s: float,
        pitch_rad: float,
        pitch_rate_rad_s: float,
    ) -> ControlOutput:
        gains = self.gains
        speed_error = target_speed_m_s - forward_speed_m_s
        candidate_integral = float(
            np.clip(
                self.speed_integral + speed_error * self.timestep,
                -gains.speed_integral_limit,
                gains.speed_integral_limit,
            )
        )
        unrestricted_reference = (
            gains.speed_kp * speed_error + gains.speed_ki * candidate_integral
        )
        raw_reference = float(
            np.clip(
                unrestricted_reference,
                -gains.pitch_reference_limit_rad,
                gains.pitch_reference_limit_rad,
            )
        )
        maximum_step = gains.pitch_reference_rate_rad_s * self.timestep
        self.pitch_reference += float(
            np.clip(raw_reference - self.pitch_reference, -maximum_step, maximum_step)
        )
        raw_torque = (
            gains.pitch_kp * (pitch_rad - self.pitch_reference)
            + gains.pitch_kd * pitch_rate_rad_s
        )
        torque = float(np.clip(raw_torque, -gains.wheel_torque_limit_nm, gains.wheel_torque_limit_nm))
        # The integral itself is tightly bounded.  Keeping it active while
        # the pitch reference is clipped preserves the bias needed to climb
        # sustained rough terrain without permitting unbounded wind-up.
        self.speed_integral = candidate_integral
        return ControlOutput(torque, self.pitch_reference, self.speed_integral)


class IndependentLegController:
    """Use differential leg posture to oppose body roll on rough terrain."""

    _LINK_LENGTH_M = math.hypot(0.075, 0.174)
    _NOMINAL_LINK_ANGLE_RAD = math.atan2(0.075, 0.174)

    def __init__(self, robot: str, timestep: float) -> None:
        if robot not in {"control", "4-bar"}:
            raise ValueError(f"unknown robot: {robot}")
        self.robot = robot
        self.timestep = timestep
        self.reset()

    def reset(self) -> None:
        self.correction_m = 0.0

    def update(
        self,
        *,
        mode: str,
        roll_rad: float,
        roll_rate_rad_s: float,
    ) -> LegPose:
        if mode == "stand":
            requested = 0.0
        else:
            # Positive roll means the +Y (left) side is high. Shorten the
            # left leg and lengthen the right leg to push roll back to zero.
            gains = leg_roll_gains(self.robot)
            requested = float(
                np.clip(
                    gains.roll_kp * roll_rad + gains.roll_kd * roll_rate_rad_s,
                    -gains.correction_limit_m,
                    gains.correction_limit_m,
                )
            )
            rate_m_s = gains.correction_rate_m_s
        if mode == "stand":
            rate_m_s = 0.12
        maximum_step = rate_m_s * self.timestep
        self.correction_m += float(
            np.clip(requested - self.correction_m, -maximum_step, maximum_step)
        )

        if self.robot == "control":
            nominal_height = 2.0 * self._LINK_LENGTH_M * math.cos(
                self._NOMINAL_LINK_ANGLE_RAD
            )
            left_height = float(
                np.clip(nominal_height - self.correction_m, 0.300, 0.375)
            )
            right_height = float(
                np.clip(nominal_height + self.correction_m, 0.300, 0.375)
            )

            def joint_targets(height_m: float) -> tuple[float, float]:
                angle = math.acos(
                    float(np.clip(height_m / (2.0 * self._LINK_LENGTH_M), -1.0, 1.0))
                )
                hip = angle - self._NOMINAL_LINK_ANGLE_RAD
                return hip, -2.0 * hip

            left_hip, left_knee = joint_targets(left_height)
            right_hip, right_knee = joint_targets(right_height)
            values = {
                "left_hip": left_hip,
                "left_knee": left_knee,
                "right_hip": right_hip,
                "right_knee": right_knee,
            }
        else:
            # Extending the horizontal strut spreads the diamond and shortens
            # that leg. Each side is controlled independently.
            nominal_strut = 0.012 if mode == "rough" else 0.0
            strut = float(np.clip(self.correction_m, -0.030, 0.030))
            values = {
                "left_hip": 0.0,
                "left_strut": float(np.clip(nominal_strut + strut, -0.030, 0.060)),
                "right_hip": 0.0,
                "right_strut": float(np.clip(nominal_strut - strut, -0.030, 0.060)),
            }
        return LegPose(values, self.correction_m)


def heading_torque_nm(gains: HeadingGains, **state: float) -> float:
    torque = (
        gains.yaw_kp * state["yaw_rad"]
        + gains.yaw_kd * state["yaw_rate_rad_s"]
        + gains.lateral_kp * state["lateral_m"]
        + gains.lateral_kd * state["lateral_speed_m_s"]
        - gains.roll_kp * state["roll_rad"]
        - gains.roll_kd * state["roll_rate_rad_s"]
    )
    return float(np.clip(torque, -gains.torque_limit_nm, gains.torque_limit_nm))


def quaternion_pitch(quaternion_wxyz: np.ndarray) -> float:
    """World-frame pitch: positive is nose-down (rotation about +Y)."""

    w, x, y, z = quaternion_wxyz
    sine = 2.0 * (w * y - z * x)
    return math.asin(float(np.clip(sine, -1.0, 1.0)))


def quaternion_roll_yaw(quaternion_wxyz: np.ndarray) -> tuple[float, float]:
    """Return ``(roll, yaw)`` from a MuJoCo w-x-y-z quaternion."""

    w, x, y, z = quaternion_wxyz
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, yaw
