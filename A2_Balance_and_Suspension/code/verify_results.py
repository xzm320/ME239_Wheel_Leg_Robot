"""Check the reported A2 pass and known-fail conditions from saved trial data."""

import json
from pathlib import Path

import numpy as np


A2 = Path(__file__).resolve().parents[1]
OUT = A2 / "results"


def trial(name):
    return json.loads((OUT / f"A2_{name}.json").read_text(encoding="utf-8"))


def motor_ok(summary):
    for name, stats in summary["motor_stats"].items():
        peak_limit = 53 if name.startswith("hip") else 22
        assert stats["rms"] <= stats["rated"]
        assert stats["peak"] <= peak_limit + 1e-9


def main():
    gains = json.loads((A2 / "gains.json").read_text(encoding="utf-8"))["nodes"]
    assert len(gains) == 5
    assert all(np.allclose(node["P"], np.transpose(node["P"])) for node in gains)
    full = json.loads((OUT / "A2_full_model_linearization.json").read_text(encoding="utf-8"))
    assert len(full["nodes"]) == 5
    for node in full["nodes"]:
        assert np.asarray(node["A"]).shape == (32, 32)
        assert np.asarray(node["B"]).shape == (32, 6)
        assert np.asarray(node["K"]).shape == (6, 32)
        assert np.asarray(node["P"]).shape == (32, 32)
        assert np.isfinite(node["P"]).all()
    schedule = json.loads((OUT / "A2_gain_schedule_push.json").read_text(encoding="utf-8"))
    assert all(node["completed"] and node["max_pitch_deg"] < 45 for node in schedule["nodes"])
    push = trial("push10")["summary"]
    assert push["completed"] and push["max_abs_pitch_deg"] < 45
    for name in ("speed5", "speed5_pid", "speed10"):
        result = trial(name)["summary"]
        assert result["completed"] and result["cruise_speed_error_rms_m_s"] < 0.2
        assert result["max_abs_pitch_deg"] < 12
        motor_ok(result)
    pid = trial("speed5_pid")["trace"]
    stop = np.asarray(pid["time_s"]) >= 38
    assert np.sqrt(np.mean(np.asarray(pid["speed_m_s"])[stop] ** 2)) < 0.2
    for speed in (1, 3, 5):
        locked = trial(f"bumps{speed}_locked")["summary"]
        active = trial(f"bumps{speed}_skyhook")["summary"]
        assert active["completed"] and active["road_vertical_accel_rms_m_s2"] < 0.5 * locked["road_vertical_accel_rms_m_s2"]
        assert active["cruise_speed_error_rms_m_s"] < 0.2 and active["cruise_mean_abs_pitch_deg"] < 5
        assert active["max_stroke_m"] < 0.06
        motor_ok(active)
    assert not trial("bumps10_skyhook")["summary"]["completed"]
    weak_locked = trial("bumps1_locked_road1")["summary"]["road_vertical_accel_rms_m_s2"]
    weak_active = trial("bumps1_skyhook_road1")["summary"]["road_vertical_accel_rms_m_s2"]
    assert weak_active > 0.5 * weak_locked
    print("A2 saved-result checks passed; 10 m/s rough road and weak road seed 1 remain failed acceptance cases")


if __name__ == "__main__":
    main()
