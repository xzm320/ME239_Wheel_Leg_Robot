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
    assert not trial("bumps10_skyhook_guard")["summary"]["completed"]
    managed = trial("bumps10_skyhook_cap5_guard")["summary"]
    assert managed["completed"] and managed["speed_requested_m_s"] == 10
    assert managed["speed_target_m_s"] == 5 and managed["distance_m"] >= 17
    assert managed["max_stroke_m"] < 0.06 and managed["cruise_speed_error_rms_m_s"] < 0.2
    motor_ok(managed)
    randomized = trial("bumps10_skyhook_cap5_guard_seed3_noise_randomized")["summary"]
    assert randomized["completed"] and randomized["distance_m"] >= 17
    assert randomized["max_stroke_m"] < 0.06 and randomized["cruise_speed_error_rms_m_s"] < 0.2
    motor_ok(randomized)
    weak_locked = trial("bumps1_locked_road1")["summary"]["road_vertical_accel_rms_m_s2"]
    weak_active = trial("bumps1_skyhook_road1")["summary"]["road_vertical_accel_rms_m_s2"]
    assert weak_active > 0.5 * weak_locked
    rows = json.loads((OUT / "A2_random_road_comparison.json").read_text(encoding="utf-8"))
    assert len(rows) == 24
    for seed in (0, 2, 3, 5, 6):
        row = next(r for r in rows if r["road_seed"] == seed and r["mode"] == "adaptive")
        assert row["passes_50pct"]
    weak = next(r for r in rows if r["road_seed"] == 1 and r["mode"] == "adaptive")
    assert weak["skyhook_activation_time_s"] is None
    assert abs(weak["vertical_rms_m_s2"] - weak_locked) < 1e-9
    envelope = json.loads((OUT / "A2_feasibility.json").read_text(encoding="utf-8"))
    assert envelope["wheel_motoring_limit_Nm_per_wheel"]["10"] < envelope["wheel_motoring_limit_Nm_per_wheel"]["5"]
    assert envelope["deceleration_distance_10_to_5_m_at_0p35_m_s2"] > 100
    print("A2 saved-result checks passed; 10 m/s rough road and three weak road seeds remain below the 50% target")


if __name__ == "__main__":
    main()
