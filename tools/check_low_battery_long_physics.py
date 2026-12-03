"""Run a fast, isolated energy feasibility check for low-battery-long."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker():
    import math

    import numpy as np

    from config import E_BATTERY_INIT, GROUND_LENGTH, GROUND_WIDTH, K, M, SLOT_NUM, T_FLY, V_MAX
    from UAV_env import UAVEnv

    common = {"use_hotspot": True, "disable_wct": False, "use_cvx_alloc": False}

    stuck = UAVEnv(**common)
    stuck.reset(seed=42)
    centers = np.asarray([
        [GROUND_LENGTH * .25, GROUND_WIDTH * .75],
        [GROUND_LENGTH * .75, GROUND_WIDTH * .75],
        [GROUND_LENGTH * .75, GROUND_WIDTH * .25],
        [GROUND_LENGTH * .25, GROUND_WIDTH * .25],
    ])
    stuck.loc_uav[:] = centers[[0, 2]]
    state = stuck._get_obs()
    hover = np.full(3 * K + M, -1.0)
    stuck_steps = 0
    for _ in range(SLOT_NUM):
        state, _, done, _ = stuck.step(hover)
        stuck_steps += 1
        if done:
            break
    if not 15 <= stuck_steps <= 22:
        raise AssertionError(f"Expected no-WCT hover to fail near 18 slots; got {stuck_steps}")

    supported = UAVEnv(**common)
    supported.reset(seed=42)
    targets = supported.wct_positions.copy()
    if len(targets) != 2:
        raise AssertionError(f"Expected two WCT sites, got {len(targets)}")
    state = supported._get_obs()
    min_battery = float(np.min(supported.e_battery_uav))
    supported_steps = 0
    for _ in range(SLOT_NUM):
        action = np.full(3 * K + M, -1.0)
        for k in range(K):
            delta = targets[k] - supported.loc_uav[k]
            distance = float(np.linalg.norm(delta))
            speed = min(V_MAX, distance / T_FLY) if distance > 0.5 else 0.0
            angle = math.atan2(delta[1], delta[0]) if distance > 0.5 else 0.0
            action[3 * k] = math.cos(angle)
            action[3 * k + 1] = math.sin(angle)
            action[3 * k + 2] = 2.0 * speed / V_MAX - 1.0
        state, _, done, info = supported.step(action)
        supported_steps += 1
        min_battery = min(min_battery, float(np.min(supported.e_battery_uav)))
        if done:
            break
    final_battery = float(np.min(supported.e_battery_uav))
    if supported_steps != SLOT_NUM or final_battery <= 3000.0:
        raise AssertionError(
            f"WCT-supported route failed: {supported_steps}/{SLOT_NUM} slots, "
            f"final min battery {final_battery:.1f} J"
        )
    print(json.dumps({
        "no_wct_survival_steps": stuck_steps,
        "wct_survival_steps": supported_steps,
        "wct_min_battery_j": min_battery,
        "wct_final_min_battery_j": final_battery,
        "initial_battery_j": E_BATTERY_INIT,
        "slot_num": SLOT_NUM,
        "wct_positions_m": targets.tolist(),
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker()
        return

    from src.dars.configuration import resolve_experiment
    from src.dars.configuration import read_yaml

    plan = resolve_experiment(read_yaml(ROOT / "configs/experiments/low-battery-long-comparison.yaml"))
    snapshot = {"parameters": plan["runs"][0]["parameters"]}
    with tempfile.TemporaryDirectory(prefix="low-battery-long-check-") as directory:
        config_path = Path(directory) / "config.json"
        config_path.write_text(json.dumps(snapshot), encoding="utf-8")
        started = time.perf_counter()
        env = os.environ | {"DARS_RUN_CONFIG": str(config_path), "PYTHONIOENCODING": "utf-8"}
        result = subprocess.run([sys.executable, __file__, "--worker"], cwd=ROOT,
                                env=env, check=True, text=True)
        elapsed = time.perf_counter() - started
    print(f"wall_time_seconds={elapsed:.3f}")
    if elapsed > 10:
        raise SystemExit(f"Physical feasibility check exceeded 10 seconds: {elapsed:.3f}s")


if __name__ == "__main__":
    main()
