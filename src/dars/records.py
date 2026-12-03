"""Write run artifacts at stable paths and retain partial data on failure."""

from contextlib import contextmanager
import csv
import json
from datetime import datetime
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile
import time


def atomic_write_text(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                # Windows can briefly lock the destination during a concurrent read or refresh.
                time.sleep(.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


TRAIN_FIELDS = (
    "episode", "env_steps", "reward", "delay_s", "rho", "survival_steps",
    "learning_updates", "shield_interventions", "shield_failures",
    "avg_q", "avg_td_error", "critic_loss",
)
EVAL_FIELDS = (
    "eval_seed", "reward", "delay_s", "rho", "survival_steps", "completed",
    "shield_interventions", "shield_failures",
    "hotspot_coverage", "energy_efficiency_mb_per_kj", "eta_e", "decision_time_ms",
    "min_battery_j", "min_battery_ratio",
)


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


class RunRecorder:
    def __init__(self, directory):
        self.directory = directory
        self.snapshot_path = directory / "config.resolved.json"
        self.snapshot = read_json(self.snapshot_path)
        self.state_path = directory / "run.json"
        self.started = time.monotonic()

    def set_state(self, status, **details):
        state = read_json(self.state_path) if self.state_path.exists() else {}
        state.update(status=status, updated_at=timestamp(), **details)
        write_json(self.state_path, state)

    def initialize(self, env, agent, needs_training):
        import numpy as np
        import torch

        self.snapshot["environment"].update({key: getattr(env, key) for key in
                                             ("use_hotspot", "disable_wct", "use_cvx_alloc")})
        if "eval_environment" in self.snapshot:
            self.snapshot["eval_environment"]["use_cvx_alloc"] = env.use_cvx_alloc
        write_json(self.snapshot_path, self.snapshot)
        model = getattr(agent, "actor", getattr(agent, "net", None))
        if model is None and getattr(agent, "actors", None):
            model = agent.actors[0]
        parameter = next(model.parameters(), None) if isinstance(model, torch.nn.Module) else None
        runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
                   "numpy": np.__version__, "platform": platform.platform(),
                   "agent_class": f"{type(agent).__module__}.{type(agent).__qualname__}",
                   "device": str(parameter.device) if parameter is not None else None}
        self.set_state("running", runtime=runtime, needs_training=needs_training)

    @contextmanager
    def training_rows(self):
        with (self.directory / "train.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRAIN_FIELDS)
            writer.writeheader()
            def append(row):
                writer.writerow(row)
                handle.flush()
            yield append

    def save_evaluation(self, rows, trace):
        import numpy as np

        with (self.directory / "eval.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVAL_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(self.directory / "traces.npz", **trace)


def run_worker(directory):
    import random

    directory = Path(directory)
    recorder = RunRecorder(directory)
    os.environ["DARS_RUN_CONFIG"] = str(recorder.snapshot_path)
    recorder.set_state("running", started_at=timestamp())
    try:
        # Import after binding this process's config. Keep Matplotlib in the parent.
        from src.dars.training import run_experiment
        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        config = recorder.snapshot
        random.seed(config["seed"])
        summary = run_experiment(config["agent"], config["episodes"], config["seed"], recorder=recorder)
        recorder.set_state("completed", elapsed_seconds=round(time.monotonic() - recorder.started, 3),
                           learning_updates=summary["learning_updates"])
    except BaseException as error:
        recorder.set_state("interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                           error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    run_worker(sys.argv[1])
