"""Plan, run and review Multi-UAV MEC experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import yaml

from src.dars.agents import ALGO_REGISTRY
from src.dars.configuration import CONFIGS, ROOT, read_yaml, resolve_experiment, slug
from src.dars.records import read_json, timestamp, write_json


def source_version():
    result = {"git_commit": None, "working_tree_dirty": None}
    files = sorted(ROOT.glob("*.py")) + sorted((ROOT / "src").rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    result["source_sha256"] = digest.hexdigest()
    try:
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        result["working_tree_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def list_assignments(assignments):
    result = {}
    for assignment in assignments:
        key, separator, value = assignment.partition("=")
        if not separator or not key or key in result:
            raise ValueError(f"Expected a unique PARAM=value assignment, got {assignment!r}")
        result[key] = yaml.safe_load(value)
    return result


def select_attempt(batch, run, skip_completed):
    directory = batch / run["case"] / run["algorithm"] / f"seed-{run['seed']}"
    directory.mkdir(parents=True, exist_ok=True)
    if skip_completed and any(
        read_json(path).get("status") == "completed" for path in directory.glob("attempt-*/run.json")
    ):
        return None
    number = 1
    while True:
        attempt = directory / f"attempt-{number:03d}"
        try:
            attempt.mkdir()
            return attempt
        except FileExistsError:
            number += 1


def execute(attempt, batch, run, version, *, stream_output=True):
    state_path = attempt / "run.json"
    write_json(state_path, {
        "status": "queued", "updated_at": timestamp(), "source": version,
        "run_id": f"{batch.name}/{attempt.relative_to(batch).as_posix()}",
    })
    write_json(attempt / "config.resolved.json", run)
    worker_env = os.environ | {"PYTHONIOENCODING": "utf-8"}
    command = [sys.executable, "-u", "-m", "src.dars.records", str(attempt)]
    rel = attempt.relative_to(batch)
    print(f"\n[START] {rel}", flush=True)
    with (attempt / "train.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, env=worker_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as worker:
            try:
                for line in worker.stdout:
                    if stream_output:
                        print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
            except KeyboardInterrupt:
                if worker.poll() is None:
                    worker.terminate()
                    worker.wait()
                state = read_json(state_path)
                state.update(status="interrupted", updated_at=timestamp())
                write_json(state_path, state)
                raise
            return_code = worker.wait()
    state = read_json(state_path)
    if return_code and state["status"] in {"queued", "running"}:
        state.update(status="failed", error=f"Worker exited with code {return_code}",
                     updated_at=timestamp())
        write_json(state_path, state)
    ok = return_code == 0 and state["status"] == "completed"
    if not stream_output:
        print(f"[{'DONE' if ok else 'FAIL'}] {rel}", flush=True)
    return ok


def run_batch(plan, args):
    from src.dars.reporting import generate_index, generate_report

    version = source_version()
    root = args.runs_dir
    root.mkdir(parents=True, exist_ok=True)
    if args.resume:
        batch = root / slug(args.resume)
        saved = read_json(batch / "experiment.json")
        if saved["plan"] != plan or saved["source"]["source_sha256"] != version["source_sha256"]:
            raise ValueError("Resume requires the same resolved experiment and Python source. Start a new batch.")
    else:
        batch_name = (f"{datetime.now():%Y%m%d-%H%M%S}-{plan['name']}-{uuid4().hex[:6]}")
        batch = root / batch_name
        batch.mkdir()
        write_json(batch / "experiment.json", {"plan": plan, "source": version, "created_at": timestamp()})
    print(f"BATCH={batch.name}", flush=True)
    runs = sorted(plan["runs"], key=lambda r: r["seed"]) if getattr(args, "seed_first", False) else plan["runs"]
    workers = max(1, int(getattr(args, "workers", 1)))
    failed = 0
    try:
        if workers == 1:
            for run in runs:
                attempt = select_attempt(batch, run, skip_completed=bool(args.resume))
                if attempt is not None:
                    failed += int(not execute(attempt, batch, run, version, stream_output=True))
        else:
            tasks = []
            for run in runs:
                attempt = select_attempt(batch, run, skip_completed=bool(args.resume))
                if attempt is not None:
                    tasks.append((attempt, run))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(execute, attempt, batch, run, version, stream_output=False)
                    for attempt, run in tasks
                ]
                for future in as_completed(futures):
                    failed += int(not future.result())
    finally:
        generate_index(root)
    if not args.no_report:
        generate_report(batch)
        generate_index(root)
    print(f"RESULTS={batch}")
    print(f"INDEX={root / 'index.html'}")
    return int(failed > 0)


def add_run_options(parser):
    parser.add_argument("--resume", metavar="BATCH", help="Retry unfinished combinations in this batch")
    parser.add_argument("--no-report", action="store_true", help="Save results and defer rendering figures")
    parser.add_argument("--workers", type=int, default=1, help="Parallel subprocess workers")
    parser.add_argument("--seed-first", action="store_true", help="Complete all cases/methods for one seed before the next")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=lambda path: Path(path).resolve(), default=ROOT / "runs")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Preview the runs in an experiment YAML")
    plan.add_argument("config", type=Path)
    run = commands.add_parser("run", help="Run all combinations in an experiment YAML")
    run.add_argument("config", type=Path)
    add_run_options(run)
    train = commands.add_parser("train", help="Train or evaluate methods with command-line settings")
    train.add_argument("--algo", nargs="+", default=["dars"])
    train.add_argument("--scenario", default="hotspot")
    train.add_argument("--eval-scenario", help="Evaluate the trained policy on this scenario preset")
    train.add_argument("--episodes", type=int, default=5000)
    train.add_argument("--seed", nargs="+", type=int, default=[42])
    train.add_argument("--eval-episodes", type=int, default=50)
    train.add_argument("--name", default="train")
    train.add_argument("--set", action="append", default=[], metavar="PARAM=VALUE")
    train.add_argument("--hparam", action="append", default=[], metavar="PARAM=VALUE")
    add_run_options(train)
    report = commands.add_parser("report", help="Regenerate plots from a batch's saved data")
    report.add_argument("batch")
    commands.add_parser("list", help="Refresh the experiment index")
    commands.add_parser("algorithms", help="List registered algorithms and preset names")
    args = parser.parse_args()
    try:
        if args.command == "algorithms":
            names = ALGO_REGISTRY.keys() | {p.stem for p in (CONFIGS / "algorithms").glob("*.yaml")}
            print("\n".join(sorted(names)))
        if args.command in {"plan", "run"}:
            resolved = resolve_experiment(read_yaml(args.config))
            if args.command == "run":
                return run_batch(resolved, args)
            print(f"{resolved['name']}: {len(resolved['runs'])} runs")
            for row in resolved["runs"]:
                values = row["parameters"]
                eval_scenario = f" eval_scenario={row['eval_scenario']}" if "eval_scenario" in row else ""
                print(f"{row['case']:16} {row['algorithm']:22} seed={row['seed']} "
                      f"K={values['K']} M={values['M']} slots={values['SLOT_NUM']} "
                      f"episodes={row['episodes']} eval={len(row['eval_seeds'])} "
                      f"scenario={row['scenario']}{eval_scenario} {row['overrides']}")
        if args.command == "train":
            if not 1 <= args.eval_episodes <= 10000:
                raise ValueError("--eval-episodes must be in [1, 10000]")
            spec = {"name": args.name, "scenario": args.scenario, "algorithms": args.algo,
                    "seeds": args.seed, "episodes": args.episodes,
                    "eval_seeds": list(range(10000, 10000 + args.eval_episodes)),
                    "cases": {"default": list_assignments(args.set)}, "training": list_assignments(args.hparam)}
            if args.eval_scenario is not None:
                spec["eval_scenario"] = args.eval_scenario
            return run_batch(resolve_experiment(spec), args)
        if args.command in {"list", "report"}:
            from src.dars.reporting import generate_index, generate_report

            if args.command == "report":
                batch = args.runs_dir / slug(args.batch)
                generate_report(batch)
                print(f"FIGURES={batch / 'figures'}")
            else:
                args.runs_dir.mkdir(parents=True, exist_ok=True)
            print(generate_index(args.runs_dir))
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Partial data is in the batch directory.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
