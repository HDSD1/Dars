"""Load reusable presets and resolve one immutable configuration per run."""

from itertools import count, islice, product
import math
from pathlib import Path
import re

import yaml

from config import PARAMETER_DEFAULTS, derive_parameters, validate_hotspot_phases
from src.dars.agents import ALGO_REGISTRY


ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
SCENARIO_KEYS = set("""
    K M H GROUND_LENGTH GROUND_WIDTH N_MAX T_TOTAL T_FLY T_COM V_MAX R_COV
    M_UAV P0 PI U_TIP V0 D0 RHO ROTOR_SOLIDITY ROTOR_AREA A_ENV B_ENV
    MU_LOS_DB MU_NLOS_DB ALPHA_PL FC C_LIGHT BANDWIDTH P_TX SIGMA2 F_UE F_UAV
    KAPPA S_CYCLES V_UE TASK_MIN TASK_MAX TASK_PROB CLUSTER_STD V_CLUSTER
    HOTSPOT_HOT_PROB HOTSPOT_COLD_PROB E_BATTERY_INIT H_WCT ETA_WCT THETA_WCT
    MU_WCT L_C P_TH P_MAX_WCT N_WCT
""".split())
DARS_KEYS = set("""
    N_STEP LAMBDA_SURPRISE ATTENTION_EMBED_DIM ATTENTION_HEADS ACTOR_DELAY
    PER_SAC_ALPHA PER_SAC_BETA_START PER_SAC_BETA_FRAMES PER_SAC_EPSILON
    PER_SAC_MAX_IS_WEIGHT REWARD_EMA_DECAY
""".split())
TRAINING_KEYS = set(PARAMETER_DEFAULTS) - SCENARIO_KEYS - {
    "SEED", "MAX_EPISODES", "N_CLUSTERS", "ACTION_BOUND"
}
DARS_METHODS = {
    "dars", "dars_local_demand", "per_sac_cvx", "att_per_sac_cvx", "no_atten",
    "per_sac_cvx_no_surprise", "per_sac_cvx_1step", "per_sac_no_cvx", "att_per_sac_eq",
}


def slug(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", value):
        raise ValueError(f"Invalid name: {value!r}")
    if value.endswith(".") or value.split(".")[0].lower() in {
        "con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }:
        raise ValueError(f"Reserved name: {value}")
    return value


def read_yaml(path):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def check_keys(mapping, allowed, where):
    if not isinstance(mapping, dict):
        raise ValueError(f"{where}: expected a mapping")
    unknown = mapping.keys() - allowed
    if unknown:
        raise ValueError(f"{where}: unknown fields {', '.join(sorted(map(str, unknown)))}")


def parameters(values, allowed, where):
    check_keys(values, allowed, where)
    for key, value in values.items():
        expected = type(PARAMETER_DEFAULTS[key])
        if expected is bool:
            if type(value) is not bool:
                raise ValueError(f"{where}.{key}: expected true or false")
            continue
        numeric = type(value) in (int, float) and math.isfinite(value)
        if not numeric or (expected is int and type(value) is not int):
            raise ValueError(f"{where}.{key}: expected a finite {expected.__name__}")
    return values


def positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name}: expected an integer >= {minimum}")


def seeds(values, name):
    if not isinstance(values, list) or not values:
        raise ValueError(f"{name}: expected a nonempty list")
    for value in values:
        positive_integer(value, name, 0)
        if value >= 2**32:
            raise ValueError(f"{name}: values must be less than 2**32")
    if len(set(values)) != len(values):
        raise ValueError(f"{name}: values must be unique")
    return values


def validation_seeds(train_seeds, eval_seeds):
    reserved = set(train_seeds) | set(eval_seeds)
    return list(islice((seed for seed in count(20000) if seed not in reserved), 5))


def scenario_preset(name):
    data = read_yaml(CONFIGS / "scenarios" / f"{slug(name)}.yaml")
    check_keys(data, {"environment", "parameters"}, f"scenario {name}")
    environment = data.get("environment", {})
    defaults = {"use_hotspot": True, "disable_wct": False}
    boolean_flags = {*defaults, "random_hotspot_phases"}
    check_keys(environment, {*boolean_flags, "hotspot_phases"}, f"scenario {name}.environment")
    if any(type(environment[key]) is not bool for key in boolean_flags & environment.keys()):
        raise ValueError(f"scenario {name}.environment: expected boolean flags")
    if environment.get("random_hotspot_phases", False) and (
            not environment.get("use_hotspot", True) or "hotspot_phases" in environment):
        raise ValueError(f"scenario {name}: random_hotspot_phases requires use_hotspot and no fixed hotspot_phases")
    if "hotspot_phases" in environment:
        validate_hotspot_phases(environment["hotspot_phases"])
        if not environment.get("use_hotspot", True):
            raise ValueError(f"scenario {name}: hotspot_phases requires use_hotspot")
    return defaults | environment, parameters(data.get("parameters", {}), SCENARIO_KEYS, name)


def algorithm_preset(name):
    path = CONFIGS / "algorithms" / f"{slug(name)}.yaml"
    data = read_yaml(path) if path.is_file() else {}
    check_keys(data, {"agent", "parameters"}, f"algorithm {name}")
    agent = data.get("agent", name)
    if not isinstance(agent, str) or agent not in ALGO_REGISTRY:
        raise ValueError(f"Unknown algorithm {agent!r}. See: python experiment.py algorithms")
    allowed = TRAINING_KEYS if agent in DARS_METHODS else TRAINING_KEYS - DARS_KEYS
    values = parameters(data.get("parameters", {}), allowed, name)
    if agent == "per_sac_cvx_1step":
        values = values | {"N_STEP": 1}
    if agent in {"sac_cvx", "att_sac_cvx", "esac_per_cvx"}:
        # These independent learners implement three-step targets internally.
        values = values | {"N_STEP": 3}
    if agent == "per_sac_cvx_no_surprise":
        values = values | {"LAMBDA_SURPRISE": 0.0}
    return agent, values


def validate(values):
    for key in ("K", "M", "N_MAX", "TASK_MIN", "TASK_MAX", "BATCH_SIZE", "MEMORY_CAPACITY",
                "HIDDEN_DIM_1", "HIDDEN_DIM_2", "N_STEP", "ACTOR_DELAY",
                "ATTENTION_EMBED_DIM", "ATTENTION_HEADS", "PER_SAC_BETA_FRAMES", "PER_BETA_FRAMES"):
        positive_integer(values[key], key)
    for key in ("T_FLY", "T_COM", "T_TOTAL", "GROUND_LENGTH", "GROUND_WIDTH", "E_BATTERY_INIT",
                "FC", "F_UE", "F_UAV", "SIGMA2", "BANDWIDTH", "LR_ACTOR", "LR_CRITIC"):
        if values[key] <= 0:
            raise ValueError(f"{key}: expected a positive value")
    for key in ("TASK_PROB", "HOTSPOT_HOT_PROB", "HOTSPOT_COLD_PROB", "GAMMA", "TAU_SOFT",
                "PER_ALPHA", "PER_BETA_START", "PER_SAC_ALPHA", "PER_SAC_BETA_START",
                "LAMBDA_SURPRISE", "REWARD_EMA_DECAY"):
        if not 0 <= values[key] <= 1:
            raise ValueError(f"{key}: expected a value in [0, 1]")
    positive_integer(values["WARMUP_STEPS"], "WARMUP_STEPS", 0)
    positive_integer(values["N_WCT"], "N_WCT", 0)
    if values["TASK_MIN"] > values["TASK_MAX"]:
        raise ValueError("TASK_MIN must be <= TASK_MAX")
    if values["BATCH_SIZE"] > values["MEMORY_CAPACITY"]:
        raise ValueError("BATCH_SIZE must be <= MEMORY_CAPACITY")
    if values["ATTENTION_EMBED_DIM"] % values["ATTENTION_HEADS"]:
        raise ValueError("ATTENTION_EMBED_DIM must be divisible by ATTENTION_HEADS")


def resolve_experiment(spec):
    check_keys(spec, {"name", "scenario", "eval_scenario", "algorithms", "seeds", "episodes", "eval_seeds",
                      "training", "cases", "sweep_axis", "smooth_window"}, "experiment")
    name = slug(spec.get("name", "experiment"))
    scenario = slug(spec.get("scenario", "hotspot"))
    scenarios = {scenario: scenario_preset(scenario)}
    eval_scenario = slug(spec["eval_scenario"]) if "eval_scenario" in spec else None
    if eval_scenario is not None:
        eval_environment, eval_values = scenario_preset(eval_scenario)
    methods = spec.get("algorithms", ["dars"])
    if not isinstance(methods, list) or not methods or len({slug(m).lower() for m in methods}) != len(methods):
        raise ValueError("algorithms: expected a nonempty list of unique names")
    agents = {method: algorithm_preset(method) for method in methods}
    train_seeds = seeds(spec.get("seeds", [42]), "seeds")
    eval_seeds = seeds(spec.get("eval_seeds", list(range(10000, 10050))), "eval_seeds")
    val_seeds = validation_seeds(train_seeds, eval_seeds)
    episodes = spec.get("episodes", PARAMETER_DEFAULTS["MAX_EPISODES"])
    window = spec.get("smooth_window", 100)
    positive_integer(episodes, "episodes")
    positive_integer(window, "smooth_window")
    common = parameters(spec.get("training", {}), TRAINING_KEYS - DARS_KEYS, "training")
    cases = spec.get("cases", {"default": {}})
    if not isinstance(cases, dict) or not cases or len({slug(c).lower() for c in cases}) != len(cases):
        raise ValueError("cases: expected a mapping with unique case names")
    axis = spec.get("sweep_axis")
    if axis is not None and (not isinstance(axis, str) or axis not in SCENARIO_KEYS):
        raise ValueError("sweep_axis must name a scenario parameter")
    case_settings = {}
    for case, values in cases.items():
        if isinstance(values, dict) and {"scenario", "parameters"} & values.keys():
            check_keys(values, {"scenario", "parameters"}, f"cases.{case}")
            case_scenario = slug(values.get("scenario", scenario))
            overrides = values.get("parameters", {})
        else:
            case_scenario, overrides = scenario, values
        if case_scenario not in scenarios:
            scenarios[case_scenario] = scenario_preset(case_scenario)
        case_settings[case] = case_scenario, parameters(overrides, SCENARIO_KEYS, f"cases.{case}")
    runs = []
    for case, method, seed in product(cases, methods, train_seeds):
        case_scenario, overrides = case_settings[case]
        environment, scenario_values = scenarios[case_scenario]
        agent, agent_values = agents[method]
        values = (PARAMETER_DEFAULTS | scenario_values | overrides | common | agent_values
                  | {"MAX_EPISODES": episodes, "SEED": seed})
        validate(values)
        values.update(derive_parameters(values))
        positive_integer(values["SLOT_NUM"], "derived SLOT_NUM")
        if len(environment.get("hotspot_phases", ())) > values["SLOT_NUM"]:
            raise ValueError("hotspot_phases cannot exceed the number of slots")
        run = {"case": case, "scenario": case_scenario, "overrides": overrides, "algorithm": method,
               "agent": agent, "seed": seed, "episodes": episodes, "eval_seeds": eval_seeds,
               "validation_seeds": val_seeds,
               "environment": environment, "parameters": values}
        if eval_scenario is not None:
            if len(eval_environment.get("hotspot_phases", ())) > values["SLOT_NUM"]:
                raise ValueError("eval_scenario hotspot_phases cannot exceed the number of slots")
            if any(values[key] != value for key, value in eval_values.items()):
                raise ValueError("eval_scenario preset parameters must match the resolved training parameters")
            run.update(eval_scenario=eval_scenario, eval_environment=eval_environment)
        runs.append(run)
    if axis:
        axis_values = [r["parameters"][axis] for r in runs if r["algorithm"] == methods[0]
                       and r["seed"] == train_seeds[0]]
        if len(set(axis_values)) != len(axis_values):
            raise ValueError("sweep_axis must have a distinct value in every case")
    return {"schema_version": 1, "name": name, "spec": spec, "sweep_axis": axis,
            "smooth_window": window, "runs": runs}
