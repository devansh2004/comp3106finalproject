import json
import argparse

from pathlib import Path
from datetime import datetime
from copy import deepcopy

from config import load_config
from main import run_config


# Experiment paths

CONFIGS_PATH = "configs"
EXPERIMENTS_PATH = "experiments"
DEFAULT_CONFIG_PATH = "configs/default.json"


def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def create_experiment_folder(output_directory):

    experiment_id = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    experiment_folder = Path(output_directory) / experiment_id

    experiment_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    return experiment_folder


def get_config_files(config_directory):

    config_directory = Path(config_directory)

    if not config_directory.is_dir():
        raise ValueError(
            f"Config directory does not exist: {config_directory}"
        )

    config_files = sorted(
        path
        for path in config_directory.glob("*.json")
        if path.name != "default.json"
    )

    if not config_files:
        raise ValueError(
            "No configuration files found"
        )

    return config_files


def build_run_config(base_config, stagnation_type, seed):

    # Copy configuration without modifying the original
    config = deepcopy(base_config)

    # Set experimental group
    config["stagnation"]["type"] = stagnation_type

    # Set simulation seed
    config["simulation"]["seed"] = seed

    # Disable rendering for experiments
    config["simulation"]["render"] = False

    # Stop once all food has been delivered
    config["simulation"]["stop_when_complete"] = True

    return config


def run_single_experiment(
    base_config,
    stagnation_type,
    seed,
    run_id
):

    config = build_run_config(
        base_config,
        stagnation_type,
        seed
    )

    # Run simulation
    results = run_config(config)

    results["run_id"] = run_id

    return results


def run_config_experiments(
    base_config,
    config_folder,
    num_runs
):

    config_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Extract initial seed
    initial_seed = base_config["simulation"]["seed"]

    # Generate identical seeds for both groups
    seeds = [
        initial_seed + i
        for i in range(num_runs)
    ]

    # Build group configurations
    group1_config = build_run_config(
        base_config,
        "swarm",
        initial_seed
    )

    group2_config = build_run_config(
        base_config,
        "individual",
        initial_seed
    )

    # Save configurations
    save_json(
        config_folder / "base_config.json",
        base_config
    )

    save_json(
        config_folder / "group1_config.json",
        group1_config
    )

    save_json(
        config_folder / "group2_config.json",
        group2_config
    )

    # Initialize experiment results
    results = {
        "config_name": config_folder.name,
        "runs_per_group": num_runs,
        "seeds": seeds,

        "group1": {
            "stagnation_type": "swarm",
            "runs": []
        },

        "group2": {
            "stagnation_type": "individual",
            "runs": []
        }
    }

    metrics_path = config_folder / "metrics.json"

    save_json(metrics_path, results)

    # Run both groups using the same seeds
    for i, seed in enumerate(seeds):

        run_id = i + 1

        # ------------------------------------------
        # Group 1: Swarm stagnation
        # ------------------------------------------

        print(
            f"[{config_folder.name}] "
            f"Group 1 - Swarm | "
            f"Run {run_id}/{num_runs} | "
            f"Seed {seed}",
            flush=True
        )

        group1_results = run_single_experiment(
            base_config,
            "swarm",
            seed,
            run_id
        )

        results["group1"]["runs"].append(
            group1_results
        )

        save_json(metrics_path, results)

        print(
            f"Completed: {group1_results['completed']} | "
            f"Steps: {group1_results['steps_taken']} | "
            f"Food delivered: "
            f"{group1_results['food_delivered']}/"
            f"{group1_results['total_food']}"
        )

        # ------------------------------------------
        # Group 2: Individual stagnation
        # ------------------------------------------

        print(
            f"[{config_folder.name}] "
            f"Group 2 - Individual | "
            f"Run {run_id}/{num_runs} | "
            f"Seed {seed}",
            flush=True
        )

        group2_results = run_single_experiment(
            base_config,
            "individual",
            seed,
            run_id
        )

        results["group2"]["runs"].append(
            group2_results
        )

        save_json(metrics_path, results)

        print(
            f"Completed: {group2_results['completed']} | "
            f"Steps: {group2_results['steps_taken']} | "
            f"Food delivered: "
            f"{group2_results['food_delivered']}/"
            f"{group2_results['total_food']}"
        )

    return results


def run_experiments(
    config_directory=CONFIGS_PATH,
    num_runs=10,
    output_directory=EXPERIMENTS_PATH,
    default_path=DEFAULT_CONFIG_PATH
):
    # Validate number of runs
    if type(num_runs) is not int or num_runs <= 0:
        raise ValueError(
            "Number of runs must be a positive integer"
        )

    # Find all configuration files
    config_files = get_config_files(config_directory)

    # Load and validate all configurations before running
    configs = {}

    for config_file in config_files:

        config = load_config(
            config_file,
            default_path
        )

        max_steps = config["simulation"]["max_steps"]

        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError(
                f"{config_file.name}: "
                "max_steps must be a positive integer "
                "when running experiments"
            )

        configs[config_file.stem] = config

    # Create experiment output folder
    experiment_folder = create_experiment_folder(
        output_directory
    )

    # Initialize experiment manifest
    manifest = {
        "experiment_id": experiment_folder.name,
        "config_directory": str(config_directory),
        "num_configs": len(configs),
        "runs_per_group": num_runs,
        "total_runs": len(configs) * num_runs * 2,

        "groups": {
            "group1": "swarm",
            "group2": "individual"
        },

        "configs": list(configs.keys()),
        "completed_configs": []
    }

    manifest_path = experiment_folder / "manifest.json"

    save_json(manifest_path, manifest)

    print("=" * 60)
    print("Starting experiments")
    print(f"Configurations: {len(configs)}")
    print(f"Runs per group: {num_runs}")
    print(f"Total simulations: {manifest['total_runs']}")
    print(f"Output: {experiment_folder}")
    print("=" * 60)

    # Run experiments for every configuration
    for config_name, base_config in configs.items():

        print()
        print("=" * 60)
        print(f"Running configuration: {config_name}")
        print("=" * 60)

        config_folder = experiment_folder / config_name

        run_config_experiments(
            base_config,
            config_folder,
            num_runs
        )

        # Record completed configuration
        manifest["completed_configs"].append(
            config_name
        )

        save_json(manifest_path, manifest)

    print()
    print("=" * 60)
    print("All experiments completed")
    print(f"Results saved to: {experiment_folder}")
    print("=" * 60)

    return experiment_folder


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run ant stagnation experiments"
    )

    parser.add_argument(
        "--configs",
        type=str,
        default=CONFIGS_PATH
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--output",
        type=str,
        default=EXPERIMENTS_PATH
    )

    parser.add_argument(
        "--defaults",
        type=str,
        default=DEFAULT_CONFIG_PATH
    )

    args = parser.parse_args()

    run_experiments(
        config_directory=args.configs,
        num_runs=args.runs,
        output_directory=args.output,
        default_path=args.defaults
    )