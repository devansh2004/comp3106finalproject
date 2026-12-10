import json
import argparse

from pathlib import Path
from datetime import datetime
from copy import deepcopy

from config import load_config


# --------------------------------------------------
# Experiment settings
# --------------------------------------------------

CONFIGS_PATH = "configs"

EXPERIMENTS_PATH = "experiments"

DEFAULT_CONFIG_PATH = "configs/default.json"

DEFAULT_BACKEND = "gpu"

DEFAULT_RUNS = 1


# --------------------------------------------------
# Select simulation backend
# --------------------------------------------------

def get_runner(backend):

    if backend == "cpu":

        from main import run_config

    elif backend == "gpu":

        from main_gpu import run_config

    else:

        raise ValueError(f"Invalid backend: {backend}")

    return run_config


# --------------------------------------------------
# Save JSON
# --------------------------------------------------

def save_json(path, data):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)


# --------------------------------------------------
# Create experiment folder
# --------------------------------------------------

def create_experiment_folder(output_directory, backend):

    experiment_id = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S_%f"
    )

    experiment_id = f"{experiment_id}_{backend}"

    experiment_folder = (
        Path(output_directory) / experiment_id
    )

    experiment_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    return experiment_folder


# --------------------------------------------------
# Find configuration files
# --------------------------------------------------

def get_config_files(config_directory):

    config_directory = Path(config_directory)

    if not config_directory.is_dir():

        raise ValueError(
            f"Config directory does not exist: "
            f"{config_directory}"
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


# --------------------------------------------------
# Validate experiment configuration
# --------------------------------------------------

def validate_experiment_config(config):

    max_steps = config["simulation"]["max_steps"]

    if type(max_steps) is not int or max_steps <= 0:

        raise ValueError(
            "max_steps must be a positive integer "
            "when running experiments"
        )

    # Prevent duplicate goal IDs
    goal_ids = [
        goal["id"]
        for goal in config["goals"]
    ]

    if len(goal_ids) != len(set(goal_ids)):

        raise ValueError(
            "Goal IDs must be unique"
        )


# --------------------------------------------------
# Build simulation configuration
# --------------------------------------------------

def build_run_config(base_config, stagnation_type, seed):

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


# --------------------------------------------------
# Run a single simulation
# --------------------------------------------------

def run_single_experiment(
    base_config,
    stagnation_type,
    seed,
    run_id,
    backend
):

    config = build_run_config(
        base_config,
        stagnation_type,
        seed
    )

    # Select CPU or GPU simulation
    run_config = get_runner(backend)

    # Run simulation
    results = run_config(config)

    # Record experiment information
    results["run_id"] = run_id

    results["backend"] = backend

    # Preserve GPU architecture information
    results.setdefault("compute_backend", backend)

    # Calculate simulation performance
    execution_time = results["execution_time_seconds"]

    steps_taken = results["steps_taken"]

    results["steps_per_second"] = (
        steps_taken / execution_time
        if execution_time > 0
        else None
    )

    return results


# --------------------------------------------------
# Print simulation results
# --------------------------------------------------

def print_run_results(results):

    steps_per_second = results["steps_per_second"]

    speed = (
        f"{steps_per_second:.2f}"
        if steps_per_second is not None
        else "N/A"
    )

    print(
        f"Backend: {results['backend'].upper()} | "
        f"Completed: {results['completed']} | "
        f"Steps: {results['steps_taken']} | "
        f"Food delivered: "
        f"{results['food_delivered']}/"
        f"{results['total_food']} | "
        f"Time: "
        f"{results['execution_time_seconds']:.2f}s | "
        f"Steps/sec: {speed}",
        flush=True
    )


# --------------------------------------------------
# Run experiments for one configuration
# --------------------------------------------------

def run_config_experiments(
    base_config,
    config_folder,
    num_runs,
    backend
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

    # Save computation backend
    save_json(
        config_folder / "backend.json",
        {
            "backend": backend,
            "simulation_file": (
                "main.py"
                if backend == "cpu"
                else "main_gpu.py"
            )
        }
    )

    # Initialize experiment results
    results = {
        "config_name": config_folder.name,

        "backend": backend,

        "runs_per_group": num_runs,

        "seeds": seeds,

        "status": "running",

        "completed_runs": 0,

        "total_runs": num_runs * 2,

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

    current_run = None

    current_group = None

    current_seed = None

    try:

        # Run both groups using identical seeds
        for i, seed in enumerate(seeds):

            run_id = i + 1

            current_run = run_id

            current_seed = seed

            # ------------------------------------------
            # Group 1: Swarm stagnation
            # ------------------------------------------

            current_group = "group1"

            print(
                f"[{backend.upper()}] "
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
                run_id,
                backend
            )

            results["group1"]["runs"].append(
                group1_results
            )

            results["completed_runs"] += 1

            save_json(metrics_path, results)

            print_run_results(group1_results)

            # ------------------------------------------
            # Group 2: Individual stagnation
            # ------------------------------------------

            current_group = "group2"

            print(
                f"[{backend.upper()}] "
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
                run_id,
                backend
            )

            results["group2"]["runs"].append(
                group2_results
            )

            results["completed_runs"] += 1

            save_json(metrics_path, results)

            print_run_results(group2_results)

        # Mark configuration as completed
        results["status"] = "completed"

        save_json(metrics_path, results)

    except KeyboardInterrupt:

        # Preserve results if manually stopped
        results["status"] = "interrupted"

        save_json(metrics_path, results)

        raise

    except Exception as error:

        # Preserve results from successful runs
        results["status"] = "failed"

        results["error"] = {
            "error_type": type(error).__name__,
            "message": str(error),
            "group": current_group,
            "run_id": current_run,
            "seed": current_seed
        }

        save_json(metrics_path, results)

        # Save a separate error log
        save_json(
            config_folder / "error.json",
            results["error"]
        )

        # Pass error to the main experiment runner
        raise

    return results


# --------------------------------------------------
# Run all experiments
# --------------------------------------------------

def run_experiments(
    config_directory=CONFIGS_PATH,
    num_runs=DEFAULT_RUNS,
    output_directory=EXPERIMENTS_PATH,
    default_path=DEFAULT_CONFIG_PATH,
    backend=DEFAULT_BACKEND
):

    # Validate number of runs
    if type(num_runs) is not int or num_runs <= 0:

        raise ValueError(
            "Number of runs must be a positive integer"
        )

    # Validate selected backend
    if backend not in ["cpu", "gpu", "both"]:

        raise ValueError(
            "Backend must be cpu, gpu, or both"
        )

    # Select computation backends
    if backend == "both":

        backends = ["cpu", "gpu"]

    else:

        backends = [backend]

    # Find all configuration files
    config_files = get_config_files(config_directory)

    # Create experiment output folder
    experiment_folder = create_experiment_folder(
        output_directory,
        backend
    )

    # Initialize experiment manifest
    manifest = {
        "experiment_id": experiment_folder.name,

        "backend": backend,

        "backends": backends,

        "config_directory": str(config_directory),

        "num_configs": len(config_files),

        "valid_configs": [],

        "runs_per_group": num_runs,

        "total_runs": (
            len(config_files)
            * num_runs
            * 2
            * len(backends)
        ),

        "scheduled_runs": 0,

        "groups": {
            "group1": "swarm",
            "group2": "individual"
        },

        "configs": [
            config_file.stem
            for config_file in config_files
        ],

        "completed_configs": [],

        "failed_configs": [],

        "completed_backends": [],

        "failed_backends": [],

        "status": "running"
    }

    manifest_path = experiment_folder / "manifest.json"

    save_json(manifest_path, manifest)

    print("=" * 60)

    print("Starting experiments")

    print(f"Backend: {backend.upper()}")

    print(f"Configurations: {len(config_files)}")

    print(f"Runs per group: {num_runs}")

    print(f"Requested simulations: {manifest['total_runs']}")

    print(f"Output: {experiment_folder}")

    print("=" * 60)

    try:

        # ------------------------------------------
        # Load and validate configurations
        # ------------------------------------------

        configs = {}

        for config_file in config_files:

            try:

                config = load_config(
                    config_file,
                    default_path
                )

                validate_experiment_config(config)

                configs[config_file.stem] = config

                manifest["valid_configs"].append(
                    config_file.stem
                )

            except Exception as error:

                # Record invalid configuration
                error_data = {
                    "config_name": config_file.stem,
                    "backend": backend,
                    "stage": "configuration_loading",
                    "error_type": type(error).__name__,
                    "error": str(error)
                }

                manifest["failed_configs"].append(
                    error_data
                )

                # Save separate error log
                error_folder = (
                    experiment_folder
                    / "invalid_configs"
                    / config_file.stem
                )

                error_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                save_json(
                    error_folder / "error.json",
                    error_data
                )

                print()

                print(
                    f"Invalid configuration: "
                    f"{config_file.name}"
                )

                print(f"Error: {error}")

                print(
                    "Skipping to the next configuration..."
                )

            save_json(manifest_path, manifest)

        # Calculate number of valid scheduled simulations
        manifest["scheduled_runs"] = (
            len(configs)
            * num_runs
            * 2
            * len(backends)
        )

        save_json(manifest_path, manifest)

        print()

        print(f"Valid configurations: {len(configs)}")

        print(
            f"Scheduled simulations: "
            f"{manifest['scheduled_runs']}"
        )

        # ------------------------------------------
        # Run selected backends
        # ------------------------------------------

        for selected_backend in backends:

            if not configs:
                break

            print()

            print("=" * 60)

            print(
                f"Running backend: "
                f"{selected_backend.upper()}"
            )

            print("=" * 60)

            # Create backend output directory
            backend_folder = (
                experiment_folder / selected_backend
            )

            backend_folder.mkdir(
                parents=True,
                exist_ok=False
            )

            backend_failed = False

            # --------------------------------------
            # Run each configuration
            # --------------------------------------

            for config_name, base_config in configs.items():

                print()

                print("=" * 60)

                print(
                    f"Running configuration: {config_name}"
                )

                print(
                    f"Backend: {selected_backend.upper()}"
                )

                print("=" * 60)

                config_folder = (
                    backend_folder / config_name
                )

                try:

                    run_config_experiments(
                        base_config,
                        config_folder,
                        num_runs,
                        selected_backend
                    )

                    # Record successful configuration
                    manifest["completed_configs"].append(
                        f"{selected_backend}/{config_name}"
                    )

                except Exception as error:

                    backend_failed = True

                    # Record failed configuration
                    error_data = {
                        "config_name": config_name,
                        "backend": selected_backend,
                        "stage": "simulation",
                        "error_type": type(error).__name__,
                        "error": str(error)
                    }

                    manifest["failed_configs"].append(
                        error_data
                    )

                    # Ensure error output exists
                    config_folder.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    # Preserve detailed run error if available
                    error_path = (
                        config_folder / "error.json"
                    )

                    if not error_path.exists():

                        save_json(
                            error_path,
                            error_data
                        )

                    print()

                    print("-" * 60)

                    print(
                        f"Configuration failed: "
                        f"{config_name}"
                    )

                    print(
                        f"Backend: "
                        f"{selected_backend.upper()}"
                    )

                    print(f"Error: {error}")

                    print(
                        "Skipping to the next configuration..."
                    )

                    print("-" * 60)

                # Save manifest regardless of success
                save_json(manifest_path, manifest)

            # Record backend status
            if backend_failed:

                manifest["failed_backends"].append(
                    selected_backend
                )

            else:

                manifest["completed_backends"].append(
                    selected_backend
                )

            save_json(manifest_path, manifest)

        # ------------------------------------------
        # Final experiment status
        # ------------------------------------------

        if not configs:

            manifest["status"] = "failed"

        elif (
            manifest["failed_configs"]
            and not manifest["completed_configs"]
        ):

            manifest["status"] = "failed"

        elif manifest["failed_configs"]:

            manifest["status"] = "completed_with_errors"

        else:

            manifest["status"] = "completed"

        save_json(manifest_path, manifest)

    except KeyboardInterrupt:

        # Preserve existing results if manually stopped
        manifest["status"] = "interrupted"

        save_json(manifest_path, manifest)

        print()

        print("Experiments interrupted")

        print(
            f"Partial results saved to: "
            f"{experiment_folder}"
        )

        raise

    except Exception as error:

        # Handle unexpected batch-level failures
        manifest["status"] = "failed"

        manifest["error"] = str(error)

        save_json(manifest_path, manifest)

        print()

        print(f"Experiment batch failed: {error}")

        print(
            f"Partial results saved to: "
            f"{experiment_folder}"
        )

        raise

    # ----------------------------------------------
    # Print final summary
    # ----------------------------------------------

    print()

    print("=" * 60)

    print("Experiment batch finished")

    print(f"Backend: {backend.upper()}")

    print(f"Status: {manifest['status']}")

    print(
        f"Successful configurations: "
        f"{len(manifest['completed_configs'])}"
    )

    print(
        f"Failed configurations: "
        f"{len(manifest['failed_configs'])}"
    )

    print(f"Results saved to: {experiment_folder}")

    print("=" * 60)

    return experiment_folder


# --------------------------------------------------
# Command-line arguments
# --------------------------------------------------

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
        default=DEFAULT_RUNS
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

    parser.add_argument(
        "--backend",
        type=str,
        choices=["cpu", "gpu", "both"],
        default=DEFAULT_BACKEND,
        help="Select CPU, GPU, or both computation backends"
    )

    args = parser.parse_args()

    run_experiments(
        config_directory=args.configs,
        num_runs=args.runs,
        output_directory=args.output,
        default_path=args.defaults,
        backend=args.backend
    )