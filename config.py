import json
from copy import deepcopy


def merge_config(defaults, config):

    result = deepcopy(defaults)

    for key, value in config.items():

        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = merge_config(result[key], value)

        else:
            result[key] = deepcopy(value)

    return result


def validate_config(config):

    required = {

        "simulation": {
            "seed": None,
            "map_path": None,
            "invert_map": None,
            "canvas_width": None,
            "canvas_height": None,
            "fps": None,
            "num_ants": None,
            "wall_color": None,
            "background_color": None,
            "max_steps": None,
            "stop_when_complete": None,
            "render": None
        },

        "pheromones": {
            "search": {
                "color": None,
                "evaporation_rate": None
            },
            "goal": {
                "color": None,
                "evaporation_rate": None
            }
        },

        "ant": {
            "size": None,
            "speed": None,
            "randomness": None,
            "look_ahead_distance": None,
            "search_color": None,
            "return_color": None,
            "stagnated_color": None,
            "initial_direction": None,
            "pheromone_size": None,

            "sensor": {
                "distance": None,
                "angle": None,
                "size": None,
                "nudge": None
            }
        },

        "stagnation": {
            "type": None,
            "exploration_randomness": None,
            "exploration_nudge": None,
            "recovery_duration": None,
            "swarm_threshold": None,

            "detection": {
                "progress_timeout": None,
                "goal_fixation": None,

                "spatial": {
                    "enabled": None,
                    "anchor_interval": None,
                    "anchor_radius": None
                }
            }
        },

        "nest": {
            "x": None,
            "y": None,
            "size": None,
            "color": None,
            "counter": None,

            "font": {
                "name": None,
                "size": None,
                "bold": None,
                "color": None
            }
        },

        "goals": None
    }

    def check_required(data, schema, path=""):

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected configuration object: {path}"
            )

        for key, value in schema.items():

            current_path = f"{path}.{key}" if path else key

            if key not in data:
                raise ValueError(
                    f"Missing required configuration: {current_path}"
                )

            if isinstance(value, dict):
                check_required(
                    data[key],
                    value,
                    current_path
                )

    # Validate general configuration
    check_required(config, required)

    # Validate stagnation configuration
    validate_stagnation(config["stagnation"])

    # Required properties for each individual goal
    required_goal = {
        "id": None,
        "x": None,
        "y": None,
        "size": None,
        "color": None,
        "counter": None,
        "attraction_rings": None,

        "font": {
            "name": None,
            "size": None,
            "bold": None,
            "color": None
        }
    }

    if not isinstance(config["goals"], list):
        raise ValueError("goals must be a list")

    # Validate each goal
    for i, goal in enumerate(config["goals"]):

        check_required(
            goal,
            required_goal,
            f"goals[{i}]"
        )

        if not isinstance(goal["attraction_rings"], list):
            raise ValueError(
                f"goals[{i}].attraction_rings must be a list"
            )

        # Validate each attraction ring
        for j, ring in enumerate(goal["attraction_rings"]):

            check_required(
                ring,
                {
                    "radius_offset": None,
                    "strength": None
                },
                f"goals[{i}].attraction_rings[{j}]"
            )


def validate_stagnation(stagnation):

    detection = stagnation["detection"]
    spatial = detection["spatial"]

    # Validate stagnation type
    if stagnation["type"] not in [
        "individual",
        "swarm",
        "none"
    ]:
        raise ValueError(
            "Invalid stagnation type. "
            "Expected individual, swarm, or none."
        )

    # Validate recovery duration
    duration = stagnation["recovery_duration"]

    if type(duration) is not int or duration <= 0:
        raise ValueError(
            "recovery_duration must be a positive integer"
        )

    # Validate swarm threshold
    threshold = stagnation["swarm_threshold"]

    if (
        type(threshold) not in (int, float)
        or not 0 < threshold <= 1
    ):
        raise ValueError(
            "swarm_threshold must be greater than 0 "
            "and less than or equal to 1"
        )

    # Validate progress timeout
    timeout = detection["progress_timeout"]

    if timeout is not None:

        if type(timeout) is not int or timeout <= 0:
            raise ValueError(
                "progress_timeout must be a positive "
                "integer or null"
            )

    # Validate goal fixation
    if type(detection["goal_fixation"]) is not bool:
        raise ValueError(
            "goal_fixation must be a boolean"
        )

    # Validate spatial stagnation
    if type(spatial["enabled"]) is not bool:
        raise ValueError(
            "spatial.enabled must be a boolean"
        )

    # Validate anchor interval
    interval = spatial["anchor_interval"]

    if type(interval) is not int or interval <= 0:
        raise ValueError(
            "anchor_interval must be a positive integer"
        )

    # Validate anchor radius
    radius = spatial["anchor_radius"]

    if (
        type(radius) not in (int, float)
        or not 0 < radius < float("inf")
    ):
        raise ValueError(
            "anchor_radius must be a finite positive number"
        )


def load_config(path="configs/config1.json", default_path="configs/default.json"):

    # Load default configuration
    with open(default_path, "r", encoding="utf-8") as file:
        defaults = json.load(file)

    # Load user configuration
    with open(path, "r", encoding="utf-8") as file:
        config = json.load(file)

    if not isinstance(defaults, dict) or not isinstance(config, dict):
        raise ValueError(
            "Configuration files must contain JSON objects"
        )

    # Extract individual goal defaults
    goal_defaults = defaults.pop("goal", {})

    # Merge default and user configuration
    config = merge_config(defaults, config)

    # Apply defaults to individual goals
    if "goals" in config:

        if not isinstance(config["goals"], list):
            raise ValueError("goals must be a list")

        for i, goal in enumerate(config["goals"]):

            if not isinstance(goal, dict):
                raise ValueError(
                    f"goals[{i}] must be an object"
                )

            config["goals"][i] = merge_config(
                goal_defaults,
                goal
            )

    # Validate final configuration
    validate_config(config)

    return config