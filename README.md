# Individual vs. Swarm-Level Stagnation Detection in Ant Colony Exploration

## COMP 3106 – Artificial Intelligence Final Project

## 1. Project Overview

This project investigates the effectiveness of individual-level and swarm-level stagnation detection in an ant colony simulation. The simulation is inspired by Ant Colony Optimization (ACO), where agents explore an unknown environment and communicate indirectly through pheromone trails.

The objective of the ants is to collect food from multiple goal locations and return it to their nest. Ants use local pheromone sensors to navigate the environment while avoiding walls.

One of the main challenges is stagnation, where ants stop making meaningful progress due to misleading pheromone trails, depleted food sources, or limited spatial exploration.

We compare two approaches to stagnation recovery:

- **Swarm-Level Recovery:** When a specified proportion of the colony is stagnating, the entire swarm switches to a more exploratory movement strategy.
- **Individual-Level Recovery:** When an individual ant is stagnating, only that ant switches to a more exploratory movement strategy.

The project includes a CPU implementation and a parallel GPU implementation. Both implementations support configurable environments, stagnation detection mechanisms, simulation visualization, automated experiments, and collection of performance metrics.

---

## 2. Requirements

The project was developed using:

- Python 3.13.0
- Pygame 2.6.1
- Taichi 1.7.4
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook

Pygame is used for visualization and the original CPU implementation. Taichi is used for parallel computation in the GPU implementation.

Pandas, Matplotlib, Seaborn, and Jupyter Notebook are used for analyzing experimental results.

### Installing Dependencies

From the root directory of the repository, run:

```bash
python -m pip install pygame numpy taichi pandas matplotlib seaborn
```

or use:

```bash
python -m pip install -r requirements.txt
```

Depending on the operating system, `python3` may need to be used instead of `python`.

### Virtual Environment (Optional)

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate the virtual environment on macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies after activating the virtual environment.

---

## 3. Project Structure

```text
comp3106finalproject/
│
├── README.md
├── main.py
├── main_gpu.py
├── gpu_engine.py
├── ant.py
├── goal.py
├── nest.py
├── config.py
├── run_experiments.py
│
├── configs/
│   ├── default.json
│   └── Custom configuration files
│
├── maps/
│   └── Environment images
│
└── experiments/
    └── Experimental results
```

### Source Files

| File | Description |
| --- | --- |
| `main.py` | Runs the original CPU implementation and handles visualization, simulation updates, and statistics. |
| `main_gpu.py` | Runs the GPU implementation and handles configuration loading, environment preparation, visualization, and statistics. |
| `gpu_engine.py` | Contains the parallel GPU implementation of ant movement, sensing, pheromone updates, food collection, and stagnation recovery. |
| `ant.py` | Contains the CPU implementation of individual ant behaviour. |
| `goal.py` | Defines food sources, their counters, and attraction rings. |
| `nest.py` | Defines the nest and its food delivery counter. |
| `config.py` | Loads, merges, and validates simulation configurations. |
| `run_experiments.py` | Automatically runs experiments across configurations, seeds, and stagnation recovery methods. |
| `configs/` | Contains default and custom simulation configurations. |
| `maps/` | Contains images representing the simulation environments. |
| `experiments/` | Contains generated experiment configurations, statistics, and error logs. |

The project also includes a Jupyter Notebook for loading experimental results, calculating statistics, and generating comparison graphs.

---

## 4. Running the Simulation

All commands should be executed from the root directory of the repository.

### CPU Implementation

```bash
python main.py
```

This runs the original Python and Pygame implementation.

### GPU Implementation

```bash
python main_gpu.py
```

This runs the Taichi implementation, where simulation calculations are performed in parallel on the GPU.

Pygame is responsible for displaying the simulation after the GPU calculations have been completed.

### Selecting a Configuration

In either `main.py` or `main_gpu.py`, locate the following variable:

```python
MAIN_CONFIG_PATH = "configs/config_maze.json"
```

Change the path to the configuration file that you want to run.

For example:

```python
MAIN_CONFIG_PATH = "configs/config_blank.json"
```

The selected configuration is merged with the default configuration before the simulation starts.

---

## 5. GPU Configuration

The GPU implementation uses Taichi, which supports multiple computation backends.

Before running the GPU implementation, locate the following variable in `main_gpu.py`:

```python
GPU_BACKEND = ti.vulkan
```

Change this variable based on the hardware available on your computer.

| Hardware | Taichi Backend | Configuration |
| --- | --- | --- |
| NVIDIA GPU | CUDA | `GPU_BACKEND = ti.cuda` |
| AMD GPU | Vulkan | `GPU_BACKEND = ti.vulkan` |
| Intel GPU | Vulkan | `GPU_BACKEND = ti.vulkan` |
| Apple Silicon (M1, M2, M3, M4, etc.) | Metal | `GPU_BACKEND = ti.metal` |
| CPU | Taichi CPU | `GPU_BACKEND = ti.cpu` |

### NVIDIA GPU

```python
GPU_BACKEND = ti.cuda
```

### AMD or Intel GPU

```python
GPU_BACKEND = ti.vulkan
```

### Apple Silicon Mac

```python
GPU_BACKEND = ti.metal
```

### Taichi CPU

```python
GPU_BACKEND = ti.cpu
```

This executes the Taichi implementation using native CPU parallelism. It is different from the original CPU implementation in `main.py`.

### GPU Initialization

The computation backend is initialized using:

```python
ti.init(
    arch=GPU_BACKEND,
    random_seed=seed,
    default_fp=ti.f32,
    enable_fallback=False
)
```

Automatic CPU fallback is disabled to prevent the GPU implementation from silently running on the CPU when a GPU backend is unavailable.

Compatible hardware and graphics drivers are required.

When the simulation starts, Taichi prints the selected architecture to the terminal.

For example:

```text
[Taichi] Starting on arch=vulkan
```

Other possible architectures include `cuda`, `metal`, and `x64`.

If the selected GPU backend is unavailable, select another supported backend or use the original CPU implementation.

For experiments recorded as GPU experiments, ensure that an actual GPU backend is selected.

---

## 6. Configuration Files

The simulation is controlled using JSON configuration files located in the `configs/` directory.

### Default Configuration

The file:

```text
configs/default.json
```

contains the default simulation parameters.

These parameters include:

- Simulation settings
- Ant properties
- Pheromone properties
- Sensor properties
- Stagnation recovery settings
- Stagnation detection settings
- Nest properties
- Default goal properties

### Custom Configurations

Custom configuration files only need to specify properties that differ from the default configuration.

The configuration loader recursively merges custom configurations with the default configuration.

For example:

```json
{
    "simulation": {
        "seed": 120,
        "map_path": "maps/blank.png",
        "num_ants": 25,
        "max_steps": 100000,
        "render": true
    },
    "stagnation": {
        "type": "individual"
    }
}
```

All unspecified properties inherit their values from `default.json`.

Nested dictionaries are merged recursively. Lists, such as the list of goals, are replaced rather than merged.

Default goal properties are applied to individual goals, allowing common properties such as size, colour, attraction rings, and font settings to be reused.

### Loading a Configuration Manually

Configurations can also be loaded directly using:

```python
from config import load_config

config = load_config(
    "configs/config_maze.json",
    "configs/default.json"
)
```

The returned configuration is a Python dictionary that can be passed into either simulation implementation.

For the CPU implementation:

```python
from main import run_config

results = run_config(config)
```

For the GPU implementation:

```python
from main_gpu import run_config

results = run_config(config)
```

Both implementations return a dictionary containing the simulation results.

---

## 7. Configuration Parameters

### 7.1 Simulation Settings

These parameters are located under the `simulation` section.

| Parameter | Description |
| --- | --- |
| `seed` | Seed used to initialize the simulation's random-number generator. |
| `map_path` | Path to the image representing the environment. |
| `invert_map` | Determines whether the colours of the map image should be inverted. |
| `canvas_width` | Width of the simulation environment in pixels. |
| `canvas_height` | Height of the simulation environment in pixels. |
| `fps` | Initial rendering frame rate. |
| `num_ants` | Number of ants in the simulation. |
| `wall_color` | RGB colour used to identify walls. |
| `background_color` | Configured background colour of the simulation. |
| `max_steps` | Maximum number of simulation steps before termination. |
| `stop_when_complete` | Determines whether the simulation stops when all food has been delivered. |
| `render` | Determines whether the simulation is displayed using Pygame. |

Each simulation step updates every ant once. Therefore, a simulation with 25 ants and a maximum of 100,000 steps allows up to 2,500,000 individual ant updates.

An ant update counts as a step even if the ant encounters a wall and does not change its position.

Setting `render` to `false` allows the simulation to run without displaying the environment, which reduces rendering overhead during experiments.

Map image dimensions should match the configured canvas dimensions for consistent behaviour across implementations.

### 7.2 Pheromone Settings

These parameters are located under the `pheromones` section.

There are two types of pheromones:

- `search`: Pheromones deposited by ants searching for food.
- `goal`: Pheromones deposited by ants returning food to the nest.

Both pheromone types have the following properties:

| Parameter | Description |
| --- | --- |
| `color` | RGB colour representing the pheromone. |
| `evaporation_rate` | Number of simulation steps between pheromone intensity reductions. |

For example:

```json
{
    "pheromones": {
        "search": {
            "color": [0, 0, 255],
            "evaporation_rate": 10
        },
        "goal": {
            "color": [0, 255, 0],
            "evaporation_rate": 10
        }
    }
}
```

Pheromone intensity decreases by one unit whenever the configured evaporation interval is reached.

A larger `evaporation_rate` results in slower evaporation, while a smaller value results in faster evaporation.

The nest and goals act as permanent pheromone sources. Goals continue emitting pheromones even after their food counters reach zero.

This behaviour is intentional and allows us to investigate how ants respond to misleading pheromone trails.

The GPU implementation stores pheromone intensities using scalar fields rather than full RGB surfaces. The configured colours are applied during visualization.

### 7.3 Ant Settings

These parameters are located under the `ant` section.

| Parameter | Description |
| --- | --- |
| `size` | Visual radius of an ant in pixels. |
| `speed` | Distance an ant attempts to move during each simulation step. |
| `randomness` | Maximum random rotation applied during normal movement, in degrees. |
| `look_ahead_distance` | Additional distance used to detect upcoming walls. |
| `search_color` | Colour of an ant searching for food. |
| `return_color` | Colour of an ant returning food to the nest. |
| `stagnated_color` | Colour of an ant undergoing stagnation recovery. |
| `initial_direction` | Initial direction vector where supported by the implementation. |
| `pheromone_size` | Radius of the pheromone deposit produced by an ant. |

The GPU implementation generates seeded random initial directions for the ants rather than using a single fixed starting direction.

### 7.4 Sensor Settings

These parameters are located under `ant.sensor`.

Each ant has three pheromone sensors:

- Left sensor
- Front sensor
- Right sensor

The sensors calculate the average pheromone intensity within their respective square regions.

| Parameter | Description |
| --- | --- |
| `distance` | Distance between the ant and the centre of each sensor. |
| `angle` | Angular offset of the left and right sensors from the current movement direction. |
| `size` | Half-width of the square sensor region. |
| `nudge` | Rotation applied towards the strongest side sensor, in degrees. |

For example:

```json
{
    "ant": {
        "sensor": {
            "distance": 10,
            "angle": 45,
            "size": 5,
            "nudge": 20
        }
    }
}
```

A sensor size of 5 produces an 11-by-11 pixel sensing region because the centre pixel and five pixels on either side are included.

An ant turns towards the left or right sensor only when that sensor has a strictly greater pheromone intensity than both other sensors.

If the front sensor is strongest, or if there is a tie, no additional pheromone-based rotation is applied.

### 7.5 Stagnation Recovery Settings

These parameters are located under the `stagnation` section.

| Parameter | Description |
| --- | --- |
| `type` | Stagnation recovery method: `individual`, `swarm`, or `none`. |
| `exploration_randomness` | Maximum random rotation applied during stagnation recovery. |
| `exploration_nudge` | Pheromone-based rotation applied during stagnation recovery. |
| `recovery_duration` | Number of simulation steps spent in recovery mode. |
| `swarm_threshold` | Proportion of ants that must satisfy stagnation conditions before the entire swarm enters recovery mode. |

The available stagnation recovery methods are:

| Type | Description |
| --- | --- |
| `individual` | Only the affected ant enters recovery mode. |
| `swarm` | The entire colony enters recovery mode once the swarm threshold is reached. |
| `none` | Stagnation recovery is disabled. |

For example:

```json
{
    "stagnation": {
        "type": "individual",
        "exploration_randomness": 45,
        "exploration_nudge": 2,
        "recovery_duration": 200,
        "swarm_threshold": 0.6
    }
}
```

A swarm threshold of `0.6` means that at least 60% of the ants must satisfy stagnation conditions before swarm-level recovery is activated.

Recovery behaviour uses separately configurable randomness and pheromone attraction values. This allows ants to explore alternative areas rather than continuing to follow potentially misleading pheromone trails.

### 7.6 Stagnation Detection Settings

These parameters are located under `stagnation.detection`.

The simulation supports three stagnation detection mechanisms:

1. Progress timeout
2. Goal fixation
3. Spatial stagnation

| Parameter | Description |
| --- | --- |
| `progress_timeout` | Number of steps without successful food collection or delivery required to detect stagnation. Set to `null` to disable this mechanism. |
| `goal_fixation` | Enables stagnation detection when an ant encounters a depleted goal. |
| `spatial.enabled` | Enables spatial stagnation detection. |
| `spatial.anchor_interval` | Number of steps in a spatial observation window. |
| `spatial.anchor_radius` | Minimum distance an ant must reach from its anchor position during the observation window. |

For example:

```json
{
    "stagnation": {
        "detection": {
            "progress_timeout": 2000,
            "goal_fixation": true,
            "spatial": {
                "enabled": true,
                "anchor_interval": 200,
                "anchor_radius": 40
            }
        }
    }
}
```

#### Progress Timeout

An ant maintains a counter representing the number of steps since its last successful food collection or delivery.

If this counter reaches the configured timeout, the ant satisfies the stagnation condition.

#### Goal Fixation

If an ant encounters a goal that no longer contains food, it may satisfy the stagnation condition.

This allows the simulation to identify ants that continue following misleading pheromone trails leading to depleted food sources.

#### Spatial Stagnation

An ant maintains an anchor position and tracks its maximum distance from that position during a specified observation window.

If the ant fails to reach the configured anchor radius within the observation window, spatial stagnation is detected.

These detection mechanisms can be enabled or disabled independently.

### 7.7 Nest Settings

These parameters are located under the `nest` section.

| Parameter | Description |
| --- | --- |
| `x` | Horizontal position of the nest. |
| `y` | Vertical position of the nest. |
| `size` | Radius of the nest in pixels. |
| `color` | RGB colour of the nest. |
| `counter` | Initial value of the nest's food counter. |
| `font.name` | Font used to display the food counter. |
| `font.size` | Size of the counter text. |
| `font.bold` | Determines whether the counter text is bold. |
| `font.color` | RGB colour of the counter text. |

All ants initially spawn at the nest.

When an ant successfully returns food, the nest counter is incremented and the ant switches back to searching behaviour.

### 7.8 Goal Settings

The `goal` section defines default goal properties, while the `goals` section contains the individual goals placed in the environment.

| Parameter | Description |
| --- | --- |
| `id` | Unique identifier of the goal. |
| `x` | Horizontal position of the goal. |
| `y` | Vertical position of the goal. |
| `size` | Radius of the goal in pixels. |
| `color` | RGB colour of the goal. |
| `counter` | Initial amount of food available at the goal. |
| `attraction_rings` | Additional pheromone attraction regions surrounding the goal. |
| `font.name` | Font used to display the food counter. |
| `font.size` | Size of the counter text. |
| `font.bold` | Determines whether the counter text is bold. |
| `font.color` | RGB colour of the counter text. |

For example:

```json
{
    "goals": [
        {
            "id": "goal1",
            "x": 100,
            "y": 100,
            "counter": 100
        },
        {
            "id": "goal2",
            "x": 700,
            "y": 500,
            "counter": 100
        }
    ]
}
```

Each goal must have a unique ID. Duplicate IDs are not supported because they can cause individual goal statistics to overwrite one another.

When a searching ant successfully reaches a goal containing food, the goal counter decreases by one and the ant switches to returning behaviour.

### 7.9 Goal Attraction Rings

Goal attraction rings create regions of pheromone attraction around food sources.

Each ring has the following properties:

| Parameter | Description |
| --- | --- |
| `radius_offset` | Additional radius beyond the goal's normal radius. |
| `strength` | Strength of the attraction ring, on a scale from 0 to 255. |

For example:

```json
{
    "goal": {
        "attraction_rings": [
            {
                "radius_offset": 30,
                "strength": 20
            },
            {
                "radius_offset": 20,
                "strength": 50
            }
        ]
    }
}
```

This creates weaker pheromone attraction further away from the goal and stronger attraction closer to the goal.

---

## 8. Creating Custom Maps

Environment images are stored in the `maps/` directory.

The simulation identifies walls using the configured `wall_color`.

With the default colour scheme:

- White pixels represent walls.
- Black pixels represent traversable areas.

If the original map uses the opposite colour scheme, enable `invert_map` in the configuration.

To create a custom environment:

1. Create an image representing the desired environment.
2. Save the image in the `maps/` directory.
3. Create a new JSON configuration in the `configs/` directory.
4. Set the `map_path` to the new image.
5. Set the canvas dimensions to match the image.
6. Specify the nest and goal positions.
7. Select the configuration in `main.py` or `main_gpu.py`.

Ensure that the nest and goals are positioned within traversable areas of the environment and that all goals have unique IDs.

---

## 9. Simulation Visualization

The simulation uses different colours to represent the environment and the current state of each ant.

The default colours are:

| Colour | Meaning |
| --- | --- |
| Red | Ant searching for food |
| Orange | Ant returning food to the nest |
| Yellow | Ant undergoing stagnation recovery |
| Blue | Search pheromones |
| Green | Goal pheromones |
| Magenta | Nest |
| Green circle | Food source |
| White | Wall |
| Black | Traversable background |

These colours can be modified through the configuration files.

### Simulation Controls

| Control | Description |
| --- | --- |
| Pause button | Pauses or resumes the simulation. |
| Spacebar | Toggles between paused and running states. |
| Speed slider | Adjusts the target rendering frame rate. |
| Step counter | Displays the current simulation step. |
| Close window | Terminates the current simulation. |

When paused, the simulation does not advance its step counter.

The GPU implementation can perform multiple simulation steps before rendering a frame. This reduces the overhead associated with transferring data from the GPU and drawing the environment.

The number of simulation steps per rendered frame can be changed in `main_gpu.py`:

```python
STEPS_PER_FRAME = 10
```

Changing this value affects rendering frequency but does not change the configured maximum number of simulation steps.

---

## 10. Running Experiments

The `run_experiments.py` file automates the process of comparing the two stagnation recovery methods.

The experiment runner loads each custom configuration from the configuration directory and runs both experimental groups.

### Experimental Groups

| Group | Stagnation Recovery Method |
| --- | --- |
| Group 1 | Swarm-level stagnation recovery |
| Group 2 | Individual-level stagnation recovery |

Both groups use the same environment, simulation parameters, starting food quantities, step limits, and sequence of random seeds.

Rendering is disabled automatically during experiments.

The experiment runner also enables early termination when all food has been successfully delivered to the nest.

### Running CPU Experiments

```bash
python run_experiments.py --backend cpu --runs 10
```

### Running GPU Experiments

```bash
python run_experiments.py --backend gpu --runs 10
```

### Running Both Implementations

```bash
python run_experiments.py --backend both --runs 10
```

The `both` option runs the CPU and GPU experiments separately. It does not run both implementations simultaneously.

This option is primarily useful for comparing computational performance.

### Running a Quick Test

```bash
python run_experiments.py --backend gpu --runs 1
```

This runs each experimental group once per configuration.

### Command-Line Arguments

| Argument | Description |
| --- | --- |
| `--backend` | Selects `cpu`, `gpu`, or `both`. |
| `--runs` | Number of simulation runs per group per configuration. |
| `--configs` | Directory containing the configuration files. |
| `--output` | Directory where experimental results are saved. |
| `--defaults` | Path to the default configuration file. |

For example:

```bash
python run_experiments.py --backend gpu --runs 30 --configs configs --output experiments --defaults configs/default.json
```

The current default settings are:

- Backend: GPU
- Runs per group: 1
- Configuration directory: `configs/`
- Output directory: `experiments/`
- Default configuration: `configs/default.json`

The `default.json` file is used to provide default parameters and is not treated as an individual experimental configuration.

### Number of Experimental Runs

The total number of requested simulations is calculated as:

```text
Total Runs = Number of Configurations
             × Runs per Group
             × Number of Groups
             × Number of Backends
```

For example, running 10 simulations per group across five configurations using only the GPU results in:

```text
5 × 10 × 2 × 1 = 100 simulations
```

### Random Seeds

The experiment runner generates consecutive seeds starting from the seed specified in the selected configuration.

For example, if the starting seed is 120 and there are five runs per group, the following seeds are used:

| Run | Group 1 Seed | Group 2 Seed |
| --- | --- | --- |
| 1 | 120 | 120 |
| 2 | 121 | 121 |
| 3 | 122 | 122 |
| 4 | 123 | 123 |
| 5 | 124 | 124 |

Using matching seeds across both experimental groups helps maintain comparable starting conditions.

### Error Handling

Invalid configurations are skipped rather than terminating the entire experiment batch.

If an error occurs during a configuration's simulations, the affected configuration is marked as failed and the experiment runner continues with the next configuration.

Previously completed simulation results are preserved.

Errors are recorded in the experiment manifest and separate error files.

Pressing `Ctrl+C` intentionally terminates the experiment batch while preserving previously saved results.

---

## 11. Experimental Output

Experimental results are saved in the `experiments/` directory.

Each experiment creates a new timestamped directory with the selected backend included in its name.

For example:

```text
experiments/
└── 2026-12-09_13-21-00_583248_gpu/
    ├── manifest.json
    │
    └── gpu/
        ├── config_blank/
        │   ├── base_config.json
        │   ├── group1_config.json
        │   ├── group2_config.json
        │   ├── backend.json
        │   └── metrics.json
        │
        └── config_maze/
            ├── base_config.json
            ├── group1_config.json
            ├── group2_config.json
            ├── backend.json
            └── metrics.json
```

### Output Files

| File | Description |
| --- | --- |
| `manifest.json` | Contains information about the entire experiment batch, including the backend, configurations, requested runs, completed configurations, failed configurations, and experiment status. |
| `base_config.json` | Contains the fully merged configuration used as the basis for the experiments. |
| `group1_config.json` | Contains the configuration template used for swarm-level recovery. |
| `group2_config.json` | Contains the configuration template used for individual-level recovery. |
| `backend.json` | Identifies the selected computation backend and simulation implementation. |
| `metrics.json` | Contains the results of individual simulation runs for both experimental groups. |
| `error.json` | Contains information about an error if a configuration fails. |

The group configuration files contain the starting seed. The seed is updated for each individual run, and the actual seed used is recorded in its metrics.

The metrics file is updated after each completed simulation. Therefore, completed simulation results remain available even if the experiment batch is interrupted.

---

## 12. Performance Metrics

Each simulation records the following metrics.

### Simulation Information

| Metric | Description |
| --- | --- |
| `run_id` | Identifier of the simulation run. |
| `seed` | Random seed used for the simulation. |
| `map_path` | Environment image used by the simulation. |
| `stagnation_type` | Stagnation recovery method used. |
| `num_ants` | Number of ants in the simulation. |
| `backend` | CPU or GPU implementation selected by the experiment runner. |
| `compute_backend` | Specific computation backend used, where reported. |

### Completion Metrics

| Metric | Description |
| --- | --- |
| `completed` | Whether all food was successfully delivered to the nest. |
| `termination_reason` | Reason the simulation ended. |
| `steps_taken` | Total number of simulation steps performed. |
| `completion_step` | Simulation step at which all food was delivered, or `null` if incomplete. |
| `max_steps` | Maximum number of simulation steps allowed. |
| `completion_percentage` | Percentage of the total food successfully delivered. |

The completion percentage is calculated as:

```text
Completion Percentage = (Food Delivered / Total Food) × 100
```

If the environment contains no food, completion percentage is defined as 100%.

### Food Metrics

| Metric | Description |
| --- | --- |
| `total_food` | Initial amount of food available across all goals. |
| `food_delivered` | Amount of food successfully returned to the nest. |
| `food_remaining` | Amount of food remaining across all goals. |
| `food_in_transit` | Amount of food currently being carried by ants. |

Food is expected to satisfy the following conservation relationship:

```text
Total Food = Food Delivered + Food Remaining + Food in Transit
```

The GPU implementation checks this relationship when extracting experimental results.

### Stagnation Metrics

| Metric | Description |
| --- | --- |
| `stagnation_events` | Number of times stagnation recovery was activated. |
| `exploratory_ant_steps` | Total individual ant updates performed while in recovery mode. |
| `exploration_percentage` | Percentage of all individual ant updates performed while in recovery mode. |
| `depleted_goal_contacts` | Number of encounters with goals that no longer contain food. |

Exploration percentage is calculated as:

```text
Exploration Percentage =
    (Exploratory Ant Steps / (Steps Taken × Number of Ants)) × 100
```

Note that a single swarm-level stagnation event activates recovery for the entire colony, whereas a single individual-level stagnation event activates recovery for only one ant.

Therefore, the raw number of stagnation events should not be directly interpreted as the total amount of recovery behaviour. Exploration percentage provides a more comparable measurement across the two approaches.

Depleted goal contacts count contact events rather than the number of unique ants that encounter depleted goals.

### Goal Metrics

The `goal_results` dictionary contains individual statistics for each goal.

| Metric | Description |
| --- | --- |
| `initial_food` | Initial amount of food available at the goal. |
| `food_collected` | Amount of food removed from the goal. |
| `food_remaining` | Amount of food remaining at the goal. |
| `depletion_step` | Simulation step at which the goal became depleted, or `null` if not depleted. |

Food collected from a goal is not necessarily food delivered to the nest, since some food may still be in transit.

### Computational Performance Metrics

| Metric | Description |
| --- | --- |
| `execution_time_seconds` | Measured simulation execution time in seconds. |
| `steps_per_second` | Number of simulation steps performed per second. |

Steps per second is calculated as:

```text
Steps per Second = Steps Taken / Execution Time
```

Execution time measures computational performance, while completion step measures the effectiveness of the stagnation recovery strategy.

GPU kernel compilation, hardware differences, and rendering settings may affect execution time.

---

## 13. Analyzing Experimental Results

Experimental results can be analyzed using the provided Jupyter Notebook.

To launch Jupyter Notebook, run:

```bash
jupyter notebook
```

Open the analysis notebook and change the experiment path to the directory containing the results that you want to analyze.

For example:

```python
exp_path = "experiments/2026-12-09_13-21-00_583248_gpu"
```

The notebook loads the individual simulation runs from the generated `metrics.json` files.

Pandas is used to organize the results into a DataFrame, while Matplotlib and Seaborn are used to generate graphs.

The experimental results can be analyzed using metrics such as:

- Food delivered
- Completion percentage
- Successful completion count
- Steps required for successful completion
- Stagnation recovery events
- Exploration percentage
- Depleted goal contacts
- Food delivery efficiency
- Computational execution time

The analysis can compare the two stagnation recovery methods across all configurations or within individual configurations.

For a fair comparison of stagnation recovery methods, results should be compared within the same computation backend.

CPU and GPU execution may produce different trajectories because of differences in random-number generation, floating-point calculations, and the order of ant updates.

---

## 14. GPU Implementation

The GPU implementation uses Taichi to perform parallel simulation calculations.

Instead of representing ants as individual Python objects, the GPU implementation stores their properties in Taichi fields.

These fields include:

- Ant positions
- Ant movement directions
- Food-carrying states
- Stagnation states
- Progress counters
- Recovery counters
- Spatial anchor positions
- Individual random-number generator states

The pheromone maps, wall map, food counters, and simulation statistics are also stored in Taichi fields.

Each simulation step consists of the following stages:

1. Update pheromone evaporation and permanent pheromone sources.
2. Calculate the movement of all ants in parallel.
3. Process food collection and delivery.
4. Update individual progress and stagnation detection.
5. Update swarm-level recovery when enabled.
6. Deposit pheromones.
7. Update completion statistics.

Separate computation stages ensure that all ants complete their sensing and movement calculations before new pheromone deposits are applied.

Atomic operations are used when multiple ants access shared resources.

These operations include:

- Atomic subtraction when collecting food.
- Atomic addition when delivering food or restoring an unsuccessful food collection attempt.
- Atomic maximum when depositing pheromones.
- Atomic addition when updating shared statistics.

Rendering is performed separately on the CPU using Pygame.

This separation allows simulation calculations to remain on the GPU without requiring visualization during automated experiments.

---

## 15. Random-Number Generation and Reproducibility

During development, we identified an issue with Taichi's built-in random-number generator when using the Vulkan backend.

Different values passed through the `random_seed` parameter produced identical random-number sequences in our tested Vulkan environment. The same behaviour was not observed when testing Taichi's CPU backend.

To address this issue, the GPU implementation uses a custom Xorshift32 pseudorandom-number generator.

Each ant maintains its own random state initialized using the simulation seed and the ant's index.

This random-number generator is used for:

- Initial ant directions.
- Random rotation during movement.
- Random rotation after wall collisions.

All random-number generation is performed directly within the GPU implementation.

Although fixed seeds provide control over the initial random states, complete GPU simulation reproducibility is not guaranteed because simultaneous food collection can depend on GPU scheduling.

---

## 16. Known Limitations

- The original CPU implementation and GPU implementation may produce different simulation trajectories even when using the same configuration and seed.
- GPU execution processes ant movement in parallel before depositing new pheromones, while the original sequential CPU implementation can update pheromones between individual ant updates.
- The order of simultaneous food collection on the GPU is not guaranteed.
- GPU compatibility and computational performance depend on the available hardware and graphics drivers.
- GPU acceleration may not always provide a performance improvement for simulations containing a small number of ants.
- The initial compilation of GPU kernels may increase measured execution time.
- The simulation records aggregate statistics and selected event steps, rather than storing the complete movement history of every ant.
- Experiment error handling can recover from ordinary Python exceptions but may not recover from GPU driver failures or process-level crashes.

These limitations should be considered when interpreting the experimental results.

---

## 17. Contributors

This project was developed as part of COMP 3106 – Artificial Intelligence at Carleton University.

All group members contributed to the design, implementation, testing, experimental analysis, and documentation of the project.