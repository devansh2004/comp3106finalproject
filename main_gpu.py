import pygame
import numpy as np
import taichi as ti
import time
import json

from goal import Goal
from nest import Nest
from config import load_config
from main import SimulationControls, invert_map
from gpu_engine import GPUEngine


MAIN_CONFIG_PATH = "configs/config_blank.json"

DEFAULT_CONFIG_PATH = "configs/default.json"

STEPS_PER_FRAME = 10

HEADLESS_BATCH_SIZE = 100

GPU_BACKEND = ti.vulkan


# --------------------------------------------------
# Prepare environment maps
# --------------------------------------------------

def prepare_maps(config, goals, nest):

    simulation = config["simulation"]
    pheromones = config["pheromones"]

    width = simulation["canvas_width"]
    height = simulation["canvas_height"]

    wall_color = simulation["wall_color"]

    # Load map image
    map_image = pygame.image.load(
        simulation["map_path"]
    )

    # Convert to RGB surface
    map_surface = pygame.Surface(map_image.get_size())

    map_surface.blit(map_image, (0, 0))

    map_image = map_surface

    # Match configured dimensions
    if map_image.get_size() != (width, height):

        map_image = pygame.transform.scale(
            map_image,
            (width, height)
        )

    if simulation["invert_map"]:

        map_image = invert_map(map_image)

    # Draw permanent environment objects
    for goal in goals:
        goal.draw(map_image)

    nest.draw(map_image)

    pixels = pygame.surfarray.array3d(map_image)

    # Identify wall pixels
    wall_map = np.all(
        pixels == np.array(wall_color),
        axis=2
    ).astype(np.int32)

    # ----------------------------------------------
    # Goal contact map
    # ----------------------------------------------

    goal_map = np.full(
        (width, height),
        -1,
        dtype=np.int32
    )

    for i, goal in enumerate(goals):

        # Match the original goal contact conditions
        color_mask = np.all(
            pixels == np.array(goal.color),
            axis=2
        )

        x1 = max(0, int(goal.x - goal.size))
        x2 = min(width, int(goal.x + goal.size) + 1)

        y1 = max(0, int(goal.y - goal.size))
        y2 = min(height, int(goal.y + goal.size) + 1)

        region = goal_map[x1:x2, y1:y2]

        mask = color_mask[x1:x2, y1:y2]

        region[mask & (region == -1)] = i

    # ----------------------------------------------
    # Nest contact map
    # ----------------------------------------------

    nest_map = np.zeros(
        (width, height),
        dtype=np.int32
    )

    color_mask = np.all(
        pixels == np.array(nest.color),
        axis=2
    )

    x1 = max(0, int(nest.x - nest.size))
    x2 = min(width, int(nest.x + nest.size) + 1)

    y1 = max(0, int(nest.y - nest.size))
    y2 = min(height, int(nest.y + nest.size) + 1)

    nest_map[x1:x2, y1:y2] = (
        color_mask[x1:x2, y1:y2]
    )

    # ----------------------------------------------
    # Permanent pheromone sources
    # ----------------------------------------------

    search_color = pheromones["search"]["color"]
    goal_color = pheromones["goal"]["color"]

    search_channel = search_color.index(
        max(search_color)
    )

    goal_channel = goal_color.index(
        max(goal_color)
    )

    search_surface = pygame.Surface((width, height))
    goal_surface = pygame.Surface((width, height))

    # Alpha masks distinguish source pixels from
    # pixels outside the permanent sources.
    search_mask = pygame.Surface(
        (width, height), pygame.SRCALPHA
    )

    goal_mask = pygame.Surface(
        (width, height), pygame.SRCALPHA
    )

    search_surface.fill((0, 0, 0))
    goal_surface.fill((0, 0, 0))

    search_mask.fill((0, 0, 0, 0))
    goal_mask.fill((0, 0, 0, 0))

    nest.draw(search_surface)
    nest.draw(search_mask)

    for goal in goals:

        goal.draw(goal_surface)
        goal.draw(goal_mask)

    # Convert to signed integers before using -1
    search_pixels = pygame.surfarray.array3d(
        search_surface
    ).astype(np.int32)

    goal_pixels = pygame.surfarray.array3d(
        goal_surface
    ).astype(np.int32)

    search_sources = np.where(
        pygame.surfarray.array_alpha(search_mask) > 0,
        search_pixels[:, :, search_channel],
        -1
    ).astype(np.int32)

    goal_sources = np.where(
        pygame.surfarray.array_alpha(goal_mask) > 0,
        goal_pixels[:, :, goal_channel],
        -1
    ).astype(np.int32)

    return (
        map_image,
        wall_map,
        goal_map,
        nest_map,
        search_sources,
        goal_sources
    )


# --------------------------------------------------
# Draw GPU simulation
# --------------------------------------------------

def draw_simulation(
    screen,
    engine,
    map_image,
    goals,
    nest,
    controls,
    config,
    frame_count
):

    ant_config = config["ant"]

    width = engine.width
    height = engine.height

    # Transfer pheromone maps from GPU to CPU
    search = engine.search_pheromones.to_numpy()

    goal = engine.goal_pheromones.to_numpy()

    # Convert intensities into RGB colours
    search_rgb = np.zeros(
        (width, height, 3),
        dtype=np.uint8
    )

    goal_rgb = np.zeros(
        (width, height, 3),
        dtype=np.uint8
    )

    search_color = np.array(
        engine.search_color,
        dtype=np.float32
    )

    goal_color = np.array(
        engine.goal_color,
        dtype=np.float32
    )

    if engine.search_strength > 0:

        search_rgb[:] = np.clip(
            search[:, :, None]
            * search_color
            / engine.search_strength,
            0,
            255
        ).astype(np.uint8)

    if engine.goal_strength > 0:

        goal_rgb[:] = np.clip(
            goal[:, :, None]
            * goal_color
            / engine.goal_strength,
            0,
            255
        ).astype(np.uint8)

    search_surface = pygame.surfarray.make_surface(
        search_rgb
    )

    goal_surface = pygame.surfarray.make_surface(
        goal_rgb
    )

    # Draw environment
    screen.blit(map_image, (0, 0))

    screen.blit(
        search_surface,
        (0, 0),
        special_flags=pygame.BLEND_RGB_ADD
    )

    screen.blit(
        goal_surface,
        (0, 0),
        special_flags=pygame.BLEND_RGB_ADD
    )

    # Transfer all ant data at once
    positions = engine.positions.to_numpy()

    returning = engine.reached_goal.to_numpy()

    stagnated = engine.stagnated.to_numpy()

    # Draw ants sequentially on CPU
    for i in range(engine.num_ants):

        if stagnated[i]:

            color = ant_config["stagnated_color"]

        elif returning[i]:

            color = ant_config["return_color"]

        else:

            color = ant_config["search_color"]

        pygame.draw.circle(
            screen,
            color,
            (
                int(positions[i, 0]),
                int(positions[i, 1])
            ),
            ant_config["size"]
        )

    # Update goal counters from GPU
    goal_counters = engine.goal_counters.to_numpy()

    for i, goal in enumerate(goals):

        goal.counter = int(goal_counters[i])

        goal.draw_counter(screen)

    # Update nest counter
    nest.counter = int(engine.nest_counter[None])

    nest.draw_counter(screen)

    # Draw controls
    controls.draw(screen, frame_count)

    pygame.display.flip()


# --------------------------------------------------
# Extract experimental results
# --------------------------------------------------

def extract_data(
    config,
    engine,
    stats,
    termination_reason,
    execution_time
):

    simulation = config["simulation"]

    total_food = engine.total_food

    steps = stats["frame_count"]

    food_delivered = (
        stats["nest_counter"]
        - engine.initial_nest_counter
    )

    food_remaining = int(
        stats["goal_counters"].sum()
    )

    food_in_transit = stats["food_in_transit"]

    total_ant_steps = steps * engine.num_ants

    completion_percentage = (
        food_delivered / total_food * 100
        if total_food > 0 else 100
    )

    exploration_percentage = (
        stats["exploratory_ant_steps"]
        / total_ant_steps * 100
        if total_ant_steps > 0 else 0
    )

    goal_results = {}

    for i, goal in enumerate(config["goals"]):

        initial_food = goal["counter"]

        remaining = int(stats["goal_counters"][i])

        depletion_step = int(
            stats["goal_depletion_steps"][i]
        )

        goal_results[goal["id"]] = {

            "initial_food": initial_food,

            "food_collected": (
                initial_food - remaining
            ),

            "food_remaining": remaining,

            "depletion_step": (
                depletion_step
                if depletion_step >= 0
                else None
            )
        }

    completion_step = stats["completion_step"]

    # Verify food conservation
    food_conserved = (
        food_delivered
        + food_remaining
        + food_in_transit
        == total_food
    )

    if not food_conserved:

        raise RuntimeError(
            "GPU simulation violated food conservation"
        )

    return {
        "seed": simulation["seed"],

        "map_path": simulation["map_path"],

        "compute_backend": str(GPU_BACKEND),

        "stagnation_type": config["stagnation"]["type"],

        "num_ants": engine.num_ants,

        "completed": food_delivered >= total_food,

        "termination_reason": termination_reason,

        "steps_taken": steps,

        "completion_step": (
            completion_step
            if completion_step >= 0
            else None
        ),

        "max_steps": simulation["max_steps"],

        "execution_time_seconds": execution_time,

        "total_food": total_food,

        "food_delivered": food_delivered,

        "food_remaining": food_remaining,

        "food_in_transit": food_in_transit,

        "completion_percentage": completion_percentage,

        "stagnation_events": stats["stagnation_events"],

        "exploratory_ant_steps": stats["exploratory_ant_steps"],

        "exploration_percentage": exploration_percentage,

        "depleted_goal_contacts": stats["depleted_goal_contacts"],

        "goal_results": goal_results
    }


# --------------------------------------------------
# Main GPU simulation
# --------------------------------------------------

def run_config(config):

    simulation = config["simulation"]

    seed = simulation["seed"]

    width = simulation["canvas_width"]

    height = simulation["canvas_height"]

    fps = simulation["fps"]

    render = simulation["render"]

    max_steps = simulation["max_steps"]

    stop_when_complete = simulation["stop_when_complete"]

    goal_ids = [
        goal["id"] for goal in config["goals"]
    ]

    if len(goal_ids) != len(set(goal_ids)):

        raise ValueError("Goal IDs must be unique")

    # Initialize Taichi
    ti.init(
        arch=GPU_BACKEND,
        random_seed=seed,
        default_fp=ti.f32,
        enable_fallback=False
    )

    pygame.init()

    try:

        # Create environment objects
        goals = [
            Goal(goal_config)
            for goal_config in config["goals"]
        ]

        nest = Nest(config["nest"])

        (
            map_image,
            wall_map,
            goal_map,
            nest_map,
            search_sources,
            goal_sources
        ) = prepare_maps(config, goals, nest)

        # Create GPU computation engine
        engine = GPUEngine(
            config,
            wall_map,
            goal_map,
            nest_map,
            search_sources,
            goal_sources
        )

        if render:

            controls = SimulationControls(
                width,
                height,
                fps
            )

            screen = pygame.display.set_mode(
                (width, height + controls.panel_height)
            )

            pygame.display.set_caption(
                "GPU Ant Colony Simulation"
            )

            clock = pygame.time.Clock()

        running = True

        frame_count = 0

        paused_time = 0

        pause_started = None

        termination_reason = None

        # Complete GPU initialization before timing
        ti.sync()

        start_time = time.perf_counter()

        # ------------------------------------------
        # Simulation loop
        # ------------------------------------------

        while running:

            # Handle rendering events
            if render:

                for event in pygame.event.get():

                    if event.type == pygame.QUIT:

                        running = False

                        termination_reason = "manual_close"

                    else:

                        controls.handle_event(event)

                if not running:
                    break

                # Pause simulation
                if controls.paused:

                    if pause_started is None:

                        pause_started = time.perf_counter()

                    controls.draw(screen, frame_count)

                    pygame.display.flip()

                    clock.tick(60)

                    continue

                # Resume simulation
                if pause_started is not None:

                    paused_time += (
                        time.perf_counter() - pause_started
                    )

                    pause_started = None

            # Check maximum steps
            if (
                max_steps is not None
                and frame_count >= max_steps
            ):

                termination_reason = "max_steps"
                break

            # Select number of GPU updates
            batch_size = (
                STEPS_PER_FRAME
                if render
                else HEADLESS_BATCH_SIZE
            )

            if max_steps is not None:

                batch_size = min(
                    batch_size,
                    max_steps - frame_count
                )

            # --------------------------------------
            # GPU computation
            # --------------------------------------

            for _ in range(batch_size):

                if stop_when_complete:

                    if engine.completion_step[None] >= 0:

                        termination_reason = "completed"
                        running = False
                        break

                engine.update()

                frame_count += 1

            # Print progress once per batch
            print(
                f"\rStep: {frame_count}/{max_steps}",
                end="",
                flush=True
            )

            # --------------------------------------
            # CPU rendering
            # --------------------------------------

            if render:

                draw_simulation(
                    screen,
                    engine,
                    map_image,
                    goals,
                    nest,
                    controls,
                    config,
                    frame_count
                )

                clock.tick(controls.fps)

        # Wait for all GPU calculations
        ti.sync()

        end_time = time.perf_counter()

        if pause_started is not None:

            paused_time += (
                end_time - pause_started
            )

        execution_time = (
            end_time - start_time - paused_time
        )

        stats = engine.get_stats()

        if (
            stop_when_complete
            and stats["completion_step"] >= 0
            and termination_reason == "max_steps"
        ):

            termination_reason = "completed"

        print()

        return extract_data(
            config,
            engine,
            stats,
            termination_reason,
            execution_time
        )

    finally:

        pygame.quit()

        ti.reset()


# --------------------------------------------------
# Run simulation
# --------------------------------------------------

if __name__ == "__main__":

    config = load_config(
        MAIN_CONFIG_PATH,
        DEFAULT_CONFIG_PATH
    )

    results = run_config(config)

    print(json.dumps(results, indent=4))