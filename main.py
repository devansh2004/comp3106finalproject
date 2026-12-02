import pygame
import random
from ant import Ant
from goal import Goal
from nest import Nest
from config import load_config


def invert_map(map_image):
    inverted_map = pygame.Surface(map_image.get_size())
    inverted_map.fill((255, 255, 255))

    inverted_map.blit(
        map_image,
        (0, 0),
        special_flags=pygame.BLEND_RGB_SUB
    )

    return inverted_map


def check_swarm_stagnation(progress, stagnation_counter):

    # TODO: Implement swarm stagnation detection.
    #
    # progress["positive"]: Number of successful events
    # progress["neutral"]: Number of neutral events
    # progress["negative"]: Number of depleted goal encounters
    #
    # Return updated stagnation counter and whether
    # stagnation has been detected.

    return stagnation_counter, False


def run_config(config):

    # Extract configuration sections
    simulation_config = config["simulation"]
    pheromone_config = config["pheromones"]
    ant_config = config["ant"]
    goal_config = config["goals"]
    nest_config = config["nest"]
    stagnation_config = config["stagnation"]

    # Simulation settings
    SEED = simulation_config["seed"]
    WIDTH = simulation_config["canvas_width"]
    HEIGHT = simulation_config["canvas_height"]
    FPS = simulation_config["fps"]
    NUM_ANTS = simulation_config["num_ants"]
    MAP_PATH = simulation_config["map_path"]
    INVERT_MAP = simulation_config["invert_map"]

    # Simulation control settings
    RENDER = simulation_config["render"]
    MAX_STEPS = simulation_config["max_steps"]
    STOP_WHEN_COMPLETE = simulation_config["stop_when_complete"]

    # Pheromone settings
    SEARCH_EVAPORATION_RATE = pheromone_config["search"]["evaporation_rate"]
    GOAL_EVAPORATION_RATE = pheromone_config["goal"]["evaporation_rate"]

    # Stagnation settings
    STAGNATION_TYPE = stagnation_config["type"]
    RECOVERY_DURATION = stagnation_config["recovery_duration"]

    # Set random seed
    random.seed(SEED)

    # Initialize Pygame
    pygame.init()

    # Only create a window if rendering is enabled
    if RENDER:
        clock = pygame.time.Clock()
        screen = pygame.display.set_mode((WIDTH, HEIGHT))

    # Load the original map
    map_image = pygame.image.load(MAP_PATH)

    # Convert the map to a standard RGB surface
    map_surface = pygame.Surface(map_image.get_size())
    map_surface.blit(map_image, (0, 0))
    map_image = map_surface

    if INVERT_MAP:
        map_image = invert_map(map_image)

    # Create goals
    goals: list[Goal] = []

    for g in goal_config:
        goal = Goal(g)
        goal.draw(map_image)
        goals.append(goal)

    # Create nest
    nest = Nest(nest_config)
    nest.draw(map_image)

    # Record initial food quantities
    total_food = sum(goal.counter for goal in goals)
    initial_nest_counter = nest.counter

    # Create independent pheromone maps
    search_pheromone_map = pygame.Surface((WIDTH, HEIGHT))
    goal_pheromone_map = pygame.Surface((WIDTH, HEIGHT))

    search_pheromone_map.fill((0, 0, 0))
    goal_pheromone_map.fill((0, 0, 0))

    # Only create the ant rendering layer if needed
    if RENDER:
        ant_layer = pygame.Surface(
            (WIDTH, HEIGHT),
            pygame.SRCALPHA
        )

    # Create ants at the nest
    ants: list[Ant] = []

    for i in range(NUM_ANTS):
        ant = Ant(
            nest.x,
            nest.y,
            ant_config,
            pheromone_config,
            simulation_config,
            stagnation_config
        )

        ants.append(ant)

    # Swarm stagnation state
    swarm_stagnated = False
    swarm_stagnation_counter = 0
    swarm_recovery_counter = 0

    running = True
    frame_count = 0

    while running:

        # Handle events only when rendering
        if RENDER:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            if not running:
                break

        # Check termination conditions
        if MAX_STEPS is not None and frame_count >= MAX_STEPS:
            break

        if STOP_WHEN_COMPLETE:
            if nest.counter - initial_nest_counter >= total_food:
                break

        # Increment simulation step
        frame_count += 1

        # Clear the ant layer
        if RENDER:
            ant_layer.fill((0, 0, 0, 0))

        # Evaporate search pheromones
        if frame_count % SEARCH_EVAPORATION_RATE == 0:
            search_pheromone_map.fill(
                (1, 1, 1),
                special_flags=pygame.BLEND_RGB_SUB
            )

        # Evaporate goal pheromones
        if frame_count % GOAL_EVAPORATION_RATE == 0:
            goal_pheromone_map.fill(
                (1, 1, 1),
                special_flags=pygame.BLEND_RGB_SUB
            )

        # Keep all goals as permanent pheromone sources
        # Even depleted goals continue emitting pheromones
        for goal in goals:
            goal.draw(goal_pheromone_map)

        # Keep nest as a permanent pheromone source
        nest.draw(search_pheromone_map)

        # Track swarm progress for the current frame
        swarm_progress = {
            "positive": 0,
            "neutral": 0,
            "negative": 0
        }

        # Update ants
        for ant in ants:

            # Determine which pheromone map the ant follows
            if ant.reached_goal:
                progress = ant.update(
                    map_image,
                    search_pheromone_map,
                    goals,
                    nest,
                    swarm_stagnated
                )
            else:
                progress = ant.update(
                    map_image,
                    goal_pheromone_map,
                    goals,
                    nest,
                    swarm_stagnated
                )

            # Track progress for swarm stagnation
            if STAGNATION_TYPE == "swarm":

                if progress == 1:
                    swarm_progress["positive"] += 1

                elif progress == -1:
                    swarm_progress["negative"] += 1

                else:
                    swarm_progress["neutral"] += 1

            # Deposit pheromones based on updated state
            if ant.reached_goal:
                ant.deposit_pheromone(goal_pheromone_map)
            else:
                ant.deposit_pheromone(search_pheromone_map)

            # Only draw the ant if rendering is enabled
            if RENDER:
                ant.draw(ant_layer)

        # Handle swarm stagnation and recovery
        if STAGNATION_TYPE == "swarm":

            # Handle recovery
            if swarm_stagnated:

                swarm_recovery_counter -= 1

                if swarm_recovery_counter <= 0:
                    swarm_stagnated = False
                    swarm_stagnation_counter = 0
                    swarm_recovery_counter = 0

            # Check for stagnation during normal behaviour
            else:

                swarm_stagnation_counter, detected = (
                    check_swarm_stagnation(
                        swarm_progress,
                        swarm_stagnation_counter
                    )
                )

                if detected:
                    swarm_stagnated = True
                    swarm_recovery_counter = RECOVERY_DURATION

        # Render the simulation
        if RENDER:

            # Draw the original map
            screen.blit(map_image, (0, 0))

            # Add search pheromones
            screen.blit(
                search_pheromone_map,
                (0, 0),
                special_flags=pygame.BLEND_RGB_ADD
            )

            # Add goal pheromones
            screen.blit(
                goal_pheromone_map,
                (0, 0),
                special_flags=pygame.BLEND_RGB_ADD
            )

            # Draw ants on top
            screen.blit(ant_layer, (0, 0))

            # Draw goal counters
            for goal in goals:
                goal.draw_counter(screen)

            # Draw nest counter
            nest.draw_counter(screen)

            # Update display
            pygame.display.flip()

            # Limit FPS only when rendering
            clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    config = load_config("config2.json")
    run_config(config)