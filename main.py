import pygame
import random
import time
import json

from ant import Ant
from goal import Goal
from nest import Nest
from config import load_config

num = 3
MAIN_CONFIG_PATH = f"configs/config_spiral.json"


def invert_map(map_image):

    inverted_map = pygame.Surface(map_image.get_size())
    inverted_map.fill((255, 255, 255))

    inverted_map.blit(
        map_image,
        (0, 0),
        special_flags=pygame.BLEND_RGB_SUB
    )

    return inverted_map


def check_swarm_stagnation(ants, swarm_threshold):

    if not ants:
        return False

    stagnated_ants = sum(
        1 for ant in ants
        if ant.check_stagnation()
    )

    stagnated_proportion = stagnated_ants / len(ants)

    return stagnated_proportion >= swarm_threshold


# --------------------------------------------------
# Simulation controls
# --------------------------------------------------

class SimulationControls:

    def __init__(self, width, height, fps):

        self.width = width
        self.height = height
        self.panel_height = 70

        self.paused = False
        self.dragging_slider = False

        # Speed settings
        self.min_fps = 1
        self.max_fps = max(10000, fps)
        self.fps = fps

        # Pause button
        self.pause_button = pygame.Rect(
            15,
            height + 15,
            100,
            40
        )

        # Speed slider
        self.slider = pygame.Rect(
            200,
            height + 32,
            width - 350,
            6
        )

        self.slider_hitbox = self.slider.inflate(20, 30)

        self.font = pygame.font.SysFont("Arial", 16)


    def update_speed(self, mouse_x):

        # Convert mouse position to slider percentage
        percentage = (
            (mouse_x - self.slider.left)
            / self.slider.width
        )

        percentage = max(0, min(1, percentage))

        # Convert percentage to FPS
        self.fps = round(
            self.min_fps
            + percentage * (self.max_fps - self.min_fps)
        )


    def handle_event(self, event):

        # Pause or resume using the spacebar
        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_SPACE:
                self.paused = not self.paused

        # Handle mouse clicks
        elif event.type == pygame.MOUSEBUTTONDOWN:

            if event.button == 1:

                if self.pause_button.collidepoint(event.pos):

                    self.paused = not self.paused

                elif self.slider_hitbox.collidepoint(event.pos):

                    self.dragging_slider = True
                    self.update_speed(event.pos[0])

        # Handle dragging the slider
        elif event.type == pygame.MOUSEMOTION:

            if self.dragging_slider:
                self.update_speed(event.pos[0])

        # Stop dragging when mouse is released
        elif event.type == pygame.MOUSEBUTTONUP:

            if event.button == 1:
                self.dragging_slider = False


    def draw(self, screen, frame_count):

        # Draw control panel background
        pygame.draw.rect(
            screen,
            (35, 35, 35),
            (
                0,
                self.height,
                self.width,
                self.panel_height
            )
        )

        # Draw pause/resume button
        pygame.draw.rect(
            screen,
            (80, 80, 80),
            self.pause_button,
            border_radius=6
        )

        button_text = "Resume" if self.paused else "Pause"

        text = self.font.render(
            button_text,
            True,
            (255, 255, 255)
        )

        screen.blit(
            text,
            text.get_rect(center=self.pause_button.center)
        )

        # Draw speed label
        speed_label = self.font.render(
            "Speed:",
            True,
            (255, 255, 255)
        )

        screen.blit(
            speed_label,
            (135, self.height + 25)
        )

        # Draw slider background
        pygame.draw.rect(
            screen,
            (100, 100, 100),
            self.slider,
            border_radius=3
        )

        # Calculate slider handle position
        percentage = (
            (self.fps - self.min_fps)
            / (self.max_fps - self.min_fps)
        )

        handle_x = int(
            self.slider.left
            + percentage * self.slider.width
        )

        # Draw filled portion of slider
        pygame.draw.line(
            screen,
            (100, 180, 255),
            (self.slider.left, self.slider.centery),
            (handle_x, self.slider.centery),
            6
        )

        # Draw slider handle
        pygame.draw.circle(
            screen,
            (255, 255, 255),
            (handle_x, self.slider.centery),
            9
        )

        # Draw FPS text
        fps_text = self.font.render(
            f"{self.fps} FPS",
            True,
            (255, 255, 255)
        )

        screen.blit(
            fps_text,
            (self.slider.right + 15, self.height + 12)
        )

        # Draw simulation step counter
        step_text = self.font.render(
            f"Step: {frame_count}",
            True,
            (200, 200, 200)
        )

        screen.blit(
            step_text,
            (self.slider.right + 15, self.height + 36)
        )


# --------------------------------------------------
# Main simulation
# --------------------------------------------------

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
    SWARM_THRESHOLD = stagnation_config["swarm_threshold"]

    # Set random seed
    random.seed(SEED)

    # Initialize Pygame
    pygame.init()

    # Only create a window if rendering is enabled
    if RENDER:

        clock = pygame.time.Clock()

        controls = SimulationControls(
            WIDTH,
            HEIGHT,
            FPS
        )

        screen = pygame.display.set_mode(
            (WIDTH, HEIGHT + controls.panel_height)
        )

        pygame.display.set_caption(
            f"Ant Simulation - {STAGNATION_TYPE.capitalize()}"
        )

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
    swarm_recovery_counter = RECOVERY_DURATION

    running = True
    frame_count = 0

    # Initialize experiment statistics
    stats = {
        "frame_count": 0,
        "total_food": total_food,
        "initial_nest_counter": initial_nest_counter,
        "completion_step": 0 if total_food == 0 else None,
        "termination_reason": None,
        "execution_time_seconds": 0,

        "stagnation_events": 0,
        "exploratory_ant_steps": 0,
        "depleted_goal_contacts": 0,

        "initial_goal_food": {
            goal.id: goal.counter
            for goal in goals
        },

        "goal_depletion_steps": {
            goal.id: 0 if goal.counter == 0 else None
            for goal in goals
        }
    }

    # Start execution timer
    start_time = time.perf_counter()

    paused_time = 0
    pause_started = None

    while running:

        # Handle events only when rendering
        if RENDER:

            for event in pygame.event.get():

                if event.type == pygame.QUIT:

                    stats["termination_reason"] = "manual_close"
                    running = False

                else:
                    controls.handle_event(event)

            if not running:
                break

            # Pause the simulation
            if controls.paused:

                if pause_started is None:
                    pause_started = time.perf_counter()

                # Keep controls responsive while paused
                controls.draw(screen, frame_count)

                pygame.display.flip()

                clock.tick(60)

                continue

            # Record time spent paused
            if pause_started is not None:

                paused_time += (
                    time.perf_counter() - pause_started
                )

                pause_started = None

        # Check if all food has been delivered
        if STOP_WHEN_COMPLETE:

            if nest.counter - initial_nest_counter >= total_food:

                stats["termination_reason"] = "completed"
                break

        # Check if the maximum steps have been reached
        if MAX_STEPS is not None and frame_count >= MAX_STEPS:

            stats["termination_reason"] = "max_steps"
            break

        # Increment simulation step
        frame_count += 1

        # Print current simulation step in place
        print(f"\rStep: {frame_count}/{MAX_STEPS}", end="", flush=True)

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

        # Update ants
        for ant in ants:

            # Record stagnation state before updating
            previously_stagnated = ant.stagnated

            # Track exploratory movement
            if STAGNATION_TYPE == "swarm":

                if swarm_stagnated:
                    stats["exploratory_ant_steps"] += 1

            elif STAGNATION_TYPE == "individual":

                if ant.stagnated:
                    stats["exploratory_ant_steps"] += 1

            # Determine which pheromone map the ant follows
            pheromone_map = (
                search_pheromone_map
                if ant.reached_goal
                else goal_pheromone_map
            )

            # Update ant movement, progress and behaviour
            progress = ant.update(
                map_image,
                pheromone_map,
                goals,
                nest,
                swarm_stagnated
            )

            # Track depleted goal contacts
            if progress == -1:
                stats["depleted_goal_contacts"] += 1

            # Track individual stagnation events
            if STAGNATION_TYPE == "individual":

                if not previously_stagnated and ant.stagnated:
                    stats["stagnation_events"] += 1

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
                    swarm_recovery_counter = RECOVERY_DURATION

            # Check for stagnation during normal behaviour
            elif check_swarm_stagnation(
                ants,
                SWARM_THRESHOLD
            ):

                swarm_stagnated = True

                stats["stagnation_events"] += 1

        # Track when each goal becomes depleted
        for goal in goals:

            if (
                goal.counter == 0
                and stats["goal_depletion_steps"][goal.id] is None
            ):
                stats["goal_depletion_steps"][goal.id] = frame_count

        # Record the step when all food has been delivered
        if (
            stats["completion_step"] is None
            and nest.counter - initial_nest_counter >= total_food
        ):
            stats["completion_step"] = frame_count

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

            # Draw simulation controls
            controls.draw(screen, frame_count)

            # Update display
            pygame.display.flip()

            # Limit FPS using the current slider value
            clock.tick(controls.fps)

    # Record remaining paused time if closed while paused
    if pause_started is not None:

        paused_time += (
            time.perf_counter() - pause_started
        )

    # Record final simulation statistics
    stats["frame_count"] = frame_count

    # Exclude paused time from execution time
    stats["execution_time_seconds"] = (
        time.perf_counter() - start_time - paused_time
    )

    pygame.quit()

    # Extract and return experiment data
    return extract_data(
        config,
        ants,
        goals,
        nest,
        stats
    )


# --------------------------------------------------
# Extract experiment statistics
# --------------------------------------------------

def extract_data(config, ants, goals, nest, stats):

    simulation_config = config["simulation"]

    # Extract final simulation values
    total_food = stats["total_food"]
    steps = stats["frame_count"]

    food_delivered = (
        nest.counter - stats["initial_nest_counter"]
    )

    food_remaining = sum(
        goal.counter for goal in goals
    )

    food_in_transit = sum(
        1 for ant in ants if ant.reached_goal
    )

    total_ant_steps = steps * len(ants)

    # Calculate completion percentage
    completion_percentage = (
        food_delivered / total_food * 100
        if total_food > 0 else 100
    )

    # Calculate exploration percentage
    exploration_percentage = (
        stats["exploratory_ant_steps"] / total_ant_steps * 100
        if total_ant_steps > 0 else 0
    )

    # Extract individual goal results
    goal_results = {}

    for goal in goals:

        initial_food = stats["initial_goal_food"][goal.id]

        goal_results[goal.id] = {
            "initial_food": initial_food,
            "food_collected": initial_food - goal.counter,
            "food_remaining": goal.counter,
            "depletion_step": stats["goal_depletion_steps"][goal.id]
        }

    # Return all experiment metrics
    return {
        "seed": simulation_config["seed"],
        "map_path": simulation_config["map_path"],
        "stagnation_type": config["stagnation"]["type"],
        "num_ants": len(ants),

        # Completion metrics
        "completed": food_delivered >= total_food,
        "termination_reason": stats["termination_reason"],
        "steps_taken": steps,
        "completion_step": stats["completion_step"],
        "max_steps": simulation_config["max_steps"],
        "execution_time_seconds": stats["execution_time_seconds"],

        # Food metrics
        "total_food": total_food,
        "food_delivered": food_delivered,
        "food_remaining": food_remaining,
        "food_in_transit": food_in_transit,
        "completion_percentage": completion_percentage,

        # Stagnation metrics
        "stagnation_events": stats["stagnation_events"],
        "exploratory_ant_steps": stats["exploratory_ant_steps"],
        "exploration_percentage": exploration_percentage,
        "depleted_goal_contacts": stats["depleted_goal_contacts"],

        # Individual goal metrics
        "goal_results": goal_results
    }


if __name__ == "__main__":

    config = load_config(MAIN_CONFIG_PATH)

    results = run_config(config)

    print(json.dumps(results, indent=4))