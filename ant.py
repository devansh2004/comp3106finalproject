import pygame
import random


class Ant:
    def __init__(
        self,
        x,
        y,
        ant_config,
        pheromone_config,
        simulation_config,
        stagnation_config
    ):
        self.x = x
        self.y = y

        # Ant properties
        self.search_color = tuple(ant_config["search_color"])
        self.return_color = tuple(ant_config["return_color"])
        self.stagnated_color = tuple(ant_config["stagnated_color"])
        self.color = self.search_color

        self.size = ant_config["size"]
        self.speed = ant_config["speed"]
        self.randomness = ant_config["randomness"]
        self.look_ahead_distance = ant_config["look_ahead_distance"]

        self.vector = pygame.math.Vector2(
            #ant_config["initial_direction"]
            random.uniform(-1, 1),
            random.uniform(-1, 1)
        )

        # Environment properties
        self.wall_color = tuple(simulation_config["wall_color"])

        # Ant state
        self.reached_goal = False

        # Sensor properties
        sensor_config = ant_config["sensor"]

        self.sensor_distance = sensor_config["distance"]
        self.sensor_angle = sensor_config["angle"]
        self.sensor_size = sensor_config["size"]
        self.nudge = sensor_config["nudge"]

        # Pheromone properties
        self.search_pheromone_color = tuple(
            pheromone_config["search"]["color"]
        )

        self.goal_pheromone_color = tuple(
            pheromone_config["goal"]["color"]
        )

        self.pheromone_size = ant_config["pheromone_size"]

        # Determine the strongest RGB channel of each pheromone
        self.search_channel = self.search_pheromone_color.index(
            max(self.search_pheromone_color)
        )

        self.goal_channel = self.goal_pheromone_color.index(
            max(self.goal_pheromone_color)
        )

        # Stagnation behaviour configuration
        self.stagnation_type = stagnation_config["type"]

        self.exploration_randomness = stagnation_config[
            "exploration_randomness"
        ]

        self.exploration_nudge = stagnation_config[
            "exploration_nudge"
        ]

        self.recovery_duration = stagnation_config[
            "recovery_duration"
        ]

        # Stagnation detection configuration
        detection_config = stagnation_config["detection"]

        self.progress_timeout = detection_config["progress_timeout"]
        self.goal_fixation = detection_config["goal_fixation"]

        spatial_config = detection_config["spatial"]

        self.spatial_enabled = spatial_config["enabled"]
        self.anchor_interval = spatial_config["anchor_interval"]
        self.anchor_radius = spatial_config["anchor_radius"]

        # Stagnation behaviour state
        self.stagnated = False
        self.recovery_counter = self.recovery_duration

        # Initialize progress tracking
        self.reset_progress()


    # --------------------------------------------------
    # Rendering and pheromone deposition
    # --------------------------------------------------

    def draw(self, surface):

        if self.stagnated:
            self.color = self.stagnated_color

        elif self.reached_goal:
            self.color = self.return_color

        else:
            self.color = self.search_color

        pygame.draw.circle(
            surface,
            self.color,
            (self.x, self.y),
            self.size
        )

    def deposit_pheromone(self, surface):

        color = (
            self.goal_pheromone_color
            if self.reached_goal
            else self.search_pheromone_color
        )

        pygame.draw.circle(
            surface,
            color,
            (int(self.x), int(self.y)),
            self.pheromone_size
        )


    # --------------------------------------------------
    # Main ant update
    # --------------------------------------------------

    def update(
        self,
        map_image,
        pheromone_map,
        goals,
        nest,
        swarm_stagnated=False
    ):

        # Update swarm-controlled behaviour
        if self.stagnation_type == "swarm":

            # Reset progress when swarm recovery finishes
            if self.stagnated and not swarm_stagnated:
                self.reset_progress()

            self.stagnated = swarm_stagnated

        elif self.stagnation_type == "none":
            self.stagnated = False

        # Update movement
        moved = self.move(map_image, pheromone_map)

        # Update all progress information
        progress = self.update_progress(
            map_image,
            goals,
            nest,
            moved
        )

        # Update stagnation behaviour
        self.update_stagnation()

        # Return environmental feedback to main
        return progress


    # --------------------------------------------------
    # Movement and sensing
    # --------------------------------------------------

    def move(self, map_image, pheromone_map):

        # Select movement behaviour
        if self.stagnated:
            randomness = self.exploration_randomness
            nudge = self.exploration_nudge
        else:
            randomness = self.randomness
            nudge = self.nudge

        # Natural wandering
        angle = random.uniform(-randomness, randomness)
        self.vector.rotate_ip(angle)

        # Look in front and to the sides for pheromones
        direction = self.vector.normalize()

        left = direction.rotate(-self.sensor_angle)
        front = direction
        right = direction.rotate(self.sensor_angle)

        # Calculate sensor positions
        left_x = self.x + left.x * self.sensor_distance
        left_y = self.y + left.y * self.sensor_distance

        front_x = self.x + front.x * self.sensor_distance
        front_y = self.y + front.y * self.sensor_distance

        right_x = self.x + right.x * self.sensor_distance
        right_y = self.y + right.y * self.sensor_distance

        # Check pheromone strength
        left_strength = self.check_square(
            pheromone_map, left_x, left_y
        )

        front_strength = self.check_square(
            pheromone_map, front_x, front_y
        )

        right_strength = self.check_square(
            pheromone_map, right_x, right_y
        )

        # Nudge towards the strongest pheromone trail
        if (
            left_strength > front_strength
            and left_strength > right_strength
        ):
            self.vector.rotate_ip(-nudge)

        elif (
            right_strength > front_strength
            and right_strength > left_strength
        ):
            self.vector.rotate_ip(nudge)

        # Get the updated direction
        direction = self.vector.normalize()

        # Calculate the next position
        new_x = self.x + direction.x * self.speed
        new_y = self.y + direction.y * self.speed

        # Calculate the look-ahead position
        look_x = new_x + direction.x * self.look_ahead_distance
        look_y = new_y + direction.y * self.look_ahead_distance

        # Check for walls
        if (
            self.is_wall(map_image, look_x, look_y)
            or self.is_wall(map_image, new_x, new_y)
        ):
            self.vector.rotate_ip(random.uniform(90, 270))

            return False

        # Move only if the position is valid
        self.x = new_x
        self.y = new_y

        return True

    def is_wall(self, screen, x, y):

        # Treat out-of-bounds positions as walls
        if not (
            0 <= x < screen.get_width()
            and 0 <= y < screen.get_height()
        ):
            return True

        return screen.get_at((int(x), int(y)))[:3] == self.wall_color

    def check_square(self, pheromone_map, x, y):

        total = 0
        count = 0

        # Determine which pheromone channel to follow
        channel = (
            self.search_channel
            if self.reached_goal
            else self.goal_channel
        )

        for dx in range(-self.sensor_size, self.sensor_size + 1):
            for dy in range(-self.sensor_size, self.sensor_size + 1):

                px = int(x) + dx
                py = int(y) + dy

                if (
                    0 <= px < pheromone_map.get_width()
                    and 0 <= py < pheromone_map.get_height()
                ):

                    color = pheromone_map.get_at((px, py))

                    total += color[channel]
                    count += 1

        return total / count if count else 0


    # --------------------------------------------------
    # Progress tracking
    # --------------------------------------------------

    def reset_progress(self):

        # Progress timeout tracking
        self.progress_counter = 0

        # Goal fixation tracking
        self.goal_fixated = False

        # Spatial progress tracking
        self.anchor_position = pygame.Vector2(
            self.x, self.y
        )

        self.anchor_counter = 0
        self.anchor_max_distance = 0
        self.spatial_stagnated = False

    def update_progress(self, map_image, goals, nest, moved):

        progress = 0

        # Check destination after successful movement
        if moved:

            if self.reached_goal:
                progress = self.check_reached_nest(
                    map_image, nest
                )
            else:
                progress = self.check_reached_goal(
                    map_image, goals
                )

        # Successful food collection or delivery
        if progress == 1:

            self.reset_progress()

            return progress

        # Skip stagnation tracking when disabled
        if self.stagnation_type == "none":
            return progress

        # Pause progress tracking during recovery
        if self.stagnated:
            return progress

        # Update goal fixation state
        self.goal_fixated = progress == -1

        # Update time without successful progress
        self.progress_counter += 1

        # Update spatial progress
        self.update_spatial_progress()

        return progress

    def update_spatial_progress(self):

        if not self.spatial_enabled:
            self.spatial_stagnated = False
            return

        # Calculate distance from the anchor
        position = pygame.Vector2(self.x, self.y)

        distance = position.distance_to(
            self.anchor_position
        )

        # Record the furthest distance from the anchor
        self.anchor_max_distance = max(
            self.anchor_max_distance,
            distance
        )

        self.anchor_counter += 1

        # Check spatial progress after the specified interval
        if self.anchor_counter >= self.anchor_interval:

            self.spatial_stagnated = (
                self.anchor_max_distance < self.anchor_radius
            )

            # Create a new anchor for the next interval
            self.anchor_position = position
            self.anchor_counter = 0
            self.anchor_max_distance = 0

        # Clear spatial stagnation if the ant escapes
        # the current anchor radius
        elif distance >= self.anchor_radius:

            self.spatial_stagnated = False

    def check_reached_goal(self, map_image, goals):

        if not self.reached_goal:

            color = map_image.get_at((int(self.x), int(self.y)))[:3]

            for goal in goals:

                # Check the configured goal color
                if color != goal.color:
                    continue

                # Check which goal the ant is inside
                if (
                    goal.x - goal.size <= self.x <= goal.x + goal.size
                    and goal.y - goal.size <= self.y <= goal.y + goal.size
                ):

                    # Reached a depleted goal
                    if goal.counter <= 0:
                        return -1

                    # Successfully collected food
                    self.reached_goal = True
                    self.vector.rotate_ip(180)

                    goal.counter -= 1

                    return 1

        return 0

    def check_reached_nest(self, map_image, nest):

        if self.reached_goal:

            color = map_image.get_at((int(self.x), int(self.y)))[:3]

            if color == nest.color:

                if (
                    nest.x - nest.size <= self.x <= nest.x + nest.size
                    and nest.y - nest.size <= self.y <= nest.y + nest.size
                ):

                    self.reached_goal = False

                    # Increment the amount of food collected
                    nest.counter += 1

                    # Turn around and start searching again
                    self.vector.rotate_ip(180)

                    return 1

        return 0


    # --------------------------------------------------
    # Stagnation detection and behaviour
    # --------------------------------------------------

    def check_stagnation(self):

        # Check goal fixation
        if self.goal_fixation and self.goal_fixated:
            return True

        # Check search or return timeout
        if (
            self.progress_timeout is not None
            and self.progress_counter >= self.progress_timeout
        ):
            return True

        # Check spatial stagnation
        if self.spatial_enabled and self.spatial_stagnated:
            return True

        return False

    def update_stagnation(self):

        if self.stagnation_type != "individual":
            return

        # Handle recovery
        if self.stagnated:

            self.recovery_counter -= 1

            if self.recovery_counter <= 0:

                self.stagnated = False
                self.recovery_counter = self.recovery_duration

                self.reset_progress()

        # Check for stagnation
        elif self.check_stagnation():

            self.stagnated = True