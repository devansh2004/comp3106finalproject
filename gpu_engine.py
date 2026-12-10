import math
import numpy as np
import taichi as ti


@ti.data_oriented
class GPUEngine:

    def __init__(
        self,
        config,
        wall_map,
        goal_map,
        nest_map,
        search_sources,
        goal_sources
    ):

        simulation = config["simulation"]
        ant = config["ant"]
        sensor = ant["sensor"]
        pheromones = config["pheromones"]
        stagnation = config["stagnation"]
        detection = stagnation["detection"]
        spatial = detection["spatial"]

        # Simulation properties
        self.seed = int(simulation["seed"]) % (2 ** 32)
        self.width = simulation["canvas_width"]
        self.height = simulation["canvas_height"]
        self.num_ants = simulation["num_ants"]
        self.num_goals = len(config["goals"])

        self.map_shape = (self.width, self.height)

        # Ant properties
        self.speed = float(ant["speed"])
        self.randomness = float(ant["randomness"])
        self.look_ahead_distance = float(
            ant["look_ahead_distance"]
        )

        self.pheromone_size = int(ant["pheromone_size"])

        # Sensor properties
        self.sensor_distance = float(sensor["distance"])
        self.sensor_angle = float(sensor["angle"])
        self.sensor_size = int(sensor["size"])
        self.nudge = float(sensor["nudge"])

        # Pheromone properties
        self.search_color = pheromones["search"]["color"]
        self.goal_color = pheromones["goal"]["color"]

        self.search_channel = self.search_color.index(
            max(self.search_color)
        )

        self.goal_channel = self.goal_color.index(
            max(self.goal_color)
        )

        self.search_strength = max(self.search_color)
        self.goal_strength = max(self.goal_color)

        self.search_evaporation = int(
            pheromones["search"]["evaporation_rate"]
        )

        self.goal_evaporation = int(
            pheromones["goal"]["evaporation_rate"]
        )

        # Stagnation properties
        self.stagnation_type = {
            "none": 0,
            "individual": 1,
            "swarm": 2
        }[stagnation["type"]]

        self.exploration_randomness = float(
            stagnation["exploration_randomness"]
        )

        self.exploration_nudge = float(
            stagnation["exploration_nudge"]
        )

        self.recovery_duration = int(
            stagnation["recovery_duration"]
        )

        self.swarm_threshold = float(
            stagnation["swarm_threshold"]
        )

        # Detection properties
        self.timeout_enabled = (
            detection["progress_timeout"] is not None
        )

        self.progress_timeout = int(
            detection["progress_timeout"] or 0
        )

        self.goal_fixation_enabled = detection["goal_fixation"]

        self.spatial_enabled = spatial["enabled"]

        self.anchor_interval = int(
            spatial["anchor_interval"]
        )

        self.anchor_radius = float(
            spatial["anchor_radius"]
        )

        self.total_food = sum(
            goal["counter"] for goal in config["goals"]
        )

        self.initial_nest_counter = config["nest"]["counter"]

        if self.num_ants <= 0:
            raise ValueError("GPU engine requires at least one ant")

        # ----------------------------------------------
        # GPU environment fields
        # ----------------------------------------------

        self.wall_map = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.goal_map = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.nest_map = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.search_sources = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.goal_sources = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.search_pheromones = ti.field(
            ti.i32, shape=self.map_shape
        )

        self.goal_pheromones = ti.field(
            ti.i32, shape=self.map_shape
        )

        # ----------------------------------------------
        # GPU ant fields
        # ----------------------------------------------

        self.positions = ti.Vector.field(
            2, ti.f32, shape=self.num_ants
        )

        self.directions = ti.Vector.field(
            2, ti.f32, shape=self.num_ants
        )

        self.reached_goal = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.stagnated = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.moved = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.progress = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.random_states = ti.field(
            ti.u32, shape=self.num_ants
        )

        # ----------------------------------------------
        # GPU stagnation fields
        # ----------------------------------------------

        self.progress_counter = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.recovery_counter = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.goal_fixated = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.spatial_stagnated = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.anchor_positions = ti.Vector.field(
            2, ti.f32, shape=self.num_ants
        )

        self.anchor_counter = ti.field(
            ti.i32, shape=self.num_ants
        )

        self.anchor_max_distance = ti.field(
            ti.f32, shape=self.num_ants
        )

        # ----------------------------------------------
        # GPU food fields
        # ----------------------------------------------

        self.goal_counters = ti.field(
            ti.i32, shape=max(1, self.num_goals)
        )

        self.goal_depletion_steps = ti.field(
            ti.i32, shape=max(1, self.num_goals)
        )

        self.nest_counter = ti.field(
            ti.i32, shape=()
        )

        # ----------------------------------------------
        # GPU swarm fields
        # ----------------------------------------------

        self.swarm_stagnated = ti.field(
            ti.i32, shape=()
        )

        self.swarm_recovery_counter = ti.field(
            ti.i32, shape=()
        )

        self.stagnated_count = ti.field(
            ti.i32, shape=()
        )

        # ----------------------------------------------
        # GPU statistics fields
        # ----------------------------------------------

        self.frame_count = ti.field(
            ti.i32, shape=()
        )

        self.completion_step = ti.field(
            ti.i32, shape=()
        )

        self.stagnation_events = ti.field(
            ti.i32, shape=()
        )

        self.exploratory_ant_steps = ti.field(
            ti.i32, shape=()
        )

        self.depleted_goal_contacts = ti.field(
            ti.i32, shape=()
        )

        # Upload environment to GPU
        self.wall_map.from_numpy(
            wall_map.astype(np.int32)
        )

        self.goal_map.from_numpy(
            goal_map.astype(np.int32)
        )

        self.nest_map.from_numpy(
            nest_map.astype(np.int32)
        )

        self.search_sources.from_numpy(
            search_sources.astype(np.int32)
        )

        self.goal_sources.from_numpy(
            goal_sources.astype(np.int32)
        )

        self.initialize(
            float(config["nest"]["x"]),
            float(config["nest"]["y"]),
            self.seed
        )

        # Upload initial goal counters
        for i, goal in enumerate(config["goals"]):

            self.goal_counters[i] = goal["counter"]

            self.goal_depletion_steps[i] = (
                0 if goal["counter"] == 0 else -1
            )

        self.nest_counter[None] = self.initial_nest_counter

        self.completion_step[None] = (
            0 if self.total_food == 0 else -1
        )

    # --------------------------------------------------
    # Seeded random-number generator
    # --------------------------------------------------

    @ti.func
    def initialize_random_state(self, i, seed):

        # Generate a unique seeded state for each ant
        state = seed + ti.cast(i + 1, ti.u32) * ti.u32(747796405)

        # Mix the initial seed
        state = (state ^ (state >> 16)) * ti.u32(0x7feb352d)
        state = (state ^ (state >> 15)) * ti.u32(0x846ca68b)
        state = state ^ (state >> 16)

        # Xorshift32 requires a nonzero state
        if state == 0:
            state = ti.u32(1)

        self.random_states[i] = state

    @ti.func
    def random_float(self, i):

        # Xorshift32 random-number generator
        state = self.random_states[i]

        state ^= state << 13
        state ^= state >> 17
        state ^= state << 5

        self.random_states[i] = state

        # Return a random float between 0 and 1
        return ti.cast(state >> 8, ti.f32) / 16777216.0

    # --------------------------------------------------
    # Initialization
    # --------------------------------------------------

    @ti.kernel
    def initialize(
        self,
        nest_x: ti.f32,
        nest_y: ti.f32,
        seed: ti.u32
    ):

        for i in range(self.num_ants):

            position = ti.Vector([nest_x, nest_y])

            self.positions[i] = position
            self.anchor_positions[i] = position

            # Random starting direction
            self.initialize_random_state(i, seed)

            angle = self.random_float(i) * 2.0 * math.pi

            self.directions[i] = ti.Vector([
                ti.cos(angle),
                ti.sin(angle)
            ])

            self.reached_goal[i] = 0
            self.stagnated[i] = 0
            self.moved[i] = 0
            self.progress[i] = 0

            self.reset_progress(i)

            self.recovery_counter[i] = self.recovery_duration

        self.frame_count[None] = 0

        self.swarm_stagnated[None] = 0

        self.swarm_recovery_counter[None] = (
            self.recovery_duration
        )

        self.stagnated_count[None] = 0
        self.stagnation_events[None] = 0
        self.exploratory_ant_steps[None] = 0
        self.depleted_goal_contacts[None] = 0

    # --------------------------------------------------
    # Movement helper functions
    # --------------------------------------------------

    @ti.func
    def rotate(self, direction, angle):

        radians = angle * math.pi / 180.0

        cosine = ti.cos(radians)
        sine = ti.sin(radians)

        return ti.Vector([
            direction.x * cosine - direction.y * sine,
            direction.x * sine + direction.y * cosine
        ])

    @ti.func
    def is_wall(self, position):

        result = 1

        if (
            0 <= position.x < self.width
            and 0 <= position.y < self.height
        ):

            x = ti.cast(position.x, ti.i32)
            y = ti.cast(position.y, ti.i32)

            result = self.wall_map[x, y]

        return result

    @ti.func
    def check_square(self, position, returning):

        total = 0
        count = 0

        center_x = ti.cast(position.x, ti.i32)
        center_y = ti.cast(position.y, ti.i32)

        for dx, dy in ti.ndrange(
            (-self.sensor_size, self.sensor_size + 1),
            (-self.sensor_size, self.sensor_size + 1)
        ):

            px = center_x + dx
            py = center_y + dy

            if (
                0 <= px < self.width
                and 0 <= py < self.height
            ):

                if returning:

                    total += self.search_pheromones[px, py]

                else:

                    total += self.goal_pheromones[px, py]

                count += 1

        strength = 0.0

        if count > 0:
            strength = ti.cast(total, ti.f32) / count

        return strength

    # --------------------------------------------------
    # Progress tracking
    # --------------------------------------------------

    @ti.func
    def reset_progress(self, i):

        self.progress_counter[i] = 0
        self.goal_fixated[i] = 0
        self.spatial_stagnated[i] = 0

        self.anchor_positions[i] = self.positions[i]

        self.anchor_counter[i] = 0
        self.anchor_max_distance[i] = 0.0

    @ti.func
    def update_spatial_progress(self, i):

        if ti.static(self.spatial_enabled):

            distance = (
                self.positions[i] - self.anchor_positions[i]
            ).norm()

            self.anchor_max_distance[i] = ti.max(
                self.anchor_max_distance[i],
                distance
            )

            self.anchor_counter[i] += 1

            if self.anchor_counter[i] >= self.anchor_interval:

                self.spatial_stagnated[i] = (
                    self.anchor_max_distance[i]
                    < self.anchor_radius
                )

                self.anchor_positions[i] = self.positions[i]

                self.anchor_counter[i] = 0
                self.anchor_max_distance[i] = 0.0

            elif distance >= self.anchor_radius:

                self.spatial_stagnated[i] = 0

        else:

            self.spatial_stagnated[i] = 0

    @ti.func
    def check_stagnation(self, i):

        result = 0

        if ti.static(self.goal_fixation_enabled):

            if self.goal_fixated[i]:
                result = 1

        if ti.static(self.timeout_enabled):

            if (
                self.progress_counter[i]
                >= self.progress_timeout
            ):
                result = 1

        if ti.static(self.spatial_enabled):

            if self.spatial_stagnated[i]:
                result = 1

        return result

    # --------------------------------------------------
    # Pheromone evaporation and permanent sources
    # --------------------------------------------------

    @ti.kernel
    def update_pheromone_maps(self):

        self.frame_count[None] += 1

        for x, y in self.search_pheromones:

            if (
                self.frame_count[None]
                % self.search_evaporation == 0
            ):

                self.search_pheromones[x, y] = ti.max(
                    0,
                    self.search_pheromones[x, y] - 1
                )

            if (
                self.frame_count[None]
                % self.goal_evaporation == 0
            ):

                self.goal_pheromones[x, y] = ti.max(
                    0,
                    self.goal_pheromones[x, y] - 1
                )

            # Permanent nest pheromone source
            if self.search_sources[x, y] >= 0:

                self.search_pheromones[x, y] = (
                    self.search_sources[x, y]
                )

            # Permanent goal pheromone sources
            if self.goal_sources[x, y] >= 0:

                self.goal_pheromones[x, y] = (
                    self.goal_sources[x, y]
                )

    # --------------------------------------------------
    # Parallel ant movement
    # --------------------------------------------------

    @ti.kernel
    def move_ants(self):

        for i in range(self.num_ants):

            # Synchronize swarm behaviour
            if ti.static(self.stagnation_type == 2):

                if (
                    self.stagnated[i]
                    and not self.swarm_stagnated[None]
                ):

                    self.reset_progress(i)

                self.stagnated[i] = self.swarm_stagnated[None]

            elif ti.static(self.stagnation_type == 0):

                self.stagnated[i] = 0

            randomness = self.randomness
            nudge = self.nudge

            # Select exploration or exploitation
            if self.stagnated[i]:

                randomness = self.exploration_randomness
                nudge = self.exploration_nudge

                ti.atomic_add(
                    self.exploratory_ant_steps[None], 1
                )

            position = self.positions[i]
            direction = self.directions[i]

            # Natural wandering
            angle = (
                self.random_float(i) * 2.0 - 1.0
            ) * randomness

            direction = self.rotate(
                direction, angle
            ).normalized()

            # Skip sensing when attraction is disabled
            if nudge != 0:

                left = self.rotate(
                    direction, -self.sensor_angle
                )

                right = self.rotate(
                    direction, self.sensor_angle
                )

                left_position = (
                    position + left * self.sensor_distance
                )

                front_position = (
                    position + direction * self.sensor_distance
                )

                right_position = (
                    position + right * self.sensor_distance
                )

                returning = self.reached_goal[i]

                left_strength = self.check_square(
                    left_position, returning
                )

                front_strength = self.check_square(
                    front_position, returning
                )

                right_strength = self.check_square(
                    right_position, returning
                )

                if (
                    left_strength > front_strength
                    and left_strength > right_strength
                ):

                    direction = self.rotate(
                        direction, -nudge
                    )

                elif (
                    right_strength > front_strength
                    and right_strength > left_strength
                ):

                    direction = self.rotate(
                        direction, nudge
                    )

            direction = direction.normalized()

            # Calculate next position
            new_position = (
                position + direction * self.speed
            )

            look_ahead = (
                new_position
                + direction * self.look_ahead_distance
            )

            self.moved[i] = 0

            # Handle wall collisions
            if (
                self.is_wall(new_position)
                or self.is_wall(look_ahead)
            ):

                bounce_angle = (
                    90.0 + self.random_float(i) * 180.0
                )

                direction = self.rotate(
                    direction, bounce_angle
                )

            else:

                self.positions[i] = new_position
                self.moved[i] = 1

            self.directions[i] = direction.normalized()

    # --------------------------------------------------
    # Parallel food collection and delivery
    # --------------------------------------------------

    @ti.kernel
    def collect_and_deliver_food(self):

        for i in range(self.num_ants):

            self.progress[i] = 0

            if self.moved[i]:

                position = self.positions[i]

                x = ti.cast(position.x, ti.i32)
                y = ti.cast(position.y, ti.i32)

                # Returning ant
                if self.reached_goal[i]:

                    if self.nest_map[x, y] == 1:

                        ti.atomic_add(
                            self.nest_counter[None], 1
                        )

                        self.reached_goal[i] = 0

                        self.directions[i] = (
                            -self.directions[i]
                        )

                        self.progress[i] = 1

                # Searching ant
                else:

                    goal_id = self.goal_map[x, y]

                    if goal_id >= 0:

                        # Atomically claim one piece of food
                        previous_food = ti.atomic_sub(
                            self.goal_counters[goal_id],
                            1
                        )

                        if previous_food > 0:

                            self.reached_goal[i] = 1

                            self.directions[i] = (
                                -self.directions[i]
                            )

                            self.progress[i] = 1

                        else:

                            # Restore unsuccessful subtraction
                            ti.atomic_add(
                                self.goal_counters[goal_id],
                                1
                            )

                            self.progress[i] = -1

                            ti.atomic_add(
                                self.depleted_goal_contacts[None],
                                1
                            )

    # --------------------------------------------------
    # Parallel individual progress and recovery
    # --------------------------------------------------

    @ti.kernel
    def update_progress_and_stagnation(self):

        for i in range(self.num_ants):

            progress = self.progress[i]

            if progress == 1:

                self.reset_progress(i)

            elif ti.static(self.stagnation_type != 0):

                if not self.stagnated[i]:

                    self.goal_fixated[i] = (
                        progress == -1
                    )

                    self.progress_counter[i] += 1

                    self.update_spatial_progress(i)

            # Individual recovery
            if ti.static(self.stagnation_type == 1):

                if self.stagnated[i]:

                    self.recovery_counter[i] -= 1

                    if self.recovery_counter[i] <= 0:

                        self.stagnated[i] = 0

                        self.recovery_counter[i] = (
                            self.recovery_duration
                        )

                        self.reset_progress(i)

                elif self.check_stagnation(i):

                    self.stagnated[i] = 1

                    self.recovery_counter[i] = (
                        self.recovery_duration
                    )

                    ti.atomic_add(
                        self.stagnation_events[None], 1
                    )

    # --------------------------------------------------
    # Swarm stagnation
    # --------------------------------------------------

    @ti.kernel
    def count_stagnated_ants(self):

        self.stagnated_count[None] = 0

        for i in range(self.num_ants):

            if self.check_stagnation(i):

                ti.atomic_add(
                    self.stagnated_count[None], 1
                )

    @ti.kernel
    def update_swarm_stagnation(self):

        if self.swarm_stagnated[None]:

            self.swarm_recovery_counter[None] -= 1

            if self.swarm_recovery_counter[None] <= 0:

                self.swarm_stagnated[None] = 0

                self.swarm_recovery_counter[None] = (
                    self.recovery_duration
                )

        else:

            proportion = (
                ti.cast(self.stagnated_count[None], ti.f32)
                / self.num_ants
            )

            if proportion >= self.swarm_threshold:

                self.swarm_stagnated[None] = 1

                self.stagnation_events[None] += 1

    # --------------------------------------------------
    # Parallel pheromone deposition
    # --------------------------------------------------

    @ti.kernel
    def deposit_pheromones(self):

        for i in range(self.num_ants):

            position = self.positions[i]

            center_x = ti.cast(position.x, ti.i32)
            center_y = ti.cast(position.y, ti.i32)

            radius = self.pheromone_size

            for dx, dy in ti.ndrange(
                (-radius, radius + 1),
                (-radius, radius + 1)
            ):

                if dx * dx + dy * dy <= radius * radius:

                    x = center_x + dx
                    y = center_y + dy

                    if (
                        0 <= x < self.width
                        and 0 <= y < self.height
                    ):

                        if self.reached_goal[i]:

                            ti.atomic_max(
                                self.goal_pheromones[x, y],
                                self.goal_strength
                            )

                        else:

                            ti.atomic_max(
                                self.search_pheromones[x, y],
                                self.search_strength
                            )

    # --------------------------------------------------
    # Completion tracking
    # --------------------------------------------------

    @ti.kernel
    def update_completion(self):

        for i in range(self.num_goals):

            if (
                self.goal_counters[i] == 0
                and self.goal_depletion_steps[i] == -1
            ):

                self.goal_depletion_steps[i] = (
                    self.frame_count[None]
                )

        if self.completion_step[None] == -1:

            delivered = (
                self.nest_counter[None]
                - self.initial_nest_counter
            )

            if delivered >= self.total_food:

                self.completion_step[None] = (
                    self.frame_count[None]
                )

    # --------------------------------------------------
    # Main GPU update
    # --------------------------------------------------

    def update(self):

        self.update_pheromone_maps()

        self.move_ants()

        self.collect_and_deliver_food()

        self.update_progress_and_stagnation()

        if self.stagnation_type == 2:

            self.count_stagnated_ants()

            self.update_swarm_stagnation()

        self.deposit_pheromones()

        self.update_completion()

    # --------------------------------------------------
    # Extract GPU results
    # --------------------------------------------------

    def get_stats(self):

        ti.sync()

        return {
            "frame_count": int(self.frame_count[None]),

            "nest_counter": int(self.nest_counter[None]),

            "goal_counters": (
                self.goal_counters.to_numpy()[:self.num_goals]
            ),

            "goal_depletion_steps": (
                self.goal_depletion_steps.to_numpy()[:self.num_goals]
            ),

            "food_in_transit": int(
                self.reached_goal.to_numpy().sum()
            ),

            "completion_step": int(
                self.completion_step[None]
            ),

            "stagnation_events": int(
                self.stagnation_events[None]
            ),

            "exploratory_ant_steps": int(
                self.exploratory_ant_steps[None]
            ),

            "depleted_goal_contacts": int(
                self.depleted_goal_contacts[None]
            )
        }