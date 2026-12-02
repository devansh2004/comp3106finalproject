import pygame


class Goal:
    def __init__(self, goal_config):
        self.id = goal_config["id"]
        self.x = goal_config["x"]
        self.y = goal_config["y"]
        self.color = tuple(goal_config["color"])
        self.size = goal_config["size"]
        self.counter = goal_config["counter"]

        # Attraction ring properties
        self.attraction_rings = []

        for ring in goal_config["attraction_rings"]:

            # Calculate the ring radius
            radius = self.size + ring["radius_offset"]

            # Calculate the ring color using the goal color
            strength = ring["strength"] / 255

            color = tuple(
                int(channel * strength)
                for channel in self.color
            )

            self.attraction_rings.append({
                "radius": radius,
                "color": color
            })

        # Sort rings from largest to smallest
        self.attraction_rings.sort(
            key=lambda ring: ring["radius"],
            reverse=True
        )

        # Font properties
        font_config = goal_config["font"]

        self.font = pygame.font.SysFont(
            font_config["name"],
            font_config["size"],
            bold=font_config["bold"]
        )

        self.font_color = tuple(font_config["color"])

    def draw(self, surface):
        # Draw attraction rings
        for ring in self.attraction_rings:
            pygame.draw.circle(
                surface,
                ring["color"],
                (self.x, self.y),
                ring["radius"]
            )

        # Draw the goal
        pygame.draw.circle(
            surface,
            self.color,
            (self.x, self.y),
            self.size
        )

    def draw_counter(self, surface):
        # Render the counter as text
        text = self.font.render(
            str(self.counter),
            True,
            self.font_color
        )

        # Center the text inside the goal
        text_rect = text.get_rect(
            center=(self.x, self.y)
        )

        # Draw the text
        surface.blit(text, text_rect)