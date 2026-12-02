import pygame


class Nest:
    def __init__(self, nest_config):
        self.x = nest_config["x"]
        self.y = nest_config["y"]
        self.color = tuple(nest_config["color"])
        self.size = nest_config["size"]
        self.counter = nest_config["counter"]

        # Font properties
        font_config = nest_config["font"]

        self.font = pygame.font.SysFont(
            font_config["name"],
            font_config["size"],
            bold=font_config["bold"]
        )

        self.font_color = tuple(font_config["color"])

    def draw(self, surface):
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

        # Center the text inside the nest
        text_rect = text.get_rect(
            center=(self.x, self.y)
        )

        # Draw the text
        surface.blit(text, text_rect)