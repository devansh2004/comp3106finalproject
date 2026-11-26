
import pygame


class Goal:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.color = (0, 255, 0)
        self.size = 10

    def draw(self, surface):
        pygame.draw.circle(
            surface, self.color, (self.x, self.y), self.size
        )
