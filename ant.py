import pygame
import random

class Ant:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.color = (255, 0, 0)
        self.size = 5
        self.vector = pygame.math.Vector2(1, 0)
        self.randomness = 10
        self.look_ahead_distance = 10

        # Pheromone properties
        self.pheromone_color = (0, 0, 255)
        self.pheromone_size = 3

    def draw(self, surface):
        # Draw the ant
        pygame.draw.circle(
            surface, self.color, (self.x, self.y), self.size
        )

    def deposit_pheromone(self, surface):
        # Deposit pheromone at the ant's current position
        pygame.draw.circle(
            surface,
            self.pheromone_color,
            (int(self.x), int(self.y)),
            self.pheromone_size
        )

    def is_wall(self, screen, x, y):
        # Treat out-of-bounds positions as walls
        if not (0 <= x < screen.get_width() and
                0 <= y < screen.get_height()):
            return True

        # Check if the pixel is black
        return screen.get_at((int(x), int(y)))[:3] == (0, 0, 0)

    def update(self, screen):
        # Slightly rotate the direction for natural wandering
        angle = random.uniform(-self.randomness, self.randomness)
        self.vector.rotate_ip(angle)

        # Calculate the next position
        new_x = self.x + self.vector.x
        new_y = self.y + self.vector.y

        # Get the direction of movement
        direction = self.vector.normalize()

        # Calculate the look-ahead position
        look_x = new_x + direction.x * self.look_ahead_distance
        look_y = new_y + direction.y * self.look_ahead_distance

        # Check for walls before moving
        if (self.is_wall(screen, look_x, look_y) or
                self.is_wall(screen, new_x, new_y)):

            self.vector.rotate_ip(random.uniform(90, 270))
            return

        # Move only if the position is valid
        self.x = new_x
        self.y = new_y