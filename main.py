import pygame
import random
from ant import Ant
from goal import Goal


# Initialize Pygame
pygame.init()

clock = pygame.time.Clock()

screen = pygame.display.set_mode((800, 600))

# Load the original map
map_image = pygame.image.load("map.png").convert()

# Create a map that stores pheromone trails
pheromone_map = map_image.copy()

# Create a semi-transparent copy of the original map
fade_map = map_image.copy()

# Higher values cause faster pheromone evaporation
evaporation_rate = 5
fade_map.set_alpha(evaporation_rate)

# Create ants
ants = []

for i in range(100):
    ant = Ant(400, 300)
    ants.append(ant)

# Create the goal
goal = Goal(700, 500)

running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Evaporate pheromones
    pheromone_map.blit(fade_map, (0, 0))

    # Draw the pheromone map
    screen.blit(pheromone_map, (0, 0))

    # Update, deposit pheromones and draw ants
    for ant in ants:
        ant.update(map_image)
        ant.deposit_pheromone(pheromone_map)
        ant.draw(screen)

    goal.draw(screen)

    pygame.display.flip()
    clock.tick(30)

pygame.quit()
