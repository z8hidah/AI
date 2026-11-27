"""Genetic Algorithm for the fictional six-stop delivery route assignment.
Run with: python ga_delivery_route.py
Only Python's standard library is required.
"""
import random

# Symmetric distances in kilometres from the assignment's fictional dataset.
DISTANCE = {
    "A": {"A": 0, "B": 4, "C": 8, "D": 6, "E": 7, "F": 9, "G": 5},
    "B": {"A": 4, "B": 0, "C": 5, "D": 7, "E": 3, "F": 8, "G": 6},
    "C": {"A": 8, "B": 5, "C": 0, "D": 4, "E": 6, "F": 3, "G": 7},
    "D": {"A": 6, "B": 7, "C": 4, "D": 0, "E": 5, "F": 6, "G": 8},
    "E": {"A": 7, "B": 3, "C": 6, "D": 5, "E": 0, "F": 4, "G": 6},
    "F": {"A": 9, "B": 8, "C": 3, "D": 6, "E": 4, "F": 0, "G": 5},
    "G": {"A": 5, "B": 6, "C": 7, "D": 8, "E": 6, "F": 5, "G": 0},
}
DEPOT = "A"
DELIVERY_STOPS = ["B", "C", "D", "E", "F", "G"]


def route_distance(chromosome):
    """Return full closed-tour distance, including both depot legs."""
    route = [DEPOT] + chromosome + [DEPOT]
    return sum(DISTANCE[left][right] for left, right in zip(route, route[1:]))


def make_initial_population(rng, population_size):
    """Create valid routes by shuffling each of the six delivery locations."""
    population = []
    for _ in range(population_size):
        route = DELIVERY_STOPS.copy()
        rng.shuffle(route)
        population.append(route)
    return population


def tournament_selection(population, rng, tournament_size=3):
    """Choose the shortest route from a random group of candidate parents."""
    contestants = rng.sample(population, tournament_size)
    return min(contestants, key=route_distance).copy()


def ordered_crossover(parent_one, parent_two, rng):
    """Ordered crossover (OX) returns a permutation with every stop once."""
    size = len(parent_one)
    left, right = sorted(rng.sample(range(size), 2))
    right += 1  # Use a half-open segment [left:right].
    child = [None] * size
    child[left:right] = parent_one[left:right]
    remaining = [stop for stop in parent_two if stop not in child]
    positions = list(range(right % size, size)) + list(range(0, right % size))
    empty_positions = [position for position in positions if child[position] is None]
    for position, stop in zip(empty_positions, remaining):
        child[position] = stop
    return child


def swap_mutation(chromosome, rng, mutation_rate=0.20):
    """Swap two delivery stops with the given per-route probability."""
    mutated = chromosome.copy()
    if rng.random() < mutation_rate:
        first, second = rng.sample(range(len(mutated)), 2)
        mutated[first], mutated[second] = mutated[second], mutated[first]
    return mutated


def run_genetic_algorithm(
    seed=42,
    population_size=80,
    generations=150,
    elite_count=2,
    tournament_size=3,
    mutation_rate=0.20,
):
    """Search for a short route and return best chromosome, distance, history."""
    rng = random.Random(seed)
    population = make_initial_population(rng, population_size)
    best_route = min(population, key=route_distance).copy()
    history = [route_distance(best_route)]

    for _ in range(generations):
        ranked = sorted(population, key=route_distance)
        next_population = [route.copy() for route in ranked[:elite_count]]

        while len(next_population) < population_size:
            parent_one = tournament_selection(population, rng, tournament_size)
            parent_two = tournament_selection(population, rng, tournament_size)
            child = ordered_crossover(parent_one, parent_two, rng)
            child = swap_mutation(child, rng, mutation_rate)
            next_population.append(child)

        population = next_population
        generation_best = min(population, key=route_distance)
        if route_distance(generation_best) < route_distance(best_route):
            best_route = generation_best.copy()
        history.append(route_distance(best_route))

    # Validate that the chromosome visits every delivery location exactly once.
    assert len(best_route) == len(DELIVERY_STOPS)
    assert sorted(best_route) == sorted(DELIVERY_STOPS)
    return best_route, route_distance(best_route), history


def main():
    seed = 42
    generations = 150
    best_route, best_distance, history = run_genetic_algorithm(
        seed=seed,
        population_size=80,
        generations=generations,
        elite_count=2,
        tournament_size=3,
        mutation_rate=0.20,
    )
    complete_route = [DEPOT] + best_route + [DEPOT]
    print("Genetic Algorithm - Delivery Route Optimisation")
    print(f"Random seed: {seed}")
    print(f"Generations: {generations}")
    print("Best route: " + " -> ".join(complete_route))
    print(f"Total distance: {best_distance} km")
    print(f"Best-so-far distance after generation 0: {history[0]} km")
    print(f"Best-so-far distance after generation {generations}: {history[-1]} km")


if __name__ == "__main__":
    main()
