import random
import math

# -------------------------
# Objective Function
# -------------------------
def objective_function(x):
    # Example: a non-linear function
    return x * math.sin(10 * math.pi * x) + 1


# -------------------------
# Fitness Function
# (Since we maximize, fitness = objective value)
# -------------------------
def fitness(x):
    return objective_function(x)


# -------------------------
# Initialize Population
# -------------------------
def initialize_population(size):
    # random values between -1 and 2
    return [random.uniform(-1, 2) for _ in range(size)]


# -------------------------
# Tournament Selection
# -------------------------
def tournament_selection(population):
    # pick 2 random individuals
    i1, i2 = random.sample(population, 2)
    
    # return the better one
    if fitness(i1) > fitness(i2):
        return i1
    else:
        return i2


# -------------------------
# Crossover (Blend)
# -------------------------
def crossover(parent1, parent2, prob=0.9):
    if random.random() < prob:
        alpha = random.random()    # blending weight
        child = alpha * parent1 + (1 - alpha) * parent2
        return child
    else:
        return parent1              # no crossover


# -------------------------
# Mutation
# -------------------------
def mutate(x, prob=0.1):
    if random.random() < prob:
        x += random.uniform(-0.1, 0.1)    # small random tweak
    return x


# -------------------------
# Main GA Loop
# -------------------------
def genetic_algorithm():
    POP_SIZE = 20
    GENERATIONS = 100

    # Step 1: Initialize population
    population = initialize_population(POP_SIZE)

    # Track best solution ever
    best_solution = None
    best_fitness = -999999

    for gen in range(GENERATIONS):

        new_population = []

        for _ in range(POP_SIZE):

            # Step 2: Selection
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)

            # Step 3: Crossover
            child = crossover(parent1, parent2)

            # Step 4: Mutation
            child = mutate(child)

            new_population.append(child)

        population = new_population

        # Track best in this generation
        current_best = max(population, key=fitness)

        if fitness(current_best) > best_fitness:
            best_fitness = fitness(current_best)
            best_solution = current_best

        if gen % 10 == 0:
            print(f"Generation {gen}: Best x = {best_solution:.4f}, f(x) = {best_fitness:.4f}")

    print("\nFinal Best Solution:")
    print(f"x = {best_solution:.6f}")
    print(f"f(x) = {best_fitness:.6f}")


# Run GA
genetic_algorithm()
