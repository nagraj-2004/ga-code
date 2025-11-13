.genetic algorithm
import random
import math

# --- Genetic Algorithm Implementation --- #

# Function to optimize (you can change this)
def objective_function(x):
    # Example: maximize f(x) = x * sin(10 * pi * x) + 2.0
    return x * math.sin(10 * math.pi * x) + 2.0

# Create initial population
def initialize_population(pop_size, bounds):
    return [random.uniform(bounds[0], bounds[1]) for _ in range(pop_size)]

# Fitness function (maximize or minimize)
def fitness(x, maximize=True):
    val = objective_function(x)
    return val if maximize else -val

# Selection (tournament)
def selection(pop, maximize=True):
    i, j = random.sample(range(len(pop)), 2)
    if fitness(pop[i], maximize) > fitness(pop[j], maximize):
        return pop[i]
    else:
        return pop[j]

# Crossover (single-point) 
# Note: This is actually a blended crossover as implemented
def crossover(parent1, parent2, crossover_rate=0.9):
    if random.random() < crossover_rate:
        alpha = random.random()
        child = alpha * parent1 + (1 - alpha) * parent2
        return child
    else:
        return parent1

# Mutation
def mutate(x, mutation_rate=0.1, bounds=(-1, 2)):
    if random.random() < mutation_rate:
        x = x + random.uniform(-0.1, 0.1)
        x = max(bounds[0], min(bounds[1], x))
    return x

# Main GA function
def genetic_algorithm(pop_size=50, generations=100, bounds=(-1, 2), maximize=True):
    # Initialize population
    population = initialize_population(pop_size, bounds)

    best = population[0]
    for gen in range(generations):
        new_population = []
        for _ in range(pop_size):
            parent1 = selection(population, maximize)
            parent2 = selection(population, maximize)
            child = crossover(parent1, parent2)
            child = mutate(child, bounds=bounds)
            new_population.append(child)
        population = new_population

        # Track best solution
        for ind in population:
            if fitness(ind, maximize) > fitness(best, maximize):
                best = ind
        
        if gen % 10 == 0:
            print(f"Generation {gen}, Best: x={best:.5f}, f(x)={objective_function(best):.5f}")

    return best

# Run the GA
best_solution = genetic_algorithm()
print("\nOptimal Solution Found:")
print(f"x = {best_solution:.5f}, f(x) = {objective_function(best_solution):.5f}")



2.N-Queens problem?
import random

# ----------------------------
# Fitness function
# ----------------------------
def fitness(state):
    """Calculate number of non-attacking pairs of queens."""
    n = len(state)
    total_pairs = n * (n - 1) // 2
    attacking = 0
    for i in range(n):
        for j in range(i + 1, n):
            # Check for horizontal or diagonal attack
            if state[i] == state[j] or abs(state[i] - state[j]) == abs(i - j):
                attacking += 1
    return total_pairs - attacking

# ----------------------------
# Generate a random state
# ----------------------------
def random_state(n):
    """Generate a random board configuration."""
    # State is a list where index is column, value is row
    return [random.randint(0, n - 1) for _ in range(n)]

# ----------------------------
# Get neighbors
# ----------------------------
def get_neighbors(state):
    """Generate all possible neighbors by moving one queen in its column."""
    neighbors = []
    n = len(state)
    for col in range(n):
        for row in range(n):
            if state[col] != row:
                neighbor = list(state)
                neighbor[col] = row
                neighbors.append(neighbor)
    return neighbors

# ----------------------------------------------
# Hill Climbing Algorithm (Steepest Ascent)
# ----------------------------------------------
def hill_climbing(n):
    current = random_state(n)
    current_fitness = fitness(current)

    while True:
        neighbors = get_neighbors(current)
        if not neighbors:
            break

        # Find the best neighbor
        neighbor = max(neighbors, key=lambda x: fitness(x))
        neighbor_fitness = fitness(neighbor)

        if neighbor_fitness <= current_fitness:
            break  # Local maxima reached
        
        # Move to the better neighbor
        current, current_fitness = neighbor, neighbor_fitness
    
    return current, current_fitness

# ----------------------------------
# Random-Restarts Hill Climbing
# ----------------------------------
def random_restart_hill_climbing(n, max_restarts=1000):
    best_solution = None
    best_fitness = -1
    goal_fitness = (n * (n - 1)) // 2  # Max possible fitness

    for restart in range(max_restarts):
        solution, score = hill_climbing(n)
        
        if score > best_fitness:
            best_solution, best_fitness = solution, score

        # Check if a perfect solution is found
        if best_fitness == goal_fitness:
            print(f"Solution found after {restart+1} restarts")
            return best_solution, best_fitness
    
    print("Max restarts reached, best solution found so far")
    return best_solution, best_fitness

# ----------------------------
# Board Display
# ----------------------------
def print_board(state):
    """Print the chessboard with queens."""
    n = len(state)
    for row in range(n):
        line = ""
        for col in range(n):
            if state[col] == row:
                line += " Q "
            else:
                line += " . "
        print(line)
    print("\n")

# ----------------------------
# Run for N-Queens
# ----------------------------
if __name__ == "__main__":
    N = 8  # Set the board size (e.g., 8 for 8-Queens)
    solution, score = random_restart_hill_climbing(N, max_restarts=500)

    print(f"\nFinal Solution (row positions of queens):", solution)
    print(f"Fitness (non-attacking pairs):", score)
    
    if score == (N * (N - 1)) // 2:
        print("Valid Solution Found")
    else:
        print("Local Maxima but Best Found")

    print("\nVisual Board:")
    print_board(solution)

3.acceptance criterion

import numpy as np
import math
import random
import matplotlib.pyplot as plt

# ----------------------------
# Utility Functions
# ----------------------------

def euclidean_distance_matrix(coords):
    """Compute pairwise Euclidean distances for a set of coordinates."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))

def tour_length(route, dist_matrix):
    """Compute total length of a tour."""
    n = len(route)
    # Sum distances between consecutive cities, wrapping around at the end
    return sum([dist_matrix[route[i], route[(i+1) % n]] for i in range(n)])

def two_opt_swap(route):
    """Perform a 2-opt swap: reverse a subsequence of the tour."""
    # Pick two distinct indices
    a, b = sorted(random.sample(range(len(route)), 2))
    # Create the new route by reversing the segment between a and b (inclusive of a, exclusive of b+1)
    new_route = route[:a] + route[a:b+1][::-1] + route[b+1:]
    return new_route

# ----------------------------
# Simulated Annealing Algorithm
# ----------------------------

def simulated_annealing(coords, T0=100, Tmin=1e-3, alpha=0.995, max_iter=20000):
    n = len(coords)
    dist_matrix = euclidean_distance_matrix(coords)

    # Initialize with a random route
    route = list(range(n))
    random.shuffle(route)
    
    # Initialize best and current states
    best_route = route[:]
    best_cost = tour_length(route, dist_matrix)
    current_cost = best_cost
    
    T = T0
    history = [best_cost]

    for it in range(max_iter):
        # Generate a neighbor by 2-opt swap
        candidate = two_opt_swap(route)
        candidate_cost = tour_length(candidate, dist_matrix)
        
        # Calculate cost difference
        delta = candidate_cost - current_cost

        # Acceptance criterion
        if delta < 0 or random.random() < math.exp(-delta / T):
            # Accept the new route
            route = candidate
            current_cost = candidate_cost
            
            # Update best-so-far if current is better
            if current_cost < best_cost:
                best_cost = current_cost
                best_route = route[:]

        # Store history
        history.append(best_cost)

        # Cool down
        T *= alpha
        if T < Tmin:
            break
            
    return best_route, best_cost, history

# ----------------------------
# Run
# ----------------------------

if __name__ == "__main__":
    # Generate random cities
    np.random.seed(42)
    coords = np.random.rand(30, 2) * 100  # 30 cities in 100x100 grid

    # Run the algorithm
    best_route, best_cost, history = simulated_annealing(coords)

    print(f"Best tour length: {best_cost:.2f}")

    # Plot progress
    plt.figure(figsize=(6, 4))
    plt.plot(history)
    plt.xlabel("Iteration")
    plt.ylabel("Best Tour Length")
    plt.title("Simulated Annealing Progress")
    plt.show()

    # Plot final tour
    plt.figure(figsize=(6, 6))
    # Reorder coordinates based on the best route
    ordered_coords = coords[best_route + [best_route[0]]]
    plt.plot(ordered_coords[:, 0], ordered_coords[:, 1], 'o-', markersize=8)
    plt.title(f"Final Tour (Length = {best_cost:.2f})")
    plt.show()

4.Ant Colony Optimization for TSP
import numpy as np
import random

# Distance matrix
distances = np.array([
    [0, 2, 9, 10],
    [2, 0, 6, 4],
    [9, 6, 0, 8],
    [10, 4, 8, 0]
])

# Get number of cities
n = distances.shape[0]

# Parameters
alpha = 1  # Pheromone importance
beta = 2   # Heuristic (distance) importance
rho = 0.1  # Evaporation rate
Q = 100    # Pheromone deposit factor
n_ants = 4
n_iterations = 20

# Initialize pheromone
pheromone = np.ones((n, n))

def tour_length(tour):
    """Calculate the total length of a given tour."""
    # Sum distances between consecutive cities, wrapping around at the end
    return sum([distances[tour[i], tour[(i+1)%n]] for i in range(n)])

# Initialize best tour and its length
best_tour = None
best_len = float('inf')

# Main algorithm loop
for it in range(n_iterations):
    all_tours = []
    
    # Ant loop: build a tour for each ant
    for k in range(n_ants):
        # Start at a random city
        start = random.randint(0, n-1)
        tour = [start]
        visited = set(tour)
        
        # Tour construction loop
        while len(tour) < n:
            i = tour[-1]  # Current city
            probs = []
            
            # Calculate probabilities for unvisited cities
            for j in range(n):
                if j not in visited:
                    # (pheromone^alpha) * (heuristic^beta)
                    # Heuristic (eta) = 1 / distance
                    tau = pheromone[i, j]**alpha
                    eta = (1.0 / (distances[i, j] + 1e-12))**beta # Add 1e-12 to avoid division by zero
                    probs.append((j, tau * eta))
            
            # Roulette wheel selection
            total = sum(val for _, val in probs)
            r = random.random() * total
            cum = 0
            
            for j, val in probs:
                cum += val
                if r <= cum:
                    tour.append(j)
                    visited.add(j)
                    break
        
        all_tours.append(tour)

    # --- Pheromone Update ---
    
    # Evaporation
    pheromone *= (1 - rho)

    # Deposit
    for tour in all_tours:
        L = tour_length(tour)
        
        # Update best tour found so far
        if L < best_len:
            best_len = L
            best_tour = tour
        
        # Add new pheromone to the paths of this tour
        deposit = Q / L
        for i in range(n):
            a, b = tour[i], tour[(i+1)%n]
            pheromone[a, b] += deposit
            pheromone[b, a] += deposit # Assuming symmetric paths

    print(f"Iter {it+1}: best length = {best_len}")

print("\nBest tour:", best_tour)
print("Length =", best_len)


5.Graph Coloring using Genetic Algorithm

import numpy as np
import matplotlib.pyplot as plt

# --- Fitness Function: Minimize Color Conflicts ---
def fitness_function(chromosome, adjacency_matrix):
    conflicts = 0
    for i in range(len(chromosome)):
        for j in range(len(chromosome)):
            if adjacency_matrix[i][j] == 1 and chromosome[i] == chromosome[j]:
                conflicts += 1
    return 1 / (1 + conflicts)  # Higher fitness for fewer conflicts

# --- Selection (Roulette Wheel) ---
def selection(population, fitness_values):
    probs = fitness_values / np.sum(fitness_values)
    idx = np.random.choice(len(population), size=2, p=probs, replace=False)
    return population[idx[0]], population[idx[1]]

# --- Crossover (Uniform) ---
def crossover(parent1, parent2):
    mask = np.random.rand(len(parent1)) < 0.5
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2

# --- Mutation (Random Recoloring) ---
def mutate(chromosome, num_colors, mutation_rate=0.1):
    for i in range(len(chromosome)):
        if np.random.rand() < mutation_rate:
            chromosome[i] = np.random.randint(0, num_colors)
    return chromosome

# --- Main Genetic Algorithm ---
def genetic_graph_coloring(adjacency_matrix, num_colors=4, pop_size=50, generations=100):
    num_nodes = len(adjacency_matrix)
    population = [np.random.randint(0, num_colors, size=num_nodes) for _ in range(pop_size)]
    best_fitness_history = []

    for gen in range(generations):
        fitness_values = np.array([fitness_function(ind, adjacency_matrix) for ind in population])
        best_fitness = np.max(fitness_values)
        best_fitness_history.append(best_fitness)

        new_population = []
        for _ in range(pop_size // 2):
            p1, p2 = selection(population, fitness_values)
            c1, c2 = crossover(p1, p2)
            new_population.append(mutate(c1, num_colors))
            new_population.append(mutate(c2, num_colors))
        population = new_population

    best_idx = np.argmax(fitness_values)
    return population[best_idx], best_fitness, best_fitness_history

# --- Example Graph (Adjacency Matrix) ---
adjacency_matrix = np.array([
    [0, 1, 1, 0, 0],
    [1, 0, 1, 1, 0],
    [1, 1, 0, 1, 1],
    [0, 1, 1, 0, 1],
    [0, 0, 1, 1, 0]
])

best_solution, best_fit, history = genetic_graph_coloring(adjacency_matrix, num_colors=3, generations=200)

print("Best Coloring:", best_solution)
print("Best Fitness:", best_fit)

# --- Plot Convergence Curve ---
plt.plot(history)
plt.title("Convergence Curve (Graph Coloring using GA)")
plt.xlabel("Generations")
plt.ylabel("Best Fitness")
plt.grid(True)
plt.show()

