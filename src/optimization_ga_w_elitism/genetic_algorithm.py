import numpy as np
from typing import Callable, List, Tuple


class GeneticAlgorithm:
    
    def __init__(
        self,
        bounds: List[Tuple[float, float]],
        population_size: int = 30,
        elite_size: int = 3,
        crossover_rate: float = 0.85,
        mutation_rate: float = 0.15,
        tournament_size: int = 3,
        max_generations: int = 20,
        random_seed: int = None
    ):
        
        self.bounds = np.array(bounds)
        self.dim = len(bounds)
        self.population_size = population_size
        self.elite_size = elite_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.max_generations = max_generations
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        # Statistics tracking
        self.best_solution = None
        self.best_fitness = float('-inf')  # Start with worst fitness (we're maximizing)
        self.history = {
            'best_fitness': [],
            'avg_fitness': [],
            'worst_fitness': []
        }
    
    def initialize_population(self) -> np.ndarray:
        population = np.random.uniform(
            low=self.bounds[:, 0],
            high=self.bounds[:, 1],
            size=(self.population_size, self.dim)
        )
        return population
    
    def tournament_selection(self, population: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        # Randomly select tournament_size individuals
        tournament_idx = np.random.choice(self.population_size, self.tournament_size, replace=False)
        tournament_fitness = fitness[tournament_idx]
        
        # Return the best individual from tournament (MAXIMUM fitness)
        winner_idx = tournament_idx[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()
    
    def blx_alpha_crossover(self, parent1: np.ndarray, parent2: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        offspring1 = np.zeros(self.dim)
        offspring2 = np.zeros(self.dim)
        
        for i in range(self.dim):
            # Calculate range
            min_val = min(parent1[i], parent2[i])
            max_val = max(parent1[i], parent2[i])
            range_val = max_val - min_val
            
            # Extend range by alpha
            lower = max(min_val - alpha * range_val, self.bounds[i, 0])
            upper = min(max_val + alpha * range_val, self.bounds[i, 1])
            
            # Generate offspring
            offspring1[i] = np.random.uniform(lower, upper)
            offspring2[i] = np.random.uniform(lower, upper)
        
        return offspring1, offspring2
    
    def gaussian_mutation(self, individual: np.ndarray, mutation_strength: float = 0.1) -> np.ndarray:
        mutated = individual.copy()
        
        for i in range(self.dim):
            if np.random.random() < self.mutation_rate:
                # Calculate mutation range
                range_val = self.bounds[i, 1] - self.bounds[i, 0]
                mutation = np.random.normal(0, mutation_strength * range_val)
                
                # Apply mutation and clip to bounds
                mutated[i] = np.clip(
                    mutated[i] + mutation,
                    self.bounds[i, 0],
                    self.bounds[i, 1]
                )
        
        return mutated
    
    def optimize(self, objective_function: Callable, verbose: bool = True) -> Tuple[np.ndarray, float]:
        # Initialize population
        population = self.initialize_population()
        fitness = np.array([objective_function(ind) for ind in population])
        
        # Track best solution (MAXIMUM fitness)
        best_idx = np.argmax(fitness)
        self.best_solution = population[best_idx].copy()
        self.best_fitness = fitness[best_idx]
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Starting Elitist Genetic Algorithm (EGA) Optimization")
            print(f"{'='*70}")
            print(f"Optimization Objective: MAXIMIZE Fitness")
            print(f"Fitness Function: Fitness(θ) = max(Accuracy_validation)")
            print(f"Population Size: {self.population_size}")
            print(f"Elite Size: {self.elite_size}")
            print(f"Max Generations: {self.max_generations}")
            print(f"Crossover Rate: {self.crossover_rate}")
            print(f"Mutation Rate: {self.mutation_rate}")
            print(f"{'='*70}\n")
        
        # Main EGA loop
        for generation in range(self.max_generations):
            # Sort population by fitness (best to worst - DESCENDING for maximization)
            sorted_idx = np.argsort(fitness)[::-1]  # Reverse for descending order
            population = population[sorted_idx]
            fitness = fitness[sorted_idx]
            
            # Update best solution (check if current best is better)
            if fitness[0] > self.best_fitness:
                self.best_fitness = fitness[0]
                self.best_solution = population[0].copy()
            
            # Record statistics
            self.history['best_fitness'].append(fitness[0])
            self.history['avg_fitness'].append(np.mean(fitness))
            self.history['worst_fitness'].append(fitness[-1])
            
            if verbose:
                print(f"\nGeneration {generation + 1}/{self.max_generations}")
                print(f"  Best Fitness: {fitness[0]:.6f} (Accuracy: {fitness[0]*100:.2f}%)")
                print(f"  Avg Fitness:  {np.mean(fitness):.6f} (Accuracy: {np.mean(fitness)*100:.2f}%)")
                print(f"  Worst Fitness: {fitness[-1]:.6f} (Accuracy: {fitness[-1]*100:.2f}%)")
            
            # Create new population
            new_population = []
            
            # Elitism: Keep best individuals (no changes, no re-evaluation needed)
            for i in range(self.elite_size):
                new_population.append(population[i].copy())
            
            # Generate offspring to fill rest of population
            while len(new_population) < self.population_size:
                # Selection
                parent1 = self.tournament_selection(population, fitness)
                parent2 = self.tournament_selection(population, fitness)
                
                # Crossover
                if np.random.random() < self.crossover_rate:
                    offspring1, offspring2 = self.blx_alpha_crossover(parent1, parent2)
                else:
                    offspring1, offspring2 = parent1.copy(), parent2.copy()
                
                # Mutation
                offspring1 = self.gaussian_mutation(offspring1)
                offspring2 = self.gaussian_mutation(offspring2)
                
                new_population.append(offspring1)
                if len(new_population) < self.population_size:
                    new_population.append(offspring2)
            
            # Replace population
            population = np.array(new_population)
            
            # Evaluate new population (skip elites as they're already evaluated)
            new_fitness = [fitness[i] if i < self.elite_size else objective_function(population[i]) 
                          for i in range(self.population_size)]
            fitness = np.array(new_fitness)
        
        # Final statistics
        if verbose:
            print(f"\n{'='*70}")
            print(f"Optimization Complete!")
            print(f"{'='*70}")
            print(f"Best Fitness: {self.best_fitness:.6f}")
            print(f"Best Accuracy: {self.best_fitness*100:.2f}%")
            print(f"\nBest Hyperparameters:")
            print(f"  Filters L1: {int(round(self.best_solution[0]))}")
            print(f"  Kernel L1: {int(round(self.best_solution[1]))}x{int(round(self.best_solution[1]))}")
            print(f"  Filters L2: {int(round(self.best_solution[2]))}")
            print(f"  Kernel L2: {int(round(self.best_solution[3]))}x{int(round(self.best_solution[3]))}")
            print(f"  Dropout: {self.best_solution[4]:.3f}")
            print(f"  Dense L1: {int(round(self.best_solution[5]))} neurons")
            print(f"  Dense L2: {int(round(self.best_solution[6]))} neurons")
            print(f"  Learning Rate: {10**self.best_solution[7]:.6f}")
            print(f"{'='*70}\n")
        
        return self.best_solution, self.best_fitness
