import numpy as np
import matplotlib.pyplot as plt
from functools import partial
import time

# Import our modules
from cnn_model import load_and_preprocess_data, evaluate_model, create_model
import cnn_model  # To access eval_count
from genetic_algorithm import GeneticAlgorithm


def plot_optimization_history(ga_optimizer, save_path='optimization_history.png'):
    history = ga_optimizer.history
    generations = range(1, len(history['best_fitness']) + 1)
    
    plt.figure(figsize=(12, 6))
    
    # Plot fitness over generations (Higher is better - we're maximizing)
    plt.subplot(1, 2, 1)
    plt.plot(generations, history['best_fitness'], 'g-', linewidth=2, label='Best Fitness')
    plt.plot(generations, history['avg_fitness'], 'b--', linewidth=2, label='Average Fitness')
    plt.plot(generations, history['worst_fitness'], 'r:', linewidth=2, label='Worst Fitness')
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Fitness (Validation Accuracy)', fontsize=12)
    plt.title('Fitness Evolution (Maximization)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot accuracy over generations (same as fitness, just scaled to percentage)
    plt.subplot(1, 2, 2)
    best_acc = [f * 100 for f in history['best_fitness']]
    avg_acc = [f * 100 for f in history['avg_fitness']]
    plt.plot(generations, best_acc, 'g-', linewidth=2, label='Best Accuracy')
    plt.plot(generations, avg_acc, 'b--', linewidth=2, label='Average Accuracy')
    plt.xlabel('Generation', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('Accuracy Evolution', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nOptimization history plot saved to: {save_path}")
    plt.show()


def main():
    print("="*70)
    print("CNN HYPERPARAMETER OPTIMIZATION USING ELITIST GENETIC ALGORITHM")
    print("="*70)
    print("Fitness Function: Fitness(θ) = max(Accuracy_validation)")
    print("Optimization Goal: MAXIMIZE Validation Accuracy")
    print("="*70)
    
    # Load and preprocess data
    print("\n[1/4] Loading and preprocessing MNIST dataset...")
    X_train, y_train_cat, X_val, y_val_cat, X_test, y_test_cat = load_and_preprocess_data()
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Define hyperparameter bounds
    bounds = [
        (10, 30),    # x0: filters in conv layer 1
        (2, 3),      # x1: kernel size in conv layer 1
        (10, 20),    # x2: filters in conv layer 2
        (2, 3),      # x3: kernel size in conv layer 2
        (0.1, 0.3),  # x4: dropout rate
        (32, 64),    # x5: neurons in dense layer 1
        (16, 32),    # x6: neurons in dense layer 2
        (-5, -3)     # x7: learning rate (log scale)
    ]
    
    print("\n[2/4] Setting up Genetic Algorithm...")
    print("  Hyperparameter bounds:")
    print(f"    Filters L1: {bounds[0]}")
    print(f"    Kernel L1: {bounds[1]}")
    print(f"    Filters L2: {bounds[2]}")
    print(f"    Kernel L2: {bounds[3]}")
    print(f"    Dropout: {bounds[4]}")
    print(f"    Dense L1: {bounds[5]}")
    print(f"    Dense L2: {bounds[6]}")
    print(f"    Learning Rate (log): {bounds[7]}")
    
    # Initialize Genetic Algorithm
    ga = GeneticAlgorithm(
        bounds=bounds,
        population_size=20,      # Number of individuals per generation
        elite_size=2,             # Number of best individuals to preserve
        crossover_rate=0.85,      # Probability of crossover
        mutation_rate=0.15,       # Probability of mutation
        tournament_size=3,        # Tournament selection size
        max_generations=15,       # Number of generations
        random_seed=42            # For reproducibility
    )
    
    # Create objective function with fixed data
    objective_function = partial(
        evaluate_model,
        X_train=X_train,
        y_train_cat=y_train_cat,
        X_val=X_val,
        y_val_cat=y_val_cat
    )
    
    # Run optimization
    print("\n[3/4] Running optimization...")
    start_time = time.time()
    
    best_params, best_fitness = ga.optimize(objective_function, verbose=True)
    
    elapsed_time = time.time() - start_time
    
    # Display results
    print("\n[4/4] Optimization Results")
    print("="*70)
    print(f"Total evaluations: {cnn_model.eval_count}")
    print(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)")
    if cnn_model.eval_count > 0:
        print(f"Time per evaluation: {elapsed_time/cnn_model.eval_count:.2f} seconds")
    else:
        print(f"Time per evaluation: N/A (no evaluations recorded)")
    print("\nBest Configuration Found:")
    print(f"  Filters in Conv Layer 1: {int(round(best_params[0]))}")
    print(f"  Kernel Size in Conv Layer 1: {int(round(best_params[1]))}x{int(round(best_params[1]))}")
    print(f"  Filters in Conv Layer 2: {int(round(best_params[2]))}")
    print(f"  Kernel Size in Conv Layer 2: {int(round(best_params[3]))}x{int(round(best_params[3]))}")
    print(f"  Dropout Rate: {best_params[4]:.3f}")
    print(f"  Neurons in Dense Layer 1: {int(round(best_params[5]))}")
    print(f"  Neurons in Dense Layer 2: {int(round(best_params[6]))}")
    print(f"  Learning Rate: {10**best_params[7]:.6f}")
    print(f"\nBest Fitness (Validation Accuracy): {best_fitness*100:.2f}%")
    print(f"Error Rate: {(1-best_fitness)*100:.2f}%")
    print("="*70)
    
    # Plot optimization history
    print("\n[5/4] Generating optimization plots...")
    plot_optimization_history(ga)
    
    #Evaluate best model on test set
    print("\nEvaluating best model on test set...")
    from cnn_model import create_model
    best_model = create_model(best_params)
    best_model.fit(
        X_train, y_train_cat,
        epochs=10,  # Train longer for final evaluation
        batch_size=128,
        verbose=1,
        validation_data=(X_val, y_val_cat)
    )
    
    test_loss, test_accuracy = best_model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\nTest Set Performance:")
    print(f"  Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"  Test Loss: {test_loss:.6f}")
    
    # Save the best model
    best_model.save('best_model_ga_optimized.keras') 
    print('\nBest model saved to: best_model_ga_optimized.keras')
    
    print("\n" + "="*70)
    print("OPTIMIZATION COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    main()
