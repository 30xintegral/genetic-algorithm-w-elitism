# CNN Hyperparameter Optimization Using Genetic Algorithm with Elitism

## 📋 Project Overview

This project implements a **Genetic Algorithm (GA) with Elitism** to automatically optimize hyperparameters of a Convolutional Neural Network (CNN) for handwritten digit classification using the MNIST dataset.

Instead of manually tuning neural network parameters through trial and error, this automated optimization process systematically searches for the best configuration using evolutionary principles.

If you find any issues or problems related to this project please contact me via email in order to solving
---

## 🎯 Objectives

- Formulate machine learning hyperparameter tuning as an optimization problem
- Implement Genetic Algorithm with Elitism for real-world application
- Understand the impact of neural network hyperparameters on model performance
- Achieve high classification accuracy (target: 98%+) on MNIST dataset

---

## 📊 Dataset

**MNIST (Modified National Institute of Standards and Technology)**
- 70,000 grayscale images of handwritten digits (0-9)
- Image size: 28×28 pixels
- Training set: 60,000 images (split into 48,000 train + 12,000 validation)
- Test set: 10,000 images
- 10 classes (digits 0-9)

---

## 🏗️ CNN Architecture

The CNN has a **fixed architecture** with the following layers:

```
INPUT (28×28×1)
    ↓
CONV LAYER 1 (filters: x₀, kernel: x₁×x₁) + ReLU + MaxPool(2×2)
    ↓
CONV LAYER 2 (filters: x₂, kernel: x₃×x₃) + ReLU + MaxPool(2×2)
    ↓
DROPOUT (rate: x₄)
    ↓
FLATTEN
    ↓
DENSE LAYER 1 (neurons: x₅) + ReLU
    ↓
DENSE LAYER 2 (neurons: x₆) + ReLU
    ↓
OUTPUT LAYER (10 neurons) + Softmax
```

---

## 🔧 Hyperparameters Being Optimized

The GA optimizes **8 hyperparameters**:

| Parameter | Symbol | Range | Type | Description |
|-----------|--------|-------|------|-------------|
| Filters (Conv 1) | x₀ | [10, 30] | Integer | Number of filters in first convolutional layer |
| Kernel Size (Conv 1) | x₁ | [2, 3] | Integer | Kernel size (2×2 or 3×3) in first conv layer |
| Filters (Conv 2) | x₂ | [10, 20] | Integer | Number of filters in second convolutional layer |
| Kernel Size (Conv 2) | x₃ | [2, 3] | Integer | Kernel size (2×2 or 3×3) in second conv layer |
| Dropout Rate | x₄ | [0.1, 0.3] | Float | Dropout rate for regularization |
| Neurons (Dense 1) | x₅ | [32, 64] | Integer | Number of neurons in first dense layer |
| Neurons (Dense 2) | x₆ | [16, 32] | Integer | Number of neurons in second dense layer |
| Learning Rate | x₇ | [-5, -3] | Float (log) | Learning rate in log scale: 10^x₇ |

**Note:** All hyperparameters except dropout rate require integer conversion via rounding.

---

## 🧬 Genetic Algorithm Details

### Fitness Function

The core of the Elitist Genetic Algorithm (EGA) is the fitness function, which objectively quantifies the performance of each candidate hyperparameter vector (or "individual"). Since the optimization objective is to maximize classification performance, the fitness is defined as the maximum validation accuracy achieved by the resulting CNN model:

**Fitness(θ) = max(Accuracy_validation)**

### Fitness Evaluation Process

The evaluation process for each individual is computationally intensive, as it requires a full training cycle. The steps are strictly controlled to ensure a fair comparison:

1. **Model Instantiation**: The CNN architecture (number of convolutional layers, filters, dense layer size, dropout rate) is dynamically constructed based on the values encoded in θ.

2. **Compilation**: The model is compiled using the Adam optimizer, incorporating the specified learning rate.

3. **Training**: The model is trained on the training set for a fixed number of epochs (with optional early stopping).

4. **Evaluation and Fitness Retrieval**: The model's performance is continuously monitored on the validation set, and the maximum validation accuracy achieved across all epochs is recorded as the fitness score.

5. **Resource Cleanup**: To manage the computational budget, the model resources are explicitly cleared using `tf.keras.backend.clear_session()` after evaluation, preparing the environment for the next individual.

### Algorithm Components

**1. Population Initialization**
- Random individuals within bounds
- Population size: 20 (configurable)

**2. Fitness Evaluation**
- Fitness = max(validation_accuracy) 
- **Higher fitness = better performance**
- Each individual trains a CNN for up to 5 epochs (with early stopping)
- Early stopping prevents overfitting and saves computation time

**3. Selection**
- Tournament selection (tournament size: 3)
- **Best individual (highest fitness) from random tournament wins**

**4. Crossover**
- BLX-α crossover (α = 0.5)
- Crossover rate: 85%
- Good for continuous optimization

**5. Mutation**
- Gaussian mutation
- Mutation rate: 15%
- Adaptive strength: 10% of parameter range

**6. Elitism** ⭐
- Top 2 individuals automatically preserved
- Ensures best solutions never lost
- Key feature for stable convergence
- **Guarantees monotonic improvement in fitness**

### Evolution Process

```
Generation 0:
    Initialize 20 random individuals
    Evaluate all 20 → Get fitness scores (accuracy values)
    
Generation 1-15:
    Sort by fitness (descending - highest first)
    Keep 2 best (elites) - no re-evaluation
    Select 18 parents via tournament (prefer high fitness)
    Apply crossover (85% probability)
    Apply mutation (15% probability)
    Create 18 new offspring
    Evaluate only the 18 new offspring
    
Final:
    Return individual with highest fitness
```

### Total Evaluations

```
Initial Population: 20 evaluations
Generations 1-15: 15 × 18 = 270 evaluations
Total: 290 evaluations
```

---

### File Descriptions

**`cnn_model.py`**
- Loads and preprocesses MNIST data
- Defines CNN model creation function
- Implements fitness evaluation function
- Handles continuous → integer parameter conversion

**`genetic_algorithm.py`**
- Complete EGA implementation
- Population initialization
- Tournament selection (maximizes fitness)
- BLX-α crossover operator
- Gaussian mutation operator
- Elitism preservation
- History tracking for visualization
- Fitness maximization (higher is better)

**`main.py`**
- Integrates CNN and GA
- Runs optimization pipeline
- Generates visualization plots
- Evaluates best model on test set
- Saves optimized model

---

## 🚀 Installation

### Requirements

```bash
python >= 3.8
numpy >= 1.20.0
tensorflow >= 2.8.0
matplotlib >= 3.3.0
```
My installend dependencies
```
requires-python = ">=3.13"
dependencies = [
    "tensorflow (>=2.20.0,<3.0.0)",
    "matplotlib (>=3.10.7,<4.0.0)",
    "keras (>=3.12.0,<4.0.0)"
]
```

### Install Dependencies

```bash
# Using pip
pip install numpy tensorflow matplotlib

# Using poetry
poetry add numpy tensorflow matplotlib

# Using conda
conda install numpy tensorflow matplotlib
```

---

## 💻 Usage

### Basic Usage

```bash
python main.py
```

### With Poetry

```bash
poetry shell
poetry run python main.py
```
---

## ⚙️ Configuration

You can modify GA parameters in `main.py`:

```python
ga = GeneticAlgorithm(
    bounds=bounds,
    population_size=20,      # Individuals per generation
    elite_size=2,            # Best individuals to preserve
    crossover_rate=0.85,     # Probability of crossover
    mutation_rate=0.15,      # Probability of mutation
    tournament_size=3,       # Tournament selection size
    max_generations=15,      # Number of generations
    random_seed=42          # For reproducibility
)
```

### Quick Test Configuration (Faster)

For testing purposes, use smaller values:

```python
ga = GeneticAlgorithm(
    bounds=bounds,
    population_size=10,      # Reduced
    elite_size=2,
    max_generations=5,       # Reduced
    random_seed=42
)
```

This reduces evaluations from 290 to 50 (~15-30 minutes instead of 2-3 hours).

---

## 📊 Performance Metrics

### Fitness Function

```python
fitness = max(validation_accuracy)
```

- **Goal:** Maximize fitness (higher is better)
- **Range:** 0.0 (worst) to 1.0 (perfect)
- **Interpretation:** Fitness of 0.9883 = 98.83% accuracy

### Success Criteria

| Metric | Good | Very Good | Excellent |
|--------|------|-----------|-----------|
| Validation Accuracy | 97%+ | 98%+ | 99%+ |
| Fitness | >0.97 | >0.98 | >0.99 |

### Achieved Results

Our optimized model achieved:
- **Validation Accuracy: 98.83%** ✅
- **Test Accuracy: 98.92%** ✅
- **Error Rate: 1.17%**

Best hyperparameters found:
- Filters L1: 26, Kernel: 3×3
- Filters L2: 17, Kernel: 3×3
- Dropout: 0.250
- Dense neurons: 64 → 20
- Learning rate: 0.000997

### Data Split

| Set | Size | Purpose | When Used |
|-----|------|---------|-----------|
| Training | 48,000 | Train CNN | Every evaluation |
| Validation | 12,000 | GA fitness | Every evaluation |
| Test | 10,000 | Final assessment | Once at end |

---

## 📈 Visualization

The script generates `optimization_history.png` with:
- Fitness evolution over generations (maximization curve)
- Accuracy evolution over generations
- Best, average, and worst performance tracking
- Shows convergence of the evolutionary process

Expected behavior: Fitness values should **increase** over generations (higher is better).

---

**Actual runtime:**
- 290 evaluations on CPU: ~198 minutes (3.3 hours)
- Average per evaluation: ~41 seconds

---

## 🎓 Key Concepts

### Why Elitism?

Elitism ensures the best solutions are **never lost** during evolution:
- Without elitism: Best solution can be destroyed by crossover/mutation
- With elitism: Best N individuals pass unchanged to next generation
- Result: **Guaranteed monotonic improvement** or maintenance of best fitness
- In maximization: Fitness can only stay the same or increase

### Why Fitness Maximization?

We maximize fitness (validation accuracy) rather than minimize loss:
- **More intuitive**: Higher number = better performance
- **Direct interpretation**: 0.98 fitness = 98% accuracy
- **Aligns with biology**: "Fitter" individuals survive
- **Clearer goal**: Maximize accuracy is more natural than minimize error

### Why BLX-α Crossover?

BLX-α (Blend Crossover) is excellent for continuous optimization:
- Creates offspring in extended range around parents
- Better exploration than simple arithmetic crossover
- Parameter α controls exploration radius
- Well-suited for real-valued hyperparameters

### Why Validation Set for Fitness?

Using validation accuracy (not training) prevents overfitting:
- Training accuracy can be misleadingly high (memorization)
- Validation accuracy shows true generalization
- Test set remains unseen until final evaluation


## 🔬 Results Interpretation

### Example Best Configuration

```
Filters L1: 26        → High complexity (near upper bound of 30)
Kernel L1: 3×3        → Larger receptive field for spatial features
Filters L2: 17        → Moderate complexity
Kernel L2: 3×3        → Consistent larger kernel choice
Dropout: 0.250        → Moderate dropout (prevents overfitting)
Dense L1: 64          → Maximum neurons (at upper bound)
Dense L2: 20          → Moderate neurons
Learning Rate: 0.000997  → Near upper bound (faster learning)
```

This configuration balances:
- **Capacity** vs **Overfitting** (dropout helps)
- **Speed** vs **Accuracy** (higher learning rate, early stopping)
- **Complexity** vs **Efficiency** (moderate filter counts)

### Fitness Evolution Pattern

Expected pattern over generations:
```
Generation 1-5:   Rapid improvement (0.88 → 0.96)
Generation 6-10:  Moderate improvement (0.96 → 0.98)
Generation 11-15: Fine-tuning (0.98 → 0.988)
```

The fitness curve should show:
- **Steep initial climb**: Random search finds good regions
- **Gradual plateau**: Fine-tuning optimal parameters
- **No decrease**: Elitism guarantees monotonic improvement

---

## 📚 References

- **MNIST Dataset:** http://yann.lecun.com/exdb/mnist/
- **Genetic Algorithms:** Goldberg, D. E. (1989). Genetic Algorithms in Search, Optimization, and Machine Learning
- **BLX-α Crossover:** Eshelman, L. J., & Schaffer, J. D. (1993). Real-Coded Genetic Algorithms and Interval-Schemata
- **Elitism:** De Jong, K. A. (1975). An Analysis of the Behavior of a Class of Genetic Adaptive Systems
- **Early Stopping:** Prechelt, L. (1998). Early Stopping - But When? Neural Networks: Tricks of the Trade

---

## 📝 License

This project is for educational purposes as part of the Metaheuristic Algorithms course.

---

## 👥 Author
**Developer** Elvin Mahmudzada
**Course:** Metaheuristic Algorithms  
**Project:** Neural Network Hyperparameter Optimization Using Elitist Genetic Algorithm  
**Approach:** Fitness Maximization (Fitness(θ) = max(Accuracy_validation))

---

## 🙏 Acknowledgments

- TensorFlow/Keras team for the deep learning framework
- MNIST dataset creators (Yann LeCun et al.)
- Genetic Algorithm research community
- Elitist selection strategy pioneers

---

## 🎉 Results Summary

**Final Performance:**
- ✅ Validation Accuracy: **98.83%**
- ✅ Test Accuracy: **98.92%**
- ✅ Error Rate: **1.17%**
- ✅ Total Training Time: **~3.3 hours (290 evaluations)**

**Best Hyperparameters:**
- Conv Layers: 26 filters (3×3) → 17 filters (3×3)
- Dropout: 25.0%
- Dense Layers: 64 → 20 neurons
- Learning Rate: 0.000997

The Elitist Genetic Algorithm successfully optimized the CNN, achieving excellent performance on both validation and test sets! 🚀

---

## 📧 Contact

For questions or issues, please refer to course materials or contact the instructor.
