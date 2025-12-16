import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras import backend as K
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# Set image data format
K.set_image_data_format('channels_last')

# Fix random seed for reproducibility
seed = 42
np.random.seed(seed)
tf.random.set_seed(seed)

# Global variable to track evaluations
eval_count = 0


def load_and_preprocess_data():
    # Load MNIST dataset
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    
    # Reshape and normalize data for 'channels_last' format
    X_train = X_train.reshape(X_train.shape[0], 28, 28, 1).astype('float32') / 255
    X_test = X_test.reshape(X_test.shape[0], 28, 28, 1).astype('float32') / 255
    
    # Split training data into train and validation sets (80-20 split)
    split_idx = int(0.8 * len(X_train))
    X_val = X_train[split_idx:]
    y_val = y_train[split_idx:]
    X_train = X_train[:split_idx]
    y_train = y_train[:split_idx]
    
    # Convert labels to one-hot encoding
    y_train_cat = to_categorical(y_train, num_classes=10)
    y_val_cat = to_categorical(y_val, num_classes=10)
    y_test_cat = to_categorical(y_test, num_classes=10)
    
    return X_train, y_train_cat, X_val, y_val_cat, X_test, y_test_cat


def create_model(params):
    # Extract and convert hyperparameters
    filters_1 = int(round(params[0]))
    kernel_size_1 = int(round(params[1]))
    filters_2 = int(round(params[2]))
    kernel_size_2 = int(round(params[3]))
    dropout_rate = params[4]  # No rounding needed
    dense_neurons_1 = int(round(params[5]))
    dense_neurons_2 = int(round(params[6]))
    learning_rate = 10 ** params[7]  # Convert from log scale
    
    # Build the model
    model = Sequential()
    
    # Convolutional Layer 1
    model.add(Conv2D(filters_1, 
                     (kernel_size_1, kernel_size_1), 
                     input_shape=(28, 28, 1), 
                     activation='relu', 
                     padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Convolutional Layer 2
    model.add(Conv2D(filters_2, 
                     (kernel_size_2, kernel_size_2), 
                     activation='relu', 
                     padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    
    # Dropout Layer
    model.add(Dropout(dropout_rate))
    
    # Flatten Layer
    model.add(Flatten())
    
    # Dense Layer 1
    model.add(Dense(dense_neurons_1, activation='relu'))
    
    # Dense Layer 2
    model.add(Dense(dense_neurons_2, activation='relu'))
    
    # Output Layer
    model.add(Dense(10, activation='softmax'))
    
    # Compile model
    model.compile(loss='categorical_crossentropy',
                  optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                  metrics=['accuracy'])
    
    return model


def evaluate_model(params, X_train, y_train_cat, X_val, y_val_cat, epochs=5):
    global eval_count
    eval_count += 1
    
    try:
        print(f"\n{'='*60}", flush=True)
        print(f"Evaluation {eval_count}:", flush=True)
        print(f"  Filters L1: {int(round(params[0]))}", flush=True)
        print(f"  Kernel L1: {int(round(params[1]))}x{int(round(params[1]))}", flush=True)
        print(f"  Filters L2: {int(round(params[2]))}", flush=True)
        print(f"  Kernel L2: {int(round(params[3]))}x{int(round(params[3]))}", flush=True)
        print(f"  Dropout: {params[4]:.3f}", flush=True)
        print(f"  Dense L1: {int(round(params[5]))} neurons", flush=True)
        print(f"  Dense L2: {int(round(params[6]))} neurons", flush=True)
        print(f"  Learning Rate: {10**params[7]:.6f}", flush=True)
        
        # Step 1: Model Instantiation
        # Dynamically construct CNN architecture based on hyperparameter vector 
        model = create_model(params)
        
        # Step 2: Compilation
        # Model is compiled in create_model() with Adam optimizer
        # using the specified learning rate from params[7]
        
        # Step 3: Training
        # Train model on training set for fixed number of epochs
        # Validation set is monitored during training
        history = model.fit(
            X_train, y_train_cat,
            epochs=epochs,
            batch_size=128,
            verbose=0,
            validation_data=(X_val, y_val_cat)
        )
        
        # Step 4: Evaluation and Fitness Retrieval
        # This is our fitness: Fitness(θ) = max(Accuracy_validation)
        fitness = max(history.history['val_accuracy'])
        
        print(f"  Fitness = max(Accuracy_val): {fitness:.4f} ({fitness*100:.2f}%)", flush=True)
        print(f"{'='*60}", flush=True)
        
        # Step 5: Resource Cleanup
        tf.keras.backend.clear_session()
        del model
        
        return fitness
    
    except Exception as e:
        print(f"\nError during evaluation: {str(e)}", flush=True)
        return 0.0  # Return worst possible fitness (0% accuracy) on error
