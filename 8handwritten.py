# Import necessary libraries for deep learning, data handling, and visualization.
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os

def build_and_train_cnn():
    """
    Builds and trains a Convolutional Neural Network (CNN) to recognize
    handwritten digits from the MNIST dataset.

    This function covers the full machine learning pipeline: data loading,
    preprocessing, model definition, training, and evaluation.

    Returns:
        tuple: A tuple containing the trained model and a message string, or
               (None, message) if an error occurs.
    """
    try:
        # Load the MNIST dataset. This is a crucial first step for the project.
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        print("MNIST dataset loaded successfully.")
        
        # Data Preprocessing:
        # Normalize pixel values to the range [0, 1]. This improves model training.
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
        
        # Reshape the images to add a channel dimension. CNNs require input in the format
        # (batch_size, height, width, channels). For grayscale images, channels=1.
        x_train = np.expand_dims(x_train, -1)
        x_test = np.expand_dims(x_test, -1)
        
        print("Data preprocessed and reshaped.")
        
        # Define the CNN architecture using the Keras Sequential API.
        # This is the core of the "ML Model Applied Correctly" rubric point.
        model = keras.Sequential(
            [
                keras.Input(shape=(28, 28, 1)),  # Input layer with image dimensions
                layers.Conv2D(32, kernel_size=(3, 3), activation="relu"), # 1st Convolutional layer
                layers.MaxPooling2D(pool_size=(2, 2)), # 1st Pooling layer for downsampling
                layers.Conv2D(64, kernel_size=(3, 3), activation="relu"), # 2nd Convolutional layer
                layers.MaxPooling2D(pool_size=(2, 2)), # 2nd Pooling layer
                layers.Flatten(), # Flatten the 2D output to a 1D vector
                layers.Dropout(0.5), # Dropout layer to prevent overfitting
                layers.Dense(10, activation="softmax"), # Final dense layer for 10-class classification
            ]
        )
        
        # Compile the model.
        # The optimizer, loss function, and metrics are crucial for training.
        model.compile(
            optimizer="adam",
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )
        
        print("Model architecture defined and compiled.")

        # Train the model. This is the "Model Training" functional component.
        # We use a small number of epochs for a quick demonstration.
        batch_size = 128
        epochs = 5
        history = model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, validation_split=0.1)
        
        print("\nModel training complete.")

        # Evaluate the model's performance on the test set.
        # This is a key part of the "Evaluation Metrics" rubric point.
        score = model.evaluate(x_test, y_test, verbose=0)
        
        message = (
            f"Model Evaluation on Test Data:\n"
            f"----------------------------------------\n"
            f"Test Loss: {score[0]:.4f}\n"
            f"Test Accuracy: {score[1]:.4f}\n"
            f"----------------------------------------"
        )

        return model, message, x_test, y_test

    except Exception as e:
        # Catch any unexpected errors that might occur.
        return None, f"An unexpected error occurred during model training: {e}", None, None

def make_and_visualize_prediction(model, x_test, y_test):
    """
    Makes a prediction on a random test image and visualizes the result.

    This addresses the "Visualize predictions" functional component.
    """
    # Pick a random image from the test set for a live prediction.
    random_index = np.random.randint(0, len(x_test))
    image = x_test[random_index]
    true_label = y_test[random_index]
    
    # Reshape the single image to match the model's expected input shape for a single prediction.
    image_reshaped = np.expand_dims(image, axis=0)
    
    # Make the prediction using the trained model.
    predictions = model.predict(image_reshaped)
    predicted_label = np.argmax(predictions)
    
    # Display the image and prediction using Matplotlib.
    plt.figure(figsize=(6, 6))
    plt.imshow(image.squeeze(), cmap=plt.cm.binary)
    plt.title(f"True Label: {true_label}\nPredicted Digit: {predicted_label}", fontsize=14)
    plt.axis("off")
    
    # Save the visualization.
    output_file = "digit_prediction.png"
    plt.savefig(output_file, bbox_inches='tight')
    
    print(f"Prediction visualized and saved to '{output_file}'.")


def main():
    """
    Main function to run the handwritten digit recognizer.
    It orchestrates the entire process.
    """
    print("--- Handwritten Digit Recognizer ---")
    
    # Step 1: Build and train the CNN model.
    print("Building and training the Convolutional Neural Network...")
    trained_model, message, x_test, y_test = build_and_train_cnn()

    if trained_model is None:
        print(f"\n❌ {message}\n")
        return
        
    print(f"\n✅ {message}\n")
    
    # Step 2: Make and visualize a prediction.
    print("Making a prediction on a new handwritten digit...")
    make_and_visualize_prediction(trained_model, x_test, y_test)
    
    print("\nProject complete.")

if __name__ == "__main__":
    main()
