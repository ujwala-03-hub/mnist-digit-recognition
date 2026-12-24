import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import datasets

# 1. Load the trained model
model = keras.models.load_model("my_mnist_model.keras")   # or "my_mnist_model.h5"

# 2. Load the dataset again (MNIST in this case)
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# Normalize and reshape (same preprocessing as training)
x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28*28)

# 3. Evaluate the model
loss, acc = model.evaluate(x_test, y_test, verbose=2)
print(f"✅ Loaded model accuracy: {acc:.4f}")

# 4. Predict on a single image
import numpy as np
import matplotlib.pyplot as plt

index = 0
img = x_test[index]

# Predict
prediction = model.predict(img.reshape(1, 784))
predicted_label = np.argmax(prediction)

print("🎯 True label:", y_test[index])
print("🤖 Predicted label:", predicted_label)

# Save the image
plt.imshow(img.reshape(28, 28), cmap="gray")
plt.title(f"True: {y_test[index]}, Predicted: {predicted_label}")
plt.savefig("prediction.png")
