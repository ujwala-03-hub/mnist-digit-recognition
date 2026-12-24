import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. Load your trained model
model = keras.models.load_model("my_mnist_model.keras")

# 2. Load image from same folder as script
img = cv2.imread("MLImage.png", cv2.IMREAD_GRAYSCALE)

if img is None:
    raise FileNotFoundError("❌ Could not load image. Make sure MLImage.png is in the same folder as this script.")

# 3. Resize to 28x28 (MNIST size)
img = cv2.resize(img, (28, 28))

# 4. Invert colors if needed (MNIST is white digit on black background)
# img = 255 - img

# 5. Normalize (0–1 range)
img = img / 255.0

# 6. Flatten (1, 784) for Dense model
img = img.reshape(1, 28*28)

# 7. Predict
prediction = model.predict(img)
predicted_label = np.argmax(prediction)
print(prediction)
# 8. Show results
plt.imshow(img.reshape(28, 28), cmap="gray")
plt.title(f"Predicted: {predicted_label}")
plt.savefig("prediction_result.png")
plt.close()

print("🤖 Model prediction:", predicted_label)
