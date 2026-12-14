import tensorflow as tf
import numpy as np
from PIL import Image
from tkinter import Tk, filedialog
# 1. Load trained model
model = tf.keras.models.load_model(
    "models/intel_image_classification_model.keras"
)
# 2. Class names
class_names = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street"
]

# 3. Select image manually
root = Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png")
    ]
)

root.destroy()
# 4. Check image selection
if image_path == "":
    print("No image selected.")
    exit()
# 5. Load image

image = Image.open(image_path)

image = image.convert("RGB")

image = image.resize((224, 224))

# 6. Convert image to NumPy array

image_array = np.array(image)

# 7. Normalize image

image_array = image_array / 255.0

# 8. Add batch dimension

image_array = np.expand_dims(
    image_array,
    axis=0
)

# 9. Predict

predictions = model.predict(
    image_array,
    verbose=0
)

# 10. Find predicted class

predicted_index = np.argmax(predictions[0])
predicted_class = class_names[predicted_index]
confidence = predictions[0][predicted_index] * 100
print("\n==============================")
print("       IMAGE PREDICTION")
print("==============================")

print("Selected Image:", image_path)

print("Predicted Class:", predicted_class)

print("Confidence:", f"{confidence:.2f}%")

print("==============================")