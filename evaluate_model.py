import tensorflow as tf
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# 1. Dataset path


test_path = "dataset/seg_test"

# 2. Load test dataset

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

# 3. Get class names BEFORE normalization

class_names = test_dataset.class_names

print("Classes:", class_names)

# 4. Normalize images

normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)

test_dataset = test_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)


# 5. Load trained model

model = tf.keras.models.load_model(
    "models/intel_image_classification_model.keras"
)

print("Model loaded successfully.")


# 6. Make predictions

true_labels = []
predicted_labels = []


for images, labels in test_dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    true_labels.extend(labels.numpy())
    predicted_labels.extend(predicted_classes)


# 7. Classification report

print("\nClassification Report:\n")

print(
    classification_report(
        true_labels,
        predicted_labels,
        target_names=class_names
    )
)

# 8. Confusion matrix

cm = confusion_matrix(
    true_labels,
    predicted_labels
)


print("\nConfusion Matrix:\n")
print(cm)


# 9. Display confusion matrix

plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    range(len(class_names)),
    class_names
)


for i in range(len(class_names)):

    for j in range(len(class_names)):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png"
)

plt.show()


print("\nConfusion matrix saved successfully.")