import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# 1. Dataset paths

train_path = "dataset/seg_train"
test_path = "dataset/seg_test"
# 2. Load training dataset

train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=(224, 224),
    batch_size=32,
    validation_split=0.2,
    subset="training",
    seed=123
)
# 3. Load validation dataset

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    train_path,
    image_size=(224, 224),
    batch_size=32,
    validation_split=0.2,
    subset="validation",
    seed=123
)
# 4. Load testing dataset

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_path,
    image_size=(224, 224),
    batch_size=32
)
# 5. Display classes
print("Classes:", train_dataset.class_names)
# 6. Normalize images
normalization_layer = tf.keras.layers.Rescaling(1.0 / 255)


train_dataset = train_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

validation_dataset = validation_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)

test_dataset = test_dataset.map(
    lambda images, labels: (normalization_layer(images), labels)
)


# 7. Build CNN model

model = Sequential([

    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(224, 224, 3)
    ),

    MaxPooling2D((2, 2)),


    Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),


    Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    MaxPooling2D((2, 2)),


    Flatten(),


    Dense(
        128,
        activation="relu"
    ),


    Dense(
        6,
        activation="softmax"
    )
])
model.summary()

# 9. Compile the model


model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("Model compiled successfully.")


# 10. Train the model

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# 11. Evaluate on test dataset

test_loss, test_accuracy = model.evaluate(test_dataset)


print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)
# 12. Save the trained model

model.save("models/intel_image_classification_model.keras")


print("Model saved successfully.")