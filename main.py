import tensorflow as tf
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

#CIFAR-10
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

#Normalizaciation
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Podział 60/20/20
x_train, x_temp, y_train, y_temp = train_test_split(
    x_train, y_train, test_size=0.40, random_state=42
)

# Z pozostałych 40% robimy 20% val i 20% test
x_val, x_test_final, y_val, y_test_final = train_test_split(
    x_temp, y_temp, test_size=0.50, random_state=42
)

print("Train:", x_train.shape)
print("Val:", x_val.shape)
print("Test:", x_test_final.shape)

#Augmentacja
datagen = ImageDataGenerator(
    rotation_range=15,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

datagen.fit(x_train)

#MODEL 1.
model1 = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model1.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model1.summary()

# TRENING model1
history1 = model1.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=12,
    validation_data=(x_val, y_val)
)


#MODEL2 deepr cnn
model2 = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

model2.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model2.summary()

#TRENING model 2
history2 = model2.fit(
    datagen.flow(x_train, y_train, batch_size=64),
    epochs=15,
    validation_data=(x_val, y_val)
)

# ============================================
#   Comparison of models
# ============================================

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# model 1 LOSS
axs[0, 0].plot(history1.history['loss'], label='Train Loss')
axs[0, 0].plot(history1.history['val_loss'], label='Val Loss')
axs[0, 0].set_title('Model 1 - Loss')
axs[0, 0].set_xlabel('Epoch')
axs[0, 0].set_ylabel('Loss')
axs[0, 0].legend()
axs[0, 0].grid(True)

# model 1 ACCURACY
axs[0, 1].plot(history1.history['accuracy'], label='Train Accuracy')
axs[0, 1].plot(history1.history['val_accuracy'], label='Val Accuracy')
axs[0, 1].set_title('Model 1 - Accuracy')
axs[0, 1].set_xlabel('Epoch')
axs[0, 1].set_ylabel('Accuracy')
axs[0, 1].legend()
axs[0, 1].grid(True)

# model 2 LOSS
axs[1, 0].plot(history2.history['loss'], label='Train Loss')
axs[1, 0].plot(history2.history['val_loss'], label='Val Loss')
axs[1, 0].set_title('Model 2 - Loss')
axs[1, 0].set_xlabel('Epoch')
axs[1, 0].set_ylabel('Loss')
axs[1, 0].legend()
axs[1, 0].grid(True)

# model 2 ACCURACY
axs[1, 1].plot(history2.history['accuracy'], label='Train Accuracy')
axs[1, 1].plot(history2.history['val_accuracy'], label='Val Accuracy')
axs[1, 1].set_title('Model 2 - Accuracy')
axs[1, 1].set_xlabel('Epoch')
axs[1, 1].set_ylabel('Accuracy')
axs[1, 1].legend()
axs[1, 1].grid(True)

plt.tight_layout()
plt.show()


# ============================================
#   Test acc 1 & 2
# ============================================

test_loss1, test_acc1 = model1.evaluate(x_test_final, y_test_final, verbose=0)
test_loss2, test_acc2 = model2.evaluate(x_test_final, y_test_final, verbose=0)

print("\n==============================")
print("   Test acc 1 & 2")
print("==============================")
print(f"Model 1 Test Accuracy: {test_acc1:.4f}")
print(f"Model 2 Test Accuracy: {test_acc2:.4f}")
print("==============================\n")


# ============================================
#   CONFUSION MATRIX 1 & 2
# ============================================

y_pred1 = model1.predict(x_test_final)
y_pred_classes1 = np.argmax(y_pred1, axis=1)

y_pred2 = model2.predict(x_test_final)
y_pred_classes2 = np.argmax(y_pred2, axis=1)

cm1 = confusion_matrix(y_test_final, y_pred_classes1)
cm2 = confusion_matrix(y_test_final, y_pred_classes2)

fig, axs = plt.subplots(1, 2, figsize=(14, 6))

disp1 = ConfusionMatrixDisplay(confusion_matrix=cm1)
disp1.plot(ax=axs[0], cmap='Blues', colorbar=False)
axs[0].set_title("Model 1 - Confusion Matrix")

disp2 = ConfusionMatrixDisplay(confusion_matrix=cm2)
disp2.plot(ax=axs[1], cmap='Blues', colorbar=False)
axs[1].set_title("Model 2 - Confusion Matrix")

plt.tight_layout()
plt.show()


# Questions (4 points)
# 1. What are the key components of a convolutional neural network (CNN) and what are their roles?
    # Convolutional layers: Extract spatial features (edges, textures, patterns) using filters/kernels.
    # Activation functions (e.g., ReLU): Introduce non-linearity so the model can learn complex patterns.
    # Pooling layers (e.g., max pooling): Reduce spatial dimensions, lowering computation and helping with translation invariance.
    # Fully connected (dense) layers: Combine extracted features to make final predictions.
    # Loss function: Measures prediction error during training.
    # Optimizer (e.g., Adam, SGD): Updates weights to minimize loss.
# 2. How does data augmentation improve model generalization and reduce overfitting?
    # Data augmentation artificially increases training data diversity by applying transformations such as rotation, flipping, cropping, or color changes.
    # This helps because:
    # The model sees more varied examples, reducing memorization of training data.
    # It learns invariant features rather than exact patterns.
    # It effectively acts as a regularizer, improving performance on unseen data.
# 3. What is the purpose of splitting data into training, validation, and test sets?
    # Training set: Used to learn model parameters (weights).
    # Validation set: Used to tune hyperparameters and monitor overfitting during training.
    # Test set: Used only once at the end to evaluate final model performance on unseen data.
# 4. How does the number of convolutional layers affect feature extraction and model performance?
    # Fewer layers: Capture simple features (edges, corners), may underfit complex data.
    # More layers: Learn hierarchical features (edges → textures → objects), improving representation power.
# 5. What is overfitting in CNNs and how can it be detected using training and validation curves?
    # Detection using curves:
    # Training loss keeps decreasing.
    # Validation loss starts increasing after some point.
    # Training accuracy becomes much higher than validation accuracy.
# 6. What information does a confusion matrix provide and how can it be used to analyze model performance?
    # A confusion matrix summarizes classification performance by comparing:
    # True positives (TP)
    # True negatives (TN)
    # False positives (FP)
    # False negatives (FN)
    # It helps to:
    # Compute metrics like accuracy, precision, recall, and F1-score.
    # Identify which classes are being confused with each other.
    # Understand types of errors (e.g., too many false positives vs. false negatives).