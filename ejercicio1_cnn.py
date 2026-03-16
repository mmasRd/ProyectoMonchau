"""
Ejercicio 1 — CNN desde cero en CIFAR-10
MP1 | RA2
"""

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# ─── 1. Cargar y normalizar CIFAR-10 ───────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# ─── 2. Definir la CNN ─────────────────────────────────────────────────────
model_cnn = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_cnn.summary()

# ─── 3. Compilar ───────────────────────────────────────────────────────────
model_cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─── 4. Entrenar ───────────────────────────────────────────────────────────
history_cnn = model_cnn.fit(
    x_train, y_train,
    epochs=20,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# ─── 5. Evaluar ────────────────────────────────────────────────────────────
test_loss, test_acc = model_cnn.evaluate(x_test, y_test, verbose=0)
print(f"\nCNN desde cero — Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

# ─── 6. Gráficas accuracy y loss ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history_cnn.history['accuracy'], label='Train')
axes[0].plot(history_cnn.history['val_accuracy'], label='Val')
axes[0].set_title('CNN — Accuracy')
axes[0].legend()

axes[1].plot(history_cnn.history['loss'], label='Train')
axes[1].plot(history_cnn.history['val_loss'], label='Val')
axes[1].set_title('CNN — Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('cnn_history.png', dpi=150)
plt.show()
