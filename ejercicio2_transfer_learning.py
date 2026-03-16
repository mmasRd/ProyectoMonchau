"""
Ejercicio 2 — Transfer Learning con MobileNetV2 (sin redimensionar)
MP1 | RA2
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt

# ─── 1. Cargar y normalizar CIFAR-10 ───────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

# MobileNetV2 espera valores en [-1, 1]
x_train = tf.keras.applications.mobilenet_v2.preprocess_input(x_train.astype('float32'))
x_test  = tf.keras.applications.mobilenet_v2.preprocess_input(x_test.astype('float32'))

# ─── 2. Base MobileNetV2 congelada ─────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(32, 32, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Congelamos todas las capas

# ─── 3. Construir modelo ───────────────────────────────────────────────────
model_tl = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

model_tl.summary()

# ─── 4. Compilar ───────────────────────────────────────────────────────────
model_tl.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─── 5. Entrenar ───────────────────────────────────────────────────────────
history_tl = model_tl.fit(
    x_train, y_train,
    epochs=10,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# ─── 6. Evaluar ────────────────────────────────────────────────────────────
test_loss, test_acc = model_tl.evaluate(x_test, y_test, verbose=0)
print(f"\nTransfer Learning (sin resize) — Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

# ─── 7. Gráficas ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history_tl.history['accuracy'], label='Train')
axes[0].plot(history_tl.history['val_accuracy'], label='Val')
axes[0].set_title('Transfer Learning — Accuracy')
axes[0].legend()

axes[1].plot(history_tl.history['loss'], label='Train')
axes[1].plot(history_tl.history['val_loss'], label='Val')
axes[1].set_title('Transfer Learning — Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('tl_history.png', dpi=150)
plt.show()
