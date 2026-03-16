"""
Ejercicio 3 — Redimensionar imágenes 32x32 → 128x128 para MobileNetV2
MP1 | RA2
Técnica: resize en tiempo real con tf.data para no agotar la RAM
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt

IMG_SIZE = 128
BATCH_SIZE = 32

# ─── 1. Cargar CIFAR-10 ────────────────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train, y_test = y_train.flatten(), y_test.flatten()

# ─── 2. Pipeline tf.data con resize en tiempo real ─────────────────────────
def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(10000)
            .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE))

val_size = int(len(x_train) * 0.1)
train_ds_final = train_ds.skip(val_size // BATCH_SIZE)
val_ds = train_ds.take(val_size // BATCH_SIZE)

test_ds = (tf.data.Dataset.from_tensor_slices((x_test, y_test))
           .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
           .batch(BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))

# ─── 3. Base MobileNetV2 congelada ─────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# ─── 4. Construir modelo ───────────────────────────────────────────────────
model_resize = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

model_resize.summary()

# ─── 5. Compilar ───────────────────────────────────────────────────────────
model_resize.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─── 6. Entrenar ───────────────────────────────────────────────────────────
history_resize = model_resize.fit(
    train_ds_final,
    epochs=10,
    validation_data=val_ds,
    verbose=1
)

# ─── 7. Evaluar ────────────────────────────────────────────────────────────
test_loss, test_acc = model_resize.evaluate(test_ds, verbose=0)
print(f"\nMobileNetV2 con resize {IMG_SIZE}x{IMG_SIZE} — Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

# ─── 8. Gráficas ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history_resize.history['accuracy'], label='Train')
axes[0].plot(history_resize.history['val_accuracy'], label='Val')
axes[0].set_title(f'MobileNetV2 resize {IMG_SIZE}x{IMG_SIZE} — Accuracy')
axes[0].legend()

axes[1].plot(history_resize.history['loss'], label='Train')
axes[1].plot(history_resize.history['val_loss'], label='Val')
axes[1].set_title(f'MobileNetV2 resize {IMG_SIZE}x{IMG_SIZE} — Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('resize_history.png', dpi=150)
plt.show()
