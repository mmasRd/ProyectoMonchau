"""
Ejercicio 4 — Fine-Tuning en MobileNetV2
MP1 | RA2
Fase 1: capas superiores congeladas (Transfer Learning)
Fase 2: descongelar las últimas capas (Fine-Tuning)
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import matplotlib.pyplot as plt

IMG_SIZE = 128
BATCH_SIZE = 32

# ─── 1. Pipeline tf.data con resize ────────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train, y_test = y_train.flatten(), y_test.flatten()

def preprocess(image, label):
    image = tf.cast(image, tf.float32)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, label

full_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
           .shuffle(10000)
           .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
           .batch(BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))

val_batches = int(len(x_train) * 0.1) // BATCH_SIZE
val_ds   = full_ds.take(val_batches)
train_ds = full_ds.skip(val_batches)

test_ds = (tf.data.Dataset.from_tensor_slices((x_test, y_test))
           .map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
           .batch(BATCH_SIZE)
           .prefetch(tf.data.AUTOTUNE))

# ─── 2. Base MobileNetV2 ───────────────────────────────────────────────────
base_model = MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Fase 1: todo congelado

# ─── 3. Construir modelo ───────────────────────────────────────────────────
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(10, activation='softmax')(x)
model_ft = tf.keras.Model(inputs, outputs)

# ─── 4. Fase 1: Transfer Learning ──────────────────────────────────────────
model_ft.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("=== FASE 1: Transfer Learning (base congelada) ===")
history_phase1 = model_ft.fit(
    train_ds,
    epochs=5,
    validation_data=val_ds,
    verbose=1
)

# ─── 5. Fase 2: Fine-Tuning (descongelar últimas 30 capas) ─────────────────
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Learning rate más bajo para no destruir los pesos preentrenados
model_ft.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(f"\n=== FASE 2: Fine-Tuning (últimas 30 capas desbloqueadas) ===")
history_phase2 = model_ft.fit(
    train_ds,
    epochs=10,
    validation_data=val_ds,
    verbose=1
)

# ─── 6. Evaluar ────────────────────────────────────────────────────────────
test_loss, test_acc = model_ft.evaluate(test_ds, verbose=0)
print(f"\nFine-Tuning MobileNetV2 — Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")

# ─── 7. Gráficas (unir las dos fases) ──────────────────────────────────────
acc    = history_phase1.history['accuracy']    + history_phase2.history['accuracy']
val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
loss   = history_phase1.history['loss']        + history_phase2.history['loss']
val_loss = history_phase1.history['val_loss']  + history_phase2.history['val_loss']

epochs_total = range(len(acc))
phase2_start = len(history_phase1.history['accuracy'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(epochs_total, acc, label='Train')
axes[0].plot(epochs_total, val_acc, label='Val')
axes[0].axvline(phase2_start, color='gray', linestyle='--', label='Fine-Tuning inicia')
axes[0].set_title('Fine-Tuning — Accuracy')
axes[0].legend()

axes[1].plot(epochs_total, loss, label='Train')
axes[1].plot(epochs_total, val_loss, label='Val')
axes[1].axvline(phase2_start, color='gray', linestyle='--', label='Fine-Tuning inicia')
axes[1].set_title('Fine-Tuning — Loss')
axes[1].legend()

plt.tight_layout()
plt.savefig('finetuning_history.png', dpi=150)
plt.show()
