"""
Ejercicio 1 — CNN desde cero en CIFAR-10 (versió millorada)
MP1 | RA2

Millores aplicades respecte la v1:
  1. Data Augmentation  — flips, rotacions, shifts i zoom per augmentar diversitat
  2. ReduceLROnPlateau  — redueix lr x0.5 si val_loss no millora en 3 epochs
  3. EarlyStopping      — atura i restaura els millors pesos si val_loss no millora en 7 epochs
  4. L2 Regularization  — penalitza pesos grans a la capa Dense per reduir overfitting
  5. 40 epochs màxim    — el model v1 encara convergia a l'època 20
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# ─── 1. Carregar i normalitzar CIFAR-10 ────────────────────────────────────
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# ─── 2. Data Augmentation ───────────────────────────────────────────────────
# Apliquem transformacions aleatòries NOMÉS a les dades d'entrenament.
# Això fa que el model vegi imatges lleugerament diferents a cada epoch,
# reduint l'overfitting i millorant la capacitat de generalització.
datagen = ImageDataGenerator(
    horizontal_flip=True,       # Mirall horitzontal (molt comú en CIFAR-10)
    rotation_range=15,          # Rotació aleatòria ±15°
    width_shift_range=0.1,      # Desplaçament horitzontal 10%
    height_shift_range=0.1,     # Desplaçament vertical 10%
    zoom_range=0.1,             # Zoom aleatori 10%
    validation_split=0.1        # 10% per validació
)

train_gen = datagen.flow(x_train, y_train, batch_size=64, subset='training')
val_gen   = datagen.flow(x_train, y_train, batch_size=64, subset='validation')

# ─── 3. Definir la CNN ──────────────────────────────────────────────────────
model_cnn = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    # Bloc 1
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    # Bloc 2
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    # Bloc 3
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),
    layers.Dropout(0.25),

    # Cap densa amb L2
    layers.Flatten(),
    layers.Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(0.001)),  # L2 regularization
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model_cnn.summary()

# ─── 4. Compilar ────────────────────────────────────────────────────────────
model_cnn.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ─── 5. Callbacks ───────────────────────────────────────────────────────────
# ReduceLROnPlateau: si val_loss no millora en 3 epochs, redueix lr a la meitat.
# Evita les oscil·lacions que vèiem a la v1.
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-6
)

# EarlyStopping: atura l'entrenament si val_loss no millora en 7 epochs
# i restaura els pesos de la millor epoch.
early_stop = EarlyStopping(
    monitor='val_loss', patience=7, restore_best_weights=True, verbose=1
)

# ─── 6. Entrenar ────────────────────────────────────────────────────────────
history_cnn = model_cnn.fit(
    train_gen,
    epochs=40,
    validation_data=val_gen,
    callbacks=[reduce_lr, early_stop],
    verbose=1
)

# ─── 7. Avaluar ─────────────────────────────────────────────────────────────
test_loss, test_acc = model_cnn.evaluate(x_test, y_test, verbose=0)
print(f"\nCNN millorada — Test accuracy: {test_acc:.4f} | Test loss: {test_loss:.4f}")
print(f"Epochs executades: {len(history_cnn.history['accuracy'])}")

# ─── 8. Gràfiques accuracy i loss ───────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history_cnn.history['accuracy'], label='Train')
axes[0].plot(history_cnn.history['val_accuracy'], label='Val')
axes[0].set_title('CNN millorada — Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].legend()

axes[1].plot(history_cnn.history['loss'], label='Train')
axes[1].plot(history_cnn.history['val_loss'], label='Val')
axes[1].set_title('CNN millorada — Loss')
axes[1].set_xlabel('Epoch')
axes[1].legend()

plt.tight_layout()
plt.savefig('cnn_history_v2.png', dpi=150)
plt.show()
