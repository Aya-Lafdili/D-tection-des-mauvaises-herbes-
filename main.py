# ============================================================================
# 1. IMPORTATION DES BIBLIOTHEQUES
# ============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from PIL import Image

# Fix Windows encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

# Deep Learning
import tensorflow as tf
import keras
from keras import layers, models, callbacks, regularizers
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import random

print("=" * 60)
print("  DETECTION DES MAUVAISES HERBES - VISION PAR ORDINATEUR")
print("=" * 60)
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU disponible: {len(tf.config.list_physical_devices('GPU')) > 0}")

# ============================================================================
# 2. CONFIGURATION
# ============================================================================
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

DATASET_PATH = "./v2-plant-seedlings-dataset"

CLASS_NAMES = [
    'Black-grass', 'Charlock', 'Cleavers', 'Common Chickweed',
    'Common wheat', 'Fat Hen', 'Loose Silky-bent', 'Maize',
    'Scentless Mayweed', 'Shepherds Purse',
    'Small-flowered Cranesbill', 'Sugar beet'
]
NUM_CLASSES = len(CLASS_NAMES)

# ============================================================================
# 3. CHARGEMENT DU DATASET AVEC image_dataset_from_directory
# ============================================================================
train_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.3,
    subset="training",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_test_ds = keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.3,
    subset="validation",
    seed=SEED,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# Split val/test en 50/50
val_size = int(0.5 * len(val_test_ds))
val_ds = val_test_ds.take(val_size)
test_ds = val_test_ds.skip(val_size)

# Prétraitement MobileNetV2
def preprocess(image, label):
    return preprocess_input(image), keras.utils.to_categorical(label, NUM_CLASSES)

train_ds = train_ds.map(preprocess)
val_ds   = val_ds.map(preprocess)
test_ds  = test_ds.map(preprocess)

# ============================================================================
# 4. DATA AUGMENTATION AVEC COUCHES
# ============================================================================
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.1),
])

# ============================================================================
# 5. CONSTRUCTION DU MODELE (MobileNetV2 + Transfer Learning)
# ============================================================================
base_model = MobileNetV2(weights='imagenet', include_top=False,
                         input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

model = models.Sequential([
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu',
                 kernel_regularizer=regularizers.l2(0.01)),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu',
                 kernel_regularizer=regularizers.l2(0.01)),
    layers.Dropout(0.3),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ============================================================================
# 6. CALLBACKS
# ============================================================================
early_stop = callbacks.EarlyStopping(
    monitor='val_loss', patience=8,
    restore_best_weights=True, verbose=1
)
reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5,
    patience=4, min_lr=1e-7, verbose=1
)

# ============================================================================
# 7. ENTRAINEMENT PHASE 1 (Feature Extraction)
# ============================================================================
EPOCHS_P1 = 30
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_P1,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ============================================================================
# 8. ENTRAINEMENT PHASE 2 (Fine-tuning)
# ============================================================================
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stop_ft = callbacks.EarlyStopping(
    monitor='val_loss', patience=8,
    restore_best_weights=True, verbose=1
)
reduce_lr_ft = callbacks.ReduceLROnPlateau(
    monitor='val_loss', factor=0.5,
    patience=4, min_lr=1e-7, verbose=1
)

EPOCHS_P2 = 20
history_ft = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_P2,
    callbacks=[early_stop_ft, reduce_lr_ft],
    verbose=1
)

# ============================================================================
# 9. SAUVEGARDE DU MODELE
# ============================================================================
model.save('weed_detection_model.h5')
print("[OK] Modele sauvegarde : weed_detection_model.h5")

# ============================================================================
# 10. EVALUATION
# ============================================================================
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
y_pred = np.argmax(model.predict(test_ds), axis=1)
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])

report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
cm = confusion_matrix(y_true, y_pred)

print(f"\nTest Accuracy: {test_acc*100:.2f}%, Loss: {test_loss:.4f}")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# ============================================================================
# 11. VISUALISATIONS (exemple : matrice de confusion)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_xlabel('Prediction')
ax.set_ylabel('Verite')
ax.set_title('Matrice de Confusion')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("[OK] confusion_matrix.png")
