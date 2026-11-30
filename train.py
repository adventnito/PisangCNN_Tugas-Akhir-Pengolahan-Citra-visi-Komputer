
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf
import numpy as np
import json
from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ==================================================
# 1. PENGATURAN
# ==================================================

DATASET_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 20
SEED = 123

print("=" * 60)
print("KLASIFIKASI KEMATANGAN PISANG MENGGUNAKAN CNN")
print("=" * 60)

# ==================================================
# 2. MEMBACA DATASET
# ==================================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
    validation_split=0.2,
    subset="training",
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
    validation_split=0.2,
    subset="validation",
    label_mode="int"
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATASET_DIR}/test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="int"
)

class_names = train_ds.class_names
jumlah_kelas = len(class_names)

print("\nKELAS YANG TERDETEKSI:")
for i, kelas in enumerate(class_names):
    print(f"{i}: {kelas}")

# ==================================================
# 3. CLASS WEIGHT
# ==================================================

jumlah_data = []

for kelas in class_names:
    folder = Path(DATASET_DIR) / "train" / kelas

    jumlah = len([
        f for f in folder.iterdir()
        if f.suffix.lower() in [
            ".jpg", ".jpeg", ".png", ".bmp", ".webp"
        ]
    ])

    jumlah_data.append(jumlah)

labels = np.concatenate([
    np.full(jumlah, i)
    for i, jumlah in enumerate(jumlah_data)
])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(jumlah_kelas),
    y=labels
)

class_weight = {
    i: float(weights[i])
    for i in range(jumlah_kelas)
}

print("\nCLASS WEIGHT:")
print(class_weight)

# ==================================================
# 4. OPTIMASI DATASET
# ==================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# ==================================================
# 5. DATA AUGMENTATION
# ==================================================

augmentasi = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
])

# ==================================================
# 6. MEMBANGUN MODEL CNN
# ==================================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),

    # Augmentasi gambar
    augmentasi,

    # Normalisasi pixel 0-255 menjadi 0-1
    tf.keras.layers.Rescaling(1./255),

    # CNN Layer 1
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # CNN Layer 2
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # CNN Layer 3
    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # CNN Layer 4
    tf.keras.layers.Conv2D(
        256, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Mengubah feature map menjadi vektor
    tf.keras.layers.GlobalAveragePooling2D(),

    # Mengurangi overfitting
    tf.keras.layers.Dropout(0.4),

    # Fully Connected Layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Output 4 kelas
    tf.keras.layers.Dense(
        jumlah_kelas,
        activation="softmax"
    )
])

# ==================================================
# 7. KOMPILASI MODEL
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nRINGKASAN MODEL:")
model.summary()

# ==================================================
# 8. CALLBACK
# ==================================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )
]

# ==================================================
# 9. TRAINING
# ==================================================

print("\nMEMULAI TRAINING CNN...")
print("=" * 60)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks
)

# ==================================================
# 9.1 MEMBUAT GRAFIK TRAINING
# ==================================================

# Membuat folder hasil jika belum tersedia
Path("hasil").mkdir(exist_ok=True)

# Mengambil data history training
akurasi_training = history.history["accuracy"]
akurasi_validasi = history.history["val_accuracy"]

loss_training = history.history["loss"]
loss_validasi = history.history["val_loss"]

epoch = range(1, len(akurasi_training) + 1)

# --------------------------------------------------
# GRAFIK ACCURACY
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    epoch,
    akurasi_training,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epoch,
    akurasi_validasi,
    marker="o",
    label="Validation Accuracy"
)

plt.title("Grafik Accuracy Model CNN")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "hasil/grafik_accuracy_pisang.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# GRAFIK LOSS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    epoch,
    loss_training,
    marker="o",
    label="Training Loss"
)

plt.plot(
    epoch,
    loss_validasi,
    marker="o",
    label="Validation Loss"
)

plt.title("Grafik Loss Model CNN")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "hasil/grafik_loss_pisang.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# MENYIMPAN DATA HISTORY TRAINING
# --------------------------------------------------

data_history = {
    "epoch": list(epoch),
    "accuracy": akurasi_training,
    "val_accuracy": akurasi_validasi,
    "loss": loss_training,
    "val_loss": loss_validasi
}

df_history = pd.DataFrame(data_history)

df_history.to_csv(
    "hasil/hasil_training_pisang.csv",
    index=False
)

print("\nGRAFIK TRAINING BERHASIL DISIMPAN!")
print("File: hasil/grafik_accuracy_pisang.png")
print("File: hasil/grafik_loss_pisang.png")
print("File: hasil/hasil_training_pisang.csv")

# ==================================================
# 10. EVALUASI DATA TEST
# ==================================================

print("\nEVALUASI DATA TEST")
print("=" * 60)

test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

# ==================================================
# 11. CLASSIFICATION REPORT
# ==================================================

y_true = np.concatenate([
    labels.numpy()
    for _, labels in test_ds
])

y_pred = np.argmax(
    model.predict(test_ds),
    axis=1
)

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print("\nCLASSIFICATION REPORT:")
print(report)

# Menyimpan classification report
with open(
    "hasil/classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nClassification Report berhasil disimpan!")

# ==================================================
# 11.1 CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(y_true, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# ==================================================
# 12. SIMPAN MODEL
# ==================================================

model.save("model_pisang.keras")

# Menyimpan nama kelas
with open(
    "class_names.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        class_names,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\nMODEL BERHASIL DISIMPAN!")
print("File: model_pisang.keras")
print("File: class_names.json")

print("\nTRAINING SELESAI!")
