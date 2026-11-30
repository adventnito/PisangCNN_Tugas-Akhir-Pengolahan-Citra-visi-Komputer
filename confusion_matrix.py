
import tensorflow as tf
import numpy as np
import json
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. MEMUAT MODEL DAN NAMA KELAS
# ==========================================

model = tf.keras.models.load_model("model_pisang.keras")

with open("class_names.json", "r", encoding="utf-8") as file:
    class_names = json.load(file)

print("Kelas:", class_names)

# ==========================================
# 2. MEMUAT DATA TEST
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,
    label_mode="int"
)

# ==========================================
# 3. MENGAMBIL LABEL ASLI
# ==========================================

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_ds
])

# ==========================================
# 4. MELAKUKAN PREDIKSI
# ==========================================

predictions = model.predict(test_ds)

y_pred = np.argmax(predictions, axis=1)

# ==========================================
# 5. MEMBUAT CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(len(class_names))
)

print("\nCONFUSION MATRIX:")
print(cm)

# ==========================================
# 6. MENAMPILKAN CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print("\nCLASSIFICATION REPORT:")
print(report)

# Menyimpan laporan ke folder hasil
with open("hasil/classification_report.txt", "w", encoding="utf-8") as file:
    file.write(report)

print("Classification Report berhasil disimpan!")
print("File: hasil/classification_report.txt")

# ==========================================
# 7. MEMBUAT VISUALISASI HEATMAP
# ==========================================

fig, ax = plt.subplots(figsize=(8, 6))

im = ax.imshow(cm, cmap="YlGn", interpolation="nearest")

# Color bar
plt.colorbar(im, ax=ax, label="Jumlah Gambar")

# Nama kelas pada sumbu
ax.set_xticks(np.arange(len(class_names)))
ax.set_yticks(np.arange(len(class_names)))

ax.set_xticklabels(class_names, rotation=30, ha="right")
ax.set_yticklabels(class_names)

# Label sumbu
ax.set_xlabel("Prediksi Model")
ax.set_ylabel("Label Aktual")

ax.set_title("Confusion Matrix Klasifikasi Kematangan Pisang")

# Menampilkan angka pada setiap kotak
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):

        warna = "white" if cm[i, j] > cm.max() / 2 else "black"

        ax.text(
            j, i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color=warna,
            fontsize=12
        )

plt.tight_layout()

# ==========================================
# 8. MENYIMPAN GAMBAR
# ==========================================

plt.savefig(
    "hasil/confusion_matrix_pisang.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion Matrix berhasil disimpan!")
print("File: hasil/confusion_matrix_pisang.png")

plt.show()
