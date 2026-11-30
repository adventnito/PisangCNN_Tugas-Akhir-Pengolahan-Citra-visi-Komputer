
import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image

# ==========================================
# 1. PENGATURAN APLIKASI
# ==========================================

st.set_page_config(
    page_title="Klasifikasi Kematangan Pisang",
    page_icon="🍌",
    layout="centered"
)

# ==========================================
# 2. MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model_pisang.keras")

    with open("class_names.json", "r", encoding="utf-8") as file:
        class_names = json.load(file)

    return model, class_names

model, class_names = load_model()

# ==========================================
# 3. TAMPILAN UTAMA
# ==========================================

st.title("🍌 Klasifikasi Kematangan Pisang")

st.write(
    "Aplikasi ini menggunakan CNN (Convolutional Neural Network) "
    "untuk mengidentifikasi tingkat kematangan pisang berdasarkan gambar."
)

st.info(
    "Silakan unggah gambar pisang untuk mendapatkan hasil prediksi."
)

# ==========================================
# 4. UPLOAD GAMBAR
# ==========================================

uploaded_file = st.file_uploader(
    "Upload gambar pisang",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# 5. PREDIKSI
# ==========================================

if uploaded_file is not None:

    # Membaca gambar
    image = Image.open(uploaded_file).convert("RGB")

    # Menampilkan gambar
    st.subheader("Gambar yang diunggah")
    st.image(image, caption="Gambar pisang", use_container_width=True)

    # Resize gambar
    image_resized = image.resize((224, 224))

    # Mengubah gambar menjadi array
    image_array = np.array(image_resized)

    # Menambahkan dimensi batch
    image_array = np.expand_dims(image_array, axis=0)

    # ======================================
    # PROSES PREDIKSI MODEL
    # ======================================

    prediction = model.predict(image_array, verbose=0)

    # Mengambil indeks prediksi tertinggi
    predicted_index = np.argmax(prediction[0])

    # Mengambil nama kelas
    predicted_class = class_names[predicted_index]

    # Mengambil nilai confidence
    confidence = float(prediction[0][predicted_index]) * 100

    # ======================================
    # MENAMPILKAN HASIL
    # ======================================

    st.divider()

    st.subheader("Hasil Prediksi")

    st.success(f"Prediksi: **{predicted_class.upper()}**")

    st.metric(
        label="Confidence Model",
        value=f"{confidence:.2f}%"
    )

    st.progress(int(confidence))

    # ======================================
    # PROBABILITAS SEMUA KELAS
    # ======================================

    st.subheader("Probabilitas Setiap Kelas")

    for i, kelas in enumerate(class_names):

        nilai = float(prediction[0][i]) * 100

        st.write(f"**{kelas}**: {nilai:.2f}%")

        st.progress(int(nilai))

    # ======================================
    # KETERANGAN
    # ======================================

    st.caption(
        "Confidence merupakan skor keluaran model, "
        "bukan jaminan bahwa prediksi selalu benar."
    )

# ==========================================
# 6. INFORMASI MODEL
# ==========================================

st.divider()

st.caption(
    "Model: CNN | Image Size: 224×224 | "
    "Jumlah Kelas: 4 | Test Accuracy: 94.13%"
)
