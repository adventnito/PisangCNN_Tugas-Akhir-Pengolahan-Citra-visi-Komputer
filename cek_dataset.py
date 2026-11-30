
from pathlib import Path
from PIL import Image

# Lokasi dataset
DATASET_DIR = Path("dataset")

# Kategori pisang
KELAS = [
    "matang",
    "mentah",
    "setengah-matang",
    "terlalu-matang"
]

# Ekstensi gambar yang didukung
EKSTENSI = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

print("=" * 50)
print("PEMERIKSAAN DATASET PISANG")
print("=" * 50)

for bagian in ["train", "test"]:
    folder = DATASET_DIR / bagian

    print(f"\nDATA {bagian.upper()}")
    print("-" * 30)

    total = 0

    for kelas in KELAS:
        folder_kelas = folder / kelas

        if not folder_kelas.exists():
            print(f"{kelas}: FOLDER TIDAK DITEMUKAN")
            continue

        gambar = [
            file for file in folder_kelas.iterdir()
            if file.suffix.lower() in EKSTENSI
        ]

        jumlah = len(gambar)
        total += jumlah

        print(f"{kelas}: {jumlah} gambar")

    print(f"TOTAL {bagian.upper()}: {total} gambar")

print("\nPemeriksaan selesai!")
