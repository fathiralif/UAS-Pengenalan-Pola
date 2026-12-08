import os
import json
import math
import pickle
import importlib.util
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Memuat fungsi ekstrak_fitur_biji dari file 1
spec = importlib.util.spec_from_file_location("latih", "1_latih_dan_validasi.py")
latih_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latih_mod)
ekstrak_fitur_biji = latih_mod.ekstrak_fitur_biji

# Membuka basis data pola
with open("basis_pola_kopi.pkl", "rb") as f:
    data_pola = pickle.load(f)

scaler = data_pola["scaler"]
model = data_pola["model"]
KELAS_INFO = data_pola["kelas_info"]

def gambar_kotak_deteksi(img_bgr, bbox, label_key, confidence):
    """Menggambar bounding box + kotak label berwarna + persentase"""
    x, y, w, h = bbox
    info = KELAS_INFO[label_key]
    warna = info["warna"]
    teks = f"{info['nama']} {int(confidence * 100)}%"

    # 1. Gambar kotak bounding box di sekeliling biji
    cv2.rectangle(img_bgr, (x, y), (x + w, y + h), warna, 3)

    # 2. Gambar kotak background tulisan label di atas bounding box
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.60
    thickness = 2
    (tw, th), _ = cv2.getTextSize(teks, font, font_scale, thickness)
    
    y_label = max(y, th + 10)
    cv2.rectangle(img_bgr, (x, y_label - th - 10), (x + tw + 8, y_label), warna, -1)

    # 3. Tulis teks putih kontras
    cv2.putText(img_bgr, teks, (x + 4, y_label - 5), font, font_scale, (255, 255, 255), thickness)
    return img_bgr

# ==============================================================================
# UJI SELURUH DATA DI FOLDER 'test'
# ==============================================================================
with open("test/_annotations.coco.json", "r") as f:
    coco_test = json.load(f)

categories = {c["id"]: c["name"] for c in coco_test["categories"]}
images = {i["id"]: i["file_name"] for i in coco_test["images"]}

semua_hasil = []
benar = 0

for ann in coco_test["annotations"]:
    lbl_asli = categories[ann["category_id"]]
    if lbl_asli not in KELAS_INFO:
        continue

    img_path = os.path.join("test", images[ann["image_id"]])
    img = cv2.imread(img_path)
    if img is None:
        continue

    x, y, w, h = map(int, ann["bbox"])
    crop = img[max(0, y):y+h, max(0, x):x+w]
    fitur = ekstrak_fitur_biji(crop)
    if fitur is None:
        continue

    # Prediksi kelas & confidence (%)
    fitur_scaled = scaler.transform([fitur])
    probs = model.predict_proba(fitur_scaled)[0]
    idx_max = np.argmax(probs)
    pred_kelas = model.classes_[idx_max]
    conf = probs[idx_max]

    if pred_kelas == lbl_asli:
        benar += 1

    # Gambar kotak & label di atas citra asli
    img_hasil = gambar_kotak_deteksi(img.copy(), (x, y, w, h), pred_kelas, conf)

    # Potong area sekitar biji + buat ukuran seragam (250x250) agar kotak rapi
    pad = 40
    y1, y2 = max(0, y - pad - 25), min(img.shape[0], y + h + pad)
    x1, x2 = max(0, x - pad), min(img.shape[1], x + w + pad)
    potongan_rgb = cv2.cvtColor(img_hasil[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    potongan_rapi = cv2.resize(potongan_rgb, (250, 250))

    semua_hasil.append({
        "gambar": potongan_rapi,
        "asli": KELAS_INFO[lbl_asli]["nama"],
        "prediksi": KELAS_INFO[pred_kelas]["nama"],
        "status": "BENAR" if pred_kelas == lbl_asli else "SALAH"
    })

total_uji = len(semua_hasil)
akurasi_uji = (benar / total_uji * 100) if total_uji > 0 else 0

print("=======================================================")
print(f"HASIL PENGUJIAN SELURUH DATA UJI (FOLDER 'test')")
print(f"Total Biji Diuji : {total_uji} biji")
print(f"Prediksi Benar   : {benar} biji")
print(f"Prediksi Salah   : {total_uji - benar} biji")
print(f"Akurasi Data Uji : {akurasi_uji:.2f}%")
print("=======================================================")

# ==============================================================================
# TAMPILKAN & SIMPAN HASIL DALAM GRID KOTAK-KOTAK RAPI (4 BARIS x 5 KOLOM / HALAMAN)
# ==============================================================================
os.makedirs("hasil_pengujian", exist_ok=True)

KOLOM = 5
BARIS = 4
PER_HALAMAN = KOLOM * BARIS
total_halaman = math.ceil(total_uji / PER_HALAMAN)

for hal in range(total_halaman):
    mulai = hal * PER_HALAMAN
    akhir = min(mulai + PER_HALAMAN, total_uji)
    batch = semua_hasil[mulai:akhir]

    fig, axes = plt.subplots(BARIS, KOLOM, figsize=(16, 13))
    fig.subplots_adjust(wspace=0.04, hspace=0.14)

    for idx in range(PER_HALAMAN):
        r = idx // KOLOM
        c = idx % KOLOM
        ax = axes[r, c]

        if idx < len(batch):
            item = batch[idx]
            ax.imshow(item["gambar"])
            # Judul kecil di bawah/atas kotak menunjukkan label asli vs status
            warna_teks = "green" if item["status"] == "BENAR" else "red"
            ax.set_title(f"Asli: {item['asli']} [{item['status']}]", fontsize=8.5, color=warna_teks, pad=3)
            # Beri bingkai kotak hitam rapi di sekeliling tiap sel
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor("black")
                spine.set_linewidth(1.2)
        else:
            ax.axis("off")

        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle(
        f"Hasil Pengujian Data Uji Biji Kopi - Halaman {hal+1}/{total_halaman} "
        f"(Total: {total_uji} Biji | Akurasi: {akurasi_uji:.2f}%)",
        fontsize=13, fontweight="bold"
    )
    
    nama_file = f"hasil_pengujian/hasil_tes_halaman_{hal+1}.png"
    plt.savefig(nama_file, dpi=150, bbox_inches="tight")
    print(f"Tersimpan: {nama_file}")

    # Tampilkan halaman pertama langsung di layar (semua halaman tetap tersimpan di folder)
    if hal == 0:
        plt.show()
    else:
        plt.close(fig)