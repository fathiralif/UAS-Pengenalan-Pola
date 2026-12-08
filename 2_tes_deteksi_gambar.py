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

def buat_kartu_deteksi(img_bgr, bbox, label_key, confidence, ukuran_kartu=260):
    """
    Memotong area biji dengan margin yang proporsional, lalu menggambar
    bounding box & label setelah di-resize agar teks TIDAK PERNAH terpotong.
    """
    x, y, w, h = bbox
    H_img, W_img = img_bgr.shape[:2]

    # Ambil area potongan dengan padding seimbang (35% dari ukuran terbesar biji)
    pad = int(max(w, h) * 0.35)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad - 15)  # Ruang ekstra di atas untuk label
    x2 = min(W_img, x + w + pad)
    y2 = min(H_img, y + h + pad)

    crop_area = img_bgr[y1:y2, x1:x2]
    ch, cw = crop_area.shape[:2]

    # Hitung skala resize ke ukuran kartu seragam (260x260)
    scale_x = ukuran_kartu / cw
    scale_y = ukuran_kartu / ch
    kartu = cv2.resize(crop_area, (ukuran_kartu, ukuran_kartu))

    # Konversi koordinat bounding box ke koordinat kartu baru
    bx = int((x - x1) * scale_x)
    by = int((y - y1) * scale_y)
    bw = int(w * scale_x)
    bh = int(h * scale_y)

    info = KELAS_INFO[label_key]
    warna = info["warna"]
    teks = f"{info['nama']} {int(confidence * 100)}%"

    # 1. Gambar kotak bounding box
    cv2.rectangle(kartu, (bx, by), (bx + bw, by + bh), warna, 2)

    # 2. Hitung ukuran teks & pastikan posisi X tidak melewati batas kanan kartu
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.50
    thickness = 2
    (tw, th), _ = cv2.getTextSize(teks, font, font_scale, thickness)

    # Jika kotak label melewati pinggir kanan kartu, geser ke kiri otomatis
    label_x = min(bx, ukuran_kartu - tw - 10)
    label_x = max(4, label_x)
    label_y = max(by, th + 10)

    # 3. Gambar background label & teks putih bersih
    cv2.rectangle(kartu, (label_x, label_y - th - 8), (label_x + tw + 6, label_y), warna, -1)
    cv2.putText(kartu, teks, (label_x + 3, label_y - 4), font, font_scale, (255, 255, 255), thickness)

    return cv2.cvtColor(kartu, cv2.COLOR_BGR2RGB)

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

    fitur_scaled = scaler.transform([fitur])
    probs = model.predict_proba(fitur_scaled)[0]
    idx_max = np.argmax(probs)
    pred_kelas = model.classes_[idx_max]
    conf = probs[idx_max]

    if pred_kelas == lbl_asli:
        benar += 1

    kartu_rgb = buat_kartu_deteksi(img, (x, y, w, h), pred_kelas, conf)

    semua_hasil.append({
        "gambar": kartu_rgb,
        "asli": KELAS_INFO[lbl_asli]["nama"],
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
# SIMPAN SEMUA 164 HASIL DALAM 1 GAMBAR PANJANG + TAMPILKAN HALAMAN 1 DI LAYAR
# ==============================================================================
os.makedirs("hasil_pengujian", exist_ok=True)

# 1. Simpan seluruh 164 biji dalam 1 gambar utuh (8 kolom x 21 baris)
KOLOM_ALL = 8
BARIS_ALL = math.ceil(total_uji / KOLOM_ALL)
fig_all, axes_all = plt.subplots(BARIS_ALL, KOLOM_ALL, figsize=(18, BARIS_ALL * 2.4))
fig_all.subplots_adjust(wspace=0.06, hspace=0.22)

for idx in range(BARIS_ALL * KOLOM_ALL):
    r, c = idx // KOLOM_ALL, idx % KOLOM_ALL
    ax = axes_all[r, c]
    if idx < total_uji:
        item = semua_hasil[idx]
        ax.imshow(item["gambar"])
        warna_teks = "green" if item["status"] == "BENAR" else "red"
        ax.set_title(f"{item['asli']} [{item['status']}]", fontsize=7.5, color=warna_teks, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.0)
    else:
        ax.axis("off")
    ax.set_xticks([])
    ax.set_yticks([])

plt.suptitle(
    f"Hasil Pengujian Seluruh Data Uji Biji Kopi (Total: {total_uji} Biji | Akurasi: {akurasi_uji:.2f}%)",
    fontsize=14, fontweight="bold", y=0.995
)
plt.savefig("hasil_pengujian/semua_164_hasil_tes.png", dpi=150, bbox_inches="tight")
plt.close(fig_all)
print("Tersimpan lengkap (164 biji): hasil_pengujian/semua_164_hasil_tes.png")

# 2. Tampilkan preview rapi (4 baris x 5 kolom) di layar agar enak dilihat saat demo
KOLOM, BARIS = 5, 4
fig, axes = plt.subplots(BARIS, KOLOM, figsize=(16, 13))
fig.subplots_adjust(wspace=0.06, hspace=0.18)

for idx in range(BARIS * KOLOM):
    r, c = idx // KOLOM, idx % KOLOM
    ax = axes[r, c]
    if idx < total_uji:
        item = semua_hasil[idx]
        ax.imshow(item["gambar"])
        warna_teks = "green" if item["status"] == "BENAR" else "red"
        ax.set_title(f"Asli: {item['asli']} [{item['status']}]", fontsize=8.5, color=warna_teks, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(1.2)
    else:
        ax.axis("off")
    ax.set_xticks([])
    ax.set_yticks([])

plt.suptitle(
    f"Preview Hasil Pengujian Biji Kopi (Total Diuji: {total_uji} Biji | Akurasi: {akurasi_uji:.2f}%)",
    fontsize=13, fontweight="bold"
)
plt.show()