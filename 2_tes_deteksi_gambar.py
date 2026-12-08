import os
import json
import pickle
import importlib.util
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Memuat fungsi ekstrak_fitur_biji langsung dari file 1_latih_dan_validasi.py
spec = importlib.util.spec_from_file_location("latih", "1_latih_dan_validasi.py")
latih_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latih_mod)
ekstrak_fitur_biji = latih_mod.ekstrak_fitur_biji

# Membuka basis data pola yang sudah disimpan oleh file 1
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

    # 2. Gambar kotak background untuk tulisan label di atas bounding box
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2
    (tw, th), _ = cv2.getTextSize(teks, font, font_scale, thickness)
    
    y_label = max(y, th + 10)
    cv2.rectangle(img_bgr, (x, y_label - th - 10), (x + tw + 8, y_label), warna, -1)

    # 3. Tulis teks putih kontras di atas label
    cv2.putText(img_bgr, teks, (x + 4, y_label - 5), font, font_scale, (255, 255, 255), thickness)
    return img_bgr

# Ambil 4 contoh gambar berbeda kelas dari folder 'test'
with open("test/_annotations.coco.json", "r") as f:
    coco_test = json.load(f)

categories = {c["id"]: c["name"] for c in coco_test["categories"]}
images = {i["id"]: i["file_name"] for i in coco_test["images"]}

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
fig.subplots_adjust(wspace=0.05)

kelas_terpilih = set()
kolom = 0

for ann in coco_test["annotations"]:
    lbl_asli = categories[ann["category_id"]]
    if lbl_asli not in KELAS_INFO or lbl_asli in kelas_terpilih:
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

    # Prediksi kelas & persentase keyakinan (%)
    fitur_scaled = scaler.transform([fitur])
    probs = model.predict_proba(fitur_scaled)[0]
    idx_max = np.argmax(probs)
    pred_kelas = model.classes_[idx_max]
    conf = probs[idx_max]

    # Gambar kotak & label di atas citra asli
    img_hasil = gambar_kotak_deteksi(img.copy(), (x, y, w, h), pred_kelas, conf)

    # Zoom pas di area sekitar biji kopi seperti pada gambar contoh
    pad = 35
    y1, y2 = max(0, y - pad - 25), min(img.shape[0], y + h + pad)
    x1, x2 = max(0, x - pad), min(img.shape[1], x + w + pad)
    tampilan = cv2.cvtColor(img_hasil[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)

    axes[kolom].imshow(tampilan)
    axes[kolom].set_xticks([])
    axes[kolom].set_yticks([])
    kelas_terpilih.add(lbl_asli)
    kolom += 1

    if kolom == 4:
        break

plt.suptitle("Hasil Pengujian Deteksi & Klasifikasi Kondisi Biji Kopi (Data Test)", fontsize=13, fontweight="bold")
plt.show()