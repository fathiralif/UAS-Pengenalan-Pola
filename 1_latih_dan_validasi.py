import json
import os
import pickle
import cv2
import numpy as np
from skimage.measure import label, regionprops
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Mapping nama kelas & warna kotak (BGR) persis seperti gaya di contoh foto
KELAS_INFO = {
    "green":    {"nama": "Normal (Hijau)", "warna": (0, 200, 0)},      # Hijau
    "black":    {"nama": "Biji Hitam",     "warna": (50, 50, 50)},     # Abu Gelap/Hitam
    "broken":   {"nama": "Biji Pecah",     "warna": (0, 140, 255)},    # Oranye
    "infested": {"nama": "Berlubang",      "warna": (255, 0, 255)},    # Magenta
}

def ekstrak_fitur_biji(crop_bgr):
    crop_resized = cv2.resize(crop_bgr, (128, 128))
    gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Segmentasi Otsu
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(mask) > 127:
        mask = cv2.bitwise_not(mask)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Fitur Morfologi Bentuk
    lbl = label(mask)
    props = regionprops(lbl)
    if not props:
        return None
    region = max(props, key=lambda r: r.area)
    if region.area < 100:
        return None

    eccentricity = region.eccentricity
    solidity = region.solidity
    minr, minc, maxr, maxc = region.bbox
    aspect_ratio = (maxc - minc) / (maxr - minr + 1e-5)

    # Fitur Warna CIE L*a*b*
    lab = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2LAB)
    pixels = lab[mask == 255]
    if len(pixels) == 0:
        return None

    color_feats = []
    for idx in range(3):
        vals = pixels[:, idx].astype(np.float64)
        mean_v = np.mean(vals)
        std_v = np.std(vals)
        skew_v = np.mean(((vals - mean_v) / (std_v + 1e-5)) ** 3)
        color_feats.extend([mean_v, std_v, skew_v])

    return np.array([eccentricity, solidity, aspect_ratio] + color_feats)

def proses_folder(folder_name):
    json_path = os.path.join(folder_name, "_annotations.coco.json")
    with open(json_path, "r") as f:
        coco = json.load(f)

    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i["file_name"] for i in coco["images"]}

    X, y = [], []
    for ann in coco["annotations"]:
        label_name = categories[ann["category_id"]]
        if label_name not in KELAS_INFO:
            continue
        img_path = os.path.join(folder_name, images[ann["image_id"]])
        img = cv2.imread(img_path)
        if img is None:
            continue
        x, y_box, w, h = map(int, ann["bbox"])
        crop = img[max(0, y_box):y_box+h, max(0, x):x+w]
        if crop.size == 0:
            continue
        fitur = ekstrak_fitur_biji(crop)
        if fitur is not None:
            X.append(fitur)
            y.append(label_name)
    return np.array(X), np.array(y)

if __name__ == "__main__":
    print("=== TAHAP 1: PEMBAGIAN DATA & PELATIHAN POLA ===")
    X_train, y_train = proses_folder("train")
    X_valid, y_valid = proses_folder("valid")

    print(f"Jumlah Data Latih (train)    : {len(X_train)} biji")
    print(f"Jumlah Data Validasi (valid) : {len(X_valid)} biji")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)

    # Gunakan KNN (K=7) agar persentase keyakinan (probability) terlihat halus
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")
    knn.fit(X_train_scaled, y_train)

    acc_valid = accuracy_score(y_valid, knn.predict(X_valid_scaled)) * 100
    print(f"Akurasi Validasi             : {acc_valid:.2f}%")

    # Simpan basis data pola ke file
    with open("basis_pola_kopi.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "model": knn, "kelas_info": KELAS_INFO}, f)
    print("Basis data pola berhasil disimpan ke 'basis_pola_kopi.pkl'!")
