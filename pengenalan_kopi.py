import json
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score

# Kelas target yang dipilih (Warna & Kondisi Fisik Biji Kopi)
TARGET_CLASSES = {
    "green": "Normal (Hijau Utuh)",
    "black": "Cacat Warna (Biji Hitam)",
    "broken": "Cacat Bentuk (Biji Pecah)",
    "infested": "Cacat Lubang (Insect Damage)"
}

# ==============================================================================
# TAHAP 1, 2, & 3: PRE-PROCESSING, SEGMENTASI, & EKSTRAKSI FITUR
# ==============================================================================
def segment_and_extract(crop_bgr):
    """
    Input : Citra potongan (crop) satu biji kopi dalam format BGR
    Output: mask (citra biner segmentasi), feature_vector (12 fitur), dict_fitur
    """
    # 1. Pre-processing: Resize standar & Gaussian Blur untuk reduksi noise
    crop_resized = cv2.resize(crop_bgr, (128, 128))
    gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Segmentasi Objek: Otsu Thresholding + Operasi Morfologi
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Pastikan biji kopi bernilai putih (255) dan background hitam (0)
    if np.mean(mask) > 127:
        mask = cv2.bitwise_not(mask)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 3A. Ekstraksi Fitur Morfologi Bentuk (3 Fitur)
    lbl = label(mask)
    props = regionprops(lbl)
    if not props:
        return None, None, None

    largest_region = max(props, key=lambda r: r.area)
    if largest_region.area < 100:  # Abaikan noise terlalu kecil
        return None, None, None

    eccentricity = largest_region.eccentricity
    solidity = largest_region.solidity
    minr, minc, maxr, maxc = largest_region.bbox
    aspect_ratio = (maxc - minc) / (maxr - minr + 1e-5)

    # 3B. Ekstraksi Fitur Color Moments CIE L*a*b* pada area biji saja (9 Fitur)
    lab = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2LAB)
    bean_pixels = lab[mask == 255]
    if len(bean_pixels) == 0:
        return None, None, None

    color_feats = []
    color_dict = {}
    for idx, ch in enumerate(["L", "a", "b"]):
        vals = bean_pixels[:, idx].astype(np.float64)
        mean_val = np.mean(vals)
        std_val = np.std(vals)
        skew_val = np.mean(((vals - mean_val) / (std_val + 1e-5)) ** 3)
        color_feats.extend([mean_val, std_val, skew_val])
        color_dict[f"{ch}_mean"] = round(mean_val, 2)
        color_dict[f"{ch}_std"] = round(std_val, 2)

    feature_vector = np.array([eccentricity, solidity, aspect_ratio] + color_feats)
    
    info_dict = {
        "Eccentricity": round(eccentricity, 3),
        "Solidity": round(solidity, 3),
        "Aspect Ratio": round(aspect_ratio, 3),
        **color_dict
    }
    return mask, feature_vector, info_dict


def load_dataset_split(split_dir):
    json_path = os.path.join(split_dir, "_annotations.coco.json")
    with open(json_path, "r") as f:
        coco = json.load(f)

    categories = {cat["id"]: cat["name"] for cat in coco["categories"]}
    images = {img["id"]: img["file_name"] for img in coco["images"]}

    X, y, samples = [], [], []

    for ann in coco["annotations"]:
        raw_label = categories[ann["category_id"]]
        if raw_label not in TARGET_CLASSES:
            continue

        img_path = os.path.join(split_dir, images[ann["image_id"]])
        img = cv2.imread(img_path)
        if img is None:
            continue

        x, y_box, w, h = map(int, ann["bbox"])
        crop = img[max(0, y_box):y_box+h, max(0, x):x+w]
        if crop.size == 0:
            continue

        mask, feat_vec, info_dict = segment_and_extract(crop)
        if feat_vec is not None:
            X.append(feat_vec)
            y.append(raw_label)
            samples.append({
                "crop_bgr": crop,
                "mask": mask,
                "true_label": raw_label,
                "info": info_dict
            })

    return np.array(X), np.array(y), samples


# ==============================================================================
# TAHAP 4: PEMBENTUKAN BASIS DATA POLA & PENGENALAN POLA (KNN)
# ==============================================================================
print("1. Memuat & mengekstrak fitur data latih (train)...")
X_train, y_train, _ = load_dataset_split("train")

print("2. Memuat & mengekstrak fitur data uji (test)...")
X_test, y_test, test_samples = load_dataset_split("test")

print(f"Total sampel latih: {len(X_train)} | Total sampel uji: {len(X_test)}")

# Normalisasi fitur (wajib untuk pengklasifikasi berbasis jarak seperti KNN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Pencocokan Pola menggunakan K-Nearest Neighbors (K=5, Jarak Euclidean)
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(X_train_scaled, y_train)

# Evaluasi pada seluruh data uji
y_pred = knn.predict(X_test_scaled)
print("\n=== HASIL EVALUASI PENGENALAN POLA BIJI KOPI ===")
print(f"Akurasi Keseluruhan: {accuracy_score(y_test, y_pred)*100:.2f}%\n")
print(classification_report(y_test, y_pred, target_names=[TARGET_CLASSES[k] for k in sorted(TARGET_CLASSES.keys())]))


# ==============================================================================
# VISUALISASI DEMO PENGENALAN CITRA (4 SAMPEL UJI BERBEDA KELAS)
# ==============================================================================
fig, axes = plt.subplots(4, 3, figsize=(13, 12))
fig.suptitle("Demo Sistem Pengenalan Pola Warna & Kondisi Biji Kopi", fontsize=14, fontweight="bold")

shown_classes = set()
row_idx = 0

for i, sample in enumerate(test_samples):
    lbl = sample["true_label"]
    if lbl not in shown_classes and row_idx < 4:
        shown_classes.add(lbl)
        
        # Prediksi 1 sampel ini
        feat_scaled = scaler.transform([X_test[i]])
        pred_lbl = knn.predict(feat_scaled)[0]
        
        crop_rgb = cv2.cvtColor(cv2.resize(sample["crop_bgr"], (128, 128)), cv2.COLOR_BGR2RGB)
        
        # Kolom 1: Citra Input Asli
        axes[row_idx, 0].imshow(crop_rgb)
        axes[row_idx, 0].set_title(f"Citra Uji ({lbl})")
        axes[row_idx, 0].axis("off")
        
        # Kolom 2: Hasil Segmentasi Biner
        axes[row_idx, 1].imshow(sample["mask"], cmap="gray")
        axes[row_idx, 1].set_title("Segmentasi Biner (Otsu)")
        axes[row_idx, 1].axis("off")
        
        # Kolom 3: Vektor Fitur & Keputusan Pengenalan Pola
        info = sample["info"]
        teks_hasil = (
            f"HASIL PENGENALAN POLA:\n"
            f"-> {TARGET_CLASSES[pred_lbl]}\n\n"
            f"Fitur Bentuk (Morfologi):\n"
            f"• Eccentricity : {info['Eccentricity']}\n"
            f"• Solidity     : {info['Solidity']}\n"
            f"• Aspect Ratio : {info['Aspect Ratio']}\n\n"
            f"Fitur Warna (CIE L*a*b* Mean):\n"
            f"• L* (Terang)  : {info['L_mean']}\n"
            f"• a* (Hijau-M) : {info['a_mean']}\n"
            f"• b* (Biru-K)  : {info['b_mean']}"
        )
        axes[row_idx, 2].text(0.05, 0.5, teks_hasil, fontsize=9.5, va="center", family="monospace",
                              bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f6f9", edgecolor="#cccccc"))
        axes[row_idx, 2].axis("off")
        
        row_idx += 1

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
