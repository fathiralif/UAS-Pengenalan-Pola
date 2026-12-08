import json
import os
import pickle
import cv2
import numpy as np
from skimage.measure import label, regionprops
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

KELAS_INFO = {
    "green":    {"nama": "Normal (Hijau)", "warna": (0, 200, 0)},      # Hijau
    "black":    {"nama": "Biji Hitam",     "warna": (50, 50, 50)},     # Abu Gelap/Hitam
    "broken":   {"nama": "Biji Pecah",     "warna": (0, 140, 255)},    # Oranye
    "infested": {"nama": "Berlubang",      "warna": (255, 0, 255)},    # Magenta
}

def ekstrak_fitur_biji(crop_bgr):
    """
    Mengekstrak 17 Fitur Pengenalan Pola:
    - 5 Fitur Morfologi Bentuk (Eccentricity, Solidity, Aspect Ratio, Extent, Euler Number)
    - 9 Fitur Warna Color Moments (Mean, Std, Skewness pada CIE L*a*b*)
    - 3 Fitur Tekstur GLCM (Contrast, Homogeneity, Energy)
    """
    # 1. Pre-processing
    crop_resized = cv2.resize(crop_bgr, (128, 128))
    gray = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Segmentasi Biner (Otsu Thresholding)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(mask) > 127:
        mask = cv2.bitwise_not(mask)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # Closing cukup 1 iterasi agar lubang kecil pada biji 'infested' tidak tertutup
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 3A. Ekstraksi Fitur Bentuk (5 Fitur)
    lbl = label(mask)
    props = regionprops(lbl)
    if not props:
        return None
    region = max(props, key=lambda r: r.area)
    if region.area < 100:
        return None

    eccentricity = region.eccentricity
    solidity = region.solidity
    extent = region.extent
    euler_number = region.euler_number  # Mendeteksi keberadaan lubang di dalam siluet biji
    minr, minc, maxr, maxc = region.bbox
    aspect_ratio = (maxc - minc) / (maxr - minr + 1e-5)

    bentuk_feats = [eccentricity, solidity, aspect_ratio, extent, euler_number]

    # 3B. Ekstraksi Fitur Warna CIE L*a*b* (9 Fitur)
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

    # 3C. Ekstraksi Fitur Tekstur GLCM (3 Fitur)
    # Masking background menjadi 0 agar tekstur hanya dihitung pada permukaan biji
    gray_masked = cv2.bitwise_and(gray, gray, mask=mask)
    glcm = graycomatrix(gray_masked, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, "contrast")[0, 0]
    homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    energy = graycoprops(glcm, "energy")[0, 0]

    tekstur_feats = [contrast, homogeneity, energy]

    return np.array(bentuk_feats + color_feats + tekstur_feats)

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
    print("=== TAHAP 1: PEMBAGIAN DATA & EKSTRAKSI 17 FITUR POLA ===")
    X_train, y_train = proses_folder("train")
    X_valid, y_valid = proses_folder("valid")

    print(f"Jumlah Data Latih (train)    : {len(X_train)} biji")
    print(f"Jumlah Data Validasi (valid) : {len(X_valid)} biji")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)

    # Gunakan SVM (RBF) dengan penyeimbang kelas otomatis & probability=True untuk persen (%)
    svm = SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)
    svm.fit(X_train_scaled, y_train)

    y_pred_valid = svm.predict(X_valid_scaled)
    acc_valid = accuracy_score(y_valid, y_pred_valid) * 100
    print(f"Akurasi Validasi             : {acc_valid:.2f}%\n")
    print(classification_report(y_valid, y_pred_valid))

    with open("basis_pola_kopi.pkl", "wb") as f:
        pickle.dump({"scaler": scaler, "model": svm, "kelas_info": KELAS_INFO}, f)
    print("Basis data pola baru berhasil disimpan ke 'basis_pola_kopi.pkl'!")