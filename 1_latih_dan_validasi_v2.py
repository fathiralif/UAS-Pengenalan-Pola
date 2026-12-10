import json
import os
import pickle
import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.measure import label, regionprops
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

KELAS_INFO = {
    "green":    {"nama": "Normal (Hijau)", "warna": (0, 200, 0)},
    "black":    {"nama": "Biji Hitam",     "warna": (50, 50, 50)},
    "broken":   {"nama": "Biji Pecah",     "warna": (0, 140, 255)},
    "infested": {"nama": "Berlubang",      "warna": (255, 0, 255)},
}

UKURAN = 128  # sisi terpanjang setelah resize (rasio aspek DIPERTAHANKAN)


# ----------------------------------------------------------------------------
# 1. PRA-PROSES & SEGMENTASI
# ----------------------------------------------------------------------------
def _resize_jaga_rasio(img, sisi=UKURAN):
    h, w = img.shape[:2]
    s = sisi / max(h, w)
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_CUBIC)


def _segmentasi(img_bgr):
    """
    Segmentasi berbasis JARAK WARNA terhadap background (diambil dari 4 sudut crop),
    lalu Otsu. Lebih stabil daripada Otsu grayscale + heuristik invert.
    """
    blur = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    k = max(3, min(h, w) // 10)
    sudut = np.concatenate([
        lab[:k, :k].reshape(-1, 3), lab[:k, -k:].reshape(-1, 3),
        lab[-k:, :k].reshape(-1, 3), lab[-k:, -k:].reshape(-1, 3),
    ])
    bg = np.median(sudut, axis=0)
    jarak = np.linalg.norm(lab - bg, axis=2)
    jarak8 = cv2.normalize(jarak, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, mask = cv2.threshold(jarak8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    lbl = label(mask > 0)
    props = regionprops(lbl)
    if not props:
        return None, None
    region = max(props, key=lambda r: r.area)
    bean = (lbl == region.label)
    return bean, region


# ----------------------------------------------------------------------------
# 2. EKSTRAKSI FITUR (bentuk + warna + tekstur)
# ----------------------------------------------------------------------------
def ekstrak_fitur_biji(crop_bgr):
    """
    Fitur Pengenalan Pola:
    - BENTUK  : area, eccentricity, solidity, extent, aspect ratio, euler number,
                circularity, rasio lubang, 7 Hu moments, ukuran asli (log)
    - WARNA   : mean, std, skewness pada L*a*b* dan HSV + persentil L + rasio piksel gelap
    - TEKSTUR : GLCM (2 jarak x 4 sudut, 5 properti) hanya di dalam biji + histogram LBP
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return None
    h0, w0 = crop_bgr.shape[:2]
    img = _resize_jaga_rasio(crop_bgr)

    bean, region = _segmentasi(img)
    if bean is None or region.area < 100:
        return None
    mask = bean.astype(np.uint8) * 255

    # ---------- BENTUK ----------
    area_ratio = region.area / float(img.shape[0] * img.shape[1])
    perimeter = max(region.perimeter, 1e-5)
    circularity = 4 * np.pi * region.area / (perimeter ** 2)
    minr, minc, maxr, maxc = region.bbox
    aspect_ratio = (maxc - minc) / (maxr - minr + 1e-5)
    major = max(region.major_axis_length, 1e-5)
    minor_over_major = region.minor_axis_length / major

    filled = binary_fill_holes(bean)
    hole_ratio = (filled.sum() - bean.sum()) / float(filled.sum() + 1e-5)

    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)

    ukuran_asli = np.log(h0 * w0 + 1.0)

    bentuk = [area_ratio, region.eccentricity, region.solidity, region.extent,
              aspect_ratio, minor_over_major, region.euler_number,
              circularity, hole_ratio, ukuran_asli] + list(hu)

    # ---------- WARNA ----------
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    warna = []
    for ruang in (lab, hsv):
        px = ruang[bean]
        for c in range(3):
            v = px[:, c].astype(np.float64)
            m, s = v.mean(), v.std()
            warna.extend([m, s, np.mean(((v - m) / (s + 1e-5)) ** 3)])

    L = lab[:, :, 0][bean].astype(np.float64)
    warna.extend(np.percentile(L, [10, 50, 90]))
    warna.append(np.mean(L < 0.6 * np.median(L)))  # rasio bintik gelap / lubang

    # ---------- TEKSTUR ----------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = gray[minr:maxr, minc:maxc]
    m = bean[minr:maxr, minc:maxc]
    q = (g.astype(np.float32) / 256.0 * 31).astype(np.uint8) + 1  # level 1..32
    q[~m] = 0
    glcm = graycomatrix(q, distances=[1, 2],
                        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=33, symmetric=True, normed=False).astype(np.float64)
    glcm[0, :, :, :] = 0  # buang pasangan yang melibatkan background
    glcm[:, 0, :, :] = 0
    glcm /= (glcm.sum(axis=(0, 1), keepdims=True) + 1e-12)

    tekstur = []
    for prop in ("contrast", "homogeneity", "energy", "correlation", "dissimilarity"):
        nilai = graycoprops(glcm, prop)  # (jarak, sudut)
        tekstur.extend(nilai.mean(axis=1))  # rata2 sudut -> rotation invariant

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[bean], bins=np.arange(0, 11), density=True)
    tekstur.extend(hist)

    fitur = np.array(bentuk + warna + tekstur, dtype=np.float64)
    return np.nan_to_num(fitur, nan=0.0, posinf=0.0, neginf=0.0)


# ----------------------------------------------------------------------------
# 3. DATA
# ----------------------------------------------------------------------------
def proses_folder(folder_name):
    with open(os.path.join(folder_name, "_annotations.coco.json"), "r") as f:
        coco = json.load(f)
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i["file_name"] for i in coco["images"]}

    X, y = [], []
    for ann in coco["annotations"]:
        label_name = categories[ann["category_id"]]
        if label_name not in KELAS_INFO:
            continue
        img = cv2.imread(os.path.join(folder_name, images[ann["image_id"]]))
        if img is None:
            continue
        x, y_box, w, h = map(int, ann["bbox"])
        crop = img[max(0, y_box):y_box + h, max(0, x):x + w]
        fitur = ekstrak_fitur_biji(crop)
        if fitur is not None:
            X.append(fitur)
            y.append(label_name)
    return np.array(X), np.array(y)


if __name__ == "__main__":
    print("=== TAHAP 1: EKSTRAKSI FITUR ===")
    X_train, y_train = proses_folder("train")
    X_valid, y_valid = proses_folder("valid")
    print(f"Data latih    : {len(X_train)} biji | jumlah fitur: {X_train.shape[1]}")
    print(f"Data validasi : {len(X_valid)} biji")
    print("Distribusi latih:", dict(zip(*np.unique(y_train, return_counts=True))))

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_valid_s = scaler.transform(X_valid)

    print("\n=== TAHAP 2: TUNING HYPERPARAMETER (Stratified 5-Fold CV pada data latih) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    gs_svm = GridSearchCV(
        SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
        {"C": [1, 10, 100, 500], "gamma": ["scale", 0.003, 0.01, 0.03]},
        cv=cv, scoring="accuracy", n_jobs=-1)
    gs_svm.fit(X_train_s, y_train)
    print(f"SVM terbaik : {gs_svm.best_params_} | CV acc = {gs_svm.best_score_ * 100:.2f}%")

    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                n_jobs=-1, random_state=42)
    et = ExtraTreesClassifier(n_estimators=500, class_weight="balanced",
                              n_jobs=-1, random_state=42)

    # Ensemble soft-voting: SVM + Random Forest + Extra Trees
    ensemble = VotingClassifier(
        estimators=[("svm", gs_svm.best_estimator_), ("rf", rf), ("et", et)],
        voting="soft", weights=[2, 1, 1], n_jobs=-1)

    cv_ens = cross_val_score(ensemble, X_train_s, y_train, cv=cv, scoring="accuracy")
    print(f"Ensemble CV acc = {cv_ens.mean() * 100:.2f}% (+/- {cv_ens.std() * 100:.2f})")

    print("\n=== TAHAP 3: VALIDASI ===")
    ensemble.fit(X_train_s, y_train)
    y_pred = ensemble.predict(X_valid_s)
    print(f"Akurasi Validasi : {accuracy_score(y_valid, y_pred) * 100:.2f}%\n")
    print(classification_report(y_valid, y_pred, digits=4))
    print("Confusion matrix (baris=asli, kolom=prediksi):")
    print(ensemble.classes_)
    print(confusion_matrix(y_valid, y_pred, labels=ensemble.classes_))

    # Model akhir dilatih ulang dengan train + valid (data uji tetap murni)
    print("\nMelatih ulang model akhir dengan train + valid ...")
    X_all = np.vstack([X_train, X_valid])
    y_all = np.concatenate([y_train, y_valid])
    scaler_final = StandardScaler().fit(X_all)
    ensemble.fit(scaler_final.transform(X_all), y_all)

    with open("basis_pola_kopi_v2.pkl", "wb") as f:
        pickle.dump({"scaler": scaler_final, "model": ensemble, "kelas_info": KELAS_INFO}, f)
    print("Tersimpan ke 'basis_pola_kopi_v2.pkl' (kompatibel dengan 2_tes_deteksi_gambar.py)")

