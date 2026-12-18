## D. Evaluasi Model
Kedua model dibandingkan dengan Accuracy, Precision, Recall, F1-Score, dan Confusion Matrix.
Karena test set hanya 11 data (1 kesalahan = turun ±9% akurasi), perbandingan utama memakai
**Repeated Stratified 5-Fold CV (10 ulangan)**.

**Pertanyaan 1: Model mana lebih baik?**
Di test set keduanya sama persis (akurasi 90,9%). Di cross-validation, SVM sedikit unggul
(akurasi 92,5% vs 91,5%, F1 0,922 vs 0,914) dengan Recall sama (0,924). Selisih ini jauh di bawah
simpangan baku (±8%), jadi tidak signifikan secara statistik. Saya memilih **SVM** karena performanya
setara/sedikit lebih baik, stabil pada data kecil, dan bekerja baik pada fitur yang sudah distandardisasi.
Kekurangannya, SVM RBF lebih sulit dijelaskan dibanding model linear (tidak ada koefisien langsung).

**Pertanyaan 3: Risiko salah prediksi**
- **False Negative** (provinsi anemia tinggi diprediksi rendah) adalah kesalahan paling berbahaya:
  wilayah yang butuh intervensi (suplementasi zat besi, skrining anak, perbaikan gizi) terlewat sehingga
  anak tetap berisiko anemia (gangguan tumbuh kembang, konsentrasi belajar, imunitas).
- **False Positive** (rendah diprediksi tinggi) risikonya lebih ringan: sumber daya terpakai di wilayah
  yang sebenarnya tidak prioritas.
- Karena itu pada kasus kesehatan masyarakat, **Recall** kelas "Anemia Tinggi" lebih diprioritaskan daripada Precision.

## E. Analisis & Kesimpulan
1. **Fitur paling berpengaruh** (permutation importance): **Province** paling dominan (SVM 0,217; RF 0,182),
   disusul **Asthma** (0,113) dan **Pneumonia** (0,044) pada SVM. `Year` hampir tidak berpengaruh (0,000),
   artinya anemia lebih ditentukan karakteristik wilayah daripada tren waktu. Bali konsisten tertinggi
   (rata-rata 31,1%), DKI Jakarta terendah (20,6%). Ini adalah **korelasi statistik, bukan sebab-akibat**.
2. **Makna bagi pengguna nyata** (dinas kesehatan/pembuat kebijakan): model bisa dipakai sebagai alat
   *screening awal* untuk memprioritaskan provinsi/tahun yang perlu perhatian program anemia, dan
   menunjukkan bahwa intervensi perlu disesuaikan per wilayah.
3. **Layak diterapkan di dunia nyata?** **Belum layak untuk dipakai langsung sebagai keputusan.** Alasannya:
   (a) data hanya 54 baris dan 6 provinsi, sehingga hasil tidak stabil dan belum tentu berlaku untuk provinsi lain;
   (b) data agregat tingkat provinsi, jadi tidak bisa memprediksi anemia pada anak individu (ecological fallacy);
   (c) label "tinggi/rendah" dibuat dari median, bukan standar klinis;
   (d) data dari provinsi yang sama muncul di train dan test, sehingga skor berpotensi terlalu optimistis;
   (e) tidak ada fitur penyebab anemia (asupan zat besi, ekonomi, sanitasi, dll.).
   Model layak sebagai **prototipe/eksplorasi**; untuk produksi perlu data lebih banyak, fitur sosial-gizi,
   ambang klinis (mis. WHO), dan validasi lebih ketat.
