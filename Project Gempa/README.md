# Project Clustering Gempa Indonesia

Proyek machine learning untuk mengelompokkan karakteristik gempa di Indonesia menggunakan `K-Means`, lalu menampilkan hasil analisis melalui web berbasis `Flask`.

## Tujuan
- Mengelompokkan data gempa berdasarkan pola gabungan `latitude`, `longitude`, `magnitude`, dan `depth`.
- Memberikan interpretasi hasil cluster yang mudah dipahami user.
- Menampilkan visualisasi PCA dan peta lokasi input user.

## Teknologi
- Python
- Pandas, NumPy
- Scikit-learn (`StandardScaler`, `KMeans`, `PCA`)
- Matplotlib, Seaborn
- Flask
- Joblib

## Struktur Folder Penting
- `hasil/app.py` -> aplikasi web Flask (entry point).
- `hasil/training/Gempa.ipynb` -> notebook eksplorasi, training, dan evaluasi model.
- `hasil/templates/index.html` -> tampilan halaman web.
- `hasil/static/style.css` -> styling web.
- `hasil/datasets/katalog_gempa_v2.tsv` -> dataset utama.
- `hasil/datasets/pca_cluster_gempa.csv` -> data PCA + label cluster historis.
- `hasil/models/model_kmeans_gempa.pkl` -> model KMeans.
- `hasil/models/scaler_gempa.pkl` -> scaler fitur.
- `hasil/models/pca.pkl` -> model PCA untuk visualisasi.
- `hasil/data/indonesia_provinces.geojson` -> batas/label provinsi untuk peta.
- `hasil/cache/` -> file cache visualisasi (opsional, akan terbuat otomatis saat aplikasi berjalan).

## Cara Kerja Aplikasi
1. User mengisi `latitude`, `longitude`, `magnitude`, `depth`.
2. Input di-scale dengan `StandardScaler`.
3. Model `KMeans` memprediksi cluster (`0-3`).
4. Sistem menampilkan:
- Label cluster dan penjelasan cluster.
- Kategori kedalaman (`Dangkal`, `Menengah`, `Dalam`) dari rule-based.
- Tingkat keyakinan model berdasarkan jarak ke centroid.
- Status stabilitas (`Stabil` / `Perbatasan`) dibanding ambang `P90` jarak centroid historis.
5. Sistem menampilkan visualisasi:
- Plot PCA cluster historis + titik input user.
- Peta lokasi (lat/long) + titik input user.

## Penjelasan Output
- `Cluster`: hasil kemiripan terhadap pola data historis, bukan klasifikasi resmi BMKG.
- `Kategori Kedalaman`: label rule-based dari nilai depth input.
- `Jarak ke Centroid`: jarak input ke pusat cluster terpilih pada ruang fitur ter-scale.
- `Ambang P90`: batas empiris dari distribusi jarak training.
- `Status Stabilitas`:
- `Stabil` jika jarak <= P90.
- `Perbatasan` jika jarak > P90 (input mirip bisa lebih sensitif terhadap perubahan hasil).

## Menjalankan Web (Lokal)
Jalankan dari folder `Project Gempa/hasil`.

```bash
cd "Project Gempa/hasil"
python3 -m venv .venv
source .venv/bin/activate
pip install -r ../requirements.txt
python app.py
```

Lalu buka:

```text
http://127.0.0.1:5000
```

## Catatan
- Jika pertama kali menjalankan aplikasi terasa lebih lambat, itu normal karena proses load data/model dan generate visualisasi awal.
- Proyek ini untuk edukasi analitik dan eksplorasi pola, bukan sistem peringatan dini.
