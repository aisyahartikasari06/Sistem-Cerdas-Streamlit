# Australia Climate Intelligence System

**Dashboard analisis suhu maksimum rata-rata tahunan Australia menggunakan Streamlit dan Random Forest Regression.**

Proyek ini dibuat untuk mata kuliah Pemrograman Sistem Cerdas. Aplikasi membantu pengguna menjelajahi persebaran suhu, mencari lokasi pengamatan, membandingkan tren historis, dan melihat hasil prediksi beserta evaluasi model.

## Dataset

File: `AustralianAverageMaxTemp.csv`

- **5.037 baris data** dari **112 lokasi pengamatan** di Australia.
- Periode pengamatan: **1975–2019**.
- Kolom: `lat` (lintang), `long` (bujur), `elev` (ketinggian), `name` (nama lokasi), `Year` (tahun), dan `Temp` (suhu maksimum rata-rata tahunan, °C).

Dataset merupakan data historis tahunan, **bukan data cuaca saat ini atau prakiraan cuaca harian**.

## Fitur dashboard

1. **Climate Overview** — ringkasan statistik, peta persebaran suhu, histogram, dan lokasi bersuhu tertinggi untuk tahun pilihan.
2. **Location Explorer** — dropdown nama lokasi yang bisa diklik atau diketik, informasi geografis, peta lokasi, dan grafik riwayat suhu.
3. **Historical Trends** — grafik perubahan suhu dan perbandingan dua lokasi berdasarkan rentang tahun.
4. **AI Temperature Prediction** — prediksi suhu maksimum rata-rata tahunan menggunakan Random Forest Regression, disertai perbandingan dengan nilai tercatat jika tersedia.
5. **Model Evaluation** — MAE, RMSE, R², grafik aktual vs prediksi, distribusi kesalahan, dan feature importance.

Data preprocessing dilakukan di dalam `app.py` dan tidak dibuat sebagai menu utama.

## Metode machine learning

Hanya satu algoritma machine learning yang digunakan, yaitu **Random Forest Regressor** dari Scikit-learn.

- **Input (X):** `lat`, `long`, `elev`, `Year`.
- **Target (y):** `Temp`.
- **Pelatihan:** data tahun 1975–2014.
- **Pengujian:** data tahun 2015–2019.
- **Evaluasi:** MAE, RMSE, dan R² pada data pengujian.

Prediksi pada periode pelatihan bukan ukuran kinerja pada data baru. Model juga tidak dimaksudkan untuk peramalan iklim jangka panjang di luar periode data.

## Struktur repository

```text
australia_climate_intelligence/
├── app.py
├── AustralianAverageMaxTemp.csv
├── requirements.txt
└── README.md
```

## Menjalankan di VS Code

Pastikan Python sudah terpasang. Buka terminal di folder yang berisi file-file proyek, kemudian jalankan:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

Jika semua library sudah terpasang di lingkungan Python yang digunakan, perintah instalasi dapat dilewati.

## Publikasi melalui GitHub dan Streamlit Community Cloud

1. Buat repository GitHub, misalnya `australia_climate_intelligence`.
2. Unggah keempat file dari proyek ini **langsung di root repository** (bukan hanya file ZIP).
3. Masuk ke [Streamlit Community Cloud](https://share.streamlit.io/) dan buat aplikasi dari repository tersebut.
4. Pilih branch `main` dan file utama `app.py`, lalu deploy.
5. Setelah berhasil, bagikan URL aplikasi yang diberikan Streamlit.

`requirements.txt` digunakan oleh server untuk menginstal library aplikasi. `README.md` berfungsi sebagai dokumentasi dan tidak memengaruhi pemrosesan prediksi.

## Catatan sumber data

Dataset CSV digunakan sebagai bahan tugas yang diperoleh melalui notebook Kaggle [Geospatial Data Visualisation | Australia](https://www.kaggle.com/code/shtrausslearning/geospatial-data-visualisation-australia). Periksa ketentuan lisensi atau izin distribusi ulang dataset sebelum memublikasikannya dalam repository public.
