# 💧 Water Prediction

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-092D8C?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FB8FCA?logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-092D8C)
![Machine Learning](https://img.shields.io/badge/Model-Random%20Forest-FB8FCA)

**Water Quality Analysis & Potability Prediction Dashboard**

Capstone Project — Data Science & Generative AI

## Project Overview

Water Prediction merupakan proyek klasifikasi potabilitas air menggunakan Machine Learning dan dashboard interaktif berbasis Streamlit. Proyek ini menganalisis karakteristik kualitas air, membandingkan performa tiga algoritma klasifikasi, serta memprediksi potabilitas sampel berdasarkan sembilan parameter fisik dan kimia.

Dashboard menggunakan model Random Forest yang telah dilatih dan disimpan sebagai pipeline. Dataset dan model dimuat otomatis dari folder proyek tanpa upload manual maupun training ulang saat aplikasi berjalan.

## Project Objectives

- Memahami karakteristik dan kualitas dataset melalui Exploratory Data Analysis (EDA).
- Menangani missing values dan ketidakseimbangan kelas pada proses training.
- Membandingkan Random Forest, Support Vector Machine (SVM), dan CatBoost.
- Menyediakan antarmuka interaktif untuk prediksi potabilitas air menggunakan model tersimpan.

## Dataset

Dataset: [`water_potability.csv`](dataset/water_potability.csv).

| Karakteristik | Jumlah |
| --- | ---: |
| Observasi | 3.276 |
| Kolom | 10 |
| Fitur input | 9 |
| Missing values | 1.434 |
| Baris duplikat | 0 |
| Tidak layak minum (0) | 1.998 (60,99%) |
| Layak minum (1) | 1.278 (39,01%) |

### Input Features

| Feature | Deskripsi |
| --- | --- |
| `ph` | Tingkat keasaman air |
| `Hardness` | Kesadahan air |
| `Solids` | Total padatan terlarut |
| `Chloramines` | Kandungan kloramin |
| `Sulfate` | Kandungan sulfat |
| `Conductivity` | Konduktivitas listrik |
| `Organic_carbon` | Kandungan karbon organik |
| `Trihalomethanes` | Kandungan trihalometana |
| `Turbidity` | Tingkat kekeruhan air |

Target: `Potability`, dengan label `0` (tidak layak minum) dan `1` (layak minum).

## Machine Learning Workflow

1. Pemeriksaan kualitas data dan eksplorasi distribusi fitur.
2. Penghapusan duplikasi dan pemisahan fitur dari target.
3. Stratified train-test split (80:20), dengan `random_state=42`.
4. Median imputation untuk missing values dan SMOTE untuk penyeimbangan kelas pada data training. SVM juga menggunakan RobustScaler.
5. Training dan evaluasi tiga algoritma klasifikasi.
6. Pemilihan model berdasarkan rata-rata Accuracy dan Precision.
7. Penyimpanan pipeline terbaik menggunakan Joblib dan integrasi ke Streamlit.

## Model Performance

Hasil evaluasi pada data testing berdasarkan output notebook:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **0.6555** | **0.5658** | 0.5039 | 0.5331 | 0.6790 | 0.6070 |
| SVM | 0.6143 | 0.5054 | **0.5469** | 0.5253 | 0.6541 | 0.5667 |
| CatBoost | 0.6479 | 0.5506 | 0.5312 | **0.5408** | **0.6799** | **0.6204** |

### Selected Model — Random Forest

Random Forest dipilih berdasarkan kriteria `(Accuracy + Precision) / 2`, dengan skor sekitar **0,6107**. CatBoost memiliki F1-score, ROC-AUC, dan PR-AUC lebih tinggi, tetapi bukan pemenang berdasarkan kriteria pemilihan yang digunakan dalam notebook.

- Accuracy: **65,55%**
- Precision: **56,58%**
- `n_estimators`: 300
- `random_state`: 42
- Pipeline: SimpleImputer (median) → SMOTE → RandomForestClassifier
- Model artifact: [`best_water_potability_model.pkl`](model/best_water_potability_model.pkl)

SMOTE hanya diterapkan ketika training; saat inferensi, pipeline melakukan imputasi dan prediksi tanpa oversampling atau training ulang.

## Dashboard Features

| Page | Description |
| --- | --- |
| **Home** | Ringkasan singkat proyek, latar belakang, tujuan, teknologi, dan model terpilih. |
| **Data Overview** | Preview dataset, tipe data, statistik deskriptif, missing values, dan duplikasi. |
| **Exploratory Data Analysis** | Histogram, boxplot, heatmap korelasi, scatter plot, dan permutation feature importance. |
| **Model Performance** | Perbandingan enam metrik evaluasi, confusion matrix, dan alasan pemilihan model. |
| **Water Prediction** | Form sembilan parameter, prediksi kelas potabilitas, dan probabilitas kelas 1 dari model tersimpan. |

Antarmuka menggunakan Deep Blue (`#092D8C`), Pink (`#FB8FCA`), dan White (`#FFFFFF`), dengan judul berbahasa Inggris dan penjelasan berbahasa Indonesia.

## Technology Stack

Python · Streamlit · Pandas · NumPy · Plotly · Scikit-learn · Imbalanced-learn · Joblib · CatBoost (eksperimen notebook).

## Project Structure

```text
Water-Prediction/
├── app/
│   └── app.py
├── dataset/
│   └── water_potability.csv
├── model/
│   └── best_water_potability_model.pkl
├── notebook/
│   └── water_prediction.ipynb
├── requirements.txt
└── README.md
```

Folder `venv/` dibuat secara lokal dan tidak perlu diunggah ke GitHub.

## Installation & Usage

Gunakan Python 3.11 atau 3.12 (disarankan). Jalankan perintah berikut pada terminal dari folder proyek.

### 1. Clone repository

```bash
git clone https://github.com/uti52/Water-Prediction.git
cd Water-Prediction
```

### 2. Create virtual environment

```bash
python -m venv venv
```

Windows (PowerShell):

```powershell
.\venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### 4. Run dashboard

```bash
python -m streamlit run app/app.py
```

Buka [http://localhost:8501](http://localhost:8501) pada browser.

### 5. Make a prediction

1. Buka halaman **Water Prediction**.
2. Masukkan sembilan parameter sesuai hasil pengukuran. Nilai awal adalah median dataset; ganti dengan nilai sampel yang sebenarnya.
3. Jika parameter belum diukur, hapus centang ketersediaannya agar pipeline menangani nilai kosong melalui imputasi. Minimal satu parameter harus tersedia.
4. Klik **Predict water potability**.
5. Lihat hasil klasifikasi dan probabilitas kelas 1.

## Troubleshooting

Model tersimpan membutuhkan `scikit-learn==1.6.1`. Dashboard memeriksa versi ini sebelum memuat model. Jika muncul pesan ketidaksesuaian versi, hentikan Streamlit, aktifkan virtual environment, lalu jalankan:

```bash
python -m pip install -r requirements.txt
python -c "import sklearn; print(sklearn.__version__)"
python -m pip check
```

Pastikan versi yang tampil adalah `1.6.1`. Dependensi juga menetapkan `imbalanced-learn==0.14.0`. Jalankan ulang dashboard menggunakan Python dari virtual environment. Pastikan dataset dan model tersedia pada lokasi sesuai struktur proyek.

## Limitations

Model memiliki accuracy 65,55% dan recall kelas layak sekitar 50,39% pada data testing. Hasil dapat salah, terutama jika data input tidak representatif atau banyak parameter tidak diukur. Probabilitas model bukan jaminan keamanan air.

**Dashboard ini merupakan proyek edukasi dan bukan pengganti pengujian laboratorium atau sertifikasi kelayakan air minum. Jangan menggunakan hasil prediksi sebagai satu-satunya dasar keputusan konsumsi air.**

## Repository

- [Training notebook](notebook/water_prediction.ipynb)
- [Dashboard source code](app/app.py)
- [GitHub repository](https://github.com/uti52/Water-Prediction)

---

**Water Prediction** · Capstone Project — Data Science & Generative AI
