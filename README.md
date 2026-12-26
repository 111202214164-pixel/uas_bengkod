# UAS Bengkel Koding Data Science — Prediksi Keinginan Pindah Kerja

- **Nama:** Dimas Nugroho Hutomo
- **NIM:** A11.2022.14164
- **Mata Kuliah:** Bengkel Koding — Data Science (Semester Ganjil 2026/2027)
- **Universitas:** Universitas Dian Nuswantoro (UDINUS)

## Deskripsi Proyek
Proyek *capstone* UAS ini membangun model Machine Learning untuk memprediksi apakah peserta pelatihan Big Data & Data Science memiliki keinginan untuk pindah kerja (`ingin_pindah_kerja`: `1 = Ya`, `0 = Tidak`) menggunakan dataset `UAS_DS_BENGKOD.csv` (25.000 baris, 27 kolom), serta melakukan *deployment* model terbaik menggunakan **Streamlit Cloud**.

## Struktur Repositori
```text
.
├── dataset/
│   └── UAS_DS_BENGKOD.csv                                  # Dataset asli
├── model/
│   ├── best_model_pipeline.joblib                          # Pipeline model terbaik (Preprocessing + Tuned RF)
│   └── model_metadata.json                                 # Metadata evaluasi 9 model & feature importance
├── UAS_DS_Dimas_Nugroho_Hutomo_A11_2022_14164.ipynb        # Notebook EDA, 9 eksperimen model, analisis & export
├── app.py                                                  # Aplikasi web Streamlit
├── requirements.txt                                        # Dependensi untuk Streamlit Cloud
└── README.md
```

## Ringkasan Eksperimen (9 Model)
Tiga kategori model yang dievaluasi pada 3 skenario (*Direct Modeling*, *Preprocessing*, dan *Hyperparameter Tuning* dengan *Stratified 5-Fold CV*):
1. **Konvensional:** Logistic Regression
2. **Ensemble Bagging:** Random Forest Classifier
3. **Ensemble Voting:** Voting Classifier (Logistic Regression + KNN + Decision Tree)

**Model Terbaik:** **Random Forest (Hyperparameter Tuned)** dengan Pipeline preprocessing anti-*data leakage* (`Accuracy: 84.26%`, `Precision: 67.02%`, `Recall: 72.57%`, `F1-Score: 69.68%`).

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment ke Streamlit Cloud
1. Unggah seluruh isi repositori ini ke GitHub (public repository).
2. Buka [share.streamlit.io](https://share.streamlit.io/), login dengan GitHub, lalu klik **New app**.
3. Pilih repositori, branch `main`, dan Main file path: `app.py`.
4. Klik **Deploy!** dan pastikan aplikasi dapat diakses publik.
