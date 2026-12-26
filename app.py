import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# -----------------------------------------------------------------------------
# Konfigurasi Halaman
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja — UAS Bengkel Koding DS",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "best_model_pipeline.joblib"
META_PATH = BASE_DIR / "model" / "model_metadata.json"

# -----------------------------------------------------------------------------
# Pemuatan Model & Metadata (Cached)
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_metadata():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

if not MODEL_PATH.exists() or not META_PATH.exists():
    st.error(
        "File model (`model/best_model_pipeline.joblib`) atau metadata (`model/model_metadata.json`) "
        "belum ditemukan. Jalankan notebook terlebih dahulu untuk menghasilkan artefak model."
    )
    st.stop()

model_pipeline = load_model()
metadata = load_metadata()

# -----------------------------------------------------------------------------
# Custom Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f2942 0%, #1d4e89 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0.45rem 0 0 0;
        color: #dbe9f6;
        font-size: 0.98rem;
    }
    .result-box-high {
        background-color: #fff1f0;
        border-left: 6px solid #d9381e;
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        color: #5c1409;
    }
    .result-box-low {
        background-color: #eefaf0;
        border-left: 6px solid #1e8e3e;
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        color: #0f4c22;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar — Identitas & Ringkasan Model
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 Identitas Capstone UAS")
    st.info(
        f"**Nama:** {metadata['student_name']}  \n"
        f"**NIM:** {metadata['student_nim']}  \n"
        "**Mata Kuliah:** Bengkel Koding — Data Science  \n"
        "**Institusi:** Universitas Dian Nuswantoro (UDINUS)"
    )

    st.markdown("### 🏆 Model Terbaik")
    m = metadata["best_metrics"]
    st.success(f"**{metadata['best_model_name']}**")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['accuracy']*100:.2f}%")
    c2.metric("F1-Score", f"{m['f1_score']*100:.2f}%")
    c3, c4 = st.columns(2)
    c3.metric("Precision", f"{m['precision']*100:.2f}%")
    c4.metric("Recall", f"{m['recall']*100:.2f}%")

    st.markdown("---")
    st.caption(
        "Model disimpan sebagai satu objek `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`) "
        "sehingga imputasi, encoding, dan scaling berjalan otomatis pada setiap input baru."
    )

# -----------------------------------------------------------------------------
# Header Utama
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <h1>💼 Sistem Prediksi Keinginan Pindah Kerja Peserta Pelatihan</h1>
        <p>
            Aplikasi Machine Learning untuk membantu perusahaan Big Data &amp; Data Science memprediksi
            apakah peserta pelatihan berpotensi mencari pekerjaan baru atau bertahan setelah lulus pelatihan.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Tabs Navigasi
# -----------------------------------------------------------------------------
tab_pred, tab_eval, tab_info = st.tabs(
    ["🔮 Prediksi Peserta", "📊 Evaluasi & Perbandingan 9 Model", "📘 Penjelasan Fitur & Metodologi"]
)

# =============================================================================
# TAB 1: PREDIKSI PESERTA
# =============================================================================
with tab_pred:
    st.subheader("Formulir Input Profil Peserta Pelatihan")
    st.write(
        "Lengkapi 17 fitur di bawah ini (sesuai fitur terpilih pada model terbaik) atau gunakan "
        "tombol **Preset Contoh** untuk pengujian cepat."
    )

    # Preset untuk kemudahan demo
    if "preset" not in st.session_state:
        st.session_state.preset = "default"

    pcol1, pcol2, pcol3 = st.columns([1.2, 1.2, 2.6])
    with pcol1:
        if st.button("🔴 Isi Contoh: Risiko Pindah Tinggi", use_container_width=True):
            st.session_state.preset = "high_risk"
    with pcol2:
        if st.button("🟢 Isi Contoh: Cenderung Bertahan", use_container_width=True):
            st.session_state.preset = "low_risk"

    if st.session_state.preset == "high_risk":
        defaults = {
            "indeks_pembangunan_kota": 0.624,
            "jenis_kelamin": "Laki-laki",
            "pengalaman_relevan": "Tidak ada",
            "status_kuliah": "Kuliah penuh waktu",
            "pendidikan": "S1",
            "jurusan": "STEM",
            "lama_pengalaman_thn": 2,
            "ukuran_perusahaan": "<10",
            "tipe_perusahaan": "Startup tahap awal",
            "jeda_pindah_kerja_thn": 1,
            "jam_pelatihan": 42,
            "jumlah_modul_selesai": 5,
            "skor_kepuasan_kerja": 38.5,
            "persentase_kenaikan_gaji": 2.0,
            "akses_lamaran_linkedin": "Sering",
            "estimasi_gaji_bulanan_juta": 9.5,
            "sertifikasi_it": "Data Science Bootcamp",
        }
    elif st.session_state.preset == "low_risk":
        defaults = {
            "indeks_pembangunan_kota": 0.920,
            "jenis_kelamin": "Laki-laki",
            "pengalaman_relevan": "Ada",
            "status_kuliah": "Tidak kuliah",
            "pendidikan": "S2",
            "jurusan": "STEM",
            "lama_pengalaman_thn": 12,
            "ukuran_perusahaan": "1000-4999",
            "tipe_perusahaan": "Swasta (PT)",
            "jeda_pindah_kerja_thn": 4,
            "jam_pelatihan": 78,
            "jumlah_modul_selesai": 10,
            "skor_kepuasan_kerja": 82.0,
            "persentase_kenaikan_gaji": 15.5,
            "akses_lamaran_linkedin": "Tidak Pernah",
            "estimasi_gaji_bulanan_juta": 32.0,
            "sertifikasi_it": "Tidak Ada",
        }
    else:
        defaults = {
            "indeks_pembangunan_kota": 0.850,
            "jenis_kelamin": "Laki-laki",
            "pengalaman_relevan": "Ada",
            "status_kuliah": "Tidak kuliah",
            "pendidikan": "S1",
            "jurusan": "STEM",
            "lama_pengalaman_thn": 5,
            "ukuran_perusahaan": "100-500",
            "tipe_perusahaan": "Swasta (PT)",
            "jeda_pindah_kerja_thn": 1,
            "jam_pelatihan": 50,
            "jumlah_modul_selesai": 8,
            "skor_kepuasan_kerja": 65.0,
            "persentase_kenaikan_gaji": 10.0,
            "akses_lamaran_linkedin": "Kadang",
            "estimasi_gaji_bulanan_juta": 18.0,
            "sertifikasi_it": "Tidak Ada",
        }

    opt_jk = ["Laki-laki", "Perempuan", "Lainnya"]
    opt_peng = ["Ada", "Tidak ada"]
    opt_kuliah = ["Tidak kuliah", "Kuliah penuh waktu", "Kuliah paruh waktu"]
    opt_pend = ["SD", "SMA", "S1", "S2", "S3"]
    opt_jur = ["STEM", "Humaniora", "Bisnis", "Seni", "Lainnya", "Tanpa jurusan"]
    opt_ukuran = ["<10", "10-49", "50-99", "100-500", "500-999", "1000-4999", "5000-9999", "10000+"]
    opt_tipe = [
        "Swasta (PT)",
        "Startup berpendanaan",
        "Sektor publik",
        "Startup tahap awal",
        "LSM",
        "Lainnya",
    ]
    opt_linkedin = ["Tidak Pernah", "Kadang", "Sering"]
    opt_sertif = ["Tidak Ada", "Data Science Bootcamp", "Sertifikasi IT Lainnya"]

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("#### 👤 Demografi & Pendidikan")
            jenis_kelamin = st.selectbox("Jenis Kelamin", opt_jk, index=opt_jk.index(defaults["jenis_kelamin"]))
            indeks_pembangunan_kota = st.slider(
                "Indeks Pembangunan Kota (0.45 - 0.95)",
                min_value=0.448,
                max_value=0.949,
                value=float(defaults["indeks_pembangunan_kota"]),
                step=0.001,
                format="%.3f",
            )
            status_kuliah = st.selectbox(
                "Status Perkuliahan", opt_kuliah, index=opt_kuliah.index(defaults["status_kuliah"])
            )
            pendidikan = st.selectbox("Jenjang Pendidikan", opt_pend, index=opt_pend.index(defaults["pendidikan"]))
            jurusan = st.selectbox("Bidang Jurusan", opt_jur, index=opt_jur.index(defaults["jurusan"]))
            sertifikasi_it = st.selectbox(
                "Sertifikasi IT", opt_sertif, index=opt_sertif.index(defaults["sertifikasi_it"])
            )

        with col_b:
            st.markdown("#### 🏢 Pengalaman & Perusahaan")
            pengalaman_relevan = st.selectbox(
                "Memiliki Pengalaman Relevan", opt_peng, index=opt_peng.index(defaults["pengalaman_relevan"])
            )
            lama_pengalaman_thn = st.slider(
                "Lama Pengalaman Kerja (tahun, 0 = <1 thn, 21 = >20 thn)",
                min_value=0,
                max_value=21,
                value=int(defaults["lama_pengalaman_thn"]),
            )
            jeda_pindah_kerja_thn = st.slider(
                "Jeda Pindah Kerja Terakhir (tahun, 0 = Belum pernah, 5 = >4 thn)",
                min_value=0,
                max_value=5,
                value=int(defaults["jeda_pindah_kerja_thn"]),
            )
            ukuran_perusahaan = st.selectbox(
                "Ukuran Perusahaan Saat Ini (jumlah karyawan)",
                opt_ukuran,
                index=opt_ukuran.index(defaults["ukuran_perusahaan"]),
            )
            tipe_perusahaan = st.selectbox(
                "Tipe Perusahaan Saat Ini", opt_tipe, index=opt_tipe.index(defaults["tipe_perusahaan"])
            )

        with col_c:
            st.markdown("#### 📈 Kepuasan, Gaji & Pelatihan")
            skor_kepuasan_kerja = st.slider(
                "Skor Kepuasan Kerja (30 - 90)",
                min_value=30.0,
                max_value=90.0,
                value=float(defaults["skor_kepuasan_kerja"]),
                step=0.5,
            )
            persentase_kenaikan_gaji = st.slider(
                "Persentase Kenaikan Gaji Terakhir (%)",
                min_value=0.0,
                max_value=20.0,
                value=float(defaults["persentase_kenaikan_gaji"]),
                step=0.5,
            )
            estimasi_gaji_bulanan_juta = st.number_input(
                "Estimasi Gaji Bulanan (Juta Rupiah)",
                min_value=0.0,
                max_value=50.0,
                value=float(defaults["estimasi_gaji_bulanan_juta"]),
                step=0.5,
            )
            akses_lamaran_linkedin = st.selectbox(
                "Frekuensi Akses Lamaran di LinkedIn",
                opt_linkedin,
                index=opt_linkedin.index(defaults["akses_lamaran_linkedin"]),
            )
            jam_pelatihan = st.number_input(
                "Jumlah Jam Pelatihan Diselesaikan (1 - 336 jam)",
                min_value=1,
                max_value=336,
                value=int(defaults["jam_pelatihan"]),
                step=1,
            )
            jumlah_modul_selesai = st.number_input(
                "Jumlah Modul Pelatihan Diselesaikan (0 - 44)",
                min_value=0,
                max_value=44,
                value=int(defaults["jumlah_modul_selesai"]),
                step=1,
            )

        submitted = st.form_submit_button("🚀 Jalankan Prediksi Keinginan Pindah Kerja", use_container_width=True, type="primary")

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "indeks_pembangunan_kota": float(indeks_pembangunan_kota),
                    "jenis_kelamin": jenis_kelamin,
                    "pengalaman_relevan": pengalaman_relevan,
                    "status_kuliah": status_kuliah,
                    "pendidikan": pendidikan,
                    "jurusan": jurusan,
                    "lama_pengalaman_thn": float(lama_pengalaman_thn),
                    "ukuran_perusahaan": ukuran_perusahaan,
                    "tipe_perusahaan": tipe_perusahaan,
                    "jeda_pindah_kerja_thn": float(jeda_pindah_kerja_thn),
                    "jam_pelatihan": float(jam_pelatihan),
                    "jumlah_modul_selesai": int(jumlah_modul_selesai),
                    "skor_kepuasan_kerja": float(skor_kepuasan_kerja),
                    "persentase_kenaikan_gaji": float(persentase_kenaikan_gaji),
                    "akses_lamaran_linkedin": akses_lamaran_linkedin,
                    "estimasi_gaji_bulanan_juta": float(estimasi_gaji_bulanan_juta),
                    "sertifikasi_it": sertifikasi_it,
                }
            ]
        )

        pred_class = int(model_pipeline.predict(input_df)[0])
        proba = model_pipeline.predict_proba(input_df)[0]
        prob_stay = float(proba[0])
        prob_leave = float(proba[1])

        st.markdown("---")
        st.subheader("📌 Hasil Prediksi Model")

        res_col1, res_col2 = st.columns([1.4, 1])
        with res_col1:
            if pred_class == 1:
                st.markdown(
                    f"""
                    <div class="result-box-high">
                        <h3 style="margin-top:0;">⚠️ Prediksi: INGIN PINDAH KERJA (Kelas 1)</h3>
                        <p style="font-size:1.05rem;">
                            Peserta ini memiliki probabilitas <b>{prob_leave*100:.2f}%</b> untuk mencari
                            pekerjaan baru setelah menyelesaikan pelatihan.
                        </p>
                        <p style="margin-bottom:0;">
                            <b>Rekomendasi:</b> Prioritaskan dalam pipeline rekrutmen apabila cocok dengan kebutuhan
                            perusahaan, atau evaluasi faktor kepuasan kerja &amp; kompensasi sebelum penempatan.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="result-box-low">
                        <h3 style="margin-top:0;">✅ Prediksi: TIDAK INGIN PINDAH KERJA (Kelas 0)</h3>
                        <p style="font-size:1.05rem;">
                            Peserta ini memiliki probabilitas <b>{prob_stay*100:.2f}%</b> untuk tetap bertahan
                            di pekerjaan saat ini (risiko pindah kerja hanya <b>{prob_leave*100:.2f}%</b>).
                        </p>
                        <p style="margin-bottom:0;">
                            <b>Rekomendasi:</b> Peserta cenderung mengikuti pelatihan murni untuk peningkatan
                            kompetensi (<i>upskilling</i>) dan memiliki potensi retensi yang stabil.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with res_col2:
            fig_prob, ax_prob = plt.subplots(figsize=(5.2, 2.7))
            labels = ["Tidak Ingin Pindah (0)", "Ingin Pindah (1)"]
            values = [prob_stay * 100, prob_leave * 100]
            colors = ["#2e8b57", "#d9534f"]
            bars = ax_prob.barh(labels, values, color=colors, height=0.55)
            ax_prob.set_xlim(0, 115)
            ax_prob.set_xlabel("Probabilitas (%)")
            ax_prob.set_title("Distribusi Probabilitas Prediksi")
            for bar, val in zip(bars, values):
                ax_prob.text(val + 2, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontweight="bold")
            sns.despine(ax=ax_prob)
            plt.tight_layout()
            st.pyplot(fig_prob)
            plt.close(fig_prob)

        with st.expander("🔍 Lihat Ringkasan Data Input yang Diproses Pipeline"):
            st.dataframe(input_df, use_container_width=True)

# =============================================================================
# TAB 2: EVALUASI & PERBANDINGAN 9 MODEL
# =============================================================================
with tab_eval:
    st.subheader("Perbandingan Performa 9 Model (3 Kategori × 3 Skenario Eksperimen)")

    comp_df = pd.DataFrame(metadata["comparison_table"])
    st.dataframe(
        comp_df.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score"], color="#d4edda"),
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "**Catatan Penting Analisis:** Skor tinggi pada *Skenario 1 (Direct Modeling)* disebabkan oleh "
        "**5.842 baris duplikat** yang bocor ke data latih & uji serta kolom *data leakage* (`sudah_ajukan_resign`). "
        "Setelah pembersihan data menyeluruh pada Skenario 2 & 3, **Tuned Random Forest** mencapai performa terbaik "
        "yang jujur dan generalizable (**F1-Score 0.6968**, **Accuracy 0.8426**, **Recall 0.7257**)."
    )

    vcol1, vcol2 = st.columns(2)

    with vcol1:
        st.markdown("#### Perbandingan F1-Score per Skenario")
        fig1, ax1 = plt.subplots(figsize=(6.5, 4.3))
        sns.barplot(data=comp_df, x="Model", y="F1-Score", hue="Skenario", palette="Set2", ax=ax1)
        ax1.set_ylim(0, 1.05)
        ax1.tick_params(axis="x", rotation=12)
        for container in ax1.containers:
            ax1.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        ax1.set_title("F1-Score Lintas 9 Eksperimen")
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with vcol2:
        st.markdown("#### Top 12 Feature Importance (Model Terbaik)")
        fi_df = pd.DataFrame(metadata["feature_importance"])
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.3))
        sns.barplot(data=fi_df, x="Importance", y="Fitur", palette="magma", ax=ax2)
        for i, v in enumerate(fi_df["Importance"]):
            ax2.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=8)
        ax2.set_xlim(0, fi_df["Importance"].max() * 1.18)
        ax2.set_title("Faktor Paling Berpengaruh (Tuned Random Forest)")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("#### Ringkasan Pembersihan Dataset & Distribusi Kelas")
    ds = metadata["dataset_summary"]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Data Mentah", f"{ds['raw_rows']:,} baris")
    d2.metric("Duplikat Dihapus", f"{ds['duplicates_removed']:,} baris")
    d3.metric("Data Bersih Unik", f"{ds['clean_rows']:,} baris")
    d4.metric("Fitur Terpilih", f"{len(ds['selected_features'])} fitur")

# =============================================================================
# TAB 3: PENJELASAN FITUR & METODOLOGI
# =============================================================================
with tab_info:
    st.subheader("Metodologi & Penjelasan Fitur")

    st.markdown(
        """
        ### Alur Kerja Data Science (CRISP-DM / Capstone Workflow)
        1. **Exploratory Data Analysis (EDA):** Audit 25.000 baris dan 27 kolom menemukan 5.842 baris duplikat (tanpa `id_peserta`),
           placeholder tersembunyi (`?`, `-`, `tidak diisi`), salah format tanggal Excel (`Oct-49` -> `10-49`),
           inkonsistensi kapitalisasi/spasi, anomali numerik (`indeks_pembangunan_kota > 1`, `jam_pelatihan <= 0` atau `> 336`, `skor_tes_awal > 100`),
           ketidakseimbangan kelas (~3:1), serta *data leakage* pada kolom `sudah_ajukan_resign`.
        2. **Direct Modeling (Skenario 1):** Pelatihan langsung `Logistic Regression`, `Random Forest`, dan `Voting Classifier (LR+KNN+DT)` dengan konversi minimal.
        3. **Preprocessing Anti-Leakage (Skenario 2):** Pembersihan data deterministik, penghapusan fitur *data leakage* & noise, lalu `ColumnTransformer`
           (imputasi median/modus, `OrdinalEncoder`, `OneHotEncoder`, `StandardScaler`) di dalam `Pipeline` yang di-`fit` hanya pada data latih,
           serta `class_weight='balanced'`.
        4. **Hyperparameter Tuning (Skenario 3):** Optimasi menggunakan *Stratified 5-Fold Cross-Validation* dengan metrik `f1`.
        5. **Deployment:** Penyimpanan `Pipeline` terbaik (`Tuned Random Forest`) dan publikasi melalui Streamlit Cloud.
        """
    )

    feature_desc = pd.DataFrame(
        [
            ("indeks_pembangunan_kota", "Numerik (0-1)", "Indeks tingkat pembangunan kota tempat tinggal peserta"),
            ("jenis_kelamin", "Nominal", "Jenis kelamin peserta (Laki-laki, Perempuan, Lainnya)"),
            ("pengalaman_relevan", "Nominal", "Apakah peserta memiliki pengalaman kerja relevan (Ada/Tidak ada)"),
            ("status_kuliah", "Nominal", "Status perkuliahan saat ini"),
            ("pendidikan", "Ordinal", "Jenjang pendidikan terakhir (SD -> S3)"),
            ("jurusan", "Nominal", "Bidang jurusan pendidikan (STEM, Bisnis, Humaniora, Seni, dll.)"),
            ("lama_pengalaman_thn", "Numerik (0-21)", "Total lama pengalaman kerja dalam tahun"),
            ("ukuran_perusahaan", "Ordinal", "Jumlah karyawan pada perusahaan tempat bekerja saat ini"),
            ("tipe_perusahaan", "Nominal", "Jenis organisasi tempat bekerja (Swasta, Startup, Publik, LSM)"),
            ("jeda_pindah_kerja_thn", "Numerik (0-5)", "Selisih tahun antara pekerjaan sebelumnya dan saat ini"),
            ("jam_pelatihan", "Numerik (1-336)", "Total jam pelatihan yang telah diselesaikan"),
            ("jumlah_modul_selesai", "Numerik (0-44)", "Jumlah modul pelatihan yang diselesaikan"),
            ("skor_kepuasan_kerja", "Numerik (30-90)", "Skor tingkat kepuasan peserta terhadap pekerjaan saat ini"),
            ("persentase_kenaikan_gaji", "Numerik (0-20%)", "Persentase kenaikan gaji terakhir peserta"),
            ("akses_lamaran_linkedin", "Ordinal", "Frekuensi peserta mengakses lowongan kerja di LinkedIn"),
            ("estimasi_gaji_bulanan_juta", "Numerik (Juta Rp)", "Perkiraan gaji bulanan peserta saat ini"),
            ("sertifikasi_it", "Nominal", "Kepemilikan sertifikasi IT / Data Science Bootcamp"),
        ],
        columns=["Nama Fitur", "Tipe", "Keterangan"],
    )
    st.markdown("### Daftar 17 Fitur Prediktor yang Digunakan Model")
    st.dataframe(feature_desc, use_container_width=True, hide_index=True)

    st.markdown("### Best Hyperparameters (Tuned Random Forest)")
    st.json(metadata["best_params"])
