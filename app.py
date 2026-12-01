import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Konfigurasi Halaman
st.set_page_config(
    page_title="FinCampus AI - Prediksi Bank Mahasiswa",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Custom CSS: Mengunci Kontras Teks Gelap di Atas Background & Kartu Terang
st.markdown("""
<style>
    /* Paksa skema warna terang agar widget bawaan Streamlit (dropdown, input) selaras */
    :root {
        color-scheme: light;
    }

    /* Background utama gradasi lembut */
    .stApp {
        background: linear-gradient(135deg, #dbeafe 0%, #eff6ff 45%, #e0f2fe 100%);
        background-attachment: fixed;
        color: #0f172a !important;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    /* Kunci semua teks umum, heading, dan label agar gelap pekat & kontras */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp span, .stApp label,
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stMarkdownContainer"] li,
    div[data-testid="stWidgetLabel"] p {
        color: #0f172a !important;
    }

    /* Banner Hero (teks di dalamnya tetap putih karena background biru tua) */
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 55%, #0284c7 100%);
        padding: 2rem 2.5rem;
        border-radius: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 12px 28px rgba(30, 58, 138, 0.25);
    }
    .hero-banner h1 {
        color: #ffffff !important;
        margin: 0;
        font-size: 2.3rem;
        font-weight: 800;
    }
    .hero-banner p {
        color: #dbeafe !important;
        margin: 0.4rem 0 0 0;
        font-size: 1.05rem;
    }

    /* Kartu Metrik */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #bfdbfe;
        padding: 1rem 1.2rem;
        border-radius: 16px;
        box-shadow: 0 4px 15px rgba(15, 23, 42, 0.06);
    }
    div[data-testid="stMetricLabel"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] div {
        color: #1e3a8a !important;
        font-weight: 800 !important;
    }

    /* Kontainer Form & Hasil (Kartu Putih Solid Sedikit Transparan) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.94);
        border-radius: 18px !important;
        border: 1px solid #bfdbfe !important;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
        padding: 0.6rem;
    }

    /* Input box & Selectbox agar terang dengan teks gelap */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        border-color: #93c5fd !important;
    }
    input {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }

    /* Kartu Hasil Prediksi (teks putih di atas gradasi gelap-cerah) */
    .result-card {
        padding: 1.6rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.14);
    }
    .result-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.22);
        color: #ffffff !important;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    .result-bank-name {
        color: #ffffff !important;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }
    .result-desc {
        color: #f8fafc !important;
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        line-height: 1.5;
    }

    /* Styling Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(255, 255, 255, 0.85);
        padding: 0.4rem;
        border-radius: 14px;
        border: 1px solid #bfdbfe;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #1e3a8a !important;
        font-weight: 600;
    }

    /* Tombol Utama */
    button[kind="primary"] {
        background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 1rem !important;
    }
    button[kind="primary"] p {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
</style>
""", unsafe_allow_html=True)

# 3. Melatih Model & Menghitung Akurasi
@st.cache_resource
def load_and_train():
    df = pd.read_csv('dataset_bank_mahasiswa.csv')
    X = df.drop('Bank_Utama', axis=1)
    y = df['Bank_Utama']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    kolom_numerik = ['Uang_Saku_Bulanan', 'Frekuensi_QRIS_Mingguan']
    kolom_kategorikal = [
        'Tujuan_Utama', 'Sensitif_Biaya_Admin',
        'Penggunaan_Ewallet', 'Butuh_ATM_Fisik'
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), kolom_numerik),
            ('cat', OneHotEncoder(handle_unknown='ignore'), kolom_kategorikal)
        ]
    )

    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    model_pipeline.fit(X_train, y_train)
    akurasi = accuracy_score(y_test, model_pipeline.predict(X_test))

    model_pipeline.fit(X, y)
    return model_pipeline, df, akurasi

model, df, akurasi = load_and_train()

TEMA_BANK = {
    "Bank Digital": {
        "ikon": "📱",
        "gradasi": "linear-gradient(135deg, #047857 0%, #10b981 100%)",
        "deskripsi": "Cocok untuk transaksi harian serba cepat, bebas biaya admin bulanan, dan integrasi QRIS/e-wallet tinggi (contoh: SeaBank, Bank Jago, Blu)."
    },
    "BCA": {
        "ikon": "🔵",
        "gradasi": "linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%)",
        "deskripsi": "Unggul dalam kemudahan transaksi online, ekosistem QRIS & mobile banking yang stabil, serta jaringan ATM luas."
    },
    "BRI": {
        "ikon": "🏦",
        "gradasi": "linear-gradient(135deg, #0369a1 0%, #0284c7 100%)",
        "deskripsi": "Ideal untuk tabungan pendidikan dengan jaringan ATM/agen hingga ke daerah dan kebutuhan transaksi tunai yang tinggi."
    },
    "BNI/Mandiri": {
        "ikon": "🟠",
        "gradasi": "linear-gradient(135deg, #b45309 0%, #d97706 100%)",
        "deskripsi": "Banyak digunakan untuk rekening kemitraan kampus, pencairan beasiswa, dan pembayaran UKT mahasiswa."
    }
}

# 4. Header Utama
st.markdown("""
<div class="hero-banner">
    <h1>💳 FinCampus AI</h1>
    <p>Sistem Klasifikasi Cerdas Preferensi & Kebiasaan Perbankan Mahasiswa</p>
</div>
""", unsafe_allow_html=True)

# Metrik Ringkas
m1, m2, m3, m4 = st.columns(4)
m1.metric("🤖 Algoritma", "Random Forest")
m2.metric("🎯 Akurasi Model", f"{akurasi * 100:.1f}%")
m3.metric("👥 Sampel Data", f"{len(df)} Mahasiswa")
m4.metric("🏦 Kategori Bank", f"{df['Bank_Utama'].nunique()} Kelas")

st.write("")

# 5. Tab Navigasi
tab1, tab2, tab3 = st.tabs(["🎯 Simulasi Prediksi", "📊 Eksplorasi Dataset", "ℹ️ Cara Kerja Model"])

with tab1:
    col_kiri, col_kanan = st.columns([1.05, 1.2], gap="large")

    with col_kiri:
        st.subheader("📝 Profil Kebiasaan Mahasiswa")
        with st.container(border=True):
            uang_saku = st.number_input(
                "💰 Uang Saku Bulanan (Rp)",
                min_value=300000, max_value=15000000, value=1500000, step=100000
            )
            st.caption(f"Nominal terbaca: **Rp {uang_saku:,.0f} / bulan**")

            qris = st.slider(
                "📲 Frekuensi Bayar Pakai QRIS (per Minggu)",
                min_value=0, max_value=35, value=12
            )

            tujuan = st.selectbox(
                "🎯 Tujuan Utama Penggunaan Rekening",
                ['Transaksi_Harian', 'Belanja_Online', 'Tabungan_Pendidikan', 'Beasiswa_Kampus'],
                format_func=lambda x: x.replace("_", " ")
            )

            c_sub1, c_sub2 = st.columns(2)
            with c_sub1:
                ewallet = st.selectbox(
                    "👛 Top-Up E-Wallet",
                    ['Jarang', 'Sedang', 'Sering']
                )
            with c_sub2:
                atm = st.selectbox(
                    "🏧 Kebutuhan ATM Fisik",
                    ['Rendah', 'Sedang', 'Tinggi']
                )

            admin = st.radio(
                "💸 Menghindari biaya admin bulanan?",
                ['Ya', 'Tidak'],
                horizontal=True
            )

            st.write("")
            tombol_prediksi = st.button("✨ Analisis & Prediksi Bank", type="primary", use_container_width=True)

    with col_kanan:
        st.subheader("📈 Hasil Klasifikasi")
        if tombol_prediksi:
            input_data = pd.DataFrame([{
                'Uang_Saku_Bulanan': uang_saku,
                'Frekuensi_QRIS_Mingguan': qris,
                'Tujuan_Utama': tujuan,
                'Sensitif_Biaya_Admin': admin,
                'Penggunaan_Ewallet': ewallet,
                'Butuh_ATM_Fisik': atm
            }])

            hasil = model.predict(input_data)[0]
            probabilitas = model.predict_proba(input_data)[0]
            kelas_bank = model.classes_

            tema = TEMA_BANK.get(hasil, {
                "ikon": "🏦",
                "gradasi": "linear-gradient(135deg, #1e3a8a 0%, #2563eb 100%)",
                "deskripsi": ""
            })
            skor_tertinggi = max(probabilitas) * 100

            st.markdown(f"""
            <div class="result-card" style="background: {tema['gradasi']};">
                <div class="result-badge">REKOMENDASI UTAMA • KECOCOKAN {skor_tertinggi:.1f}%</div>
                <div class="result-bank-name">{tema['ikon']} {hasil}</div>
                <p class="result-desc">{tema['deskripsi']}</p>
            </div>
            """, unsafe_allow_html=True)

            with st.container(border=True):
                st.write("**Distribusi Probabilitas Semua Kategori Bank:**")
                df_prob = pd.DataFrame({
                    'Kategori Bank': kelas_bank,
                    'Probabilitas': probabilitas
                }).sort_values(by='Probabilitas', ascending=False)

                for _, row in df_prob.iterrows():
                    persen = row['Probabilitas'] * 100
                    st.write(f"**{row['Kategori Bank']}** — `{persen:.1f}%`")
                    st.progress(float(row['Probabilitas']))
        else:
            with st.container(border=True):
                st.info("👈 Atur parameter kebiasaan mahasiswa di panel sebelah kiri, lalu klik tombol **Analisis & Prediksi Bank** untuk melihat hasilnya.")
                st.markdown("""
                **Karakteristik Tiap Kategori Bank:**
                * 🟢 **Bank Digital:** Uang saku menengah, aktif QRIS & e-wallet, sensitif biaya admin, jarang butuh ATM fisik.
                * 🔵 **BCA:** Uang saku lebih tinggi, transaksi QRIS & belanja online sangat aktif, tidak keberatan biaya admin.
                * 🩵 **BRI:** Fokus tabungan pendidikan, jarang memakai QRIS/e-wallet, sangat membutuhkan ATM fisik.
                * 🟠 **BNI/Mandiri:** Dominan untuk keperluan beasiswa kampus dan pembayaran akademik.
                """)

with tab2:
    with st.container(border=True):
        st.subheader("📊 Distribusi Data Latih Mahasiswa")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Jumlah Mahasiswa per Kategori Bank**")
            st.bar_chart(df['Bank_Utama'].value_counts(), color="#1d4ed8")
        with c2:
            st.write("**Rata-Rata Uang Saku per Kategori Bank (Rp)**")
            rata_saku = df.groupby('Bank_Utama')['Uang_Saku_Bulanan'].mean()
            st.bar_chart(rata_saku, color="#0284c7")

        st.write("**Pratinjau Dataset (`dataset_bank_mahasiswa.csv`)**")
        st.dataframe(df, use_container_width=True, height=300)

with tab3:
    with st.container(border=True):
        st.subheader("ℹ️ Arsitektur Machine Learning")
        st.markdown("""
        Aplikasi ini menggunakan pendekatan **Supervised Learning (Klasifikasi Multi-Kelas)** dengan tahapan berikut:
        1. **Preprocessing Numerik (`StandardScaler`):** Menyamakan skala fitur `Uang_Saku_Bulanan` dan `Frekuensi_QRIS_Mingguan`.
        2. **Preprocessing Kategorikal (`OneHotEncoder`):** Mengubah fitur teks seperti `Tujuan_Utama` dan `Penggunaan_Ewallet` menjadi representasi numerik.
        3. **Algoritma Klasifikasi (`RandomForestClassifier`):** Menggabungkan 100 pohon keputusan (*decision trees*) untuk memprediksi kategori bank paling sesuai beserta probabilitasnya.
        """)
