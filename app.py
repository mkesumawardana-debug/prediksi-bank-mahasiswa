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
    initial_sidebar_state="expanded"
)

# 2. Custom CSS untuk Mempercantik Tampilan
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        opacity: 0.9;
    }
    .result-card {
        background-color: #f8fafc;
        border-left: 6px solid #2563eb;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
        margin-bottom: 1rem;
    }
    .result-title {
        color: #64748b;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 0.3rem;
    }
    .result-bank {
        color: #0f172a;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

# 3. Melatih Model & Menghitung Akurasi (Cached)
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

    # Latih ulang dengan seluruh data untuk prediksi maksimal
    model_pipeline.fit(X, y)
    return model_pipeline, df, akurasi

model, df, akurasi = load_and_train()

# Mapping ikon & deskripsi tiap bank
INFO_BANK = {
    "Bank Digital": ("📱", "Cocok untuk transaksi harian serba cepat, bebas biaya admin bulanan, dan integrasi QRIS/e-wallet tinggi (contoh: SeaBank, Bank Jago, Blu)."),
    "BCA": ("🔵", "Unggul dalam kemudahan transaksi online, ekosistem QRIS & mobile banking yang stabil, serta jaringan ATM luas."),
    "BRI": ("🏦", "Ideal untuk tabungan pendidikan dengan jaringan ATM/agen hingga ke daerah dan kebutuhan transaksi tunai yang tinggi."),
    "BNI/Mandiri": ("🟠", "Banyak digunakan untuk rekening kemitraan kampus, pencairan beasiswa, dan pembayaran UKT mahasiswa.")
}

# 4. Header Utama
st.markdown("""
<div class="main-header">
    <h1>💳 FinCampus AI</h1>
    <p>Sistem Klasifikasi Cerdas Preferensi & Kebiasaan Perbankan Mahasiswa</p>
</div>
""", unsafe_allow_html=True)

# Metrik Ringkas di Bagian Atas
m1, m2, m3, m4 = st.columns(4)
m1.metric("Algoritma", "Random Forest")
m2.metric("Akurasi Model", f"{akurasi * 100:.1f}%")
m3.metric("Total Sampel Data", f"{len(df)} Mahasiswa")
m4.metric("Kategori Bank", f"{df['Bank_Utama'].nunique()} Kelas")

st.write("")

# 5. Tab Navigasi
tab1, tab2, tab3 = st.tabs(["🎯 Simulasi Prediksi", "📊 Eksplorasi Dataset", "ℹ️ Cara Kerja Model"])

with tab1:
    col_kiri, col_kanan = st.columns([1.1, 1.2], gap="large")

    with col_kiri:
        st.subheader("📝 Profil Kebiasaan Mahasiswa")
        with st.container(border=True):
            uang_saku = st.number_input(
                "💰 Uang Saku Bulanan (Rp)",
                min_value=300000, max_value=15000000, value=1500000, step=100000,
                help="Estimasi total uang saku atau pemasukan per bulan."
            )
            st.caption(f"Terbaca: **Rp {uang_saku:,.0f} / bulan**")

            qris = st.slider(
                "📲 Frekuensi Bayar Pakai QRIS (per Minggu)",
                min_value=0, max_value=35, value=12,
                help="Rata-rata jumlah transaksi menggunakan scan QRIS dalam 7 hari."
            )

            tujuan = st.selectbox(
                "🎯 Tujuan Utama Penggunaan Rekening",
                ['Transaksi_Harian', 'Belanja_Online', 'Tabungan_Pendidikan', 'Beasiswa_Kampus'],
                format_func=lambda x: x.replace("_", " ")
            )

            col_sub1, col_sub2 = st.columns(2)
            with col_sub1:
                ewallet = st.selectbox(
                    "👛 Intensitas Top-Up E-Wallet",
                    ['Jarang', 'Sedang', 'Sering']
                )
            with col_sub2:
                atm = st.selectbox(
                    "🏧 Kebutuhan ATM Fisik",
                    ['Rendah', 'Sedang', 'Tinggi']
                )

            admin = st.radio(
                "💸 Apakah menghindari biaya admin bulanan?",
                ['Ya', 'Tidak'],
                horizontal=True
            )

            tombol_prediksi = st.button("🔍 Analisis & Prediksi Bank", type="primary", use_container_width=True)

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

            ikon, deskripsi = INFO_BANK.get(hasil, ("🏦", ""))
            skor_tertinggi = max(probabilitas) * 100

            # Kartu Hasil Utama
            st.markdown(f"""
            <div class="result-card">
                <div class="result-title">Rekomendasi Kategori Bank Utama</div>
                <div class="result-bank">{ikon} {hasil}</div>
                <p style="margin-top:0.5rem; color:#334155;">{deskripsi}</p>
            </div>
            """, unsafe_allow_html=True)

            st.info(f"**Tingkat Keyakinan Model:** {skor_tertinggi:.1f}% cocok dengan profil input Anda.")

            # Rincian Probabilitas per Kelas
            st.write("**Distribusi Probabilitas Tiap Kategori Bank:**")
            df_prob = pd.DataFrame({
                'Kategori Bank': kelas_bank,
                'Probabilitas': probabilitas
            }).sort_values(by='Probabilitas', ascending=False)

            for _, row in df_prob.iterrows():
                persen = row['Probabilitas'] * 100
                st.write(f"**{row['Kategori Bank']}** — {persen:.1f}%")
                st.progress(float(row['Probabilitas']))
        else:
            with st.container(border=True):
                st.info("👈 Atur parameter kebiasaan mahasiswa di panel sebelah kiri, lalu klik tombol **Analisis & Prediksi Bank** untuk melihat hasil klasifikasi beserta rincian probabilitasnya.")
                st.markdown("""
                **Contoh Pola yang Dipelajari Model:**
                * **Bank Digital:** Uang saku menengah, frekuensi QRIS & e-wallet tinggi, sensitif biaya admin, jarang butuh ATM fisik.
                * **BCA:** Uang saku lebih tinggi, transaksi QRIS & belanja online sangat aktif, tidak keberatan biaya admin.
                * **BRI:** Fokus tabungan pendidikan, jarang memakai QRIS/e-wallet, sangat membutuhkan ATM fisik.
                * **BNI/Mandiri:** Dominan untuk keperluan beasiswa kampus dan pembayaran akademik.
                """)

with tab2:
    st.subheader("📊 Distribusi Data Latih Mahasiswa")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Jumlah Mahasiswa per Kategori Bank**")
        st.bar_chart(df['Bank_Utama'].value_counts())
    with c2:
        st.write("**Rata-Rata Uang Saku per Kategori Bank (Rp)**")
        rata_saku = df.groupby('Bank_Utama')['Uang_Saku_Bulanan'].mean()
        st.bar_chart(rata_saku)

    st.write("**Pratinjau Dataset (`dataset_bank_mahasiswa.csv`)**")
    st.dataframe(df, use_container_width=True, height=300)

with tab3:
    st.subheader("ℹ️ Arsitektur Machine Learning")
    st.markdown("""
    Aplikasi ini menggunakan pendekatan **Supervised Learning (Klasifikasi Multi-Kelas)** dengan alur pemrosesan sebagai berikut:
    1. **Preprocessing Numerik (`StandardScaler`):** Menyamakan skala fitur `Uang_Saku_Bulanan` (jutaan) dan `Frekuensi_QRIS_Mingguan` (puluhan).
    2. **Preprocessing Kategorikal (`OneHotEncoder`):** Mengubah fitur teks seperti `Tujuan_Utama` dan `Penggunaan_Ewallet` menjadi vektor biner.
    3. **Algoritma Klasifikasi (`RandomForestClassifier`):** Menggabungkan 100 pohon keputusan (*decision trees*) untuk memprediksi kategori bank paling sesuai beserta probabilitasnya.
    """)
