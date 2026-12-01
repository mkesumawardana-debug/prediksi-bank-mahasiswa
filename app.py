import streamlit as st
import pandas as pd
import joblib

# Konfigurasi halaman web
st.set_page_config(page_title="Prediksi Bank Mahasiswa", page_icon="🏦", layout="centered")

# Memuat model yang sudah dilatih
@st.cache_resource
def load_model():
    return joblib.load('model_bank_mahasiswa.pkl')

model = load_model()

# Judul dan deskripsi aplikasi
st.title("🏦 Klasifikasi Preferensi Bank Mahasiswa")
st.write("Masukkan profil kebiasaan finansial mahasiswa di bawah ini untuk memprediksi bank utama yang paling sesuai.")
st.divider()

# Form input pengguna
with st.form("form_prediksi"):
    col1, col2 = st.columns(2)
    
    with col1:
        uang_saku = st.number_input(
            "Uang Saku Bulanan (Rp)", 
            min_value=300000, max_value=15000000, value=1500000, step=100000
        )
        tujuan = st.selectbox(
            "Tujuan Utama Rekening",
            ['Transaksi_Harian', 'Belanja_Online', 'Tabungan_Pendidikan', 'Beasiswa_Kampus']
        )
        ewallet = st.selectbox(
            "Intensitas Top-Up E-Wallet",
            ['Jarang', 'Sedang', 'Sering']
        )
        
    with col2:
        qris = st.slider(
            "Frekuensi Bayar Pakai QRIS (per Minggu)", 
            min_value=0, max_value=40, value=10
        )
        admin = st.radio(
            "Menghindari Biaya Admin Bulanan?",
            ['Ya', 'Tidak'], horizontal=True
        )
        atm = st.selectbox(
            "Kebutuhan Mesin ATM Fisik",
            ['Rendah', 'Sedang', 'Tinggi']
        )
        
    submit = st.form_submit_button("Prediksi Bank Utama", use_container_width=True)

# Proses prediksi saat tombol ditekan
if submit:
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
    
    st.success(f"### Rekomendasi / Prediksi Bank Utama: **{hasil}**")
    
    # Menampilkan grafik probabilitas tiap bank
    st.write("**Tingkat Kecocokan (Probabilitas) per Kategori Bank:**")
    df_prob = pd.DataFrame({
        'Kategori Bank': kelas_bank,
        'Probabilitas (%)': [round(p * 100, 1) for p in probabilitas]
    }).sort_values(by='Probabilitas (%)', ascending=False)
    
    st.bar_chart(df_prob.set_index('Kategori Bank'))