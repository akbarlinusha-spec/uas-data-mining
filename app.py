import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from models.diabetes_model import DiabetesModel
from models.clustering_model import CoffeeClusteringModel
import warnings
warnings.filterwarnings('ignore')

# ========== KONFIGURASI HALAMAN ==========
st.set_page_config(
    page_title="UAS Data Mining - Prediksi Diabetes & Analisis Gerai Kopi",
    page_icon="📊",
    layout="wide"
)

# ========== SIDEBAR ==========
st.sidebar.title("📊 UAS Data Mining")
st.sidebar.markdown("---")
st.sidebar.markdown("**Nama:** Muhammad Akbar")
st.sidebar.markdown("**NIM:** 23146078")
st.sidebar.markdown("**Mata Kuliah:** Data Mining (SIF304)")
st.sidebar.markdown("**Dosen:** Teuku Rizky Noviandy, S.Kom., M.Kom.")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "📌 Pilih Halaman",
    ["🏠 Home", "🩺 Prediksi Diabetes", "☕ Analisis Gerai Kopi"]
)

# ========== LOAD MODEL (CACHE) ==========
@st.cache_resource
def load_diabetes_model():
    """Load model diabetes"""
    with st.spinner('⏳ Memuat model diabetes...'):
        model = DiabetesModel()
        model.load_data()
        model.train_models()
        return model

@st.cache_resource
def load_clustering_model():
    """Load model clustering"""
    with st.spinner('⏳ Memuat model clustering...'):
        model = CoffeeClusteringModel(n_clusters=3)
        model.load_data()
        model.train()
        return model

# ============================================================
# HALAMAN HOME
# ============================================================
if page == "🏠 Home":
    st.title("🏠 Selamat Datang di Proyek UAS Data Mining")
    st.markdown("---")
    
    st.markdown("""
    ### 📋 Deskripsi Proyek
    
    Proyek ini mengimplementasikan **dua model data mining** dalam satu aplikasi web:
    
    1. **🩺 Klasifikasi Diabetes** - Memprediksi risiko diabetes menggunakan 3 metode
    2. **☕ Clustering Gerai Kopi** - Mengelompokkan lokasi gerai dan mendeteksi zona sepi
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🩺 Klasifikasi Diabetes")
        st.markdown("""
        **Metode:**
        - K-Nearest Neighbors (KNN)
        - Naïve Bayesian
        - Decision Tree
        
        **Evaluasi:**
        - Accuracy, Precision, Recall, F1-Score
        - Confusion Matrix
        
        **Fitur:**
        - Input data pasien
        - Prediksi risiko diabetes
        """)
    
    with col2:
        st.subheader("☕ Clustering Gerai Kopi")
        st.markdown("""
        **Metode:**
        - K-Means Clustering
        
        **Analisis:**
        - Visualisasi persebaran gerai
        - Identifikasi zona ramai/sepi
        - Informasi detail tiap klaster
        
        **Fitur:**
        - Prediksi klaster lokasi baru
        """)
    
    st.info("👈 **Gunakan sidebar di kiri untuk navigasi ke halaman lainnya**")

# ============================================================
# HALAMAN PREDIKSI DIABETES
# ============================================================
elif page == "🩺 Prediksi Diabetes":
    st.title("🩺 Prediksi Risiko Diabetes")
    st.markdown("Berdasarkan **Pima Indians Diabetes Database**")
    st.markdown("---")
    
    # Load model
    model = load_diabetes_model()
    
    # ===== EVALUASI MODEL =====
    st.header("📊 Evaluasi Model")
    
    # Buat dataframe metrik
    metrics_data = []
    for name, results in model.results.items():
        metrics_data.append({
            'Model': name,
            'Accuracy': f"{results['accuracy']:.3f}",
            'Precision': f"{results['precision']:.3f}",
            'Recall': f"{results['recall']:.3f}",
            'F1-Score': f"{results['f1']:.3f}"
        })
    
    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
    
    # ===== CONFUSION MATRIX =====
    st.subheader("📈 Confusion Matrix")
    cols = st.columns(3)
    
    for idx, (name, results) in enumerate(model.results.items()):
        with cols[idx]:
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(
                results['confusion_matrix'],
                annot=True,
                fmt='d',
                cmap='Blues',
                ax=ax,
                cbar=False
            )
            ax.set_title(f'{name}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            st.pyplot(fig)
            plt.close()
    
    # ===== FORM PREDIKSI =====
    st.header("🔮 Prediksi Pasien")
    st.markdown("Masukkan data pasien untuk prediksi risiko diabetes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pregnancies = st.number_input("👶 Jumlah Kehamilan", 0, 20, 1)
        glucose = st.number_input("🩸 Kadar Glukosa", 0, 200, 120)
        blood_pressure = st.number_input("💓 Tekanan Darah", 0, 150, 70)
        skin_thickness = st.number_input("📏 Ketebalan Kulit", 0, 100, 20)
    
    with col2:
        insulin = st.number_input("💉 Kadar Insulin", 0, 900, 80)
        bmi = st.number_input("⚖️ BMI", 0.0, 70.0, 30.0)
        diabetes_pedigree = st.number_input("🧬 Diabetes Pedigree", 0.0, 3.0, 0.5)
        age = st.number_input("🎂 Usia", 1, 100, 30)
    
    selected_model = st.selectbox(
        "📌 Pilih Model",
        list(model.models.keys())
    )
    
    if st.button("🔮 Prediksi", type="primary", use_container_width=True):
        features = [pregnancies, glucose, blood_pressure, skin_thickness,
                   insulin, bmi, diabetes_pedigree, age]
        
        prediction, probability = model.predict(selected_model, features)
        
        st.markdown("### 📋 Hasil Prediksi")
        
        col1, col2, col3 = st.columns([2, 1, 1])
        
        with col1:
            if prediction == 1:
                st.error("⚠️ **Pasien Berisiko DIABETES**")
                st.warning("Segera konsultasikan ke dokter untuk pemeriksaan lebih lanjut")
            else:
                st.success("✅ **Pasien TIDAK Berisiko Diabetes**")
                st.info("Tetap jaga pola hidup sehat!")
        
        with col2:
            st.metric("Status", "Diabetes" if prediction == 1 else "Normal")
        
        with col3:
            st.metric("Probabilitas", f"{probability[prediction]*100:.1f}%")

# ============================================================
# HALAMAN ANALISIS GERAI KOPI
# ============================================================
else:
    st.title("☕ Analisis Klaster Gerai Kopi")
    st.markdown("Identifikasi **Zona Sepi** dan **Zona Ramai**")
    st.markdown("---")
    
    # Load model
    model = load_clustering_model()
    
    # ===== VISUALISASI =====
    st.header("🗺️ Visualisasi Persebaran Gerai Kopi")
    
    if 'latitude' in model.data.columns and 'longitude' in model.data.columns:
        fig = px.scatter(
            model.data,
            x='longitude',
            y='latitude',
            color='Cluster',
            title='Persebaran Gerai Kopi Berdasarkan Klaster',
            labels={'longitude': 'Longitude', 'latitude': 'Latitude'},
            color_continuous_scale='Viridis',
            hover_data=['Cluster']
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("⚠️ Dataset tidak memiliki kolom latitude/longitude untuk visualisasi")
        st.dataframe(model.data.head(10), use_container_width=True)
    
    # ===== INFORMASI KLASTER =====
    st.header("📋 Informasi Klaster")
    
    cols = st.columns(model.n_clusters)
    
    for idx, col in enumerate(cols):
        info = model.get_cluster_info(idx)
        
        with col:
            st.markdown(f"### Klaster {idx}")
            
            if info['is_quiet']:
                st.error("🔴 **Zona Sepi**")
                st.caption("Gerai sedikit, berpotensi sepi")
            else:
                st.success("🟢 **Zona Ramai**")
                st.caption("Gerai banyak, berpotensi ramai")
            
            st.metric("Jumlah Gerai", info['size'])
            
            # Tampilkan rata-rata fitur
            with st.expander("📊 Detail Rata-rata"):
                for feat, val in info['centers'].items():
                    if feat != 'Cluster':
                        st.metric(feat.replace('_', ' ').title(), f"{val:.2f}")
    
    # ===== PREDIKSI LOKASI BARU =====
    st.header("🔮 Prediksi Klaster Lokasi Baru")
    st.markdown("Masukkan data lokasi baru untuk menentukan klaster")
    
    if model.feature_columns:
        input_values = []
        cols = st.columns(min(len(model.feature_columns), 3))
        
        for idx, feature in enumerate(model.feature_columns):
            with cols[idx % len(cols)]:
                label = feature.replace('_', ' ').title()
                value = st.number_input(label, value=0.0, format="%.2f")
                input_values.append(value)
        
        if st.button("🔮 Prediksi Klaster", type="primary", use_container_width=True):
            if len(input_values) == len(model.feature_columns):
                cluster = model.predict_cluster(input_values)
                info = model.get_cluster_info(cluster)
                
                st.markdown("### 📋 Hasil Prediksi")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Klaster", f"Klaster {cluster}")
                
                with col2:
                    status = "🔴 Zona Sepi" if info['is_quiet'] else "🟢 Zona Ramai"
                    st.metric("Status", status)
                
                with col3:
                    st.metric("Jumlah Gerai di Klaster", info['size'])
    else:
        st.warning("⚠️ Tidak ada fitur untuk prediksi. Pastikan dataset memiliki kolom numerik.")