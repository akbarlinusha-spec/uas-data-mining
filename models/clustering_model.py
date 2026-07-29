import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class CoffeeClusteringModel:
    def __init__(self, n_clusters=3):
        self.n_clusters = n_clusters
        self.model = None
        self.scaler = StandardScaler()
        self.data = None
        self.feature_columns = []
        
    def load_data(self):
        """Load dataset gerai kopi"""
        self.data = pd.read_csv('data/coffee_shops.csv')
        return self.data
    
    def prepare_features(self):
        """Pilih fitur untuk clustering"""
        # Ambil kolom numerik
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Fitur yang mungkin digunakan
        possible_features = ['latitude', 'longitude', 'customer_density', 
                           'visitor_count', 'competitor_distance', 'population']
        
        # Pilih fitur yang ada di dataset
        self.feature_columns = [col for col in possible_features if col in numeric_cols]
        
        # Kalau ga ada, pakai semua kolom numerik
        if not self.feature_columns:
            self.feature_columns = numeric_cols
            
        return self.feature_columns
    
    def train(self):
        """Train K-Means clustering"""
        self.prepare_features()
        
        # Ambil data fitur
        X = self.data[self.feature_columns].copy()
        
        # Handle missing values
        X = X.fillna(X.mean())
        
        # Scaling
        X_scaled = self.scaler.fit_transform(X)
        
        # K-Means
        self.model = KMeans(n_clusters=self.n_clusters, random_state=42)
        self.labels = self.model.fit_predict(X_scaled)
        
        # Tambahkan label ke data
        self.data['Cluster'] = self.labels
        return self.data
    
    def predict_cluster(self, features):
        """Prediksi klaster untuk lokasi baru"""
        features_scaled = self.scaler.transform([features])
        cluster = self.model.predict(features_scaled)
        return cluster[0]
    
    def get_cluster_info(self, cluster_id):
        """Dapatkan info klaster"""
        cluster_data = self.data[self.data['Cluster'] == cluster_id]
        avg_size = len(self.data) / self.n_clusters
        
        info = {
            'size': len(cluster_data),
            'is_quiet': len(cluster_data) < (avg_size * 0.6),
            'centers': {}
        }
        
        for col in self.feature_columns:
            if col in cluster_data.columns:
                info['centers'][col] = cluster_data[col].mean()
        
        return info