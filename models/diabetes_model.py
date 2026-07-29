import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class DiabetesModel:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.results = {}
        self.feature_names = []
        
    def load_data(self):
        """Load dataset diabetes"""
        df = pd.read_csv('data/diabetes.csv')
        
        # TAMPILKAN NAMA KOLOM DI TERMINAL
        print("=" * 60)
        print("📊 KOLOM YANG TERSEDIA:")
        for i, col in enumerate(df.columns):
            print(f"   {i+1}. '{col}'")
        print("=" * 60)
        
        # CARI TAHU KOLOM TARGET
        # Coba berbagai kemungkinan nama
        possible_targets = ['Outcome', 'outcome', 'Class', 'class', 'target', 'Target', 'diabetes', 'Diabetes', 'y']
        
        target_col = None
        for col in possible_targets:
            if col in df.columns:
                target_col = col
                break
        
        # KALAU TIDAK KETEMU, CARI KOLOM YANG ISINYA 0/1
        if target_col is None:
            for col in df.columns:
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) == 2 and sorted(unique_vals) == [0, 1]:
                    target_col = col
                    print(f"🔍 Menemukan target di kolom: '{col}' (berisi 0 dan 1)")
                    break
        
        # KALAU MASIH TIDAK KETEMU, PAKAI KOLOM TERAKHIR
        if target_col is None:
            target_col = df.columns[-1]
            print(f"⚠️ Menggunakan kolom TERAKHIR: '{target_col}' sebagai target")
        
        print(f"✅ TARGET: '{target_col}'")
        print("=" * 60)
        
        # PISAHKAN FITUR DAN TARGET
        X = df.drop(columns=[target_col])
        y = df[target_col]
        
        self.feature_names = X.columns.tolist()
        print(f"📋 FITUR: {self.feature_names}")
        print(f"📊 TOTAL DATA: {len(df)} samples")
        print("=" * 60)
        
        # SPLIT DATA
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # SCALING
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        return df
        
    def train_models(self):
        """Train 3 model"""
        models = {
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'Naive Bayes': GaussianNB(),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        
        for name, model in models.items():
            model.fit(self.X_train_scaled, self.y_train)
            self.models[name] = model
            
            y_pred = model.predict(self.X_test_scaled)
            
            self.results[name] = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred),
                'recall': recall_score(self.y_test, y_pred),
                'f1': f1_score(self.y_test, y_pred),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred),
                'y_pred': y_pred,
                'y_test': self.y_test
            }
            print(f"✅ {name}: Accuracy = {self.results[name]['accuracy']:.4f}")
        
        return self.results
    
    def predict(self, model_name, features):
        """Prediksi dengan model tertentu"""
        model = self.models[model_name]
        features_scaled = self.scaler.transform([features])
        prediction = model.predict(features_scaled)
        probability = model.predict_proba(features_scaled)
        return prediction[0], probability[0]