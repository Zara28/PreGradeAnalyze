import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class ClusterCode:
    def train(self):
        print("\n=== ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ КОДА ===")

        # 1. Загрузка данных
        try:
            df = pd.read_csv('code_qualification_dataset_arch_graf.csv')
        except FileNotFoundError:
            print("❌ Ошибка: Файл датасета не найден!")
            return

        # Разделяем признаки
        metrics_cols = ['loc', 'complexity', 'inheritance', 'coupling']

        # Находим колонки эмбеддингов (поддерживаем и v_, и emb_)
        emb_cols = [c for c in df.columns if c.startswith('emb_') or c.startswith('v_')]

        if not emb_cols:
            print("❌ Ошибка: Колонки эмбеддингов не найдены в датасете.")
            return

        # 2. Масштабирование метрик
        scaler = StandardScaler()
        scaled_metrics = scaler.fit_transform(df[metrics_cols])

        # 3. Объединение (Fusion): метрики + эмбеддинги
        X = np.hstack([scaled_metrics, df[emb_cols].values])

        # 5. Финальная кластеризация (K=3 для грейдов)
        print("Обучение алгоритма KMeans...")
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        df['cluster'] = kmeans.fit_predict(X)

        # ==========================================
        # 💾 СОХРАНЕНИЕ ЦЕНТРОИДОВ И МОДЕЛЕЙ ДЛЯ ИНФЕРЕНСА
        # ==========================================
        print("Сохранение моделей и центроидов...")
        os.makedirs('models', exist_ok=True)

        joblib.dump(scaler, 'models/code_metrics_scaler.pkl')
        joblib.dump(kmeans, 'models/code_kmeans_model.pkl')

        # Сохранение центроидов в CSV
        centroids = kmeans.cluster_centers_
        centroid_cols = metrics_cols + emb_cols
        centroids_df = pd.DataFrame(centroids, columns=centroid_cols)
        centroids_df.index.name = 'cluster_id'
        centroids_df.to_csv('models/code_centroids.csv', sep=';')

        print("✅ Модели успешно сохранены в папку 'models/'!")
