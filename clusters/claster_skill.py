import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import joblib
import os
import warnings

warnings.filterwarnings('ignore')


class ClusterSkills:
    def train(self):
        print("\n=== ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ НАВЫКОВ ===")

        # 1. Загрузка данных
        try:
            df = pd.read_csv("ANALYZED_VACANCIES.csv", sep=';').reset_index(drop=True)
        except FileNotFoundError:
            print("❌ Ошибка: Файл ANALYZED_VACANCIES.csv не найден!")
            return

        df = df.dropna(subset=['exp_years_norm'])
        df['all_skills_str'] = (df['tech_list'].fillna('') + "," + df['arch_keywords'].fillna('')).str.lower()

        print("Анализ матрицы навыков...")
        # Создаем матрицу вероятностей (Навык x Год)
        skill_data = []
        for idx, row in df.iterrows():
            unique_skills = set([s.strip() for s in row['all_skills_str'].split(',') if len(s.strip()) > 2])
            for s in unique_skills:
                skill_data.append({'year': int(row['exp_years_norm']), 'skill': s})

        df_flat = pd.DataFrame(skill_data)

        # Фильтруем редкие навыки (минимум 3% упоминаний), чтобы не было "мусора"
        threshold = len(df) * 0.03
        popular_skills = df_flat['skill'].value_counts()[df_flat['skill'].value_counts() > threshold].index
        df_filtered = df_flat[df_flat['skill'].isin(popular_skills)]

        # Матрица: строки - навыки, столбцы - годы опыта (от 0 до 10)
        matrix = pd.crosstab(df_filtered['skill'], df_filtered['year'])
        year_counts = df[df['exp_years_norm'] <= 10]['exp_years_norm'].value_counts()
        matrix_norm = matrix.div(year_counts, axis=1).fillna(0)

        # 2. КЛАСТЕРИЗАЦИЯ (K-Means) И PCA (Снижение размерности до 2D)
        print("Обучение алгоритма кластеризации навыков...")
        n_clusters = 4  # Выделяем 4 архетипа навыков
        scaler = StandardScaler()
        scaled_matrix = scaler.fit_transform(matrix_norm)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_matrix)

        # Сжимаем измерения (годы) в 2 измерения (X и Y) для графиков и инференса
        pca = PCA(n_components=2)
        components = pca.fit_transform(scaled_matrix)

        df_pca = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
        df_pca['skill'] = matrix_norm.index
        df_pca['cluster'] = clusters

        # ==========================================
        # 💾 СОХРАНЕНИЕ МОДЕЛЕЙ И БАЗЫ ЗНАНИЙ НАВЫКОВ
        # ==========================================
        print("Сохранение базы знаний навыков...")
        os.makedirs('models', exist_ok=True)

        # Сохраняем модели (для возможности перекластеризации новых одиночных навыков)
        joblib.dump(scaler, 'models/skills_scaler.pkl')
        joblib.dump(kmeans, 'models/skills_kmeans_model.pkl')
        joblib.dump(pca, 'models/skills_pca_model.pkl')  # PCA тоже сохраняем!

        # СОХРАНЯЕМ ГЛАВНЫЙ СЛОВАРЬ (Навык -> Кластер -> Координаты)
        # Именно этот файл будет читать Predictor при анализе резюме
        df_pca.to_csv('models/skills_clustering_map.csv', sep=';', index=False)

        print("✅ Модели и карта навыков успешно сохранены в папку 'models/'!")
        # ==========================================

        # # ВЫВОД СОСТАВА КЛАСТЕРОВ
        # print("\n" + "=" * 50)
        # print("РАСПРЕДЕЛЕНИЕ НАВЫКОВ ПО КЛАСТЕРАМ")
        # print("=" * 50)
        # for i in range(n_clusters):
        #     skills_in_cluster = list(df_pca[df_pca['cluster'] == i]['skill'])
        #     print(f"\n🏷️ КЛАСТЕР {i} ({len(skills_in_cluster)} навыков):")
        #     print(f"   {', '.join(skills_in_cluster)}")
