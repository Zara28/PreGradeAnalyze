# predictor.py
import re
import os
import subprocess
import json
import time
import pandas as pd
import torch
import numpy as np
import joblib
from transformers import AutoTokenizer, AutoModel
import warnings
from metrics_config import BERT_INFERENCE_TIME, CODE_SIZE_BYTES
warnings.filterwarnings('ignore')


class Predictor:
    def __init__(self):
        """Инициализация модуля прогнозирования (Инференс)"""
        print("\nИнициализация системы оценки (Predictor)...")

        # 1. Загрузка весов и моделей КОДА
        if not os.path.exists('models/code_metrics_scaler.pkl'):
            print("❌ Ошибка: Не найдены обученные модели в папке 'models/'!")
            self.is_ready = False
            return

        self.code_scaler = joblib.load('models/code_metrics_scaler.pkl')
        self.code_kmeans = joblib.load('models/code_kmeans_model.pkl')

        # 2. Загрузка базы знаний НАВЫКОВ
        # Используем карту кластеризации, которую сгенерировал ClusterSkills
        self.skills_df = pd.read_csv("models/skills_clustering_map.csv", sep=';')

        # 3. Инициализация ИИ (GraphCodeBERT)
        print("Загрузка ИИ-модели в память...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base")
        self.model = AutoModel.from_pretrained("microsoft/graphcodebert-base").to(self.device)

        # Системные словари для итоговой оценки
        self.grade_weights = {"Junior": 1, "Middle": 2, "Senior": 3}
        self.reverse_weights = {1: "Junior", 2: "Middle", 3: "Senior"}

        # Правила маппинга C# -> Навыки
        self.mapping_rules = {
            "system.linq": ["linq"],
            "system.threading.tasks": ["async/await", "асинхронность", "асинхронные системы"],
            "system.collections.concurrent": ["multithreading", "многопоточность"],
            "system.text.json": ["json"],
            "newtonsoft.json": ["json"],
            "microsoft.aspnetcore.mvc": ["mvc", "asp.net mvc", "asp.net core"],
            "microsoft.aspnetcore": ["asp.net core", "web api"],
            "microsoft.aspnetcore.signalr": ["signalr", "websockets"],
            "swashbuckle.aspnetcore": ["swagger", "openapi"],
            "graphql": ["graphql"],
            "grpc": ["grpc"],
            "microsoft.entityframeworkcore": ["entity framework core", "ef core", "orm"],
            "dapper": ["dapper", "orm"],
            "npgsql": ["postgresql", "postgres"],
            "microsoft.data.sqlclient": ["ms sql server", "t-sql"],
            "mongodb.driver": ["mongodb", "mongo"],
            "stackexchange.redis": ["redis", "кэширование"],
            "rabbitmq.client": ["rabbitmq", "rabbit mq", "message brokers"],
            "confluent.kafka": ["kafka", "apache kafka", "message brokers"],
            "masstransit": ["masstransit", "очереди сообщений"],
            "mediatr": ["mediatr", "cqrs"],
            "automapper": ["automapper"],
            "xunit": ["xunit", "unit-тесты", "unit testing"],
            "nunit.framework": ["nunit", "unit-тесты", "unit testing"],
            "moq": ["moq"],
            "serilog": ["serilog"],
            "opentelemetry": ["opentelemetry", "observability"],
            "system.windows.forms": ["winforms", "windows forms"],
            "system.windows.controls": ["wpf", "xaml"],
            " dbcontext": ["entity framework core"],
            "[httpget]": ["rest api", "rest"],
            "[authorize]": ["jwt", "security"],
            "imediator": ["mediatr", "cqrs"],
            "icache": ["кэширование"]
        }

        self.is_ready = True
        print("✅ Predictor готов к работе!")

    # ==========================
    # ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ: НАВЫКИ
    # ==========================
    def map_code_to_skills(self, source_code, using_directives):
        """Поиск навыков по словарям"""
        detected_skills = set()
        source_lower = source_code.lower()

        # Проверка библиотек (using)
        for directive in using_directives:
            for rule_key, mapped_skills in self.mapping_rules.items():
                if rule_key in directive:
                    detected_skills.update(mapped_skills)

        # Проверка ключевых слов прямо в тексте
        for rule_key, mapped_skills in self.mapping_rules.items():
            if rule_key.lower() in source_lower:
                detected_skills.update(mapped_skills)

        return list(detected_skills)

    def extract_code_skills(self, repo_path):
        """Парсинг всего C# проекта для поиска навыков"""
        using_directives = set()
        raw_code_lines = []
        using_pattern = re.compile(r'^\s*using\s+([a-zA-Z0-9_.]+)\s*;', re.MULTILINE)

        for root, dirs, files in os.walk(repo_path):
            if any(x in root for x in ['bin', 'obj', '.git']): continue
            for file in files:
                if file.endswith(".cs"):
                    file_path = os.path.join(root, file)
                    try:
                        with open(file_path, "r", encoding="utf-8") as f:
                            source = f.read()
                        raw_code_lines.append(source)
                        matches = using_pattern.findall(source)
                        for m in matches:
                            using_directives.add(m.lower())
                    except Exception:
                        pass

        full_raw_code = "\n".join(raw_code_lines)
        return self.map_code_to_skills(full_raw_code, using_directives)

    # ==========================
    # ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ: КОД И ИИ
    # ==========================
    def get_structural_metrics(self, repo_path):
        """Вызов Roslyn (C# Analyzer)"""
        from metrics_config import ROS_ANALYSIS_TIME
        with ROS_ANALYSIS_TIME.time():
            CS_PROJECT_PATH = r"C:\Users\Alena\WorkFolder\Study\politech\mag\analyze\metrics\CodeAnalyzer"
            try:
                result = subprocess.run(
                    ['dotnet', 'run', '--project', CS_PROJECT_PATH, repo_path],
                    capture_output=True, text=True, encoding='utf-8'
                )
                output = result.stdout.strip()
                start_idx = output.find('{')
                end_idx = output.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    return json.loads(output[start_idx:end_idx])
                return None
            except Exception:
                return None

    def get_semantic_vector(self, repo_path, max_files=15):
        """Извлечение вектора через GraphCodeBERT"""
        from metrics_config import BERT_INFERENCE_TIME, CODE_SIZE_BYTES
        with BERT_INFERENCE_TIME.time():
            # Считаем размер файлов для статистики пропускной способности
            total_size = 0
            file_vectors = []
            for root, _, files in os.walk(repo_path):
                if any(x in root for x in ['bin', 'obj', '.git', 'Migrations']): continue
                for f in files:
                    if f.endswith(".cs") and len(file_vectors) < max_files:
                        try:
                            with open(os.path.join(root, f), 'r', encoding='utf-8') as src:
                                file_size = os.path.getsize(os.path.join(root, f))
                                total_size += file_size
                                code = src.read()
                                if len(code) < 100: continue
                                inputs = self.tokenizer(code, return_tensors="pt", truncation=True, max_length=512).to(
                                    self.device)
                                with torch.no_grad():
                                    outputs = self.model(**inputs)
                                vec = outputs.last_hidden_state[:, 0, :].cpu().squeeze().numpy()
                                file_vectors.append(vec)
                        except:
                            continue
            CODE_SIZE_BYTES.inc(total_size)
            return np.mean(file_vectors, axis=0) if file_vectors else None

    # ==========================
    # БИЗНЕС-ЛОГИКА (ГРЕЙДИРОВАНИЕ)
    # ==========================
    def get_skills_grade(self, repo_path):
        """Оценка грейда по найденным навыкам (сверяемся с картой PCA)"""
        mapped_skills = self.extract_code_skills(repo_path)

        if not mapped_skills:
            return "Junior"  # Базовый грейд, если ничего не найдено

        # Ищем навыки соискателя в нашей базе знаний
        matched_df = self.skills_df[self.skills_df['skill'].isin(mapped_skills)]

        if matched_df.empty:
            return "Junior"

        # У нас есть координата PC1 - Вектор профессиональной зрелости (из модуля ClusterSkills)
        # Вычисляем среднюю "зрелость" всех используемых соискателем навыков
        avg_maturity = matched_df['PC1'].mean()

        # Разделяем на грейды (пороги можно подстроить под ваши данные)
        if avg_maturity < -0.2:
            return "Junior"
        elif avg_maturity < 0.5:
            return "Middle"
        else:
            return "Senior"

    def get_code_grade(self, repo_path):
        """Оценка грейда по коду с использованием обученных весов KMeans"""
        metrics = self.get_structural_metrics(repo_path)
        ai_vector = self.get_semantic_vector(repo_path)

        if not metrics or ai_vector is None:
            return "Не удалось проанализировать код"

        m_loc = metrics.get("TotalLinesOfCode", 0)
        m_comp = metrics.get("AverageCyclomaticComplexity", 0)
        m_inh = metrics.get("MaxInheritanceDepth", 0)
        m_coup = metrics.get("AverageClassCoupling", 0)

        raw_vector = np.array([m_loc, m_comp, m_inh, m_coup] + ai_vector.tolist())
        metrics_part = self.code_scaler.transform([raw_vector[:4]])[0]
        final_vector = np.hstack([metrics_part, raw_vector[4:]])

        predicted_cluster_id = self.code_kmeans.predict([final_vector])[0]

        if predicted_cluster_id == 0:
            return "Junior"
        elif predicted_cluster_id == 1:
            return "Middle"
        else:
            return "Senior"

    def final_decision(self, grade_skills, grade_metrics):
        """Сборка итогового решения с плюсами и минусами"""
        if grade_skills == grade_metrics:
            return grade_skills

        val1 = self.grade_weights.get(grade_skills, 1)
        val2 = self.grade_weights.get(grade_metrics, 1)
        min_val = min(val1, val2)

        return self.reverse_weights[min_val] + "+"

    # ==========================
    # ГЛАВНЫЙ ВЫЗОВ
    # ==========================
    def evaluate_developer(self, repo_path):
        """Полный цикл оценки одного кандидата"""
        print(f"\nАнализ репозитория: {os.path.basename(repo_path)}...")

        start_time = time.time()

        # 1. Оценка по метрикам кода (Roslyn + BERT)
        print("  -> Сбор метрик кода и семантики...")
        grade_metrics = self.get_code_grade(repo_path)

        # 2. Оценка по навыкам (using-директивы и ключевые слова)
        print("  -> Сбор используемых навыков и библиотек...")
        grade_skills = self.get_skills_grade(repo_path)

        # 3. Принимаем финальное решение
        final_grade = self.final_decision(grade_skills, grade_metrics)

        calc_time = time.time() - start_time
        print(f"✅ Анализ завершен за {calc_time:.2f} сек.")
        print(f"   Код: {grade_metrics} | Навыки: {grade_skills} | Вердикт: {final_grade}")

        return {
            "Skills_Grade": grade_skills,
            "Metrics_Grade": grade_metrics,
            "Final_Grade": final_grade,
            "Time_Sec": round(calc_time, 2)
        }