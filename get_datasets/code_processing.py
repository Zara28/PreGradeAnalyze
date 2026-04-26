import os
import subprocess
import json
import time
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


class CodeDataProcessing:
    def __init__(self,
                 cs_analyzer_path=r"C:\Users\Alena\WorkFolder\Study\politech\mag\analyze\metrics\CodeAnalyzer",
                 repos_base_path=r"C:\Users\Alena\WorkFolder\Study\politech\mag\репы\выгрузка",
                 output_file="code_qualification_dataset_arch_graf.csv"):

        self.CS_PROJECT_PATH = cs_analyzer_path
        self.REPOS_BASE_PATH = repos_base_path
        self.OUTPUT_FILE = output_file
        self.REPOS_TO_ANALYZE = []

        # Формируем список репозиториев для анализа
        if os.path.exists(self.REPOS_BASE_PATH):
            for grade in ['junior', 'middle', 'senior']:
                grade_path = os.path.join(self.REPOS_BASE_PATH, grade)
                if os.path.exists(grade_path):
                    subfolders = [(f.path, f.name) for f in os.scandir(grade_path) if f.is_dir()]
                    for path, name in subfolders:
                        self.REPOS_TO_ANALYZE.append((name, path, grade))
        else:
            print(f"⚠️ Внимание: Базовый путь к репозиториям не найден: {self.REPOS_BASE_PATH}")

        print("Загрузка модели GraphCodeBERT...")
        # Убрал лишние логи HuggingFace
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        quant_config = BitsAndBytesConfig(load_in_8bit=True)
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base", quantization_config=quant_config).to("cuda")
        self.model = AutoModel.from_pretrained("microsoft/graphcodebert-base", quantization_config=quant_config).to("cuda")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Модель загружена на устройство: {self.device}")

    def get_structural_metrics(self, repo_path):
        """Вызывает C# Roslyn анализатор"""
        try:
            # Запускаем C# консольное приложение и передаем путь к репо
            result = subprocess.run(
                ['dotnet', 'run', '--project', self.CS_PROJECT_PATH, repo_path],
                capture_output=True, text=True, encoding='utf-8'
            )

            # Ищем JSON в выводе (на случай, если dotnet пишет что-то еще в stdout)
            output = result.stdout.strip()
            # Простейшая эвристика: берем то, что похоже на JSON
            if output.startswith('{') and output.endswith('}'):
                return json.loads(output)
            else:
                # Если вывод грязный, пытаемся найти границы JSON
                start_idx = output.find('{')
                end_idx = output.rfind('}') + 1
                if start_idx != -1 and end_idx != 0:
                    return json.loads(output[start_idx:end_idx])
                return None
        except Exception as e:
            print(f"\n  ❌ Ошибка в C# анализе: {e}")
            return None

    def get_semantic_vector(self, repo_path, max_files=15):
        """Извлекает семантический вектор проекта через GraphCodeBERT"""
        file_vectors = []

        for root, _, files in os.walk(repo_path):
            if any(x in root for x in ['bin', 'obj', '.git', 'Migrations', 'node_modules']):
                continue
            for f in files:
                if f.endswith(".cs") and len(file_vectors) < max_files:
                    try:
                        with open(os.path.join(root, f), 'r', encoding='utf-8') as src:
                            code = src.read()
                            if len(code) < 100: continue

                            inputs = self.tokenizer(code, return_tensors="pt", truncation=True, max_length=512).to(
                                self.device)
                            with torch.no_grad():
                                outputs = self.model(**inputs)
                            vec = outputs.last_hidden_state[:, 0, :].cpu().squeeze().numpy()
                            file_vectors.append(vec)
                    except Exception:
                        continue

        return np.mean(file_vectors, axis=0) if file_vectors else None

    def process(self):
        print("\n=== ЭТАП 1: ОБРАБОТКА ИСХОДНОГО КОДА (Метрики + ИИ) ===")

        if not self.REPOS_TO_ANALYZE:
            print("❌ Ошибка: Не найдено ни одного репозитория для анализа!")
            return False

        # Подгружаем уже обработанные репозитории, чтобы не делать двойную работу
        processed_repos = set()
        if os.path.exists(self.OUTPUT_FILE):
            existing_df = pd.read_csv(self.OUTPUT_FILE)
            if 'repo_name' in existing_df.columns:
                processed_repos = set(existing_df['repo_name'].values)
                print(f"🔄 Найден существующий датасет. Пропущено {len(processed_repos)} уже обработанных проектов.")

        repos_to_process = [r for r in self.REPOS_TO_ANALYZE if r[0] not in processed_repos]

        if not repos_to_process:
            print("✅ Все репозитории уже обработаны! Переход к следующему этапу.")
            return True

        print(f"Начинаю анализ {len(repos_to_process)} новых репозиториев...")
        start_time = time.perf_counter()

        # Цикл с прогресс-баром
        for name, path, grade in tqdm(repos_to_process, desc="Анализ кода"):
            metrics = self.get_structural_metrics(path)
            vector = self.get_semantic_vector(path)

            if metrics and vector is not None:
                row = {
                    "repo_name": name,
                    "target_grade": grade,
                    "loc": metrics.get("TotalLinesOfCode", 0),
                    "complexity": metrics.get("AverageCyclomaticComplexity", 0),
                    "inheritance": metrics.get("MaxInheritanceDepth", 0),
                    "coupling": metrics.get("AverageClassCoupling", 0)
                }

                # Распаковка эмбеддингов
                for i, val in enumerate(vector):
                    row[f"emb_{i}"] = val

                # Запись "на лету" (чтобы не потерять данные при сбое)
                temp_df = pd.DataFrame([row])
                write_header = not os.path.exists(self.OUTPUT_FILE)
                temp_df.to_csv(self.OUTPUT_FILE, mode='a', index=False, header=write_header, encoding='utf-8-sig')

        elapsed = time.perf_counter() - start_time
        print(f"\n✅ Обработка кода завершена за {elapsed:.1f} сек!")
        print(f"Данные сохранены в {self.OUTPUT_FILE}")
        return True


if __name__ == "__main__":
    processor = CodeDataProcessing()
    processor.process()