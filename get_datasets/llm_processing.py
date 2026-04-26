import pandas as pd
import ollama
import json
import os
from tqdm import tqdm  # для красивого прогресс-бара: pip install tqdm
import warnings

warnings.filterwarnings('ignore')


class LLMProcessing:
    def __init__(self, input_file="vacancies_csharp_telegram.csv", output_file="ANALYZED_VACANCIES.csv",
                 model="akdengi/saiga-llama3-8b"):
        self.INPUT_FILE = input_file
        self.OUTPUT_FILE = output_file
        self.MODEL = model

    def get_analysis_from_llm(self, title, description, raw_exp):
        prompt = f"""
        Ты — технический эксперт. Проанализируй вакансию и выдели данные в формате JSON.

        ВАКАНСИЯ:
        Название: {title}
        Требования: {description}
        Указанный опыт: {raw_exp}

        ИНСТРУКЦИЯ:
        1. experience_years: Выдели минимальный требуемый опыт в годах (число) из текста или соотвествующего заголовка. Если указано "Senior", но нет лет — пиши 5. Если "Middle" — 3. Если "Junior" — 1. Если не указано — пиши null.
        2. tech_stack: Список извлеченных технологий (C#, Docker, и т.д.).
        3. responsibilities_level: Оцени уровень ответственности от 1 до 5, где:
           1 - поддержка/багфикс, 3 - разработка фич, 5 - проектирование архитектуры и техлидство.
        4. keywords: Главные архитектурные слова (например: Microservices, Highload, DDD, SOLID).

        Отвечай СТРОГО в формате JSON:
        {{
          "experience_years": число,
          "tech_stack": ["навык1", "навык2"],
          "responsibilities_level": число,
          "keywords": ["слово1", "слово2"]
        }}
        """

        try:
            response = ollama.generate(model=self.MODEL, prompt=prompt, format="json",
                                       options={
                                           "temperature": 0,  # Детерминированность (важно для грейда)
                                           "num_thread": 12,  # Используем все 12 потоков твоего Ryzen 5 3600
                                           "num_gpu": 1,  # Принудительно используем видеокарту
                                           "low_vram": False
                                           # У тебя 8ГБ, этого хватит для 4-bit Llama 3 без "эконом-режима"
                                       }
                                       )
            return json.loads(response['response'])
        except Exception as e:
            # Тихий пропуск ошибок парсинга, чтобы не ломать прогресс-бар
            return None

    def unify_columns(self, df):
        """Приводит разные названия колонок к единому стандарту"""
        cols = {c: c for c in df.columns}  # Карта текущих колонок

        # План переименования (откуда: куда)
        mapping = {
            'text': 'description',
            'Description': 'description',
            'Title': 'title',
            'Grade': 'experience',
            'meta': 'experience',  # В Habr Career в meta лежит грейд
            'salary': 'salary',
            'Link': 'url',
            'url': 'url',
            'msg_id': 'msg_id'
        }

        new_cols = {}
        for old_name, new_name in mapping.items():
            if old_name in df.columns:
                new_cols[old_name] = new_name

        return df.rename(columns=new_cols)


    def process(self):
        print("\n=== ЭТАП 1: LLM-ОБРАБОТКА ВАКАНСИЙ (ИЗВЛЕЧЕНИЕ ПРИЗНАКОВ) ===")

        if not os.path.exists(self.INPUT_FILE):
            print(f"❌ Ошибка: Исходный файл {self.INPUT_FILE} не найден!")
            print("Убедитесь, что парсер вакансий отработал корректно.")
            return False

        all_dfs = []
        df = pd.read_csv(self.INPUT_FILE, sep=';')

        # Если файл уже существует, подгружаем его, чтобы продолжить с места остановки
        # if os.path.exists(self.OUTPUT_FILE):
        #     processed_df = pd.read_csv(self.OUTPUT_FILE, sep=';')
        #     processed_ids = set(processed_df['description'].values)
        #     print(f"🔄 Найден существующий файл. Пропущено {len(processed_ids)} уже обработанных вакансий.")
        # else:
        #     processed_ids = set()

        df = self.unify_columns(df)
        processed_ids = []
        # processed_df = pd.read_csv(self.OUTPUT_FILE, sep=';')
        # processed_ids = set(processed_df['description'].values)

        # Добавляем инфо об источнике
        df['file_origin'] = self.INPUT_FILE

        # Оставляем только нужные нам колонки (если каких-то нет — создаст пустые)
        target_cols = ['title', 'experience', 'description', 'salary', 'url', 'file_origin']
        for col in target_cols:
            if col not in df.columns:
                df[col] = "Не указано"

        all_dfs.append(df[target_cols])

        # Фильтруем датафрейм, оставляя только необработанные строки
        df_to_process = df[target_cols]

        if len(df_to_process) == 0:
            print("✅ Все вакансии уже обработаны! Переход к следующему этапу.")
            return True

        print(f"Начинаю анализ {len(df_to_process)} новых вакансий через модель {self.MODEL}...")

        # Цикл с прогресс-баром
        for index, row in tqdm(df_to_process.iterrows(), total=len(df_to_process), desc="LLM Processing"):
            # Получаем сырой опыт (если колонки 'experience' нет, пробуем 'raw_experience' или передаем пустую строку)
            raw_exp = row.get('experience', row.get('raw_experience', ''))

            analysis = self.get_analysis_from_llm(row['title'], row['description'], raw_exp)

            if analysis:
                # Объединяем исходные данные и анализ нейронки
                combined = {
                    'title': row['title'],
                    'raw_experience': raw_exp,
                    'exp_years_norm': analysis.get('experience_years'),
                    'tech_count': len(analysis.get('tech_stack', [])),
                    'tech_list': ", ".join(analysis.get('tech_stack', [])),
                    'resp_level': analysis.get('responsibilities_level'),
                    'arch_keywords': ", ".join(analysis.get('keywords', [])),
                    'description': row['description']
                }

                # Записываем по одной строке в файл (режим 'a' - append)
                temp_df = pd.DataFrame([combined])
                write_header = not os.path.exists(self.OUTPUT_FILE)
                temp_df.to_csv(self.OUTPUT_FILE, mode='a', index=False, sep=';', header=write_header,
                               encoding='utf-8-sig')

        print(f"\n✅ LLM-анализ завершен! Подготовленные данные сохранены в {self.OUTPUT_FILE}")
        return True