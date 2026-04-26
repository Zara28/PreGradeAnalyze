
import os
import time
from datetime import datetime
import requests
from github import Github

class DownloadFromGitHub:
    def __init__(self):
        GITHUB_TOKEN = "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"
        self.SAVE_PATH = r"C:\Users\Alena\WorkFolder\Study\politech\mag\репы\\"
        self.g = Github(GITHUB_TOKEN)
        self.SEARCH_CONFIG = {
            "junior": {
                "query": 'language:C# "laboratory" OR "homework" OR "task"',
                "min_stars": 0,
                "max_stars": 10,
                "exp_min": 1,
                "exp_max": 2
            },
            "middle": {
                "query": 'language:C# "WebAPI" OR "App" OR "Service" OR "Pet-Project"',
                "min_stars": 10,
                "max_stars": 100,
                "exp_min": 3,
                "exp_max": 5
            },
            "senior": {
                "query": 'language:C# "DDD" OR "Microservices" OR "Clean Architecture" OR "CQRS"',
                "min_stars": 50,
                "max_stars": 10000,
                "exp_min": 6,
                "exp_max": 10
            }
        }

        self.QUERIES = {
            "junior": 'language:C# "laboratory work" OR "лабораторная работа" OR "homework" fork:false pushed:>2024-01-01',
            "middle": 'language:C# "pet project" OR "pet-project" "WebAPI" stars:5..100 fork:false pushed:>2024-01-01',
            "senior": 'language:C# "DDD" OR "Clean Architecture" OR "Microservices" stars:>100 fork:false pushed:>2024-01-01'
        }

    def get_user_experience(self, user):
        """Вычисляет возраст аккаунта в годах"""
        created_at = user.created_at
        now = datetime.now()
        return now.year - created_at.year

    def collect_data(self):
        now_year = datetime.now().year

        for grade, cfg in self.SEARCH_CONFIG.items():
            print(f"\n>>> Сбор данных для грейда: {grade.upper()} (Опыт {cfg['exp_min']}-{cfg['exp_max']} лет)")

            # Формируем папку
            grade_path = os.path.join(self.SAVE_PATH, grade)
            os.makedirs(grade_path, exist_ok=True)

            # Выполняем поиск
            full_query = f"{cfg['query']} stars:{cfg['min_stars']}..{cfg['max_stars']} fork:false"
            repos = self.g.search_repositories(query=full_query, sort='updated')

            downloaded_in_grade = 0
            for repo in repos:
                if downloaded_in_grade >= 5: break  # По 5 репозиториев каждого типа для MVP

                # Проверяем опыт владельца
                owner_exp = self.get_user_experience(repo.owner)

                if cfg['exp_min'] <= owner_exp <= cfg['exp_max']:
                    repo_folder = os.path.join(grade_path, repo.full_name.replace("/", "_"))
                    os.makedirs(repo_folder, exist_ok=True)

                    print(f"  [FOUND] {repo.full_name} | Опыт автора: {owner_exp} л. | Stars: {repo.stargazers_count}")

                    try:
                        contents = repo.get_contents("")
                        downloaded_files = 0

                        while contents:
                            file_content = contents.pop(0)
                            if file_content.type == "dir":
                                # Игнорируем папки тестов и системный мусор
                                if any(x in file_content.path.lower() for x in ['test', 'bin', 'obj', 'migrations']):
                                    continue
                                contents.extend(repo.get_contents(file_content.path))
                            elif file_content.name.endswith(".cs"):
                                # Скачиваем файл
                                raw_code = requests.get(file_content.download_url).text
                                with open(os.path.join(repo_folder, file_content.name), "w", encoding="utf-8") as f:
                                    f.write(raw_code)
                                downloaded_files += 1

                        downloaded_in_grade += 1
                        print(f"  [DONE] Скачано {downloaded_files} файлов.")
                    except Exception as e:
                        print(f"  [SKIP] Ошибка при доступе к {repo.full_name}: {e}")

                time.sleep(1)  # Защита от лимитов GitHub

    def download_file(self, url, local_path):
        r = requests.get(url)
        with open(local_path, 'wb') as f:
            f.write(r.content)

    def collect_grade_data(self, grade, query, limit=7):
        print(f"\nНачинаю сбор для грейда: {grade.upper()}")
        grade_folder = os.path.join(self.SAVE_PATH, grade)
        os.makedirs(grade_folder, exist_ok=True)

        repos = self.g.search_repositories(query=query, sort='updated')

        downloaded_repos = 0
        for repo in repos:
            if downloaded_repos >= limit: break

            repo_name = repo.full_name.replace("/", "_")
            repo_path = os.path.join(grade_folder, repo_name)
            os.makedirs(repo_path, exist_ok=True)

            print(f"  Скачиваю файлы из {repo.full_name} (Stars: {repo.stargazers_count})...")

            # Получаем список файлов .cs через дерево Git
            contents = repo.get_contents("")
            cs_files = []

            # Рекурсивный поиск .cs файлов (упрощенно)
            while contents:
                file_content = contents.pop(0)
                if file_content.type == "dir":
                    if any(x in file_content.path.lower() for x in ['bin', 'obj', 'migrations', 'test']): continue
                    contents.extend(repo.get_contents(file_content.path))
                elif file_content.name.endswith(".cs"):
                    cs_files.append(file_content)

            # Скачивание
            for cf in cs_files:
                local_file_path = os.path.join(repo_path, cf.name)
                try:
                    self.download_file(cf.download_url, local_file_path)
                except:
                    continue

            downloaded_repos += 1
            print(f"  Готово: {len(cs_files)} файлов.")
            time.sleep(2)  # Задержка для API

    def process(self, need_exp):
        if need_exp:
            self.collect_data()
        else:
            for grade, query in self.QUERIES.items():
                try:
                    self.collect_grade_data(grade, query)
                except Exception as e:
                    print(f"Ошибка на грейде {grade}: {e}")
                    continue
        print("\nСбор датасета завершен!")