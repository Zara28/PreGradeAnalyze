import sys
import os
import threading
import time
import concurrent.futures


import warnings

import psutil

from Download.download import DownloadFromGitHub
from Download.get_vacansies import GetVacansies
from MainProcess.process import Predictor
from clusters.claster_skill import ClusterSkills
from clusters.cluster_code import ClusterCode
from prometheus_client import start_http_server, Gauge, Counter, Histogram

from get_datasets.code_processing import CodeDataProcessing
from get_datasets.llm_processing import LLMProcessing
from metrics_config import SYSTEM_RAM, SYSTEM_CPU, ACTIVE_WORKERS, INFERENCE_TIME, PROCESSED_REPOS

warnings.filterwarnings('ignore')
# ==========================================
# 2. БЛОК УПРАВЛЕНИЯ (КОНТРОЛЛЕР)
# ==========================================
class SystemMonitor:
    def __init__(self, ram_threshold=80.0):
        self.ram_threshold = ram_threshold
        self.is_throttling = False
        self.predictor = Predictor()

    def update_metrics(self):
        """Фоновый процесс опроса датчиков ОС"""
        while True:
            ram = psutil.virtual_memory().percent
            cpu = psutil.cpu_percent(interval=1)

            # Отправляем данные в Prometheus
            SYSTEM_RAM.set(ram)
            SYSTEM_CPU.set(cpu)

            # Логика управления: если ОЗУ переполнено - включаем защиту
            # if ram > self.ram_threshold:
            #     if not self.is_throttling:
            #         print(f"\n⚠️ [АЛЕРТ] RAM превысила {self.ram_threshold}% (Текущая: {ram}%). Включаем адаптивную деградацию (Троттлинг)!")
            #         self.is_throttling = True
            # else:
            #     # Гистерезис: отключаем защиту только когда память опустится на 5% ниже порога,
            #     # чтобы система не "дергалась" туда-сюда
            #     if self.is_throttling and ram < (self.ram_threshold - 5.0):
            #         print(f"\n✅ [НОРМА] RAM стабилизировалась ({ram}%). Отключаем троттлинг. Возобновляем потоки.")
            #         self.is_throttling = False

            time.sleep(2)

    def wait_if_overloaded(self):
        """Управляющее воздействие: Приостановка работы (Throttling)"""
        while self.is_throttling:
            time.sleep(1) # Поток засыпает и ждет, пока GC не очистит память
class HRSystemController:
    def __init__(self):
        self.predictor = None
        self.is_training = False

        # Запускаем APM-сервер Prometheus на порту 8000
        start_http_server(9091)
        print("📊 [MONITORING] Сервер метрик Prometheus запущен на http://localhost:8000")

        # Инициализируем и запускаем контроллер управления в фоне
        self.monitor = SystemMonitor(ram_threshold=85.0)  # Поставь тут 60.0 для теста, если у тебя много памяти
        threading.Thread(target=self.monitor.update_metrics, daemon=True).start()

    def process_repo_with_monitoring(self, repo_url):
        """Обертка над Predictor для сбора метрик и применения управления"""
        # ДОБАВЬ ЭТО: Проверка, инициализирован ли предиктор
        if self.predictor is None:
            from MainProcess.process import Predictor
            print("📦 [INIT] Загрузка Predictor перед обработкой...")
            self.predictor = Predictor()
        # 1. Запрос разрешения у Контроллера
        self.monitor.wait_if_overloaded()

        # 2. Фиксируем начало работы
        ACTIVE_WORKERS.inc()
        start_time = time.time()

        try:
            result = self.predictor.evaluate_developer(repo_url)
            return result
        finally:
            # 3. Фиксируем окончание и пишем телеметрию
            duration = time.time() - start_time
            INFERENCE_TIME.observe(duration)
            PROCESSED_REPOS.inc()
            ACTIVE_WORKERS.dec()

    def load_test_concurrent(self, repos, concurrent_requests=3):
        """Имитация высокой нагрузки на систему"""
        if not self.predictor:
            self.predictor = Predictor()

        # Искусственно дублируем репозитории, чтобы создать очередь задач для теста
        test_queue = repos * 4
        print(f"\n🔥 [НАГРУЗОЧНЫЙ ТЕСТ] Запуск очереди из {len(test_queue)} задач в {concurrent_requests} потоков...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_requests) as executor:
            futures = [executor.submit(self.process_repo_with_monitoring, repo) for repo in test_queue]

            for future in concurrent.futures.as_completed(futures):
                try:
                    res = future.result()
                    # print(f"Готово. Оценка: {res}")
                except Exception as e:
                    print(f"❌ Ошибка при обработке: {e}")

    def background_training_pipeline(self):
        """Полный цикл: Сбор данных -> Обработка ИИ -> Кластеризация"""
        self.is_training = True
        print("\n[ФОНОВЫЙ ПРОЦЕСС] Начинаем полное обновление баз знаний (Парсинг + Обучение)...")
        start_time = time.time()

        try:
            # ==========================================
            # 1. ПАЙПЛАЙН НАВЫКОВ (Telegram + LLM)
            # ==========================================
            print("\n--- Шаг 1.1: Сбор свежих вакансий из Telegram ---")
            import asyncio

            scraper = GetVacansies()
            # Внимание: здесь нужно вызвать твою главную функцию запуска из get_vacansies.py
            # Так как Telethon асинхронный, запускаем его через asyncio:
            asyncio.run(scraper.main())
            print("✅ Вакансии собраны.")

            print("\n--- Шаг 1.2: Обработка вакансий через LLM (Saiga) ---")
            llm_processor = LLMProcessing(input_file="vacancies_csharp_telegram.csv")
            # Вызови метод, который запускает цикл обработки (в твоем коде там iterrows)
            llm_processor.process()
            print("✅ LLM-анализ завершен.")

            print("\n--- Шаг 1.3: Кластеризация навыков ---")
            ClusterSkills().train()

            # ==========================================
            # 2. ПАЙПЛАЙН КОДА (GitHub + GraphCodeBERT)
            # ==========================================
            print("\n--- Шаг 2.1: Сбор новых репозиториев с GitHub ---")
            github_downloader = DownloadFromGitHub()
            github_downloader.process(need_exp=False)  # Используем твой метод
            print("✅ Репозитории скачаны.")

            print("\n--- Шаг 2.2: Извлечение метрик и семантики (GraphCodeBERT) ---")
            code_processor = CodeDataProcessing()
            # Вызови метод, который запускает обход папок и формирование датасета
            code_processor.process()
            print("✅ Датасет по коду сформирован.")

            print("\n--- Шаг 2.3: Кластеризация кода ---")
            ClusterCode().train()

            elapsed = time.time() - start_time
            print(f"\n🎉 [ФОНОВЫЙ ПРОЦЕСС] Полное обновление успешно завершено за {elapsed:.1f} сек!")

        except Exception as e:
            print(f"\n❌ [ОШИБКА ОБНОВЛЕНИЯ]: {e}")
        finally:
            self.is_training = False

    def interpret_result(self, repo_path, result_dict):
        """Блок визуальной и текстовой интерпретации решения ИИ (Explainable AI)"""
        if not self.predictor: return

        print("\n" + "=" * 50)
        print(" 🧠 ИНТЕРПРЕТАЦИЯ РЕЗУЛЬТАТА ИИ")
        print("=" * 50)

        # 1. Текстовое обоснование по навыкам
        skills = self.predictor.extract_code_skills(repo_path)
        print(
            f"🛠️  Обнаруженные ключевые навыки: {', '.join(skills) if skills else 'Не найдено (оценивается как Junior)'}")

        # 2. Текстовое обоснование по коду
        metrics = self.predictor.get_structural_metrics(repo_path)
        if metrics:
            print(f"\n📊 Метрики кода кандидата:")
            print(f"   - Объем (LOC): {metrics.get('TotalLinesOfCode')}")
            print(f"   - Цикломат. сложность: {metrics.get('AverageCyclomaticComplexity'):.2f}")
            print(f"   - Глубина наследования: {metrics.get('MaxInheritanceDepth')}")
            print(f"   - Связность (Coupling): {metrics.get('AverageClassCoupling'):.2f}")

        print(f"\n💡 ИТОГОВОЕ РЕШЕНИЕ: Алгоритм отнес кандидата к уровню '{result_dict['Final_Grade']}', так как "
              f"архитектурный профиль кода соответствует кластеру '{result_dict['Metrics_Grade']}', "
              f"а используемый стек технологий характерен для уровня '{result_dict['Skills_Grade']}'.")

        # 3. Визуальное наложение (Двойная радарная диаграмма)
        try:
            self._plot_double_radar_overlay(metrics, skills)
        except Exception as e:
            print(f"Не удалось построить график интерпретации: {e}")

    def _plot_double_radar_overlay(self, candidate_metrics, candidate_skills):
        """Строит двойную радарную диаграмму: Код (слева) и Навыки (справа)"""
        import numpy as np
        import pandas as pd
        import os
        import matplotlib.pyplot as plt
        from sklearn.preprocessing import MinMaxScaler

        # Создаем фигуру с двумя графиками (1 строка, 2 колонки)
        fig, (ax1, ax2) = plt.subplots(1, 2, subplot_kw=dict(polar=True), figsize=(15, 7))

        # ========================================
        # ГРАФИК 1: АРХИТЕКТУРНЫЙ ПРОФИЛЬ КОДА (Слева)
        # ========================================
        if candidate_metrics and os.path.exists('models/code_centroids.csv'):
            centroids_df = pd.read_csv('models/code_centroids.csv', sep=';')
            analysis_metrics = ['loc', 'complexity', 'inheritance', 'coupling']
            readable_names = ['Объем (LOC)', 'Сложность', 'Наследование', 'Связность']

            # Берем только эталонные центроиды для настройки масштаба
            plot_df = centroids_df[analysis_metrics].copy()

            # 1. Обучаем скейлер ТОЛЬКО на эталонных центроидах (фиксируем сетку!)
            scaler_plot = MinMaxScaler()
            scaler_plot.fit(plot_df)
            normalized_centroids = scaler_plot.transform(plot_df)

            # 2. Подготавливаем кандидата
            candidate_row_df = pd.DataFrame([{
                'loc': candidate_metrics.get("TotalLinesOfCode", 0),
                'complexity': candidate_metrics.get("AverageCyclomaticComplexity", 0),
                'inheritance': candidate_metrics.get("MaxInheritanceDepth", 0),
                'coupling': candidate_metrics.get("AverageClassCoupling", 0)
            }])

            # 3. Применяем ТОТ ЖЕ скейлер к кандидату
            normalized_candidate = scaler_plot.transform(candidate_row_df)

            # Обрезаем значение до 1.0 (100%), чтобы график не вылез за пределы круга
            normalized_candidate = np.clip(normalized_candidate, 0, 1)

            # 4. Собираем данные обратно для отрисовки (3 эталона + 1 кандидат)
            normalized_data = np.vstack([normalized_centroids, normalized_candidate])
            N1 = len(readable_names)
            angles1 = [n / float(N1) * 2 * np.pi for n in range(N1)]
            angles1 += angles1[:1]

            ax1.set_xticks(angles1[:-1])
            ax1.set_xticklabels(readable_names, color='black', size=11)
            ax1.set_rlabel_position(0)
            ax1.set_yticks([0.25, 0.5, 0.75], ["25%", "50%", "75%"], color="grey", size=8)
            ax1.set_ylim(0, 1)

            colors = {0: '#2ca02c', 1: '#1f77b4', 2: '#d62728'}
            labels = {0: 'Эталон: Junior', 1: 'Эталон: Middle', 2: 'Эталон: Senior'}

            # Рисуем центроиды (индексы 0, 1, 2)
            for i in range(3):
                values = normalized_data[i].flatten().tolist()
                values += values[:1]
                ax1.plot(angles1, values, linewidth=1.5, linestyle='--', label=labels[i], color=colors[i], alpha=0.5)

            # Рисуем Кандидата (индекс 3)
            cand_values1 = normalized_data[3].flatten().tolist()
            cand_values1 += cand_values1[:1]
            ax1.plot(angles1, cand_values1, linewidth=3, linestyle='solid', label="КАНДИДАТ", color='#ff7f0e')
            ax1.fill(angles1, cand_values1, color='#ff7f0e', alpha=0.2)

            ax1.set_title("Архитектурный профиль кода", size=14, y=1.1)
            ax1.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2)
        else:
            ax1.text(0.5, 0.5, "Нет данных по коду", horizontalalignment='center', verticalalignment='center')

        # ========================================
        # ГРАФИК 2: ПРОФИЛЬ КОМПЕТЕНЦИЙ (Справа)
        # ========================================
        # Группируем навыки по смысловым доменам
        skill_categories = {
            "Базовый C#": ["linq", "async/await", "асинхронность", "json", "multithreading", "многопоточность"],
            "Web & API": ["mvc", "asp.net core", "web api", "signalr", "websockets", "swagger", "openapi", "graphql",
                          "grpc", "rest api", "rest", "jwt", "security"],
            "Базы данных": ["entity framework core", "ef core", "orm", "dapper", "postgresql", "postgres",
                            "ms sql server", "t-sql", "mongodb", "clickhouse"],
            "Highload\n(Очереди/Кэш)": ["redis", "кэширование", "rabbitmq", "kafka", "message brokers", "masstransit",
                                        "очереди сообщений"],
            "Архитектура\nи Тесты": ["mediatr", "cqrs", "automapper", "xunit", "unit testing", "moq", "serilog",
                                     "opentelemetry"]
        }

        if not candidate_skills: candidate_skills = []
        cand_skill_counts = []
        cat_names = list(skill_categories.keys())

        # Считаем, сколько навыков кандидат показал в каждой категории
        for cat, kw_list in skill_categories.items():
            count = sum(1 for s in candidate_skills if s in kw_list)
            cand_skill_counts.append(count)

        # Нормализуем для графика (допустим, 3 навыка в домене — это уровень "Эксперт")
        max_expected = 3.0
        normalized_skills = [min(c / max_expected, 1.0) for c in cand_skill_counts]

        N2 = len(cat_names)
        angles2 = [n / float(N2) * 2 * np.pi for n in range(N2)]
        angles2 += angles2[:1]

        ax2.set_xticks(angles2[:-1])
        ax2.set_xticklabels(cat_names, color='black', size=11)
        ax2.set_rlabel_position(0)
        ax2.set_yticks([0.33, 0.66, 1.0])
        ax2.set_yticklabels(["Базово", "Уверенно", "Эксперт"], color="grey", size=8)
        ax2.set_ylim(0, 1)

        # Рисуем "Ожидаемые" профили для наглядности
        ref_junior = [0.7, 0.3, 0.3, 0.0, 0.0]
        ref_middle = [1.0, 0.7, 0.6, 0.3, 0.2]  # Профиль Middle (Синий)
        ref_senior = [1.0, 0.9, 0.8, 0.8, 0.7]

        ax2.plot(angles2, ref_junior + ref_junior[:1], linewidth=1.5, linestyle='--', label="Ожидание: Junior",
                 color='#2ca02c', alpha=0.5)
        ax2.plot(angles2, ref_middle + ref_middle[:1], linewidth=1.5, linestyle='--', label="Ожидание: Middle",
                 color='#1f77b4', alpha=0.5)
        ax2.plot(angles2, ref_senior + ref_senior[:1], linewidth=1.5, linestyle='--', label="Ожидание: Senior",
                 color='#d62728', alpha=0.5)

        # Рисуем профиль Кандидата
        values_skills = normalized_skills + normalized_skills[:1]
        ax2.plot(angles2, values_skills, linewidth=3, linestyle='solid', label="КАНДИДАТ",
                 color='#9467bd')  # Фиолетовый цвет
        ax2.fill(angles2, values_skills, color='#9467bd', alpha=0.2)

        ax2.set_title("Профиль компетенций (Стек)", size=14, y=1.1)
        ax2.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2)

        plt.suptitle("Комплексная мультимодальная оценка кандидата", size=16, weight='bold', y=1.05)
        plt.tight_layout()
        plt.show()


    def load_test_concurrent(self, repos_list, concurrent_requests=3):
        """Многопоточное тестирование (Fast Path)"""
        if not self.predictor:
            self.predictor = Predictor()

        print(f"\nЗапуск пакета из {len(repos_list)} репозиториев в {concurrent_requests} потока(ов)...")
        start_total = time.time()

        def process_repo(repo_path):
            try:
                return repo_path, self.predictor.evaluate_developer(repo_path)
            except Exception as e:
                return repo_path, {"Error": str(e)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrent_requests) as executor:
            futures = [executor.submit(process_repo, r) for r in repos_list]
            for future in concurrent.futures.as_completed(futures):
                path, res = future.result()
                name = os.path.basename(path)
                if "Error" in res:
                    print(f"❌ {name}: Ошибка - {res['Error']}")
                else:
                    print(
                        f"✅ {name}: {res['Final_Grade']} (Код: {res['Metrics_Grade']}, Навыки: {res['Skills_Grade']})")

        print(f"\n⏱️ Пакетная обработка завершена за {time.time() - start_total:.2f} сек.")

    # def run_menu(self):
    #     while True:
    #         print("\n" + "=" * 50)
    #         print(" УМНАЯ СИСТЕМА ОЦЕНКИ ИТ-СПЕЦИАЛИСТОВ")
    #         print("=" * 50)
    #
    #         if self.is_training:
    #             print(" ⚠️  ВНИМАНИЕ: Идет пересчет кластеров (KMeans). Инференс использует старые веса.")
    #
    #         print("1. Пересчитать кластеры навыков и кода (Асинхронно / В фоне)")
    #         print("2. Оценить 1 репозиторий (с интерпретацией ИИ)")
    #         # print("3. Нагрузочное тестирование (Многопоточный инференс)")
    #         print("0. Выход")
    #         print("=" * 50)
    #
    #         choice = input("Выберите действие: ")
    #
    #         if choice == '1':
    #             if self.is_training:
    #                 print("Обучение уже идет!")
    #             else:
    #                 # Графики matplotlib должны рисоваться в главном потоке.
    #                 print("🚀 Запуск процесса кластеризации...")
    #                 self.background_training_pipeline()
    #
    #         elif choice == '2':
    #             repo_url = input("\nВведите путь до папки с кодом соискателя: ")
    #             if not os.path.exists(repo_url):
    #                 print("❌ Путь не существует.")
    #                 continue
    #
    #             if not self.predictor:
    #                 self.predictor = Predictor()
    #
    #             if self.predictor.is_ready:
    #                 result = self.predictor.evaluate_developer(repo_url)
    #                 self.interpret_result(repo_url, result)
    #
    #         elif choice == '3':
    #             path1 = input("Введите путь к репозиторию 1: ")
    #             path2 = input("Введите путь к репозиторию 2: ")
    #             path3 = input("Введите путь к репозиторию 3: ")
    #
    #             repos = [p for p in [path1, path2, path3] if os.path.exists(p)]
    #             if repos:
    #                 self.load_test_concurrent(repos, concurrent_requests=3)
    #             else:
    #                 print("Нет валидных путей для теста.")
    #
    #         elif choice == '0':
    #             print("Завершение работы системы.")
    #             sys.exit(0)
    #         else:
    #             print("❌ Неверный ввод.")


if __name__ == "__main__":
    controller = HRSystemController()

    while True:
        print("\n=== HR GRADE SYSTEM ===")
        print("1. Запустить обновление баз знаний (Парсинг + Кластеризация)")
        print("2. Оценить компетенции по коду (Один репозиторий)")
        print("3. Запустить НАГРУЗОЧНОЕ ТЕСТИРОВАНИЕ (Проверка мониторинга)")
        print("0. Выход")
        choice = input("Выберите действие: ")

        if choice == '1':
            controller.background_training_pipeline()
        elif choice == '2':
            repo_url = input("\nВведите путь до папки с кодом соискателя: ")
            if not os.path.exists(repo_url):
                print("❌ Путь не существует.")
                continue
            if not controller.predictor:
                controller.predictor = Predictor()
            if controller.predictor.is_ready:
                res = controller.process_repo_with_monitoring(repo_url)
                controller.interpret_result(repo_url, res)
        elif choice == '3':
            path1 = input("Введите путь к репозиторию 1: ")
            repos = [p for p in [path1] if os.path.exists(p)]
            if repos:
                # Специально ставим 5 потоков, чтобы гарантированно перегрузить GraphCodeBERT
                controller.load_test_concurrent(repos, concurrent_requests=5)
            else:
                print("Нет валидных путей для теста.")
        elif choice == '0':
            print("Завершение работы системы.")
            sys.exit(0)
        else:
            print("❌ Неверный ввод.")