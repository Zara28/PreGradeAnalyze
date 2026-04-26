import os
import time
import datetime
import threading
from main import HRSystemController


def log_event(message, is_start=True):
    """Красивое логирование меток времени для Grafana"""
    now = datetime.datetime.now()
    timestamp = now.strftime("%H:%M:%S")
    unix_time = int(time.time())
    border = ">>>" if is_start else "<<<"
    print(f"\n{border} {message}")
    print(f"   Время: {timestamp} | Unix: {unix_time}")
    print("-" * 50)


def run_comprehensive_test():
    # Инициализация (RAM порог 95% для стабильности теста)
    controller = HRSystemController()
    controller.monitor.ram_threshold = 95.0

    print("\n" + "=" * 60)
    print("🚀 ЗАПУСК АВТОМАТИЗИРОВАННОГО ТЕСТИРОВАНИЯ СИСТЕМЫ")
    print("=" * 60)

    # --- ЭТАП 1: ОДИНОЧНЫЙ ИНФЕРЕНС (Проверка точности и SLA) ---
    # Этот этап покажет базовую нагрузку одного запроса [cite: 164, 207]
    test_repo = r"c:\Users\Alena\WorkFolder\Study\politech\mag\репы\выгрузка\senior\dotnetcore_CAP"

    if os.path.exists(test_repo):
        log_event("СТАРТ ЭТАПА 1: Одиночная оценка репозитория")

        if controller.predictor is None:
            from MainProcess.process import Predictor
            controller.predictor = Predictor()

        start_eval = time.perf_counter()
        result = controller.process_repo_with_monitoring(test_repo)
        elapsed = time.perf_counter() - start_eval

        print(f"✅ Результат: {result['Final_Grade']} | Время: {elapsed:.2f}с")
        log_event("ФИНИШ ЭТАПА 1", is_start=False)
    else:
        print(f"⚠️ Путь {test_repo} не найден. Пропуск Этапа 1.")

    # Небольшая пауза, чтобы графики в Grafana "остыли" перед стресс-тестом
    time.sleep(10)

    # --- ЭТАП 2: НАГРУЗОЧНЫЙ ТЕСТ (Критические отметки) ---
    # Имитируем ситуацию из ЛР №3: 10 конкурентных запросов [cite: 299, 301]
    if os.path.exists(test_repo):
        log_event("СТАРТ ЭТАПА 2: Нагрузочное тестирование (10 запросов)")

        # Создаем очередь из 10 задач для создания конкуренции за GPU [cite: 304]
        stress_queue = [test_repo] * 10

        start_stress = time.perf_counter()
        controller.load_test_concurrent(stress_queue, concurrent_requests=10)
        stress_elapsed = time.perf_counter() - start_stress

        print(f"✅ Нагрузочный цикл завершен за {stress_elapsed:.2f}с")
        log_event("ФИНИШ ЭТАПА 2", is_start=False)

    # --- ЭТАП 3: ФОНОВОЕ ОБНОВЛЕНИЕ (Пакетная обработка) ---
    # Самый ресурсоемкий процесс (может занять часы) [cite: 190, 192]
    log_event("СТАРТ ЭТАПА 3: Фоновое обучение (Parsing + LLM + Clusters)")
    controller.background_training_pipeline()
    log_event("ФИНИШ ЭТАПА 3", is_start=False)

    print("\n" + "=" * 60)
    print("🏁 ТЕСТИРОВАНИЕ ЗАВЕРШЕНО. МОЖНО ДЕЛАТЬ СКРИНШОТЫ.")
    print("=" * 60)


if __name__ == "__main__":
    run_comprehensive_test()