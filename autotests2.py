import os
import time
import datetime
from main import HRSystemController


def log_event(message, is_start=True, extra=""):
    now = datetime.datetime.now()
    unix_time = int(time.time())
    marker = ">>>" if is_start else "<<<"
    print(f"\n{marker} {message} {extra}")
    print(f"   Время: {now.strftime('%H:%M:%S')} | Unix: {unix_time}")
    print("-" * 50)


def get_repos_by_size(base_path):
    """Автоматически находит репозитории разного масштаба для теста"""
    size_map = []

    # Ищем во всех грейдах
    for grade in ['junior', 'middle', 'senior']:
        path = os.path.join(base_path, grade)
        if not os.path.exists(path): continue

        for entry in os.scandir(path):
            if entry.is_dir():
                # Считаем количество .cs файлов как метрику размера
                cs_count = sum(
                    [len(files) for r, d, files in os.walk(entry.path) if any(f.endswith('.cs') for f in files)])

                size_map.append((entry.path, cs_count))

    return size_map


def run_scaling_test():
    controller = HRSystemController()
    controller.monitor.ram_threshold = 98.0  # Максимальная стабильность для замера

    # Базовый путь из твоих настроек
    base_path = r"C:\Users\Alena\WorkFolder\Study\politech\mag\репы\выгрузка"
    repos = get_repos_by_size(base_path)

    print("\n" + "=" * 60)
    print("🚀 ЗАПУСК СЦЕНАРИЯ: АНАЛИЗ МАСШТАБИРУЕМОСТИ (Scalability Test)")
    print("=" * 60)

    # Таблица для финального отчета
    stats = []

    for path, size in repos:
        if path is None: continue

        log_event(f"СТАРТ: Анализ проекта ", extra=f"({size} .cs файлов)")

        start = time.perf_counter()
        result = controller.process_repo_with_monitoring(path)
        elapsed = time.perf_counter() - start

        stats.append((path, size, elapsed, result['Final_Grade']))

        log_event(f"ФИНИШ: {path}", is_start=False)
        time.sleep(5)  # Пауза для разделения пиков в Grafana

    # --- ИТОГОВАЯ ТАБЛИЦА ---
    print("\n" + "=" * 60)
    print(f"{'Тип репозитория':<15} | {'Файлов':<8} | {'Время (сек)':<12} | {'Вердикт'}")
    print("-" * 60)
    for label, count, elapsed, grade in stats:
        print(f"{label.upper():<15} | {count:<8} | {elapsed:<12.2f} | {grade}")
    print("=" * 60)
    print("🏁 ТЕСТ ЗАВЕРШЕН. СРАВНИ ВРЕМЯ SMALL И LARGE В GRAFANA.")


if __name__ == "__main__":
    run_scaling_test()