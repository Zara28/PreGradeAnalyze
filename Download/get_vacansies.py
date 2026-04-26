import asyncio
import qrcode
import pandas as pd
from telethon import TelegramClient
from telethon.tl.functions.messages import GetHistoryRequest
from datetime import datetime
import getpass # Добавьте этот импорт в самое начало файла
from telethon.errors import SessionPasswordNeededError
import csv

class GetVacansies:
    def __init__(self):
        self.API_ID = '38845032'
        self.API_HASH = '5b880c38d8b10223f2786e978bd4aa3b'
        self.CHANNELS = [
            'csharpdevjob',
            'job_dotnet',
            'g_jobbot',
            'perezvonyu',
            'proglib_jobs'
        ]

        # Ключевые слова для фильтрации вакансий
        self.KEYWORDS = ['c#', '.net', 'asp', 'dotnet', 'backend', 'разработчик', 'winforms', 'wpf', 'blazor']

    async def login_with_qr(self, client):
        """Логика входа через QR-код с поддержкой 2FA"""
        if not await client.is_user_authorized():
            print("Начинаю процесс авторизации через QR-код...")
            qr_login = await client.qr_login()

            print("\n" + "=" * 50)
            print("СКАНИРУЙТЕ ЭТОТ КОД В ПРИЛОЖЕНИИ TELEGRAM:")
            print("Настройки -> Устройства -> Подключить устройство")
            print("=" * 50 + "\n")

            qr = qrcode.QRCode()
            qr.add_data(qr_login.url)
            qr.print_ascii()

            try:
                # Ждем сканирования
                await qr_login.wait(timeout=120)
                print("\n[ИНФО] QR отсканирован.")

            except SessionPasswordNeededError:
                # Если вылетает эта ошибка, запрашиваем пароль
                print("\n" + "!" * 50)
                print("У ВАС ВКЛЮЧЕН ОБЛАЧНЫЙ ПАРОЛЬ (2FA).")
                # getpass скроет вводимые символы в консоли для безопасности
                password = getpass.getpass("Введите ваш облачный пароль Telegram: ")
                try:
                    await client.sign_in(password=password)
                    print("[УСПЕХ] Пароль принят!")
                except Exception as e:
                    print(f"[ОШИБКА] Не удалось войти с паролем: {e}")
                    return False

            except asyncio.TimeoutError:
                print("\n[ОШИБКА] Время ожидания истекло. Попробуйте снова.")
                return False
            except Exception as e:
                print(f"\n[ОШИБКА] Произошло что-то странное: {e}")
                return False

        print("\n[УСПЕХ] Вы успешно авторизованы!")
        return True

    async def scrape_channels(self, client):
        """Сбор сообщений из каналов"""
        all_vacancies = []

        for channel_username in self.CHANNELS:
            print(f"Парсинг канала: @{channel_username}...")
            try:
                entity = await client.get_entity(channel_username)

                # Собираем последние 500 сообщений
                history = await client(GetHistoryRequest(
                    peer=entity,
                    offset_id=0,
                    offset_date=None,
                    add_offset=0,
                    limit=5000,
                    max_id=0,
                    min_id=0,
                    hash=0
                ))

                for msg in history.messages:
                    if msg.message:
                        text_lower = msg.message.lower()

                        # Проверяем наличие ключевых слов C# стека
                        if any(word in text_lower for word in self.KEYWORDS):
                            all_vacancies.append({
                                'source': channel_username,
                                'date': msg.date.strftime('%Y-%m-%d %H:%M:%S'),
                                'text': msg.message,
                                'msg_id': msg.id,
                                'url': f"https://t.me/{channel_username}/{msg.id}"
                            })

            except Exception as e:
                print(f"Ошибка при обработке @{channel_username}: {e}")

        return all_vacancies

    async def main(self):
        # Используем имитацию официального клиента для надежности
        client = TelegramClient(
            'parser_session',
            self.API_ID,
            self.API_HASH,
            device_model="Master Thesis Parser",
            system_version="Windows 11"
        )

        await client.connect()

        # Пытаемся авторизоваться
        if await self.login_with_qr(client):
            # Если вошли, запускаем сбор
            data = await self.scrape_channels(client)

            if data:
                df = pd.DataFrame(data)

                # --- КОРРЕКТИРОВКА ФОРМАТА (чтобы не было хаоса) ---

                # 1. Очистка текста от символов, которые ломают CSV
                def clean_text(text):
                    if not text: return ""
                    # Удаляем символы возврата каретки, оставляем только перевод строки
                    text = text.replace('\r', '')
                    # Заменяем табуляцию на пробелы
                    text = text.replace('\t', ' ')
                    # Удаляем специфические невидимые символы (soft hyphens и т.д.)
                    text = "".join(ch for ch in text if ch.isprintable() or ch == '\n')
                    return text.strip()

                df['text'] = df['text'].apply(clean_text)

                # 2. Удаление дубликатов (важно для чистоты данных)
                df.drop_duplicates(subset=['text'], inplace=True)

                # 3. Формирование имени файла
                timestamp = datetime.now().strftime('%Y%m%d_%H%M')
                csv_filename = f"vacancies_csharp_telegram.csv"
                xlsx_filename = f"vacancies_csharp_telegram.xlsx"

                # 4. СОХРАНЕНИЕ В CSV (Максимально строгий формат)
                # Используем sep=';' и QUOTE_ALL, чтобы текст со знаками препинания не разваливался
                df.to_csv(
                    csv_filename,
                    index=False,
                    sep=';',
                    encoding='utf-8-sig',  # Чтобы Excel сразу видел кириллицу
                    quoting=csv.QUOTE_ALL,  # Заключаем каждое поле в кавычки
                    escapechar='\\'  # Экранируем вложенные кавычки
                )

                # 5. СОХРАНЕНИЕ В EXCEL (Бонус: он лучше всего держит многострочный текст)
                try:
                    df.to_excel(xlsx_filename, index=False)
                    print(f"Данные также сохранены в Excel: {xlsx_filename}")
                except ImportError:
                    print("Для сохранения в Excel установите: pip install openpyxl")

                print(f"\n[УСПЕХ] Собрано уникальных вакансий: {len(df)}")
                print(f"CSV-файл (без хаоса): {csv_filename}")
            else:
                print("\nВакансий не найдено.")

        await client.disconnect()