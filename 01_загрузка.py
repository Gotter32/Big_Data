
import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

SOURCE = "guillemservera/global-daily-climate-data"

WEATHER_FILE = RAW_DIR / "daily_weather.parquet"
CITIES_FILE = RAW_DIR / "cities.csv"
COUNTRIES_FILE = RAW_DIR / "countries.csv"

READY_FILE = PROCESSED_DIR / "climate_2013_2023.parquet"


def download_data():
    print("Скачивание данных с Kaggle...")

    command = [
        sys.executable, "-m", "kaggle",
        "datasets", "download", SOURCE,
        "-p", str(RAW_DIR),
        "--unzip",
        "--force"
    ]

    subprocess.run(command, check=True)

    required_files = [WEATHER_FILE, CITIES_FILE, COUNTRIES_FILE]
    missing = [file.name for file in required_files if not file.exists()]

    if missing:
        raise FileNotFoundError(
            f"После скачивания отсутствуют файлы: {missing}"
        )

    print("Все исходные файлы успешно загружены.")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if READY_FILE.exists():
        print("Подготовленный датасет уже существует.")
        print(f"Путь: {READY_FILE}")
        return

    required_files = [WEATHER_FILE, CITIES_FILE, COUNTRIES_FILE]

    if all(file.exists() for file in required_files):
        print("Исходные данные уже имеются. Скачивание не требуется.")
    else:
        download_data()

    print("Загрузка завершена. Можно приступать к подготовке данных.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        print("Ошибка при скачивании данных с Kaggle.")
        sys.exit(1)
    except Exception as error:
        print(f"Ошибка: {error}")
        sys.exit(1)
