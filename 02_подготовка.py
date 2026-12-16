
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# ПУТИ И НАСТРОЙКИ
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

WEATHER_FILE = RAW_DIR / "daily_weather.parquet"
CITIES_FILE = RAW_DIR / "cities.csv"
COUNTRIES_FILE = RAW_DIR / "countries.csv"

HDFS_OUTPUT = (
    "hdfs://namenode:8020/"
    "climate/processed/climate_2013_2023.parquet"
)

NUMERIC_COLUMNS = [
    "avg_temp_c",
    "min_temp_c",
    "max_temp_c",
    "precipitation_mm",
    "snow_depth_mm",
    "avg_wind_dir_deg",
    "avg_wind_speed_kmh",
    "peak_wind_gust_kmh",
    "avg_sea_level_pres_hpa",
    "sunshine_total_min",
]


# ============================================================
# ПРОВЕРКА УНИКАЛЬНОСТИ КЛЮЧЕЙ
# ============================================================

def check_unique_keys(data, keys, name):
    duplicates = (
        data.groupBy(*keys)
        .count()
        .filter(F.col("count") > 1)
    )

    count = duplicates.count()

    if count:
        duplicates.show(10, truncate=False)
        raise ValueError(
            f"Повторяющиеся ключи в {name}: {count}"
        )


# ============================================================
# ПОДГОТОВКА ДАННЫХ
# ============================================================

def prepare_data(spark):

    # Проверяем наличие исходных файлов в Docker
    for file in [WEATHER_FILE, CITIES_FILE, COUNTRIES_FILE]:
        if not file.exists():
            raise FileNotFoundError(
                f"Не найден исходный файл: {file}"
            )

    print("=" * 60)
    print("ПОДГОТОВКА КЛИМАТИЧЕСКИХ ДАННЫХ")
    print("=" * 60)

    # --------------------------------------------------------
    # ЧТЕНИЕ ПОГОДНЫХ ДАННЫХ
    # --------------------------------------------------------

    print("\nЧтение погодных данных...")

    weather = (
        spark.read.parquet(WEATHER_FILE.as_uri())
        .withColumn("station_id", F.trim("station_id"))
        .withColumn("city_name", F.trim("city_name"))
        .withColumn("date", F.to_date("date"))
        .filter(
            (F.col("date") >= "2013-01-01") &
            (F.col("date") <= "2023-12-31")
        )
    )

    # --------------------------------------------------------
    # ОБРАБОТКА ПОВТОРНЫХ НАБЛЮДЕНИЙ
    # --------------------------------------------------------

    print("Обработка повторных наблюдений...")

    weather = (
        weather.groupBy(
            "station_id",
            "city_name",
            "date"
        )
        .agg(
            F.first(
                "season",
                ignorenulls=True
            ).alias("season"),

            *[
                F.avg(column).alias(column)
                for column in NUMERIC_COLUMNS
            ],

            F.count("*").alias("source_rows")
        )
    )

    duplicate_groups = (
        weather.filter(F.col("source_rows") > 1).count()
    )

    print(
        f"Групп повторных наблюдений: {duplicate_groups}"
    )

    # --------------------------------------------------------
    # СПРАВОЧНИК ГОРОДОВ
    # --------------------------------------------------------

    print("\nПодготовка справочника городов...")

    cities = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(CITIES_FILE.as_uri())
        .withColumn("station_id", F.trim("station_id"))
        .withColumn("city_name", F.trim("city_name"))
        .withColumn("iso3", F.upper(F.trim("iso3")))
    )

    cities = cities.filter(
        ~(
            (F.col("station_id") == "78397") &
            (F.col("country") == "Norfolk Island")
        )
    )

    city_ref = (
        cities.filter(F.col("station_id") != "78397")
        .select(
            "station_id",
            "city_name",
            F.col("country").alias("country_name"),
            F.col("state").alias("state"),
            "iso2",
            "iso3",
            "latitude",
            "longitude"
        )
    )

    check_unique_keys(
        city_ref,
        ["station_id", "city_name"],
        "cities.csv"
    )

    # --------------------------------------------------------
    # СПРАВОЧНИК СТРАН
    # --------------------------------------------------------

    print("\nПодготовка справочника стран...")

    countries = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(COUNTRIES_FILE.as_uri())
        .withColumn("iso3", F.upper(F.trim("iso3")))
        .filter(F.col("country") != "Wales")
        .select(
            "iso3",
            F.col("continent").alias("continent"),
            F.col("population").alias("country_population"),
            F.col("area").alias("country_area"),
            F.col("capital").alias("capital"),
            F.col("capital_lat").alias("capital_latitude"),
            F.col("capital_lng").alias("capital_longitude")
        )
    )

    check_unique_keys(
        countries,
        ["iso3"],
        "countries.csv"
    )

    # --------------------------------------------------------
    # ОБЪЕДИНЕНИЕ ПОГОДЫ И ГОРОДОВ
    # --------------------------------------------------------

    print("\nОбъединение погодных данных и городов...")

    w = weather.alias("w")
    c = city_ref.alias("c")

    join_condition = (
        (F.col("w.station_id") == F.col("c.station_id")) &
        F.col("w.city_name").eqNullSafe(F.col("c.city_name"))
    )

    result = (
        w.join(c, join_condition, "left")
        .select(
            F.col("w.station_id"),

            F.coalesce(
                F.col("w.city_name"),
                F.col("c.state")
            ).alias("city_name"),

            F.col("c.country_name"),
            F.col("c.state"),
            F.col("c.iso2"),
            F.col("c.iso3"),
            F.col("c.latitude"),
            F.col("c.longitude"),

            F.col("w.date"),
            F.col("w.season"),

            *[
                F.col(f"w.{column}")
                for column in NUMERIC_COLUMNS
            ],

            F.col("w.source_rows")
        )
    )

    # --------------------------------------------------------
    # ОБЪЕДИНЕНИЕ СО СПРАВОЧНИКОМ СТРАН
    # --------------------------------------------------------

    print("\nОбъединение со справочником стран...")

    result = result.join(
        countries,
        on="iso3",
        how="left"
    )

    # --------------------------------------------------------
    # СТАТУСЫ ГЕОГРАФИИ И КАЧЕСТВА
    # --------------------------------------------------------

    result = result.withColumn(
        "location_status",
        F.when(
            F.col("station_id") == "78397",
            "ambiguous_station"
        ).when(
            F.col("iso3").isNull(),
            "unmatched_country"
        ).otherwise("matched")
    )

    result = (
        result
        .withColumn(
            "quality_status",
            F.when(
                (F.col("station_id") == "60725") &
                (F.col("date") == F.lit("2023-04-01").cast("date")),
                "excluded"
            ).otherwise("valid")
        )
        .withColumn(
            "quality_reason",
            F.when(
                F.col("quality_status") == "excluded",
                "physically_implausible_temperature"
            )
        )
    )

    # --------------------------------------------------------
    # ПРОВЕРКА РЕЗУЛЬТАТА
    # --------------------------------------------------------

    print("\nПроверка результата...")

    weather_count = weather.count()
    result_count = result.count()

    if weather_count != result_count:
        raise ValueError(
            f"Изменилось количество строк: "
            f"{weather_count} -> {result_count}"
        )

    print(f"Строк до объединения: {weather_count}")
    print(f"Строк после объединения: {result_count}")

    print(
        "Количество станций:",
        result.select("station_id").distinct().count()
    )

    print(
        "Количество городов:",
        result.select("city_name").distinct().count()
    )

    print("\nСТАТУСЫ ГЕОГРАФИЧЕСКОГО СОПОСТАВЛЕНИЯ:")

    result.groupBy("location_status").count().show(
        10, truncate=False
    )

    print("\nКАЧЕСТВО ДАННЫХ:")

    result.groupBy(
        "quality_status",
        "quality_reason"
    ).count().show(10, truncate=False)

    print("\nПЕРИОД ДАННЫХ:")

    result.select(
        F.min("date").alias("Начало"),
        F.max("date").alias("Конец")
    ).show(1, truncate=False)

    # --------------------------------------------------------
    # СОХРАНЕНИЕ В HDFS
    # --------------------------------------------------------

    print("\nСохранение подготовленных данных в HDFS...")
    print(f"Путь: {HDFS_OUTPUT}")

    (
        result.write
        .mode("overwrite")
        .parquet(HDFS_OUTPUT)
    )

    print("\n" + "=" * 60)
    print("ПОДГОТОВКА ЗАВЕРШЕНА УСПЕШНО")
    print("=" * 60)

    print(f"Количество строк: {result_count}")
    print(f"Результат в HDFS: {HDFS_OUTPUT}")
    print("Локальная резервная копия не изменялась.")


# ============================================================
# ЗАПУСК
# ============================================================

def main():

    spark = (
        SparkSession.builder
        .appName("ClimateDataPreparation")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        prepare_data(spark)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
