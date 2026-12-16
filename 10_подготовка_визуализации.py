
from pathlib import Path
import shutil

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# НАСТРОЙКИ
# ============================================================

HDFS_BASE = "hdfs://namenode:8020/climate"

HDFS_PROCESSED = (
    f"{HDFS_BASE}/processed/climate_2013_2023.parquet"
)

HDFS_ANALYSIS = f"{HDFS_BASE}/analysis"

OUTPUT_DIR = Path("/workspace/data/visualization")


# ============================================================
# СОЗДАНИЕ SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("ClimateVisualizationPreparation")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.sql.autoBroadcastJoinThreshold", "-1")
    .config("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# ВЫГРУЗКА DATAFRAME В ОДИН ЛОКАЛЬНЫЙ CSV
# ============================================================

def export_csv(df, filename):
    """
    Записывает DataFrame в один CSV-файл
    в локальную папку проекта.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / f"{filename}.csv"
    temp_dir = OUTPUT_DIR / f"_tmp_{filename}"

    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    if output_file.exists():
        output_file.unlink()

    (
        df.coalesce(1)
        .write
        .mode("overwrite")
        .option("header", "true")
        .option("encoding", "UTF-8")
        .csv(temp_dir.as_uri())
    )

    csv_files = list(temp_dir.glob("part-*.csv"))

    if not csv_files:
        raise RuntimeError(
            f"Не найден CSV-файл для {filename}"
        )

    shutil.move(str(csv_files[0]), str(output_file))
    shutil.rmtree(temp_dir)

    print(f"[OK] {output_file.name}")


# ============================================================
# ЧТЕНИЕ ГОТОВЫХ АНАЛИТИЧЕСКИХ РЕЗУЛЬТАТОВ ИЗ HDFS
# ============================================================

def read_hdfs_csv(path):
    return (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )


def export_hdfs_result(hdfs_path, filename):
    df = read_hdfs_csv(hdfs_path)
    export_csv(df, filename)


print("=" * 60)
print("ПОДГОТОВКА ДАННЫХ ДЛЯ ВИЗУАЛИЗАЦИИ")
print("=" * 60)


# ============================================================
# 1. ГОТОВЫЕ РЕЗУЛЬТАТЫ ТЕМПЕРАТУРНОГО АНАЛИЗА
# ============================================================

print("\n1. ТЕМПЕРАТУРА")

export_hdfs_result(
    f"{HDFS_ANALYSIS}/temperature/annual_temperature",
    "annual_temperature"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/temperature/monthly_temperature",
    "monthly_temperature"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/temperature/temperature_anomalies",
    "temperature_anomalies"
)


# ============================================================
# 2. АНОМАЛИИ
# ============================================================

print("\n2. АНОМАЛИИ")

export_hdfs_result(
    f"{HDFS_ANALYSIS}/anomalies/annual_anomalies",
    "annual_anomalies"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/anomalies/country_anomalies",
    "country_anomalies"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/anomalies/strongest_hot",
    "strongest_hot"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/anomalies/strongest_cold",
    "strongest_cold"
)


# ============================================================
# 3. ЭКСТРЕМАЛЬНЫЕ ЗНАЧЕНИЯ
# ============================================================

print("\n3. ЭКСТРЕМУМЫ")

export_hdfs_result(
    f"{HDFS_ANALYSIS}/extremes/hottest",
    "hottest"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/extremes/coldest",
    "coldest"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/extremes/suspicious",
    "suspicious"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/extremes/inconsistent",
    "extremes_inconsistent"
)


# ============================================================
# 4. КАЧЕСТВО ДАННЫХ
# ============================================================

print("\n4. КАЧЕСТВО ДАННЫХ")

export_hdfs_result(
    f"{HDFS_ANALYSIS}/data_quality/quality_summary",
    "quality_summary"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/data_quality/excluded_records",
    "excluded_records"
)


# ============================================================
# 5. СОГЛАСОВАННОСТЬ ДАННЫХ
# ============================================================

print("\n5. СОГЛАСОВАННОСТЬ")

export_hdfs_result(
    f"{HDFS_ANALYSIS}/consistency/by_country",
    "consistency_by_country"
)

export_hdfs_result(
    f"{HDFS_ANALYSIS}/consistency/by_station",
    "consistency_by_station"
)


# ============================================================
# 6. ЧТЕНИЕ ПОДГОТОВЛЕННОГО ДАТАСЕТА
# ============================================================

print("\n6. ПОДГОТОВЛЕННЫЙ ДАТАСЕТ")

df = spark.read.parquet(HDFS_PROCESSED)

valid = df.filter(F.col("quality_status") == "valid")


# ============================================================
# 7. ОБЩАЯ СТАТИСТИКА
# ============================================================

print("\n7. ОБЩАЯ СТАТИСТИКА")

overview = df.agg(
    F.count("*").alias("total_records"),

    F.countDistinct("station_id").alias("stations"),

    F.countDistinct("city_name").alias("cities"),

    F.countDistinct("country_name").alias("countries"),

    F.min("date").alias("date_from"),

    F.max("date").alias("date_to"),

    F.sum(
        F.when(
            F.col("quality_status") == "valid", 1
        ).otherwise(0)
    ).alias("valid_records"),

    F.sum(
        F.when(
            F.col("quality_status") == "excluded", 1
        ).otherwise(0)
    ).alias("excluded_records")
)

export_csv(overview, "overview")


# ============================================================
# 8. ГЕОГРАФИЯ: СТАТИСТИКА ПО СТРАНАМ
# ============================================================

print("\n8. СТАТИСТИКА ПО СТРАНАМ")

country_stats = (
    valid
    .filter(F.col("country_name").isNotNull())
    .groupBy("country_name")
    .agg(
        F.count("*").alias("observations"),

        F.countDistinct("station_id").alias("stations"),

        F.round(
            F.avg("avg_temp_c"), 2
        ).alias("avg_temp_c"),

        F.round(
            F.avg("precipitation_mm"), 2
        ).alias("avg_precipitation_mm")
    )
    .orderBy(F.desc("observations"))
)

export_csv(country_stats, "country_stats")


# ============================================================
# 9. ГЕОГРАФИЯ: СТАТИСТИКА ПО СТАНЦИЯМ
# ============================================================

print("\n9. СТАТИСТИКА ПО СТАНЦИЯМ")

station_stats = (
    valid
    .filter(
        F.col("latitude").isNotNull()
        & F.col("longitude").isNotNull()
    )
    .groupBy(
        "station_id",
        "city_name",
        "country_name",
        "latitude",
        "longitude"
    )
    .agg(
        F.count("*").alias("observations"),

        F.round(
            F.avg("avg_temp_c"), 2
        ).alias("avg_temp_c"),

        F.round(
            F.avg("precipitation_mm"), 2
        ).alias("avg_precipitation_mm"),

        F.min("date").alias("date_from"),

        F.max("date").alias("date_to")
    )
)

export_csv(station_stats, "station_stats")


# ============================================================
# 10. ПРОПУСКИ В ДАННЫХ
# ============================================================

print("\n10. ПРОПУСКИ")

columns_to_check = [
    "avg_temp_c",
    "min_temp_c",
    "max_temp_c",
    "precipitation_mm",
    "snow_depth_mm",
    "avg_wind_dir_deg",
    "avg_wind_speed_kmh",
    "peak_wind_gust_kmh",
    "avg_sea_level_pres_hpa",
    "sunshine_total_min"
]

total = df.count()

missing_expressions = []

for column in columns_to_check:
    missing_expressions.append(
        F.sum(
            F.when(F.col(column).isNull(), 1)
            .otherwise(0)
        ).alias(f"{column}_missing")
    )

missing_row = df.agg(*missing_expressions).collect()[0]

missing_data = []

for column in columns_to_check:
    missing_count = missing_row[f"{column}_missing"]

    missing_data.append(
        (
            column,
            int(missing_count),
            round(missing_count / total * 100, 2)
        )
    )

missing_df = spark.createDataFrame(
    missing_data,
    [
        "column_name",
        "missing_records",
        "missing_percentage"
    ]
)

export_csv(missing_df, "missing_data")


# ============================================================
# ЗАВЕРШЕНИЕ
# ============================================================

print("\n" + "=" * 60)
print("ПОДГОТОВКА ЗАВЕРШЕНА")
print("=" * 60)

print(f"Файлы сохранены в: {OUTPUT_DIR}")

print("\nСозданные CSV-файлы:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(f"{file.name}: {file.stat().st_size:,} байт")

spark.stop()
