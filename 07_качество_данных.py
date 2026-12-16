
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, round as spark_round


HDFS_INPUT = (
    "hdfs://namenode:8020/climate/processed/"
    "climate_2013_2023.parquet"
)

HDFS_OUTPUT = (
    "hdfs://namenode:8020/climate/analysis/data_quality"
)


spark = (
    SparkSession.builder
    .appName("ClimateDataQualityReport")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 60)
print("ОТЧЁТ О КАЧЕСТВЕ ДАННЫХ")
print("=" * 60)

print("\nЧтение подготовленных данных из HDFS...")
print(f"Источник: {HDFS_INPUT}")

df = spark.read.parquet(HDFS_INPUT)

total_count = df.count()

summary = (
    df.groupBy("quality_status", "quality_reason")
    .agg(count("*").alias("records"))
    .withColumn(
        "percentage",
        spark_round(col("records") / total_count * 100, 4)
    )
    .orderBy("quality_status")
)

excluded = (
    df.filter(col("quality_status") == "excluded")
    .select(
        "station_id",
        "city_name",
        "country_name",
        "date",
        "avg_temp_c",
        "min_temp_c",
        "max_temp_c",
        "quality_status",
        "quality_reason"
    )
    .orderBy("date")
)

valid_count = df.filter(
    col("quality_status") == "valid"
).count()

excluded_count = excluded.count()

print("\n1. ОБЩАЯ СТАТИСТИКА")

print(f"Всего наблюдений: {total_count:,}")
print(f"Корректных наблюдений: {valid_count:,}")
print(f"Исключённых наблюдений: {excluded_count:,}")

print("\n2. СТАТУСЫ КАЧЕСТВА ДАННЫХ")

summary.show(10, truncate=False)

print("\n3. ИСКЛЮЧЁННЫЕ НАБЛЮДЕНИЯ")

excluded.show(10, truncate=False)

if valid_count + excluded_count != total_count:
    raise ValueError("Количество записей не совпадает.")

# Сохранение результатов в HDFS

summary.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/quality_summary")

excluded.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/excluded_records")

print("\n4. СОХРАНЕНИЕ ОТЧЁТА")

print(f"Сводка: {HDFS_OUTPUT}/quality_summary")
print(f"Исключённые записи: {HDFS_OUTPUT}/excluded_records")

print("\n" + "=" * 60)
print("ОТЧЁТ СФОРМИРОВАН УСПЕШНО")
print("=" * 60)

spark.stop()
