
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    lag,
    lead,
)
from pyspark.sql.window import Window


HDFS_INPUT = (
    "hdfs://namenode:8020/climate/processed/"
    "climate_2013_2023.parquet"
)

HDFS_OUTPUT = (
    "hdfs://namenode:8020/climate/analysis/extremes"
)


spark = (
    SparkSession.builder
    .appName("ClimateExtremeValidation")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 60)
print("ПРОВЕРКА ЭКСТРЕМАЛЬНЫХ ТЕМПЕРАТУР")
print("=" * 60)

print("\nЧтение подготовленных данных из HDFS...")
print(f"Источник: {HDFS_INPUT}")

df = spark.read.parquet(HDFS_INPUT)


# 1. Исключённые наблюдения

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
        "quality_reason",
    )
)

print("\n1. ИСКЛЮЧЁННЫЕ НАБЛЮДЕНИЯ")
print(f"Количество: {excluded.count()}")
excluded.show(10, truncate=False)


# 2. Экстремальные допустимые температуры

valid = df.filter(
    (col("quality_status") == "valid")
    & col("avg_temp_c").isNotNull()
)

print("\n2. САМЫЕ НИЗКИЕ ТЕМПЕРАТУРЫ")

cold = (
    valid.orderBy(col("avg_temp_c").asc())
    .select(
        "city_name",
        "country_name",
        "date",
        "avg_temp_c",
        "min_temp_c",
        "max_temp_c",
    )
)

cold.show(10, truncate=False)

print("\n3. САМЫЕ ВЫСОКИЕ ТЕМПЕРАТУРЫ")

hot = (
    valid.orderBy(col("avg_temp_c").desc())
    .select(
        "city_name",
        "country_name",
        "date",
        "avg_temp_c",
        "min_temp_c",
        "max_temp_c",
    )
)

hot.show(10, truncate=False)


# 3. Проверка согласованности температур

inconsistent = valid.filter(
    (
        col("min_temp_c").isNotNull()
        & col("max_temp_c").isNotNull()
        & (col("min_temp_c") > col("max_temp_c"))
    )
    | (
        col("min_temp_c").isNotNull()
        & (col("avg_temp_c") < col("min_temp_c"))
    )
    | (
        col("max_temp_c").isNotNull()
        & (col("avg_temp_c") > col("max_temp_c"))
    )
)

print("\n4. НЕСОГЛАСОВАННЫЕ ТЕМПЕРАТУРНЫЕ ПОКАЗАТЕЛИ")
print(f"Количество: {inconsistent.count()}")

inconsistent.select(
    "station_id",
    "city_name",
    "date",
    "avg_temp_c",
    "min_temp_c",
    "max_temp_c",
).show(10, truncate=False)


# 4. Соседние дни для экстремальных значений

window = Window.partitionBy("station_id").orderBy("date")

daily = (
    valid.select(
        "station_id",
        "city_name",
        "country_name",
        "date",
        "avg_temp_c",
    )
    .withColumn("previous_temp", lag("avg_temp_c").over(window))
    .withColumn("next_temp", lead("avg_temp_c").over(window))
)

suspicious = daily.filter(
    (col("avg_temp_c") < -30)
    | (col("avg_temp_c") > 40)
)

print("\n5. ЭКСТРЕМАЛЬНЫЕ ЗНАЧЕНИЯ И СОСЕДНИЕ ДНИ")
print(f"Количество: {suspicious.count()}")

suspicious.orderBy(
    col("avg_temp_c").asc()
).show(10, truncate=False)


# 5. Общая статистика

print("\n6. ОБЩАЯ СТАТИСТИКА")

valid_count = valid.count()
excluded_count = excluded.count()

valid.agg(
    {"avg_temp_c": "min"}
).show()

valid.agg(
    {"avg_temp_c": "max"}
).show()

print(f"Допустимых наблюдений: {valid_count:,}")
print(f"Исключённых наблюдений: {excluded_count:,}")


# 6. Сохранение результатов в HDFS

print("\n7. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В HDFS")

excluded.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/excluded")

cold.limit(10).coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/coldest")

hot.limit(10).coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/hottest")

inconsistent.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/inconsistent")

suspicious.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/suspicious")

print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ УСПЕШНО")

print(f"Исключённые наблюдения: {HDFS_OUTPUT}/excluded")
print(f"Самые низкие температуры: {HDFS_OUTPUT}/coldest")
print(f"Самые высокие температуры: {HDFS_OUTPUT}/hottest")
print(f"Несогласованные показатели: {HDFS_OUTPUT}/inconsistent")
print(f"Подозрительные значения: {HDFS_OUTPUT}/suspicious")

print("\n" + "=" * 60)
print("ПРОВЕРКА ЗАВЕРШЕНА УСПЕШНО")
print("=" * 60)

spark.stop()
