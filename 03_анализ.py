
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, count, countDistinct, max as spark_max,
    min as spark_min, sum as spark_sum, when, year,
)


# ============================================================
# ПУТИ И НАСТРОЙКИ
# ============================================================

HDFS_INPUT = (
    "hdfs://namenode:8020/"
    "climate/processed/climate_2013_2023.parquet"
)


# ============================================================
# СОЗДАНИЕ SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("ClimateAnalysis")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


try:
    print("=" * 60)
    print("АНАЛИЗ КАЧЕСТВА КЛИМАТИЧЕСКИХ ДАННЫХ")
    print("=" * 60)

    print("\nЧтение подготовленных данных из HDFS...")

    df = spark.read.parquet(HDFS_INPUT)

    print(f"Источник: {HDFS_INPUT}")

    print("\nСТРУКТУРА ДАННЫХ")
    df.printSchema()

    print("\nОБЩАЯ СТАТИСТИКА")

    total_rows = df.count()
    print(f"Количество наблюдений: {total_rows:,}")

    stats = df.agg(
        spark_min("date").alias("first_date"),
        spark_max("date").alias("last_date"),
        countDistinct("station_id").alias("stations"),
        countDistinct("city_name").alias("cities"),
    ).first()

    print(f"Начальная дата: {stats['first_date']}")
    print(f"Последняя дата: {stats['last_date']}")
    print(f"Количество станций: {stats['stations']:,}")
    print(f"Количество городов: {stats['cities']:,}")

    print("\nПРОПУСКИ ПО КОЛОНКАМ")

    missing_expr = [
        spark_sum(
            when(col(c).isNull(), 1).otherwise(0)
        ).alias(c)
        for c in df.columns
    ]

    missing = df.agg(*missing_expr).first()

    for name in df.columns:
        value = missing[name] or 0
        percent = value / total_rows * 100
        print(f"{name}: {value:,} ({percent:.2f}%)")

    print("\nОСНОВНЫЕ ПОГОДНЫЕ ПОКАЗАТЕЛИ")

    weather_stats = df.agg(
        spark_min("avg_temp_c").alias("min_temp"),
        spark_max("avg_temp_c").alias("max_temp"),
        spark_min("precipitation_mm").alias("min_precip"),
        spark_max("precipitation_mm").alias("max_precip"),
    ).first()

    print(
        f"Минимальная средняя температура: "
        f"{weather_stats['min_temp']}"
    )
    print(
        f"Максимальная средняя температура: "
        f"{weather_stats['max_temp']}"
    )
    print(f"Минимальные осадки: {weather_stats['min_precip']}")
    print(f"Максимальные осадки: {weather_stats['max_precip']}")

    print("\nРАСПРЕДЕЛЕНИЕ НАБЛЮДЕНИЙ ПО ГОДАМ")

    year_stats = (
        df.withColumn("year", year("date"))
        .groupBy("year")
        .agg(count("*").alias("observations"))
        .orderBy("year")
        .collect()
    )

    for row in year_stats:
        print(f"{row['year']}: {row['observations']:,}")

    print("\n" + "=" * 60)
    print("АНАЛИЗ ЗАВЕРШЁН УСПЕШНО")
    print("=" * 60)

    print(f"Источник данных: {HDFS_INPUT}")
    print(f"Обработано наблюдений: {total_rows:,}")


finally:
    spark.stop()
