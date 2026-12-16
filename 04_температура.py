
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg, col, countDistinct, desc, month,
    year, round as spark_round,
)


# ============================================================
# ПУТИ И НАСТРОЙКИ
# ============================================================

HDFS_INPUT = (
    "hdfs://namenode:8020/"
    "climate/processed/climate_2013_2023.parquet"
)

HDFS_OUTPUT = (
    "hdfs://namenode:8020/"
    "climate/analysis/temperature"
)


# ============================================================
# СОЗДАНИЕ SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("ClimateTemperatureAnalysis")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


try:
    print("=" * 60)
    print("АНАЛИЗ ТЕМПЕРАТУРЫ")
    print("=" * 60)

    print("\nЧтение подготовленных данных из HDFS...")

    df = spark.read.parquet(HDFS_INPUT)

    print(f"Источник: {HDFS_INPUT}")

    excluded_count = df.filter(
        col("quality_status") == "excluded"
    ).count()

    temperature = df.filter(
        (col("quality_status") == "valid") &
        col("avg_temp_c").isNotNull()
    )

    print(f"\nИсключено записей из анализа: {excluded_count}")

    print("\n1. СРЕДНЕГОДОВАЯ ТЕМПЕРАТУРА")

    station_year = (
        temperature
        .withColumn("year", year("date"))
        .groupBy("station_id", "year")
        .agg(avg("avg_temp_c").alias("station_avg_temp"))
    )

    annual = (
        station_year
        .groupBy("year")
        .agg(
            spark_round(
                avg("station_avg_temp"), 2
            ).alias("avg_temp_c"),
            countDistinct("station_id").alias("stations"),
        )
        .orderBy("year")
    )

    for row in annual.collect():
        print(
            f"{row['year']}: {row['avg_temp_c']} °C, "
            f"станций: {row['stations']}"
        )

    print("\n2. СРЕДНЕМЕСЯЧНАЯ ТЕМПЕРАТУРА")

    station_month = (
        temperature
        .withColumn("year", year("date"))
        .withColumn("month", month("date"))
        .groupBy("station_id", "year", "month")
        .agg(avg("avg_temp_c").alias("station_avg_temp"))
    )

    monthly = (
        station_month
        .groupBy("month")
        .agg(
            spark_round(
                avg("station_avg_temp"), 2
            ).alias("avg_temp_c"),
            countDistinct("station_id").alias("stations"),
        )
        .orderBy("month")
    )

    for row in monthly.collect():
        print(
            f"Месяц {row['month']:02d}: "
            f"{row['avg_temp_c']} °C, "
            f"станций: {row['stations']}"
        )

    print("\n3. ТЕМПЕРАТУРНЫЕ АНОМАЛИИ")

    baseline = (
        station_month
        .filter(
            (col("year") >= 2013) &
            (col("year") <= 2022)
        )
        .groupBy("station_id", "month")
        .agg(avg("station_avg_temp").alias("normal_temp"))
    )

    anomalies = (
        station_month
        .join(baseline, ["station_id", "month"], "inner")
        .withColumn(
            "anomaly",
            col("station_avg_temp") - col("normal_temp")
        )
    )

    annual_anomalies = (
        anomalies
        .groupBy("year")
        .agg(
            spark_round(
                avg("anomaly"), 2
            ).alias("avg_anomaly"),
            spark_round(
                avg("station_avg_temp"), 2
            ).alias("avg_temp"),
            countDistinct("station_id").alias("stations"),
        )
        .orderBy("year")
    )

    for row in annual_anomalies.collect():
        print(
            f"{row['year']}: "
            f"отклонение {row['avg_anomaly']} °C, "
            f"средняя температура {row['avg_temp']} °C, "
            f"станций: {row['stations']}"
        )

    print("\n4. НАИБОЛЕЕ ВЫСОКИЕ ТЕМПЕРАТУРЫ")

    hot_days = (
        temperature
        .select(
            "date",
            "city_name",
            "country_name",
            "station_id",
            "avg_temp_c"
        )
        .orderBy(desc("avg_temp_c"))
        .limit(10)
        .collect()
    )

    for row in hot_days:
        print(
            f"{row['date']} | {row['city_name']} | "
            f"{row['country_name']} | {row['avg_temp_c']} °C"
        )

    print("\n5. НАИБОЛЕЕ НИЗКИЕ ТЕМПЕРАТУРЫ")

    cold_days = (
        temperature
        .select(
            "date",
            "city_name",
            "country_name",
            "station_id",
            "avg_temp_c"
        )
        .orderBy(col("avg_temp_c"))
        .limit(10)
        .collect()
    )

    for row in cold_days:
        print(
            f"{row['date']} | {row['city_name']} | "
            f"{row['country_name']} | {row['avg_temp_c']} °C"
        )

    print("\nСОХРАНЕНИЕ РЕЗУЛЬТАТОВ В HDFS")

    annual_output = f"{HDFS_OUTPUT}/annual_temperature"
    monthly_output = f"{HDFS_OUTPUT}/monthly_temperature"
    anomalies_output = f"{HDFS_OUTPUT}/temperature_anomalies"

    annual.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(annual_output)

    monthly.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(monthly_output)

    annual_anomalies.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(anomalies_output)

    print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ УСПЕШНО")
    print(f"Среднегодовая температура: {annual_output}")
    print(f"Среднемесячная температура: {monthly_output}")
    print(f"Температурные аномалии: {anomalies_output}")

    print("\n" + "=" * 60)
    print("АНАЛИЗ ТЕМПЕРАТУРЫ ЗАВЕРШЁН УСПЕШНО")
    print("=" * 60)


finally:
    spark.stop()
