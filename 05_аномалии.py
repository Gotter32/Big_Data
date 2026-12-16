
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    avg, col, count, desc, month,
    round as spark_round, sum as spark_sum, when, year,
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
    "climate/analysis/anomalies"
)

THRESHOLD = 5.0


# ============================================================
# СОЗДАНИЕ SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("ClimateAnomalyAnalysis")
    .master("local[*]")
    .config("spark.sql.autoBroadcastJoinThreshold", "-1")
    .config("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


try:
    print("=" * 60)
    print("АНАЛИЗ ТЕМПЕРАТУРНЫХ АНОМАЛИЙ")
    print("=" * 60)

    print("\nЧтение подготовленных данных из HDFS...")

    df = spark.read.parquet(HDFS_INPUT)

    print(f"Источник: {HDFS_INPUT}")

    excluded_count = df.filter(
        col("quality_status") == "excluded"
    ).count()

    temperature = (
        df.filter(
            (col("quality_status") == "valid")
            & col("avg_temp_c").isNotNull()
        )
        .withColumn("year", year("date"))
        .withColumn("month", month("date"))
    )

    print(f"\nИсключено записей из анализа: {excluded_count}")

    print("\n1. РАСЧЁТ ТЕМПЕРАТУРНОЙ НОРМЫ")

    baseline = (
        temperature
        .filter(
            (col("year") >= 2013) &
            (col("year") <= 2022)
        )
        .groupBy("station_id", "month")
        .agg(avg("avg_temp_c").alias("normal_temp"))
    )

    anomalies = (
        temperature
        .join(baseline, ["station_id", "month"], "inner")
        .withColumn(
            "anomaly",
            col("avg_temp_c") - col("normal_temp")
        )
        .withColumn(
            "anomaly_type",
            when(col("anomaly") >= THRESHOLD, "hot")
            .when(col("anomaly") <= -THRESHOLD, "cold")
            .otherwise("normal")
        )
    )

    print(
        "Норма рассчитана для каждой станции "
        "и календарного месяца."
    )

    print("\n2. КОЛИЧЕСТВО АНОМАЛИЙ ПО ГОДАМ")

    annual = (
        anomalies
        .groupBy("year")
        .agg(
            count("*").alias("observations"),
            spark_sum(
                when(col("anomaly_type") == "hot", 1).otherwise(0)
            ).alias("hot_days"),
            spark_sum(
                when(col("anomaly_type") == "cold", 1).otherwise(0)
            ).alias("cold_days"),
            spark_round(
                avg("anomaly"), 2
            ).alias("avg_anomaly"),
        )
        .withColumn(
            "anomaly_days",
            col("hot_days") + col("cold_days")
        )
        .orderBy("year")
    )

    for row in annual.collect():
        print(
            f"{row['year']}: жарких {row['hot_days']:,}, "
            f"холодных {row['cold_days']:,}, "
            f"всего {row['anomaly_days']:,}, "
            f"среднее отклонение {row['avg_anomaly']} °C"
        )

    print("\n3. АНОМАЛИИ ПО СТРАНАМ")

    countries = (
        anomalies
        .filter(
            col("country_name").isNotNull()
            & (col("anomaly_type") != "normal")
        )
        .groupBy("country_name")
        .agg(
            count("*").alias("anomaly_days"),
            spark_sum(
                when(col("anomaly_type") == "hot", 1).otherwise(0)
            ).alias("hot_days"),
            spark_sum(
                when(col("anomaly_type") == "cold", 1).otherwise(0)
            ).alias("cold_days"),
        )
        .orderBy(desc("anomaly_days"))
    )

    for row in countries.limit(10).collect():
        print(
            f"{row['country_name']}: "
            f"всего {row['anomaly_days']:,}, "
            f"жарких {row['hot_days']:,}, "
            f"холодных {row['cold_days']:,}"
        )

    print("\n4. САМЫЕ СИЛЬНЫЕ ЖАРКИЕ АНОМАЛИИ")

    hot = (
        anomalies
        .filter(col("anomaly_type") == "hot")
        .select(
            "date", "city_name", "country_name",
            "avg_temp_c", "normal_temp", "anomaly"
        )
        .orderBy(desc("anomaly"))
        .limit(10)
    )

    for row in hot.collect():
        print(
            f"{row['date']} | {row['city_name']} | "
            f"{row['country_name']} | "
            f"{row['avg_temp_c']} °C | "
            f"отклонение +{row['anomaly']:.2f} °C"
        )

    print("\n5. САМЫЕ СИЛЬНЫЕ ХОЛОДНЫЕ АНОМАЛИИ")

    cold = (
        anomalies
        .filter(col("anomaly_type") == "cold")
        .select(
            "date", "city_name", "country_name",
            "avg_temp_c", "normal_temp", "anomaly"
        )
        .orderBy(col("anomaly"))
        .limit(10)
    )

    for row in cold.collect():
        print(
            f"{row['date']} | {row['city_name']} | "
            f"{row['country_name']} | "
            f"{row['avg_temp_c']} °C | "
            f"отклонение {row['anomaly']:.2f} °C"
        )

    print("\n6. СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В HDFS")

    annual_output = f"{HDFS_OUTPUT}/annual_anomalies"
    countries_output = f"{HDFS_OUTPUT}/country_anomalies"
    hot_output = f"{HDFS_OUTPUT}/strongest_hot"
    cold_output = f"{HDFS_OUTPUT}/strongest_cold"
    all_output = f"{HDFS_OUTPUT}/all_anomalies"

    annual.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(annual_output)

    countries.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(countries_output)

    hot.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(hot_output)

    cold.coalesce(1).write.mode("overwrite").option(
        "header", "true"
    ).csv(cold_output)

    anomalies.filter(
        col("anomaly_type") != "normal"
    ).write.mode("overwrite").parquet(
        all_output
    )

    print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ УСПЕШНО")
    print(f"Годовые аномалии: {annual_output}")
    print(f"Аномалии по странам: {countries_output}")
    print(f"Сильнейшие жаркие аномалии: {hot_output}")
    print(f"Сильнейшие холодные аномалии: {cold_output}")
    print(f"Все аномальные наблюдения: {all_output}")

    print("\n" + "=" * 60)
    print("АНАЛИЗ АНОМАЛИЙ ЗАВЕРШЁН УСПЕШНО")
    print("=" * 60)


finally:
    spark.stop()
