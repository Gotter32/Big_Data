
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    sum as spark_sum,
    when,
    round as spark_round,
    greatest,
)


HDFS_INPUT = (
    "hdfs://namenode:8020/climate/processed/"
    "climate_2013_2023.parquet"
)

HDFS_OUTPUT = (
    "hdfs://namenode:8020/climate/analysis/consistency"
)


spark = (
    SparkSession.builder
    .appName("ClimateConsistencyCheck")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 60)
print("ПРОВЕРКА СОГЛАСОВАННОСТИ ТЕМПЕРАТУР")
print("=" * 60)

print("\nЧтение подготовленных данных из HDFS...")
print(f"Источник: {HDFS_INPUT}")

df = spark.read.parquet(HDFS_INPUT)

valid = df.filter(col("quality_status") == "valid")

has_all = (
    col("avg_temp_c").isNotNull()
    & col("min_temp_c").isNotNull()
    & col("max_temp_c").isNotNull()
)

has_minmax = (
    col("min_temp_c").isNotNull()
    & col("max_temp_c").isNotNull()
)

below_min = has_all & (col("avg_temp_c") < col("min_temp_c"))
above_max = has_all & (col("avg_temp_c") > col("max_temp_c"))
min_above_max = has_minmax & (col("min_temp_c") > col("max_temp_c"))

violation = below_min | above_max | min_above_max

checked = (
    valid
    .withColumn("below_min", below_min)
    .withColumn("above_max", above_max)
    .withColumn("min_above_max", min_above_max)
    .withColumn("violation", violation)
    .withColumn(
        "avg_deviation",
        when(below_min, col("min_temp_c") - col("avg_temp_c"))
        .when(above_max, col("avg_temp_c") - col("max_temp_c"))
    )
    .withColumn(
        "minmax_deviation",
        when(
            min_above_max,
            col("min_temp_c") - col("max_temp_c")
        )
    )
)

inconsistent = checked.filter(col("violation"))

total = valid.count()
inconsistent_count = inconsistent.count()

# 1. Общая статистика

print("\n1. ОБЩАЯ СТАТИСТИКА")

checked.agg(
    count(when(has_all, 1)).alias("complete_records"),
    count(when(below_min, 1)).alias("avg_below_min"),
    count(when(above_max, 1)).alias("avg_above_max"),
    count(when(min_above_max, 1)).alias("min_above_max"),
).show(10, truncate=False)

print(f"Всего допустимых записей: {total:,}")
print(f"Записей с нарушениями: {inconsistent_count:,}")
print(
    f"Доля нарушений: "
    f"{inconsistent_count / total * 100:.4f}%"
)

# 2. Распределение по странам

country = (
    checked.groupBy("country_name")
    .agg(
        count("*").alias("total_records"),
        count(when(has_all, 1)).alias("complete_records"),
        count(when(has_minmax, 1)).alias("minmax_records"),
        spark_sum(
            when(below_min, 1).otherwise(0)
        ).alias("avg_below_min"),
        spark_sum(
            when(above_max, 1).otherwise(0)
        ).alias("avg_above_max"),
        spark_sum(
            when(min_above_max, 1).otherwise(0)
        ).alias("min_above_max"),
        spark_sum(
            when(violation, 1).otherwise(0)
        ).alias("all_violations"),
    )
    .withColumn(
        "avg_violation_pct",
        spark_round(
            (col("avg_below_min") + col("avg_above_max"))
            / col("complete_records") * 100,
            4
        )
    )
    .withColumn(
        "minmax_violation_pct",
        spark_round(
            col("min_above_max")
            / col("minmax_records") * 100,
            4
        )
    )
    .orderBy(col("all_violations").desc())
)

print("\n2. СТРАНЫ С НАИБОЛЬШИМ ЧИСЛОМ НАРУШЕНИЙ")
country.show(10, truncate=False)

# 3. Повторяющиеся нарушения на станциях

stations = (
    inconsistent.groupBy(
        "station_id",
        "city_name",
        "country_name"
    )
    .agg(
        count("*").alias("violation_records"),
        spark_sum(
            when(col("below_min"), 1).otherwise(0)
        ).alias("avg_below_min"),
        spark_sum(
            when(col("above_max"), 1).otherwise(0)
        ).alias("avg_above_max"),
        spark_sum(
            when(col("min_above_max"), 1).otherwise(0)
        ).alias("min_above_max"),
        spark_round(
            spark_sum(
                greatest(
                    col("avg_deviation"),
                    col("minmax_deviation")
                )
            ) / count("*"),
            2
        ).alias("avg_deviation_c"),
    )
    .orderBy(col("violation_records").desc())
)

print("\n3. СТАНЦИИ С ПОВТОРЯЮЩИМИСЯ НАРУШЕНИЯМИ")
stations.show(10, truncate=False)

print(
    "Количество станций с нарушениями: "
    f"{stations.count():,}"
)

# 4. Примеры отдельных нарушений

examples = (
    inconsistent.select(
        "station_id",
        "city_name",
        "country_name",
        "date",
        "avg_temp_c",
        "min_temp_c",
        "max_temp_c",
        "below_min",
        "above_max",
        "min_above_max",
        "avg_deviation",
        "minmax_deviation",
    )
    .orderBy(
        greatest(
            col("avg_deviation"),
            col("minmax_deviation")
        ).desc_nulls_last()
    )
)

print("\n4. НАИБОЛЕЕ ЗНАЧИТЕЛЬНЫЕ РАСХОЖДЕНИЯ")
examples.show(10, truncate=False)

# 5. Сохранение результатов в HDFS

country.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/by_country")

stations.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/by_station")

examples.coalesce(1).write.mode("overwrite").option(
    "header", "true"
).csv(f"{HDFS_OUTPUT}/records")

print("\n5. РЕЗУЛЬТАТЫ СОХРАНЕНЫ")
print(f"Страны: {HDFS_OUTPUT}/by_country")
print(f"Станции: {HDFS_OUTPUT}/by_station")
print(f"Записи: {HDFS_OUTPUT}/records")

print("\n" + "=" * 60)
print("ПРОВЕРКА ЗАВЕРШЕНА УСПЕШНО")
print("=" * 60)

spark.stop()
