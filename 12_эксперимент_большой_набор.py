
import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path


# ==================================================
# НАСТРОЙКИ
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "climate_2013_2023.parquet"
)

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "large_dataset_experiment"
)

SCALABILITY_DIR = RESULTS_DIR / "scalability_experiment"

DOCKER_CONTAINER = "climate-spark-runner"

DOCKER_SCRIPT = "/workspace/12_эксперимент_большой_набор.py"

DOCKER_DATA_FILE = (
    "file:///workspace/data/processed/"
    "climate_2013_2023.parquet"
)

COLUMNS = [
    "date",
    "avg_temp_c",
    "country_name",
    "station_id",
]

REPEATS = 3

PARALLELISM_LEVELS = [1, 2, 4]

# Одинаковое количество shuffle-партиций
# для всех трёх режимов.
SHUFFLE_PARTITIONS = 200

# Результаты предыдущего эксперимента.
PANDAS_BASELINE = RESULTS_DIR / "pandas_results.json"
SPARK_BASELINE = RESULTS_DIR / "spark_results.json"


# ==================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==================================================

def clean_value(value):
    """Преобразование значений в совместимый с JSON формат."""

    if value is None:
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and not math.isfinite(value):
        return None

    return value


def records_to_json(data):
    """Преобразование Pandas DataFrame в список словарей."""

    records = []

    for record in data.to_dict(orient="records"):
        records.append({
            key: clean_value(value)
            for key, value in record.items()
        })

    return records


def save_json(data, path):
    """Сохранение JSON."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_operation_key(operation):
    return {
        "by_year": "year",
        "by_country": "country_name",
        "by_station": "station_id",
    }[operation]


# ==================================================
# АНАЛИТИЧЕСКИЕ ОПЕРАЦИИ PANDAS
# ==================================================

def pandas_by_year(df):

    data = df.dropna(subset=["year"])

    result = (
        data.groupby("year", observed=True)
        .agg(
            records_count=("avg_temp_c", "size"),
            average_temperature=("avg_temp_c", "mean"),
            minimum_temperature=("avg_temp_c", "min"),
            maximum_temperature=("avg_temp_c", "max"),
        )
        .reset_index()
        .sort_values("year")
    )

    result["year"] = result["year"].astype(int)

    return result


def pandas_by_country(df):

    data = df.dropna(subset=["country_name"])

    result = (
        data.groupby("country_name", observed=True)
        .agg(
            records_count=("avg_temp_c", "size"),
            average_temperature=("avg_temp_c", "mean"),
            minimum_temperature=("avg_temp_c", "min"),
            maximum_temperature=("avg_temp_c", "max"),
            stations_count=("station_id", "nunique"),
        )
        .reset_index()
        .sort_values("country_name")
    )

    return result


def pandas_by_station(df):

    data = df.dropna(subset=["station_id"])

    result = (
        df.dropna(subset=["station_id"])
        .groupby("station_id", observed=True)
        .agg(
            records_count=("avg_temp_c", "size"),
            average_temperature=("avg_temp_c", "mean"),
            minimum_temperature=("avg_temp_c", "min"),
            maximum_temperature=("avg_temp_c", "max"),
        )
        .reset_index()
        .sort_values("station_id")
    )

    return result


# ==================================================
# АНАЛИТИЧЕСКИЕ ОПЕРАЦИИ SPARK
# ==================================================

def spark_by_year(df, F):

    return (
        df.filter(F.col("year").isNotNull())
        .groupBy("year")
        .agg(
            F.count("*").alias("records_count"),
            F.avg("avg_temp_c").alias("average_temperature"),
            F.min("avg_temp_c").alias("minimum_temperature"),
            F.max("avg_temp_c").alias("maximum_temperature"),
        )
        .orderBy("year")
        .collect()
    )


def spark_by_country(df, F):

    return (
        df.filter(F.col("country_name").isNotNull())
        .groupBy("country_name")
        .agg(
            F.count("*").alias("records_count"),
            F.avg("avg_temp_c").alias("average_temperature"),
            F.min("avg_temp_c").alias("minimum_temperature"),
            F.max("avg_temp_c").alias("maximum_temperature"),
            F.countDistinct("station_id").alias("stations_count"),
        )
        .orderBy("country_name")
        .collect()
    )


def spark_by_station(df, F):

    return (
        df.filter(F.col("station_id").isNotNull())
        .groupBy("station_id")
        .agg(
            F.count("*").alias("records_count"),
            F.avg("avg_temp_c").alias("average_temperature"),
            F.min("avg_temp_c").alias("minimum_temperature"),
            F.max("avg_temp_c").alias("maximum_temperature"),
        )
        .orderBy("station_id")
        .collect()
    )


SPARK_OPERATIONS = {
    "by_year": spark_by_year,
    "by_country": spark_by_country,
    "by_station": spark_by_station,
}


PANDAS_OPERATIONS = {
    "by_year": pandas_by_year,
    "by_country": pandas_by_country,
    "by_station": pandas_by_station,
}


# ==================================================
# ЗАПУСК ОТДЕЛЬНОЙ ОПЕРАЦИИ SPARK
# ==================================================

def execute_spark_operation(df, F, operation_name):

    operation = SPARK_OPERATIONS[operation_name]

    result = operation(df, F)

    return [
        {
            key: clean_value(value)
            for key, value in record.asDict().items()
        }
        for record in result
    ]


# ==================================================
# SPARK WORKER
# ВЫПОЛНЯЕТСЯ В DOCKER
# ==================================================

def run_spark_worker(output_file, parallelism):

    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    master = f"local[{parallelism}]"

    print("\n" + "=" * 65)
    print(f"ЭКСПЕРИМЕНТ APACHE SPARK: {master}")
    print("=" * 65)

    start_total = time.perf_counter()

    start_session = time.perf_counter()

    spark = (
        SparkSession.builder
        .appName(f"NOAA-Scalability-local-{parallelism}")
        .master(master)
        .config("spark.ui.enabled", "false")
        .config(
            "spark.sql.shuffle.partitions",
            str(SHUFFLE_PARTITIONS)
        )
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    session_time = time.perf_counter() - start_session

    df = None

    try:

        # ------------------------------------------
        # ЧТЕНИЕ И КЭШИРОВАНИЕ
        # ------------------------------------------

        start_read = time.perf_counter()

        df = (
            spark.read
            .parquet(DOCKER_DATA_FILE)
            .select(*COLUMNS)
            .withColumn(
                "date",
                F.to_date("date")
            )
            .withColumn(
                "year",
                F.year("date")
            )
            .cache()
        )

        records_count = df.count()

        read_time = time.perf_counter() - start_read

        input_partitions = df.rdd.getNumPartitions()

        print(f"\nРежим: {master}")
        print(f"Записей: {records_count:,}")
        print(f"Партиций исходного DataFrame: {input_partitions}")
        print(f"Shuffle partitions: {SHUFFLE_PARTITIONS}")
        print(f"Создание SparkSession: {session_time:.4f} сек.")
        print(f"Чтение и кэширование: {read_time:.4f} сек.")

        # ------------------------------------------
        # ИЗМЕРЕНИЕ ОТДЕЛЬНЫХ ОПЕРАЦИЙ
        # ------------------------------------------

        operations_results = {}
        timings = {}

        for name, operation in SPARK_OPERATIONS.items():

            print(f"\nОперация: {name}")

            # Прогрев только нужной операции.
            execute_spark_operation(df, F, name)

            times = []
            result = None

            for iteration in range(REPEATS):

                start = time.perf_counter()

                result = execute_spark_operation(
                    df,
                    F,
                    name
                )

                elapsed = time.perf_counter() - start

                times.append(elapsed)

                print(
                    f"  Повтор {iteration + 1}/{REPEATS}: "
                    f"{elapsed:.4f} сек."
                )

            operations_results[name] = result

            timings[name] = {
                "average_seconds": sum(times) / len(times),
                "min_seconds": min(times),
                "max_seconds": max(times),
                "repeats": REPEATS,
                "result_groups": len(result),
                "individual_times_seconds": times,
            }

        analysis_time = sum(
            item["average_seconds"]
            for item in timings.values()
        )

        total_time = time.perf_counter() - start_total

        summary = {
            "system": "Apache Spark",
            "spark_version": spark.version,
            "master": master,
            "parallelism": parallelism,
            "records_count": records_count,
            "input_partitions": input_partitions,
            "shuffle_partitions": SHUFFLE_PARTITIONS,
            "session_start_seconds": session_time,
            "read_time_seconds": read_time,
            "analysis_time_seconds": analysis_time,
            "total_time_seconds": total_time,
            "operations": timings,
        }

        save_json(
            {
                "summary": summary,
                "results": operations_results,
            },
            output_file
        )

        print("\nРезультаты Spark сохранены.")
        print(f"Файл: {output_file}")

    finally:

        if df is not None:
            df.unpersist()

        spark.stop()


# ==================================================
# СРАВНЕНИЕ РЕЗУЛЬТАТОВ
# ==================================================

def compare_results(reference_data, test_data):

    comparisons = {}

    for operation in SPARK_OPERATIONS:

        reference_rows = reference_data["results"][operation]
        test_rows = test_data["results"][operation]

        key = get_operation_key(operation)

        reference_map = {
            row[key]: row
            for row in reference_rows
        }

        test_map = {
            row[key]: row
            for row in test_rows
        }

        same_keys = set(reference_map) == set(test_map)

        differences = []

        if same_keys:

            for group_key in reference_map:

                reference_row = reference_map[group_key]
                test_row = test_map[group_key]

                for column in reference_row:

                    first = reference_row[column]
                    second = test_row.get(column)

                    if first is None and second is None:
                        continue

                    if first is None or second is None:

                        differences.append(
                            f"{group_key}: {column}"
                        )

                        continue

                    if isinstance(first, (int, float)) and isinstance(
                        second, (int, float)
                    ):

                        if not math.isclose(
                            float(first),
                            float(second),
                            rel_tol=1e-6,
                            abs_tol=1e-5
                        ):

                            differences.append(
                                f"{group_key}: {column}"
                            )

                    elif first != second:

                        differences.append(
                            f"{group_key}: {column}"
                        )

        comparisons[operation] = {
            "reference_groups": len(reference_rows),
            "test_groups": len(test_rows),
            "same_groups": same_keys,
            "differences_count": len(differences),
            "differences_examples": differences[:10],
            "results_match": same_keys and not differences,
        }

    return comparisons


# ==================================================
# СОХРАНЕНИЕ CSV
# ==================================================

def save_csv(rows, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ==================================================
# РАСЧЁТ УСКОРЕНИЯ И ЭФФЕКТИВНОСТИ
# ==================================================

def calculate_scalability(results):

    if 1 not in results:
        return []

    baseline = results[1]["summary"]

    baseline_analysis = baseline["analysis_time_seconds"]

    rows = []

    for parallelism in PARALLELISM_LEVELS:

        if parallelism not in results:
            continue

        summary = results[parallelism]["summary"]

        current_analysis = summary["analysis_time_seconds"]

        speedup = (
            baseline_analysis / current_analysis
            if current_analysis > 0
            else None
        )

        efficiency = (
            speedup / parallelism * 100
            if speedup is not None
            else None
        )

        row = {
            "master": summary["master"],
            "parallelism": parallelism,
            "records_count": summary["records_count"],
            "input_partitions": summary["input_partitions"],
            "shuffle_partitions": summary["shuffle_partitions"],
            "session_start_seconds": summary["session_start_seconds"],
            "read_time_seconds": summary["read_time_seconds"],
            "analysis_time_seconds": current_analysis,
            "total_time_seconds": summary["total_time_seconds"],
            "speedup": speedup,
            "efficiency_percent": efficiency,
        }

        for operation, timing in summary["operations"].items():

            row[f"{operation}_seconds"] = (
                timing["average_seconds"]
            )

        rows.append(row)

    return rows


# ==================================================
# ОСНОВНОЙ ЭКСПЕРИМЕНТ МАСШТАБИРУЕМОСТИ
# ==================================================

def run_scalability_experiment():

    print("\n" + "=" * 70)
    print("ИССЛЕДОВАНИЕ МАСШТАБИРУЕМОСТИ APACHE SPARK")
    print("Полный набор NOAA: 4,5 млн наблюдений")
    print("=" * 70)

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Не найден исходный файл: {DATA_FILE}"
        )

    if not PANDAS_BASELINE.exists():

        raise FileNotFoundError(
            "Не найден предыдущий результат Pandas:\n"
            f"{PANDAS_BASELINE}\n"
            "Сначала необходимо сохранить baseline предыдущего "
            "эксперимента."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    SCALABILITY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"\nИсходный файл: {DATA_FILE}")
    print(f"Результаты: {SCALABILITY_DIR}")

    # ----------------------------------------------
    # ЗАГРУЗКА PANDAS BASELINE
    # ----------------------------------------------

    pandas_data = load_json(PANDAS_BASELINE)

    print("\nПредыдущий Pandas baseline найден.")

    print(
        "Количество записей: "
        f"{pandas_data['summary']['records_count']:,}"
    )

    # ----------------------------------------------
    # ПРОВЕРКА DOCKER
    # ----------------------------------------------

    check = subprocess.run(
        [
            "docker",
            "exec",
            DOCKER_CONTAINER,
            "test",
            "-f",
            DOCKER_SCRIPT
        ],
        capture_output=True,
        text=True
    )

    if check.returncode != 0:

        raise RuntimeError(
            "Docker не видит экспериментальный скрипт "
            "по пути /workspace."
        )

    all_results = {}

    # ----------------------------------------------
    # ЗАПУСК local[1], local[2], local[4]
    # ----------------------------------------------

    for parallelism in PARALLELISM_LEVELS:

        master = f"local[{parallelism}]"

        print("\n" + "=" * 70)
        print(f"ЗАПУСК ЭКСПЕРИМЕНТА {master}")
        print("=" * 70)

        experiment_dir = (
            SCALABILITY_DIR
            / f"local_{parallelism}"
        )

        experiment_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            experiment_dir
            / "spark_results.json"
        )

        docker_output = (
            f"/workspace/results/large_dataset_experiment/"
            f"scalability_experiment/local_{parallelism}/"
            f"spark_results.json"
        )

        command = [
            "docker",
            "exec",
            DOCKER_CONTAINER,
            "/opt/spark/bin/spark-submit",
            DOCKER_SCRIPT,
            "--spark-worker",
            "--parallelism",
            str(parallelism),
            "--output",
            docker_output,
        ]

        start_docker = time.perf_counter()

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
        )

        docker_total_time = (
            time.perf_counter() - start_docker
        )

        if process.returncode != 0:

            print("\nВывод Spark:")
            print(process.stdout[-5000:])

            print("\nОшибки Spark:")
            print(process.stderr[-8000:])

            raise RuntimeError(
                f"Эксперимент {master} завершился с ошибкой."
            )

        print(process.stdout[-5000:])

        if not output_file.exists():

            raise FileNotFoundError(
                f"Spark не создал результат {master}: "
                f"{output_file}"
            )

        spark_data = load_json(output_file)

        spark_data["summary"][
            "docker_process_total_seconds"
        ] = docker_total_time

        save_json(
            spark_data,
            output_file
        )

        all_results[parallelism] = spark_data

        # ------------------------------------------
        # СРАВНЕНИЕ С PANDAS BASELINE
        # ------------------------------------------

        comparisons = compare_results(
            pandas_data,
            spark_data
        )

        save_json(
            comparisons,
            experiment_dir / "pandas_comparison.json"
        )

        print(f"\nПроверка результатов {master}:")

        for operation, result in comparisons.items():

            status = (
                "СОВПАДАЮТ"
                if result["results_match"]
                else "ЕСТЬ РАСХОЖДЕНИЯ"
            )

            print(
                f"{operation}: {status}; "
                f"Pandas: {result['reference_groups']}; "
                f"Spark: {result['test_groups']}; "
                f"расхождений: {result['differences_count']}"
            )

    # ----------------------------------------------
    # РАСЧЁТ МАСШТАБИРУЕМОСТИ
    # ----------------------------------------------

    scalability_rows = calculate_scalability(
        all_results
    )

    save_csv(
        scalability_rows,
        SCALABILITY_DIR / "scalability_comparison.csv"
    )

    save_json(
        {
            "experiment": "Apache Spark scalability",
            "dataset": str(DATA_FILE),
            "parallelism_levels": PARALLELISM_LEVELS,
            "repeats": REPEATS,
            "shuffle_partitions": SHUFFLE_PARTITIONS,
            "results": scalability_rows,
        },
        SCALABILITY_DIR / "scalability_comparison.json"
    )

    # ----------------------------------------------
    # ОБЩАЯ СВОДКА
    # ----------------------------------------------

    print("\n" + "=" * 70)
    print("ИТОГИ ЭКСПЕРИМЕНТА МАСШТАБИРУЕМОСТИ")
    print("=" * 70)

    for row in scalability_rows:

        print(f"\n{row['master']}")

        print(
            f"Время чтения: "
            f"{row['read_time_seconds']:.4f} сек."
        )

        print(
            f"Время аналитики: "
            f"{row['analysis_time_seconds']:.4f} сек."
        )

        print(
            f"Полное время: "
            f"{row['total_time_seconds']:.4f} сек."
        )

        if row["speedup"] is not None:

            print(
                f"Ускорение: "
                f"{row['speedup']:.4f}x"
            )

            print(
                f"Эффективность: "
                f"{row['efficiency_percent']:.2f}%"
            )

        for operation in SPARK_OPERATIONS:

            print(
                f"{operation}: "
                f"{row[f'{operation}_seconds']:.4f} сек."
            )

    # ----------------------------------------------
    # СОХРАНЕНИЕ ПОЛНЫХ РЕЗУЛЬТАТОВ
    # ----------------------------------------------

    save_json(
        {
            "parallelism_results": {
                str(key): value
                for key, value in all_results.items()
            },
            "scalability": scalability_rows,
        },
        SCALABILITY_DIR / "full_experiment_results.json"
    )

    print("\n" + "=" * 70)
    print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
    print("=" * 70)

    print(f"\nРезультаты: {SCALABILITY_DIR}")


# ==================================================
# ТОЧКА ВХОДА
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--spark-worker",
        action="store_true"
    )

    parser.add_argument(
        "--parallelism",
        type=int,
        choices=[1, 2, 4],
        default=1
    )

    parser.add_argument(
        "--output"
    )

    args = parser.parse_args()

    if args.spark_worker:

        if not args.output:
            parser.error(
                "Не указан путь для результатов Spark."
            )

        run_spark_worker(
            args.output,
            args.parallelism
        )

    else:

        run_scalability_experiment()
