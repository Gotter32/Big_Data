
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==================================================
# 1. ПУТИ ПРОЕКТА
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

# Результаты трёх прежних экспериментов
OLD_RESULTS_DIR = (
    PROJECT_DIR.parent
    / "Big Data (готовый первый вариант)"
    / "results"
)

# Результаты полного набора NOAA — 4,5 млн наблюдений
LARGE_RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "large_dataset_experiment"
)

LARGE_COMPARISON_DIR = LARGE_RESULTS_DIR / "comparison"


DATASETS = {
    "dataset_01": "Январь 2024",
    "dataset_02": "Весь 2024 год",
    "dataset_03": "2022–2024 годы",
    "dataset_large": "Полный набор NOAA — 4,5 млн наблюдений",
}


# ==================================================
# 2. НАСТРОЙКИ STREAMLIT
# ==================================================

st.set_page_config(
    page_title="Эксперимент Python и Spark",
    page_icon="📊",
    layout="wide"
)

st.title("Эксперимент: Python/Pandas и Apache Spark")

st.markdown(
    """
    Сравнение производительности обработки метеорологических данных
    на наборах различного объёма: от нескольких тысяч до 4,5 млн наблюдений.
    """
)


# ==================================================
# 3. ЗАГРУЗКА ФАЙЛОВ
# ==================================================

@st.cache_data
def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def find_value(data, key):
    """Ищет значение по имени ключа во вложенном JSON."""

    if isinstance(data, dict):
        if key in data:
            return data[key]

        for value in data.values():
            result = find_value(value, key)

            if result is not None:
                return result

    elif isinstance(data, list):
        for item in data:
            result = find_value(item, key)

            if result is not None:
                return result

    return None


def get_metric(data, key, default=None):
    value = find_value(data, key)

    if value is None:
        return default

    try:
        return float(value)
    except (ValueError, TypeError):
        return default


# ==================================================
# 4. ЗАГРУЗКА ПРЕЖНИХ НАБОРОВ
# ==================================================

def load_dataset(dataset_name):

    folder = OLD_RESULTS_DIR / dataset_name

    python_file = folder / "analytics" / "summary_python.json"
    spark_file = folder / "analytics" / "summary_spark.json"
    benchmark_file = folder / "experiments" / "spark_benchmark_results.csv"

    for file_path in [
        python_file,
        spark_file,
        benchmark_file
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Не найден файл: {file_path}"
            )

    python_data = load_json(python_file)
    spark_data = load_json(spark_file)
    benchmark_data = load_csv(benchmark_file)

    return python_data, spark_data, benchmark_data


# ==================================================
# 5. ЗАГРУЗКА ПОЛНОГО НАБОРА NOAA
# ==================================================

def load_large_dataset():

    timing_file = (
        LARGE_COMPARISON_DIR
        / "timing_comparison.csv"
    )

    validation_file = (
        LARGE_COMPARISON_DIR
        / "results_comparison.json"
    )

    for file_path in [
        timing_file,
        validation_file
    ]:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Не найден файл: {file_path}"
            )

    timing_data = load_csv(timing_file)
    validation_data = load_json(validation_file)

    return timing_data, validation_data


# ==================================================
# 6. ВЫБОР НАБОРА ДАННЫХ
# ==================================================

selected_dataset = st.selectbox(
    "Выберите набор данных",
    options=list(DATASETS.keys()),
    format_func=lambda x: f"{x} — {DATASETS[x]}"
)


# ==================================================
# 7. ОТДЕЛЬНАЯ ВЕТКА ДЛЯ 4,5 МЛН НАБЛЮДЕНИЙ
# ==================================================

if selected_dataset == "dataset_large":

    try:
        timing_data, validation_data = load_large_dataset()

    except Exception as error:
        st.error(f"Ошибка загрузки результатов: {error}")
        st.stop()

    # --------------------------------------------------
    # Общая информация
    # --------------------------------------------------

    st.subheader("Характеристики набора данных")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Количество записей",
        "4 536 676"
    )

    col2.metric(
        "Количество станций",
        "1 227"
    )

    col3.metric(
        "Количество столбцов",
        "30"
    )

    col4.metric(
        "Период данных",
        "2013–2023"
    )

    st.caption(
        "Полный набор метеорологических наблюдений NOAA."
    )

    # --------------------------------------------------
    # Подготовка временных показателей
    # --------------------------------------------------

    required_columns = {
        "system",
        "read_time_seconds",
        "analysis_time_seconds",
        "total_time_seconds",
        "by_year_seconds",
        "by_country_seconds",
        "by_station_seconds"
    }

    if not required_columns.issubset(timing_data.columns):
        st.error(
            "В timing_comparison.csv отсутствуют необходимые столбцы."
        )
        st.stop()

    timing_data["system"] = (
        timing_data["system"]
        .astype(str)
        .str.strip()
    )

    numeric_columns = [
        "read_time_seconds",
        "analysis_time_seconds",
        "total_time_seconds",
        "by_year_seconds",
        "by_country_seconds",
        "by_station_seconds"
    ]

    for column in numeric_columns:
        timing_data[column] = pd.to_numeric(
            timing_data[column],
            errors="coerce"
        )

    pandas_row = timing_data[
        timing_data["system"].str.contains(
            "Python/Pandas",
            case=False,
            regex=False
        )
    ]

    spark_row = timing_data[
        timing_data["system"].str.contains(
            "Apache Spark",
            case=False,
            regex=False
        )
    ]

    if pandas_row.empty or spark_row.empty:
        st.error(
            "Не удалось найти строки Python/Pandas и Apache Spark."
        )
        st.stop()

    pandas_row = pandas_row.iloc[0]
    spark_row = spark_row.iloc[0]

    # --------------------------------------------------
    # Сравнение Pandas и Spark
    # --------------------------------------------------

    st.divider()
    st.header("1. Сравнение Python/Pandas и Apache Spark")

    timing_data_plot = pd.DataFrame({
        "Этап": [
            "Чтение данных",
            "Аналитика",
            "Полное выполнение",
            "Чтение данных",
            "Аналитика",
            "Полное выполнение"
        ],
        "Время, сек.": [
            pandas_row["read_time_seconds"],
            pandas_row["analysis_time_seconds"],
            pandas_row["total_time_seconds"],
            spark_row["read_time_seconds"],
            spark_row["analysis_time_seconds"],
            spark_row["total_time_seconds"]
        ],
        "Система": [
            "Python/Pandas",
            "Python/Pandas",
            "Python/Pandas",
            "Apache Spark",
            "Apache Spark",
            "Apache Spark"
        ]
    })

    fig = px.bar(
        timing_data_plot,
        x="Этап",
        y="Время, сек.",
        color="Система",
        barmode="group",
        text_auto=".3f",
        title="Время выполнения операций на 4,5 млн наблюдений"
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Время, секунды",
        legend_title="Система"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Карточки показателей
    # --------------------------------------------------

    st.subheader("Итоговое время выполнения")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Python/Pandas",
        f'{pandas_row["total_time_seconds"]:.3f} сек.'
    )

    col2.metric(
        "Apache Spark",
        f'{spark_row["total_time_seconds"]:.3f} сек.'
    )

    total_ratio = (
        spark_row["total_time_seconds"]
        / pandas_row["total_time_seconds"]
    )

    col3.metric(
        "Отношение времени Spark/Pandas",
        f"{total_ratio:.2f}×"
    )

    st.caption(
        "Полное время включает дополнительные накладные расходы "
        "запуска и выполнения процесса. Оно не равно сумме только "
        "времени чтения и аналитики."
    )

    # --------------------------------------------------
    # Сравнение отдельных операций
    # --------------------------------------------------

    st.subheader("Время выполнения аналитических операций")

    operations = pd.DataFrame({
        "Операция": [
            "По годам",
            "По странам",
            "По станциям"
        ],
        "Python/Pandas": [
            pandas_row["by_year_seconds"],
            pandas_row["by_country_seconds"],
            pandas_row["by_station_seconds"]
        ],
        "Apache Spark": [
            spark_row["by_year_seconds"],
            spark_row["by_country_seconds"],
            spark_row["by_station_seconds"]
        ]
    })

    operations_plot = operations.melt(
        id_vars="Операция",
        var_name="Система",
        value_name="Время, сек."
    )

    fig = px.bar(
        operations_plot,
        x="Операция",
        y="Время, сек.",
        color="Система",
        barmode="group",
        text_auto=".3f",
        title="Сравнение времени отдельных агрегаций"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Проверка корректности результатов
    # --------------------------------------------------

    st.divider()
    st.header("2. Проверка корректности вычислений")

    validation_rows = []

    validation_names = {
        "by_year": "По годам",
        "by_country": "По странам",
        "by_station": "По станциям"
    }

    for key, label in validation_names.items():

        result = validation_data.get(key, {})

        validation_rows.append({
            "Операция": label,
            "Группы Pandas": result.get("pandas_groups", "—"),
            "Группы Spark": result.get("spark_groups", "—"),
            "Расхождения": result.get("differences_count", "—"),
            "Результаты совпадают": (
                "Да" if result.get("results_match") is True
                else "Нет"
            )
        })

    validation_table = pd.DataFrame(validation_rows)

    st.dataframe(
        validation_table,
        use_container_width=True,
        hide_index=True
    )

    all_match = all(
        validation_data.get(key, {}).get("results_match") is True
        for key in validation_names
    )

    if all_match:
        st.success(
            "Результаты Pandas и Spark совпадают по всем трём операциям."
        )
    else:
        st.warning(
            "Обнаружены расхождения в результатах вычислений."
        )

    # --------------------------------------------------
    # Масштабируемость Spark
    # --------------------------------------------------

    st.divider()
    st.header("3. Масштабируемость Apache Spark")

    st.markdown(
        """
        Дополнительный эксперимент показывает изменение времени
        аналитических операций при увеличении числа потоков Spark.
        """
    )

    scalability = pd.DataFrame({
        "Режим": [
            "local[1]",
            "local[2]",
            "local[4]"
        ],
        "Потоки": [1, 2, 4],
        "Входные партиции": [1, 2, 5],
        "Время аналитики, сек.": [
            1.3629,
            1.0608,
            0.9282
        ],
        "Ускорение": [
            1.0000,
            1.2849,
            1.4684
        ],
        "Эффективность, %": [
            100.00,
            64.24,
            36.71
        ],
        "Полное время, сек.": [
            13.9273,
            11.4324,
            10.3627
        ]
    })

    fig = px.line(
        scalability,
        x="Потоки",
        y="Время аналитики, сек.",
        markers=True,
        text="Время аналитики, сек.",
        title="Влияние числа потоков на время аналитики",
        labels={
            "Потоки": "Количество потоков local[n]",
            "Время аналитики, сек.": "Время, секунды"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="top center"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Ускорение Spark
    # --------------------------------------------------

    st.subheader("Ускорение относительно local[1]")

    fig = px.bar(
        scalability,
        x="Режим",
        y="Ускорение",
        text="Ускорение",
        title="Ускорение аналитических операций Spark",
        labels={
            "Режим": "Конфигурация Spark",
            "Ускорение": "Ускорение, раз"
        }
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        annotation_text="Базовый уровень local[1]"
    )

    fig.update_traces(
        texttemplate="%{text:.3f}×",
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Таблица масштабируемости
    # --------------------------------------------------

    st.subheader("Результаты масштабируемости")

    st.dataframe(
        scalability.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Количество входных партиций в исходном эксперименте "
        "различалось: 1, 2 и 5 соответственно. Поэтому результаты "
        "показывают совокупный эффект изменения параллелизма "
        "и количества входных партиций."
    )

    # --------------------------------------------------
    # Итоговые данные
    # --------------------------------------------------

    st.divider()
    st.header("4. Итоговые временные показатели")

    display_timing = timing_data[
        [
            "system",
            "read_time_seconds",
            "analysis_time_seconds",
            "total_time_seconds",
            "by_year_seconds",
            "by_country_seconds",
            "by_station_seconds"
        ]
    ].copy()

    display_timing.columns = [
        "Система",
        "Чтение, сек.",
        "Аналитика, сек.",
        "Общее время, сек.",
        "По годам, сек.",
        "По странам, сек.",
        "По станциям, сек."
    ]

    st.dataframe(
        display_timing.round(4),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # Выводы
    # --------------------------------------------------

    st.divider()
    st.header("5. Методика и интерпретация")

    st.markdown(
        """
        **Методика эксперимента:**

        - Использован полный набор NOAA за 2013–2023 годы.
        - Объём данных — 4 536 676 наблюдений.
        - Сравнивались Python/Pandas и Apache Spark.
        - Выполнялись агрегации по годам, странам и метеостанциям.
        - Корректность результатов проверялась сравнением итоговых групп.

        **Результаты сравнения:**

        - Pandas показал меньшее время чтения и аналитической обработки.
        - Spark имел дополнительные накладные расходы на запуск и подготовку данных.
        - При переходе от local[1] к local[4] время аналитики Spark уменьшилось.
        - Ускорение Spark оказалось нелинейным.

        **Ограничения эксперимента:**

        - Spark использовался в локальном режиме, а не на нескольких вычислительных узлах.
        - Количество входных партиций в эксперименте масштабируемости различалось.
        - Результаты характеризуют производительность на использованном оборудовании
          и конкретном наборе данных.
        """
    )

    st.info(
        "На наборе из 4,5 млн наблюдений Pandas оказался быстрее "
        "в проведённых измерениях. Spark при этом продемонстрировал "
        "ускорение аналитических операций при увеличении параллелизма."
    )


# ==================================================
# 8. ПРЕЖНИЕ ТРИ НАБОРА ДАННЫХ
# ==================================================

else:

    try:
        python_data, spark_data, benchmark = load_dataset(
            selected_dataset
        )

    except Exception as error:
        st.error(
            f"Ошибка загрузки результатов: {error}"
        )
        st.stop()

    # --------------------------------------------------
    # Общая информация
    # --------------------------------------------------

    records_count = get_metric(
        python_data,
        "records_count",
        get_metric(spark_data, "records_count", 0)
    )

    stations_count = get_metric(
        python_data,
        "stations_count",
        get_metric(spark_data, "stations_count", 0)
    )

    average_temperature = get_metric(
        python_data,
        "average_temperature",
        get_metric(spark_data, "average_temperature")
    )

    st.subheader("Характеристики набора данных")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Количество записей",
        f"{int(records_count):,}".replace(",", " ")
    )

    col2.metric(
        "Количество станций",
        int(stations_count)
        if stations_count is not None else "—"
    )

    col3.metric(
        "Средняя температура",
        f"{average_temperature:.2f} °C"
        if average_temperature is not None else "—"
    )

    col4.metric(
        "Вариант эксперимента",
        selected_dataset
    )

    # --------------------------------------------------
    # Временные показатели
    # --------------------------------------------------

    python_read = get_metric(
        python_data,
        "read_time_seconds"
    )

    python_analysis = get_metric(
        python_data,
        "analysis_time_seconds"
    )

    python_total = get_metric(
        python_data,
        "total_time_seconds"
    )

    spark_read = get_metric(
        spark_data,
        "read_time_seconds"
    )

    spark_analysis = get_metric(
        spark_data,
        "analysis_time_seconds"
    )

    spark_total = get_metric(
        spark_data,
        "total_time_seconds"
    )

    st.divider()
    st.header("1. Сравнение Python/Pandas и Spark")

    if all(
        value is not None
        for value in [
            python_read,
            python_analysis,
            python_total,
            spark_read,
            spark_analysis,
            spark_total
        ]
    ):

        timing_data = pd.DataFrame({
            "Этап": [
                "Чтение данных",
                "Аналитика",
                "Полное выполнение",
                "Чтение данных",
                "Аналитика",
                "Полное выполнение"
            ],
            "Время, сек.": [
                python_read,
                python_analysis,
                python_total,
                spark_read,
                spark_analysis,
                spark_total
            ],
            "Система": [
                "Python/Pandas",
                "Python/Pandas",
                "Python/Pandas",
                "Apache Spark",
                "Apache Spark",
                "Apache Spark"
            ]
        })

        fig = px.bar(
            timing_data,
            x="Этап",
            y="Время, сек.",
            color="Система",
            barmode="group",
            text_auto=".3f",
            title="Время выполнения операций"
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title="Время, секунды",
            legend_title="Система"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Полное время Python/Pandas",
            f"{python_total:.3f} сек."
        )

        col2.metric(
            "Полное время Apache Spark",
            f"{spark_total:.3f} сек."
        )

        st.caption(
            "Полное время включает дополнительные накладные расходы "
            "запуска и выполнения процесса. Оно не равно сумме только "
            "времени чтения и аналитики."
        )

    else:
        st.warning(
            "Не удалось получить все временные показатели "
            "из summary JSON."
        )

    # --------------------------------------------------
    # Бенчмарк Spark
    # --------------------------------------------------

    st.divider()
    st.header("2. Производительность Apache Spark")

    required_columns = {
        "workers",
        "partitions",
        "average_seconds",
        "speedup"
    }

    if not required_columns.issubset(benchmark.columns):
        st.error(
            "В CSV отсутствуют необходимые столбцы бенчмарка."
        )
        st.stop()

    for column in [
        "workers",
        "partitions",
        "average_seconds",
        "speedup"
    ]:
        benchmark[column] = pd.to_numeric(
            benchmark[column],
            errors="coerce"
        )

    benchmark = benchmark.dropna(
        subset=[
            "workers",
            "partitions",
            "average_seconds",
            "speedup"
        ]
    )

    # --------------------------------------------------
    # Время по партициям
    # --------------------------------------------------

    st.subheader(
        "Время агрегации в зависимости от числа партиций"
    )

    fig = px.line(
        benchmark,
        x="partitions",
        y="average_seconds",
        color="workers",
        markers=True,
        title="Время выполнения при разном числе партиций",
        labels={
            "partitions": "Количество партиций",
            "average_seconds": "Среднее время, сек.",
            "workers": "Количество потоков"
        }
    )

    fig.update_layout(
        legend_title="Потоки local[n]"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Ускорение
    # --------------------------------------------------

    st.subheader(
        "Ускорение при изменении числа потоков"
    )

    available_partitions = sorted(
        benchmark["partitions"].unique()
    )

    selected_partitions = st.selectbox(
        "Количество партиций для анализа ускорения",
        options=available_partitions,
        index=(
            available_partitions.index(4)
            if 4 in available_partitions else 0
        )
    )

    speedup_data = benchmark[
        benchmark["partitions"] == selected_partitions
    ].sort_values("workers")

    fig = px.line(
        speedup_data,
        x="workers",
        y="speedup",
        markers=True,
        text="speedup",
        title=f"Ускорение при {selected_partitions} партициях",
        labels={
            "workers": "Количество потоков local[n]",
            "speedup": "Ускорение"
        }
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        annotation_text="Базовый уровень"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}",
        textposition="top center"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------
    # Эффективность параллелизма
    # --------------------------------------------------

    if "efficiency_percent" in benchmark.columns:

        st.subheader(
            "Эффективность использования потоков"
        )

        benchmark["efficiency_percent"] = pd.to_numeric(
            benchmark["efficiency_percent"],
            errors="coerce"
        )

        fig = px.line(
            benchmark,
            x="workers",
            y="efficiency_percent",
            color="partitions",
            markers=True,
            title="Эффективность параллелизма",
            labels={
                "workers": "Количество потоков local[n]",
                "efficiency_percent": "Эффективность, %",
                "partitions": "Количество партиций"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------
    # Таблица результатов
    # --------------------------------------------------

    st.divider()
    st.header("3. Результаты измерений")

    display_columns = [
        column
        for column in [
            "workers",
            "partitions",
            "repeats",
            "average_seconds",
            "median_seconds",
            "min_seconds",
            "max_seconds",
            "speedup",
            "efficiency_percent",
            "result_groups",
            "records_count",
            "process_total_seconds"
        ]
        if column in benchmark.columns
    ]

    table = benchmark[display_columns].copy()

    st.dataframe(
        table.round(4),
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # Методика
    # --------------------------------------------------

    st.divider()
    st.header("4. Методика и интерпретация")

    st.markdown(
        """
        **Методика эксперимента:**

        - Использованы три набора метеорологических данных.
        - Spark запускался в локальном режиме `local[1]`, `local[2]` и `local[4]`.
        - Проверялось от 1 до 16 партиций.
        - Каждая конфигурация измерялась три раза.
        - Перед измерениями выполнялся прогревочный запуск.
        - Время бенчмарка включает перераспределение данных и агрегацию
          с получением результата через `collect()`.

        **Как интерпретировать результаты:**

        - `average_seconds` — среднее время выполнения измеряемой операции.
        - `speedup` — ускорение относительно `local[1]` при том же
          количестве партиций.
        - `efficiency_percent` — эффективность использования потоков.
        - `process_total_seconds` — время выполнения отдельного процесса,
          включая запуск Spark и подготовку данных.

        **Ограничения эксперимента:**

        - Spark использовался в локальном режиме, а не в распределённом режиме
          на нескольких вычислительных узлах.
        - Наборы данных относительно небольшие, поэтому накладные расходы
          Spark существенно влияют на полное время выполнения.
        - Результаты характеризуют производительность только на использованных
          наборах данных и конфигурации оборудования.
        """
    )

    st.info(
        "Для небольших наборов Python/Pandas может выполнять обработку быстрее. "
        "Преимущество Spark следует оценивать с учётом накладных расходов "
        "и возможностей параллельной обработки более крупных данных."
    )
