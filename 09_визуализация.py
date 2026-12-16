
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# 1. НАСТРОЙКИ ПРИЛОЖЕНИЯ
# ============================================================

st.set_page_config(
    page_title="Climate Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "visualization"

COLORS = {
    "background": "#0E1726",
    "card": "#17263B",
    "blue": "#3498DB",
    "cyan": "#20C9C3",
    "orange": "#F39C12",
    "red": "#E74C3C",
    "green": "#2ECC71",
    "text": "#EAF2F8",
    "muted": "#9FB3C8"
}

PLOT_TEMPLATE = "plotly_dark"


# ============================================================
# 2. СТИЛИ
# ============================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E1726;
    }

    section[data-testid="stSidebar"] {
        background-color: #111F32;
    }

    div[data-testid="stMetric"] {
        background-color: #17263B;
        border: 1px solid #263B55;
        padding: 16px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #9FB3C8;
    }

    div[data-testid="stMetricValue"] {
        color: #EAF2F8;
    }

    h1, h2, h3 {
        color: #EAF2F8;
    }

    .subtitle {
        color: #9FB3C8;
        font-size: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. ЗАГРУЗКА ДАННЫХ
# ============================================================

FILES = {
    "overview": "overview.csv",
    "annual_temperature": "annual_temperature.csv",
    "monthly_temperature": "monthly_temperature.csv",
    "temperature_anomalies": "temperature_anomalies.csv",
    "annual_anomalies": "annual_anomalies.csv",
    "country_anomalies": "country_anomalies.csv",
    "strongest_hot": "strongest_hot.csv",
    "strongest_cold": "strongest_cold.csv",
    "hottest": "hottest.csv",
    "coldest": "coldest.csv",
    "suspicious": "suspicious.csv",
    "extremes_inconsistent": "extremes_inconsistent.csv",
    "quality_summary": "quality_summary.csv",
    "excluded_records": "excluded_records.csv",
    "consistency_by_country": "consistency_by_country.csv",
    "consistency_by_station": "consistency_by_station.csv",
    "country_stats": "country_stats.csv",
    "station_stats": "station_stats.csv",
    "missing_data": "missing_data.csv"
}


@st.cache_data
def load_data():
    data = {}

    for key, filename in FILES.items():
        path = DATA_DIR / filename

        if path.exists():
            try:
                data[key] = pd.read_csv(path)
            except Exception as error:
                data[key] = pd.DataFrame()
                print(f"Ошибка чтения {filename}: {error}")
        else:
            data[key] = pd.DataFrame()

    return data


data = load_data()


def get_df(name):
    return data.get(name, pd.DataFrame())


def has_data(name):
    return not get_df(name).empty


def show_table(name, columns=None):
    df = get_df(name)

    if df.empty:
        st.info("Нет данных для отображения.")
        return

    if columns:
        available = [col for col in columns if col in df.columns]
        if available:
            df = df[available]

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )


def format_number(value):
    try:
        return f"{int(value):,}".replace(",", " ")
    except (ValueError, TypeError):
        return "—"


def chart_layout(fig, height=400):
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["card"],
        font=dict(
            color=COLORS["text"],
            family="Arial"
        ),
        margin=dict(l=30, r=30, t=55, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    return fig


def empty_chart_message():
    st.info("Для этого графика пока недостаточно данных.")


# ============================================================
# 4. ПРОВЕРКА НАЛИЧИЯ ДАННЫХ
# ============================================================

if not DATA_DIR.exists():
    st.error(
        f"Не найдена папка с данными: {DATA_DIR}"
    )
    st.stop()

missing_files = [
    filename
    for key, filename in FILES.items()
    if not (DATA_DIR / filename).exists()
]

if missing_files:
    st.warning(
        "Не найдены некоторые файлы: "
        + ", ".join(missing_files)
    )


overview = get_df("overview")

if overview.empty:
    st.error("Не удалось загрузить общую статистику.")
    st.stop()


# ============================================================
# 5. ПОДГОТОВКА ОБЩИХ ПОКАЗАТЕЛЕЙ
# ============================================================

def overview_value(column):
    if column not in overview.columns:
        return 0

    value = overview.iloc[0][column]

    if pd.isna(value):
        return 0

    return value


total_records = overview_value("total_records")
valid_records = overview_value("valid_records")
excluded_records = overview_value("excluded_records")
stations_count = overview_value("stations")
cities_count = overview_value("cities")
countries_count = overview_value("countries")

date_from = overview_value("date_from")
date_to = overview_value("date_to")

annual = get_df("annual_temperature")

if not annual.empty and "year" in annual.columns:
    annual["year"] = pd.to_numeric(
        annual["year"], errors="coerce"
    )

    years = sorted(
        annual["year"].dropna().astype(int).unique().tolist()
    )
else:
    years = []


# ============================================================
# 6. БОКОВАЯ ПАНЕЛЬ
# ============================================================

with st.sidebar:
    st.title("🌍 Climate Analytics")

    st.caption("Анализ климатических данных NOAA GSOD")

    st.divider()

    st.subheader("Параметры анализа")

    if years:
        selected_years = st.slider(
            "Период анализа",
            min_value=min(years),
            max_value=max(years),
            value=(min(years), max(years)),
            step=1
        )
    else:
        selected_years = (2013, 2023)

    country_stats = get_df("country_stats")

    country_options = ["Все страны"]

    if (
        not country_stats.empty
        and "country_name" in country_stats.columns
    ):
        country_options += sorted(
            country_stats["country_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    selected_country = st.selectbox(
        "Страна",
        country_options
    )

    st.divider()

    st.caption("Источник: NOAA GSOD")
    st.caption(f"Период данных: {date_from} — {date_to}")
    st.caption("Обработка: Apache Spark + HDFS")


# ============================================================
# 7. ФИЛЬТРАЦИЯ ПО ГОДАМ
# ============================================================

def filter_years(df):
    if df.empty or "year" not in df.columns:
        return df

    result = df.copy()

    result["year"] = pd.to_numeric(
        result["year"], errors="coerce"
    )

    return result[
        (result["year"] >= selected_years[0])
        & (result["year"] <= selected_years[1])
    ]


# ============================================================
# 8. ЗАГОЛОВОК
# ============================================================

st.title("🌍 Climate Analytics Dashboard")

st.markdown(
    """
    <div class="subtitle">
    Интерактивная аналитическая система исследования
    климатических изменений и экстремальных погодных явлений.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# 9. ВКЛАДКИ ПРИЛОЖЕНИЯ
# ============================================================

tab_overview, tab_temperature, tab_anomalies, tab_extremes, tab_geo, tab_quality = st.tabs(
    [
        "📊 Обзор",
        "🌡️ Температура",
        "🔥 Аномалии",
        "❄️ Экстремумы",
        "🗺️ География",
        "🔍 Качество данных"
    ]
)


# ============================================================
# ВКЛАДКА 1. ОБЩИЙ ОБЗОР
# ============================================================

with tab_overview:

    st.header("Общая характеристика данных")

    st.markdown(
        "Основные показатели подготовленного климатического датасета."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Всего наблюдений",
        format_number(total_records)
    )

    col2.metric(
        "Метеостанций",
        format_number(stations_count)
    )

    col3.metric(
        "Городов",
        format_number(cities_count)
    )

    col4.metric(
        "Стран",
        format_number(countries_count)
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Корректные записи",
        format_number(valid_records)
    )

    col2.metric(
        "Исключённые записи",
        format_number(excluded_records)
    )

    valid_share = (
        valid_records / total_records * 100
        if total_records else 0
    )

    col3.metric(
        "Доля корректных данных",
        f"{valid_share:.2f}%"
    )

    st.divider()

    st.subheader("Количество наблюдений по годам")

    yearly_data = filter_years(annual)

    if not yearly_data.empty:
        fig = px.bar(
            yearly_data,
            x="year",
            y="stations",
            title="Количество задействованных метеостанций",
            labels={
                "year": "Год",
                "stations": "Количество станций"
            }
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    else:
        empty_chart_message()

    st.info(
        "Важно: 2023 год представлен неполным периодом "
        "(до 5 сентября 2023 года). Его нельзя напрямую "
        "сравнивать с полными календарными годами."
    )

    st.subheader("Паспорт датасета")

    passport = pd.DataFrame({
        "Показатель": [
            "Источник",
            "Начало периода",
            "Конец периода",
            "Всего наблюдений",
            "Метеостанции",
            "Города",
            "Страны"
        ],
        "Значение": [
            "NOAA GSOD",
            str(date_from),
            str(date_to),
            format_number(total_records),
            format_number(stations_count),
            format_number(cities_count),
            format_number(countries_count)
        ]
    })

    st.dataframe(
        passport,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# ВКЛАДКА 2. ТЕМПЕРАТУРА
# ============================================================

with tab_temperature:

    st.header("Температурные показатели")

    st.markdown(
        "Динамика средней температуры и отклонения от климатической нормы."
    )

    annual_temp = filter_years(get_df("annual_temperature"))
    monthly_temp = get_df("monthly_temperature")
    temp_anomalies = filter_years(
        get_df("temperature_anomalies")
    )

    if not annual_temp.empty:

        st.subheader("Среднегодовая температура")

        fig = px.line(
            annual_temp,
            x="year",
            y="avg_temp_c",
            markers=True,
            title="Средняя температура по годам",
            labels={
                "year": "Год",
                "avg_temp_c": "Температура, °C"
            }
        )

        fig.update_traces(
            line=dict(color=COLORS["cyan"], width=3),
            marker=dict(size=9)
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    if not monthly_temp.empty:

        st.subheader("Среднемесячная температура")

        month_names = {
            1: "Январь",
            2: "Февраль",
            3: "Март",
            4: "Апрель",
            5: "Май",
            6: "Июнь",
            7: "Июль",
            8: "Август",
            9: "Сентябрь",
            10: "Октябрь",
            11: "Ноябрь",
            12: "Декабрь"
        }

        monthly_temp = monthly_temp.copy()

        monthly_temp["month"] = pd.to_numeric(
            monthly_temp["month"], errors="coerce"
        )

        monthly_temp["month_name"] = (
            monthly_temp["month"].map(month_names)
        )

        fig = px.bar(
            monthly_temp,
            x="month_name",
            y="avg_temp_c",
            title="Средняя температура по месяцам",
            labels={
                "month_name": "Месяц",
                "avg_temp_c": "Температура, °C"
            }
        )

        fig.update_traces(
            marker_color=COLORS["blue"]
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    if not temp_anomalies.empty:

        st.subheader("Температурные аномалии")

        fig = px.bar(
            temp_anomalies,
            x="year",
            y="avg_anomaly",
            title="Среднее отклонение от климатической нормы",
            labels={
                "year": "Год",
                "avg_anomaly": "Отклонение, °C"
            }
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="white"
        )

        fig.update_traces(
            marker_color=[
                COLORS["red"] if value > 0 else COLORS["blue"]
                for value in temp_anomalies["avg_anomaly"]
            ]
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.caption(
        "Аномалия — отклонение температуры от нормы "
        "для соответствующей метеостанции и календарного месяца."
    )

    st.subheader("Таблица температурных показателей")

    show_table(
        "annual_temperature",
        ["year", "avg_temp_c", "stations"]
    )


# ============================================================
# ВКЛАДКА 3. АНОМАЛИИ
# ============================================================

with tab_anomalies:

    st.header("Анализ температурных аномалий")

    annual_anomalies = filter_years(
        get_df("annual_anomalies")
    )

    country_anomalies = get_df("country_anomalies")

    if not annual_anomalies.empty:

        st.subheader("Горячие и холодные аномалии по годам")

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=annual_anomalies["year"],
                y=annual_anomalies["hot_days"],
                name="Горячие аномалии",
                marker_color=COLORS["red"]
            )
        )

        fig.add_trace(
            go.Bar(
                x=annual_anomalies["year"],
                y=annual_anomalies["cold_days"],
                name="Холодные аномалии",
                marker_color=COLORS["blue"]
            )
        )

        fig.update_layout(
            barmode="group",
            title="Количество горячих и холодных аномалий",
            xaxis_title="Год",
            yaxis_title="Количество наблюдений"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

        st.subheader("Среднее отклонение по годам")

        fig = px.line(
            annual_anomalies,
            x="year",
            y="avg_anomaly",
            markers=True,
            labels={
                "year": "Год",
                "avg_anomaly": "Отклонение, °C"
            }
        )

        fig.add_hline(y=0, line_dash="dash")

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    if not country_anomalies.empty:

        st.subheader("Распределение аномалий по странам")

        country_view = country_anomalies.copy()

        if selected_country != "Все страны":
            country_view = country_view[
                country_view["country_name"] == selected_country
            ]
        else:
            country_view = country_view.nlargest(
                15, "anomaly_days"
            )

        if not country_view.empty:

            fig = px.bar(
                country_view.sort_values("anomaly_days"),
                x="anomaly_days",
                y="country_name",
                orientation="h",
                title="Количество дней с температурными аномалиями",
                labels={
                    "anomaly_days": "Количество аномалий",
                    "country_name": "Страна"
                }
            )

            st.plotly_chart(
                chart_layout(fig, 500),
                use_container_width=True
            )

        else:
            empty_chart_message()

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Самые сильные горячие аномалии")
        show_table(
            "strongest_hot",
            [
                "date",
                "city_name",
                "country_name",
                "avg_temp_c",
                "normal_temp",
                "anomaly"
            ]
        )

    with col2:
        st.subheader("Самые сильные холодные аномалии")
        show_table(
            "strongest_cold",
            [
                "date",
                "city_name",
                "country_name",
                "avg_temp_c",
                "normal_temp",
                "anomaly"
            ]
        )

    st.caption(
        "Горячая аномалия означает температуру выше нормы "
        "для конкретной станции и месяца, а не обязательно "
        "высокую абсолютную температуру."
    )


# ============================================================
# ВКЛАДКА 4. ЭКСТРЕМУМЫ
# ============================================================

with tab_extremes:

    st.header("Экстремальные погодные явления")

    hottest = get_df("hottest")
    coldest = get_df("coldest")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Самые высокие температуры")

        if not hottest.empty:
            fig = px.bar(
                hottest.sort_values("avg_temp_c"),
                x="avg_temp_c",
                y="city_name",
                orientation="h",
                color="avg_temp_c",
                color_continuous_scale="Reds",
                labels={
                    "avg_temp_c": "Температура, °C",
                    "city_name": "Город"
                }
            )

            st.plotly_chart(
                chart_layout(fig, 400),
                use_container_width=True
            )

            show_table(
                "hottest",
                [
                    "city_name",
                    "country_name",
                    "date",
                    "avg_temp_c",
                    "min_temp_c",
                    "max_temp_c"
                ]
            )

    with col2:

        st.subheader("Самые низкие температуры")

        if not coldest.empty:
            fig = px.bar(
                coldest.sort_values("avg_temp_c"),
                x="avg_temp_c",
                y="city_name",
                orientation="h",
                color="avg_temp_c",
                color_continuous_scale="Blues_r",
                labels={
                    "avg_temp_c": "Температура, °C",
                    "city_name": "Город"
                }
            )

            st.plotly_chart(
                chart_layout(fig, 400),
                use_container_width=True
            )

            show_table(
                "coldest",
                [
                    "city_name",
                    "country_name",
                    "date",
                    "avg_temp_c",
                    "min_temp_c",
                    "max_temp_c"
                ]
            )

    st.divider()

    st.subheader("Подозрительные температурные значения")

    suspicious = get_df("suspicious")

    if not suspicious.empty:

        st.write(
            f"Количество подозрительных наблюдений: "
            f"**{format_number(len(suspicious))}**"
        )

        st.dataframe(
            suspicious.head(100),
            use_container_width=True,
            hide_index=True
        )

    else:
        empty_chart_message()

    st.subheader("Нарушения согласованности температур")

    inconsistent = get_df("extremes_inconsistent")

    if not inconsistent.empty:

        st.write(
            f"Количество записей: "
            f"**{format_number(len(inconsistent))}**"
        )

        st.dataframe(
            inconsistent.head(100),
            use_container_width=True,
            hide_index=True
        )

    else:
        empty_chart_message()

    st.caption(
        "Подозрительные и несогласованные записи не обязательно "
        "являются ошибочными. Они требуют дополнительной проверки."
    )


# ============================================================
# ВКЛАДКА 5. ГЕОГРАФИЯ
# ============================================================

with tab_geo:

    st.header("Географический анализ")

    country_data = get_df("country_stats")
    station_data = get_df("station_stats")

    if not station_data.empty:

        st.subheader("Карта метеостанций")

        map_data = station_data.copy()

        for column in ["latitude", "longitude", "avg_temp_c"]:
            if column in map_data.columns:
                map_data[column] = pd.to_numeric(
                    map_data[column], errors="coerce"
                )

        map_data = map_data.dropna(
            subset=["latitude", "longitude"]
        )

        if selected_country != "Все страны":
            map_data = map_data[
                map_data["country_name"] == selected_country
            ]

        if not map_data.empty:

            fig = px.scatter_geo(
                map_data,
                lat="latitude",
                lon="longitude",
                color="avg_temp_c",
                hover_name="city_name",
                hover_data={
                    "country_name": True,
                    "station_id": True,
                    "observations": True,
                    "avg_temp_c": ":.2f",
                    "latitude": False,
                    "longitude": False
                },
                color_continuous_scale="RdYlBu_r",
                projection="natural earth",
                title="Средняя температура по метеостанциям",
                labels={
                    "avg_temp_c": "Температура, °C"
                }
            )

            fig.update_geos(
                showcountries=True,
                showland=True,
                landcolor="#24364B",
                showocean=True,
                oceancolor="#0E1726"
            )

            st.plotly_chart(
                chart_layout(fig, 600),
                use_container_width=True
            )

        else:
            st.info("Нет станций для выбранной страны.")

    if not country_data.empty:

        country_view = country_data.copy()

        if selected_country != "Все страны":
            country_view = country_view[
                country_view["country_name"] == selected_country
            ]
        else:
            country_view = country_view.nlargest(
                15, "observations"
            )

        st.subheader("Средняя температура по странам")

        if not country_view.empty:

            fig = px.bar(
                country_view.sort_values("avg_temp_c"),
                x="avg_temp_c",
                y="country_name",
                orientation="h",
                color="avg_temp_c",
                color_continuous_scale="RdYlBu_r",
                labels={
                    "avg_temp_c": "Температура, °C",
                    "country_name": "Страна"
                }
            )

            st.plotly_chart(
                chart_layout(fig, 500),
                use_container_width=True
            )

        st.subheader("Количество наблюдений по странам")

        fig = px.bar(
            country_view.sort_values("observations"),
            x="observations",
            y="country_name",
            orientation="h",
            labels={
                "observations": "Наблюдения",
                "country_name": "Страна"
            }
        )

        st.plotly_chart(
            chart_layout(fig, 500),
            use_container_width=True
        )

    st.divider()

    st.subheader("Статистика по метеостанциям")

    if not station_data.empty:

        station_view = station_data.copy()

        if selected_country != "Все страны":
            station_view = station_view[
                station_view["country_name"] == selected_country
            ]

        st.dataframe(
            station_view,
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# ВКЛАДКА 6. КАЧЕСТВО ДАННЫХ
# ============================================================

with tab_quality:

    st.header("Контроль качества данных")

    quality = get_df("quality_summary")
    missing = get_df("missing_data")
    consistency_country = get_df("consistency_by_country")
    consistency_station = get_df("consistency_by_station")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Всего записей",
        format_number(total_records)
    )

    col2.metric(
        "Корректных записей",
        format_number(valid_records)
    )

    col3.metric(
        "Исключено",
        format_number(excluded_records)
    )

    st.divider()

    st.subheader("Статусы качества данных")

    if not quality.empty:

        fig = px.pie(
            quality,
            names="quality_status",
            values="records",
            hole=0.55,
            title="Распределение записей по статусам",
            color="quality_status",
            color_discrete_map={
                "valid": COLORS["green"],
                "excluded": COLORS["red"]
            }
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

        show_table("quality_summary")

    st.divider()

    st.subheader("Пропуски в данных")

    if not missing.empty:

        missing = missing.sort_values(
            "missing_percentage",
            ascending=True
        )

        fig = px.bar(
            missing,
            x="missing_percentage",
            y="column_name",
            orientation="h",
            color="missing_percentage",
            color_continuous_scale="OrRd",
            title="Доля пропущенных значений по показателям",
            labels={
                "missing_percentage": "Пропуски, %",
                "column_name": "Показатель"
            }
        )

        st.plotly_chart(
            chart_layout(fig, 500),
            use_container_width=True
        )

        show_table(
            "missing_data",
            [
                "column_name",
                "missing_records",
                "missing_percentage"
            ]
        )

    st.divider()

    st.subheader("Нарушения согласованности по странам")

    if not consistency_country.empty:

        country_view = consistency_country.copy()

        if selected_country != "Все страны":
            country_view = country_view[
                country_view["country_name"] == selected_country
            ]
        else:
            country_view = country_view.nlargest(
                15, "all_violations"
            )

        if not country_view.empty:

            fig = px.bar(
                country_view.sort_values("all_violations"),
                x="all_violations",
                y="country_name",
                orientation="h",
                title="Количество нарушений по странам",
                labels={
                    "all_violations": "Нарушения",
                    "country_name": "Страна"
                }
            )

            st.plotly_chart(
                chart_layout(fig, 500),
                use_container_width=True
            )

            show_table(
                "consistency_by_country",
                [
                    "country_name",
                    "total_records",
                    "complete_records",
                    "avg_below_min",
                    "avg_above_max",
                    "min_above_max",
                    "all_violations",
                    "avg_violation_pct",
                    "minmax_violation_pct"
                ]
            )

    st.divider()

    st.subheader("Станции с нарушениями")

    if not consistency_station.empty:

        st.dataframe(
            consistency_station.head(20),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    st.subheader("Исключённые записи")

    show_table("excluded_records")


# ============================================================
# 10. ПОДВАЛ
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#9FB3C8; padding:10px;">
        Climate Analytics Dashboard |
        Apache Spark · HDFS · Streamlit · Plotly
        <br>
        Анализ климатических данных NOAA GSOD, 2013–2023
    </div>
    """,
    unsafe_allow_html=True
)
