"""Reproducible analysis of operating modes in steel-industry energy data."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / "results" / ".mplconfig"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler


DATA_DEFAULT = PROJECT_DIR.parent / "1_homework" / "data" / "Steel_Industry.csv"
FEATURES = ["Usage_kWh", "Lagging_Current_Reactive_Power_kVarh"]
NAMES = ["Низкая нагрузка", "Средняя нагрузка", "Высокая нагрузка"]
SOURCE_URL = "https://archive.ics.uci.edu/dataset/851/steel%2Bindustry%2Benergy%2Bconsumption"
RANDOM_STATE = 42


def load_and_validate(path: Path) -> tuple[pd.DataFrame, dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Файл данных не найден: {path}")
    data = pd.read_csv(path)
    required = {"date", "WeekStatus", "Load_Type", *FEATURES}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise ValueError(f"Отсутствуют столбцы: {', '.join(sorted(missing_columns))}")

    missing = int(data.isna().sum().sum())
    duplicate_rows = int(data.duplicated().sum())
    data["date"] = pd.to_datetime(data["date"], format="%d/%m/%Y %H:%M", errors="raise")
    duplicate_dates = int(data["date"].duplicated().sum())
    non_numeric = [name for name in FEATURES if not pd.api.types.is_numeric_dtype(data[name])]
    if non_numeric:
        raise ValueError(f"Не числовые признаки: {', '.join(non_numeric)}")
    invalid_values = int((~np.isfinite(data[FEATURES].to_numpy(dtype=float))).sum())
    negative_values = int((data[FEATURES] < 0).sum().sum())
    if missing or duplicate_dates or invalid_values or negative_values:
        raise ValueError(
            "Некорректные данные: "
            f"пропусков={missing}, повторов времени={duplicate_dates}, "
            f"нечисловых/бесконечных={invalid_values}, отрицательных={negative_values}"
        )
    data = data.sort_values("date").reset_index(drop=True)
    interval_errors = int((data["date"].diff().iloc[1:] != pd.Timedelta(minutes=15)).sum())
    if interval_errors:
        raise ValueError(f"Нарушена 15-минутная сетка: {interval_errors} интервалов")
    if not data["WeekStatus"].isin(["Weekday", "Weekend"]).all():
        raise ValueError("Неизвестное значение WeekStatus")
    checks = {
        "observations": len(data),
        "start": str(data["date"].min()),
        "end": str(data["date"].max()),
        "missing_required_values": missing,
        "duplicate_rows": duplicate_rows,
        "duplicate_timestamps": duplicate_dates,
        "negative_feature_values": negative_values,
        "irregular_15min_intervals": interval_errors,
        "zero_usage_observations": int((data["Usage_kWh"] == 0).sum()),
    }
    return data, checks


def classify_measurement(bundle: dict, measurement: dict) -> str:
    """Assign a measured 15-minute interval to one of the trained modes."""
    absent = [name for name in FEATURES if name not in measurement]
    if absent:
        raise ValueError(f"Отсутствуют признаки: {', '.join(absent)}")
    try:
        values = np.array([float(measurement[name]) for name in FEATURES], dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Признаки должны быть числами") from exc
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Признаки должны быть конечными неотрицательными числами")
    scaled = bundle["scaler"].transform(pd.DataFrame([values], columns=FEATURES))
    label = int(bundle["model"].predict(scaled)[0])
    return bundle["label_to_name"][label]


def save_figures(
    data: pd.DataFrame,
    test: pd.DataFrame,
    test_labels: np.ndarray,
    centers: np.ndarray,
    scores: dict,
    output: Path,
) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    colors = ["#2b83ba", "#fdae61", "#d7191c"]

    daily = data.groupby(data["date"].dt.date)["Usage_kWh"].mean()
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(pd.to_datetime(daily.index), daily.to_numpy(), color="#226c8a", lw=1.1)
    ax.set(title="Среднее потребление по дням, 2018", xlabel="Дата", ylabel="Потребление за 15 мин, кВт·ч")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "01_daily_usage.png", dpi=170)
    plt.close(fig)

    profile = data.assign(hour=data["date"].dt.hour).groupby(["WeekStatus", "hour"])["Usage_kWh"].mean()
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for status, label, color in [("Weekday", "Рабочий день", "#d95f02"), ("Weekend", "Выходной", "#1b9e77")]:
        ax.plot(range(24), profile.loc[status].to_numpy(), marker="o", ms=3, label=label, color=color)
    ax.set(title="Суточный профиль нагрузки", xlabel="Час суток", ylabel="Среднее за 15 мин, кВт·ч", xticks=range(0, 24, 2))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "02_hourly_profile.png", dpi=170)
    plt.close(fig)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(test), size=min(4500, len(test)), replace=False)
    fig, ax = plt.subplots(figsize=(8, 5.3))
    for rank, (name, color) in enumerate(zip(NAMES, colors)):
        selected = sample_idx[test_labels[sample_idx] == rank]
        ax.scatter(test.iloc[selected][FEATURES[0]], test.iloc[selected][FEATURES[1]],
                   s=5, alpha=0.33, color=color, label=name, rasterized=True)
        ax.scatter(*centers[rank], s=130, marker="X", color=color, edgecolors="black", linewidths=0.8)
    ax.set(title="Режимы на данных июля–декабря", xlabel="Потребление за 15 мин, кВт·ч",
           ylabel="Отстающая реактивная энергия за 15 мин, квар·ч")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(output / "03_clusters.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ks = sorted(scores, key=int)
    ax.bar([str(k) for k in ks], [scores[k]["silhouette_train_sample"] for k in ks], color="#438ab1")
    ax.set(title="Сравнение числа режимов", xlabel="Число кластеров k", ylabel="Silhouette (выборка обучения)", ylim=(0, 0.85))
    for i, key in enumerate(ks):
        ax.text(i, scores[key]["silhouette_train_sample"] + 0.012,
                f"{scores[key]['silhouette_train_sample']:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(output / "04_k_comparison.png", dpi=170)
    plt.close(fig)


def build_report(metrics: dict) -> str:
    scores = metrics["k_comparison"]
    centers = metrics["centers"]
    shares_train = metrics["train_shares_pct"]
    shares_test = metrics["test_shares_pct"]
    rows = "\n".join(
        f"| {k} | {scores[str(k)]['silhouette_train_sample']:.3f} |"
        for k in (2, 3, 4)
    )
    group_rows = "\n".join(
        f"| {NAMES[i]} | {centers[i][0]:.1f} | {centers[i][1]:.1f} | "
        f"{shares_train[i]:.1f}% | {shares_test[i]:.1f}% |"
        for i in range(3)
    )
    checks = metrics["data_checks"]
    demo = metrics["demo"]
    return f"""# Отчёт: режимы энергопотребления сталелитейного предприятия

## Задача и производственный смысл

На основе потребления электроэнергии и отстающей реактивной энергии за 15 минут выделить характерные режимы работы предприятия. Энергетик может использовать группы для обзора нагрузки и поиска интервалов, которые стоит проверить. Кластеры сами по себе не доказывают неисправность или перерасход. Успех проекта — воспроизводимые, интерпретируемые группы, сохраняющие смысл на более позднем периоде.

## Данные

Источник: [UCI Steel Industry Energy Consumption]({SOURCE_URL}), измерения DAEWOO Steel Co. Ltd, Южная Корея, лицензия CC BY 4.0. Локальная копия находится в `../1_homework/data/Steel_Industry.csv`. Одно наблюдение — 15-минутный интервал. В файле {checks['observations']:,} строк за период {checks['start']} — {checks['end']}. Для группировки взяты `Usage_kWh` (кВт·ч за интервал) и `Lagging_Current_Reactive_Power_kVarh` (квар·ч за интервал). `Load_Type` применяется только для внешнего описания групп, в модель не подаётся. Целевой переменной нет.

## Подготовка и исследование

Проверены обязательные столбцы, даты, 15-минутная сетка, пропуски, дубликаты и отрицательные/бесконечные значения. Пропусков: {checks['missing_required_values']}; полных дубликатов: {checks['duplicate_rows']}; повторов времени: {checks['duplicate_timestamps']}; разрывов сетки: {checks['irregular_15min_intervals']}; отрицательных значений выбранных признаков: {checks['negative_feature_values']}. Нулевое потребление встретилось {checks['zero_usage_observations']} раз; без контекста процесса оно не объявлено ошибкой. Удалять строки не потребовалось.

![Среднее потребление по дням](results/01_daily_usage.png)

Дневное среднее существенно меняется по ходу года: режим работы не одинаков во все месяцы.

![Профиль по часам](results/02_hourly_profile.png)

На рабочих днях дневная нагрузка выше, чем на выходных; это подтверждает связь режимов с расписанием предприятия, но расписание не использовано при кластеризации.

## Метод и организация проверки

Январь–июнь ({metrics['train_rows']:,} строк) — обучающая часть, июль–декабрь ({metrics['test_rows']:,} строк) — отложенная проверка. `StandardScaler` обучен только на январе–июне; затем KMeans с фиксированным `random_state=42` и `n_init=10` сравнивается при k=2, 3, 4. Silhouette рассчитан на воспроизводимой выборке из 2500 обучающих наблюдений. Метрика оценивает компактность и разделённость групп; она не измеряет экономическую пользу.

| k | Silhouette |
|---:|---:|
{rows}

При k=2 силуэт выше, но объединяет среднюю и высокую нагрузку. Для основного анализа выбрано k=3: это позволяет отдельно показать три уровня, а качество разделения остаётся высоким. Кластеры названы по возрастанию центра `Usage_kWh`; названия являются аналитическими, не техническими состояниями оборудования.

| Режим | Центр, кВт·ч | Центр, квар·ч | Янв–июн | Июл–дек |
|---|---:|---:|---:|---:|
{group_rows}

![Кластеры на отложенных данных](results/03_clusters.png)

![Сравнение k](results/04_k_comparison.png)

На июле–декабре доли режимов изменились умеренно. Если заново обучить k=3 только на июле–декабре при масштабе января–июня, согласие разметки с исходной моделью составляет ARI={metrics['stability_ari']:.3f}. Это проверка устойчивости групп на другом временном отрезке того же предприятия, а не проверка на новом заводе.

## Пограничные случаи

У {metrics['near_boundary_test_count']:,} интервалов отложенного периода ({metrics['near_boundary_test_pct']:.1f}%) расстояние до второго ближайшего центра превышает расстояние до первого не более чем на 20%. Их назначение менее устойчиво к небольшому изменению измерений. Пример: {metrics['near_boundary_example']['timestamp']}, {metrics['near_boundary_example']['usage_kwh']:.2f} кВт·ч и {metrics['near_boundary_example']['reactive_kvarh']:.2f} квар·ч; модель относит его к режиму «{metrics['near_boundary_example']['mode']}». Для такого интервала стоит смотреть соседние измерения, а не принимать решение по одной метке.

## Пример применения и ошибка входа

Отложенный интервал {demo['timestamp']}: {FEATURES[0]}={demo['usage_kwh']:.2f} кВт·ч, {FEATURES[1]}={demo['reactive_kvarh']:.2f} квар·ч → **{demo['mode']}**. Если отсутствует обязательный признак, функция возвращает понятную ошибку: `{demo['invalid_input_error']}`. Самостоятельная демонстрация находится в `predict.py`.

## Выводы и ограничения

Два измерения позволяют выделить три различимых уровня нагрузки. Энергетик может использовать такую разметку для сводки по времени и разбора нетипичных смен режима. Обнаружение аварии, причин высокой нагрузки или экономического эффекта этими данными не доказано. Данные охватывают один завод и один год; границы кластеров могут сместиться при другом оборудовании, сезоне или тарифном графике. KMeans назначит группу даже необычному, но числовому входу, поэтому перед производственным применением нужен контроль диапазонов и проверка специалистом.

## Воспроизводимость и источники

Команды установки и запуска приведены в `README.md`. `run_analysis.py` воспроизводит графики, числа, модель и этот отчёт. Исходный набор: [UCI, DOI 10.24432/C52G8C]({SOURCE_URL}). Использованы Python {metrics['versions']['python']}, NumPy {metrics['versions']['numpy']}, pandas {metrics['versions']['pandas']}, Matplotlib {metrics['versions']['matplotlib']}, SciPy {metrics['versions']['scipy']}, scikit-learn {metrics['versions']['sklearn']}, joblib {metrics['versions']['joblib']}. Код и текст анализа подготовлены для данного проекта; для разработки использован OpenAI Codex.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT, help="Путь к Steel_Industry.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "results", help="Каталог результатов")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    data, checks = load_and_validate(args.data)
    train = data[data["date"] < pd.Timestamp("2018-07-01")].copy()
    test = data[data["date"] >= pd.Timestamp("2018-07-01")].copy()
    if train.empty or test.empty:
        raise ValueError("Для проверки нужны наблюдения до и после 2018-07-01")
    scaler = StandardScaler().fit(train[FEATURES])
    x_train = scaler.transform(train[FEATURES])
    x_test = scaler.transform(test[FEATURES])

    models = {}
    comparison = {}
    for k in (2, 3, 4):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(x_train)
        models[k] = model
        comparison[str(k)] = {
            "silhouette_train_sample": round(float(silhouette_score(
                x_train, model.labels_, sample_size=2500, random_state=RANDOM_STATE
            )), 5),
            "inertia_train": round(float(model.inertia_), 2),
        }

    model = models[3]
    centers_unsorted = scaler.inverse_transform(model.cluster_centers_)
    order = np.argsort(centers_unsorted[:, 0])
    label_to_rank = {int(label): rank for rank, label in enumerate(order)}
    centers = centers_unsorted[order]
    train_labels = np.array([label_to_rank[int(x)] for x in model.labels_])
    test_labels = np.array([label_to_rank[int(x)] for x in model.predict(x_test)])
    second_fit = KMeans(n_clusters=3, n_init=10, random_state=RANDOM_STATE).fit(x_test)
    stability_ari = float(adjusted_rand_score(model.predict(x_test), second_fit.labels_))
    distances = np.sort(model.transform(x_test), axis=1)
    near_boundary = distances[:, 1] <= 1.2 * distances[:, 0]
    boundary_index = int(np.flatnonzero(near_boundary)[0]) if near_boundary.any() else int(np.argmin(distances[:, 1] / np.maximum(distances[:, 0], 1e-12)))
    boundary_row = test.iloc[boundary_index]

    bundle = {"scaler": scaler, "model": model,
              "label_to_name": {int(label): NAMES[rank] for label, rank in label_to_rank.items()},
              "features": FEATURES, "source": SOURCE_URL}
    joblib.dump(bundle, output / "mode_model.joblib")

    first = test.iloc[0]
    example = {name: float(first[name]) for name in FEATURES}
    try:
        classify_measurement(bundle, {FEATURES[0]: example[FEATURES[0]]})
    except ValueError as exc:
        invalid_error = str(exc)
    else:
        raise AssertionError("Неполный вход должен вызвать ошибку")

    metrics = {
        "data_checks": checks,
        "features": FEATURES,
        "train_rows": len(train), "test_rows": len(test),
        "split_date": "2018-07-01",
        "k_comparison": comparison,
        "selected_k": 3,
        "centers": centers.round(4).tolist(),
        "train_shares_pct": [round(float(np.mean(train_labels == rank) * 100), 3) for rank in range(3)],
        "test_shares_pct": [round(float(np.mean(test_labels == rank) * 100), 3) for rank in range(3)],
        "stability_ari": round(stability_ari, 5),
        "near_boundary_test_count": int(near_boundary.sum()),
        "near_boundary_test_pct": round(float(near_boundary.mean() * 100), 3),
        "near_boundary_example": {
            "timestamp": str(boundary_row["date"]),
            "usage_kwh": float(boundary_row[FEATURES[0]]),
            "reactive_kvarh": float(boundary_row[FEATURES[1]]),
            "mode": NAMES[test_labels[boundary_index]],
        },
        "hourly_profile": {
            status: data.loc[data["WeekStatus"] == status].groupby(data.loc[data["WeekStatus"] == status, "date"].dt.hour)["Usage_kWh"].mean().round(3).tolist()
            for status in ("Weekday", "Weekend")
        },
        "test_weekend_share_by_mode": [round(float(np.mean(test.loc[test_labels == rank, "WeekStatus"] == "Weekend")), 4) for rank in range(3)],
        "demo": {"timestamp": str(first["date"]), "usage_kwh": example[FEATURES[0]],
                 "reactive_kvarh": example[FEATURES[1]],
                 "mode": classify_measurement(bundle, example),
                 "invalid_input_error": invalid_error},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "matplotlib": matplotlib.__version__, "scipy": scipy.__version__,
                     "sklearn": sklearn.__version__, "joblib": joblib.__version__},
    }
    save_figures(data, test, test_labels, centers, comparison, output)
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (PROJECT_DIR / "REPORT.md").write_text(build_report(metrics), encoding="utf-8")
    print(f"Данные: {len(data)} строк; обучение: {len(train)}, проверка: {len(test)}")
    print("Silhouette:", {k: v["silhouette_train_sample"] for k, v in comparison.items()})
    print(f"ARI при повторном обучении на второй половине года: {stability_ari:.3f}")
    print("Пример:", example, "→", metrics["demo"]["mode"])
    print("Некорректный вход:", invalid_error)
    print(f"Результаты: {output}")


if __name__ == "__main__":
    main()
