import os
import csv
import requests
import pandas as pd

INPUT_CSV = "life_expectancy_2019.csv"
OUTPUT_CSV = "life_expectancy_analysis_2019.csv"
INDICATOR_URL = (
    "https://api.worldbank.org/v2/country/all/indicator/SP.DYN.LE00.IN"
    "?date=2019&format=json&per_page=500"
)


def ensure_input_csv(filename: str) -> None:
    """Створює вхідний CSV-файл із API Світового банку, якщо він відсутній."""
    if os.path.exists(filename):
        return

    response = requests.get(INDICATOR_URL, timeout=15)
    response.raise_for_status()
    payload = response.json()

    rows = []
    for item in payload[1]:
        if item.get("value") is not None:
            rows.append([
                item["country"]["value"],
                item["date"],
                round(float(item["value"]), 2),
            ])

    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Country", "Year", "Life expectancy at birth, total (years)"])
        writer.writerows(rows)


def main():
    try:
        ensure_input_csv(INPUT_CSV)

        # 1. Завантаження CSV та перетворення у DataFrame
        df = pd.read_csv(INPUT_CSV, encoding="utf-8")

        # 2. Базовий аналіз даних
        print("=== Базова інформація про DataFrame ===")
        print("Розмір (рядки, стовпці):", df.shape)
        print("\nПерші 5 рядків:")
        print(df.head())
        print("\nТипи даних та пропуски:")
        print(df.info())
        print("\nОписова статистика:")
        print(df.describe(include="all"))

        # 3. Попереднє оброблення даних та додавання нових показників
        value_col = "Life expectancy at birth, total (years)"
        df["Country"] = df["Country"].astype(str).str.strip()
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")

        df = df.dropna(subset=["Country", "Year", value_col]).drop_duplicates(
            subset=["Country", "Year"]
        ).copy()

        # Нові показники: відхилення від середнього значення та категорія тривалості життя
        mean_val = df[value_col].mean()
        df["Diff_from_mean"] = (df[value_col] - mean_val).round(2)
        df["Longevity_category"] = pd.cut(
            df[value_col],
            bins=[0, 65, 75, 120],
            labels=["Low (<65)", "Medium (65-75)", "High (>75)"],
        )

        # 4. Фільтрація та сортування (країни з показником вище середнього, за спаданням)
        filtered_sorted_df = df[df[value_col] > mean_val].sort_values(
            by=value_col, ascending=False
        ).reset_index(drop=True)

        print(f"\n=== Країни з показником вище середнього ({mean_val:.2f} років), топ-10 ===")
        print(filtered_sorted_df.head(10))

        # 5. Групування та агрегація за категоріями тривалості життя
        grouped_df = (
            df.groupby("Longevity_category", observed=False)[value_col]
            .agg(
                countries_count="count",
                mean_life_expectancy="mean",
                min_life_expectancy="min",
                max_life_expectancy="max",
            )
            .round(2)
            .reset_index()
        )

        print("\n=== Групування та агрегація за категоріями ===")
        print(grouped_df)

        # 6. Збереження результатів аналізу у новий CSV-файл
        filtered_sorted_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
        print(f"\nРезультати аналізу збережено у файл: {OUTPUT_CSV}")

    except FileNotFoundError:
        print(f"Помилка: файл '{INPUT_CSV}' не знайдено.")
    except pd.errors.EmptyDataError:
        print(f"Помилка: файл '{INPUT_CSV}' порожній.")
    except Exception as e:
        print(f"Виникла помилка під час виконання аналізу: {e}")


if __name__ == "__main__":
    main()