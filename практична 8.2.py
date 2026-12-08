import matplotlib.pyplot as plt
import pandas as pd

plt.style.use("ggplot")
plt.rcParams["figure.figsize"] = (12, 5)

file_path = "montreal_cyclistes.csv"


def load_montreal_csv(path: str) -> pd.DataFrame:
  last_err = None
  for enc in ("utf-8-sig", "utf-8", "latin1"):
    for sep in (",", ";"):
      try:
        temp = pd.read_csv(path, sep=sep, encoding=enc, low_memory=False)
        if temp.shape[1] > 1:
          return temp
      except Exception as e:
        last_err = e
  raise ValueError(
      f"Не вдалося прочитати файл '{path}'. Остання помилка: {last_err}"
  )


df = load_montreal_csv(file_path)

# Визначення стовпця дати/періоду
date_col = next(
    (col for col in df.columns if col.strip().lower() in {"periode", "date"}),
    df.columns[0],
)
df[date_col] = pd.to_datetime(df[date_col], utc=True, errors="coerce")
df = df.dropna(subset=[date_col]).copy()

# За бажанням: переводимо в часовий пояс Монреаля і прибираємо tz-info для зручності
df[date_col] = df[date_col].dt.tz_convert("America/Toronto").dt.tz_localize(None)
df = df.dropna(subset=[date_col]).copy()

# Фільтрація за 2010 рік
df_2010 = df[df[date_col].dt.year == 2010].copy()

if df_2010.empty:
  available_years = sorted(df[date_col].dt.year.dropna().unique().tolist())
  print(
      f"Увага: у файлі немає записів за 2010 рік. Доступні роки:"
      f" {available_years}"
  )
  target_year = available_years[-1] if available_years else None
  work_df = (
      df[df[date_col].dt.year == target_year].copy() if target_year else df
  )
else:
  target_year = 2010
  work_df = df_2010

work_df = work_df.sort_values(date_col).reset_index(drop=True)

# 2. Первинний аналіз
print("head()")
print(work_df.head())

print("\ninfo()")
print(work_df.info())

print("\ndescribe()")
print(work_df.describe(include="all"))

# Стовпець кількості ('volume')
vol_col = next(
    (col for col in work_df.columns if col.strip().lower() == "volume"), None
)
if vol_col is None:
  raise KeyError("У файлі не знайдено стовпець 'volume'.")

work_df[vol_col] = pd.to_numeric(work_df[vol_col], errors="coerce").fillna(0)

# Назва велодоріжки / локації (комбінуємо rue_1 та rue_2 або беремо instance)
if {"rue_1", "rue_2"}.issubset(work_df.columns):
  work_df["path_name"] = (
      work_df["rue_1"].fillna("").astype(str).str.strip()
      + " / "
      + work_df["rue_2"].fillna("").astype(str).str.strip()
  ).str.strip(" /")
elif "instance" in work_df.columns:
  work_df["path_name"] = work_df["instance"].astype(str)
else:
  work_df["path_name"] = "Усі велодоріжки"

# 3. Загальна кількість велосипедистів за обраний рік для всіх велодоріжок
total_per_path = (
    work_df.groupby("path_name")[vol_col].sum().sort_values(ascending=False)
)
print(f"\nЗагальна кількість за {target_year} рік по локаціях")
print(total_per_path)
print(f"Загалом за {target_year} рік: {total_per_path.sum():,.0f}")

# 4. Найбільш популярний місяць для 3 обраних локацій
work_df["Month"] = work_df[date_col].dt.month
monthly_by_path = (
    work_df.groupby(["path_name", "Month"])[vol_col].sum().unstack(fill_value=0)
)

top3_paths = list(total_per_path.head(3).index)
print(
    f"\nНайбільш популярний місяць для 3 локацій ({target_year} рік)"
)
for p in top3_paths:
  best_m = int(monthly_by_path.loc[p].idxmax())
  best_val = monthly_by_path.loc[p].max()
  print(f"- {p}: місяць {best_m} ({best_val:,.0f})")

# 5. Динаміка за місяцями для однієї велодоріжки та графік
chosen_path = top3_paths[0]
chosen_series = monthly_by_path.loc[chosen_path].reindex(
    range(1, 13), fill_value=0
)

print(
    f"\nДинаміка за місяцями для '{chosen_path}' ({target_year} рік)"
)
print(chosen_series)

plt.figure(figsize=(10, 5))
plt.plot(
    chosen_series.index, chosen_series.values, marker="o", linewidth=2
)  # графік за місяцями
plt.title(
    f"Кількість велосипедистів за місяцями ({target_year}) — {chosen_path}"
)
plt.xlabel("Місяць")
plt.ylabel("Кількість (volume)")
plt.xticks(range(1, 13))
plt.grid(True)
plt.tight_layout()
plt.show()