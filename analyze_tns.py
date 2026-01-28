import os
import sys
from dataclasses import dataclass
from typing import List, Tuple


def _project_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _ensure_local_lib() -> None:
    """
    Add local .venv_lib (used in this project) to sys.path if present.
    This allows the script to work both inside Cursor sandbox and on the user's machine.
    """
    root = _project_root()
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import pandas as pd  # noqa: E402


@dataclass
class Record:
    station: str
    year: int
    month: int
    date: pd.Timestamp
    Q_Gcal: float
    V1_m3: float
    V2_m3: float
    T1_C: float
    T2_C: float


def find_daily_files(base_dir: str) -> List[Tuple[str, str, int, int]]:
    """
    Find all daily Excel files that contain 'сутки' in their name.

    Returns a list of tuples: (station, full_path, year, month)
    where station is a folder name like 'ТНС16' or 'ТНС30'.
    """
    result: List[Tuple[str, str, int, int]] = []

    for station in ("ТНС16", "ТНС30"):
        station_dir = os.path.join(base_dir, station)
        if not os.path.isdir(station_dir):
            continue

        for year_name in os.listdir(station_dir):
            year_path = os.path.join(station_dir, year_name)
            if not os.path.isdir(year_path):
                continue
            try:
                year = int(year_name)
            except ValueError:
                continue

            for month_name in os.listdir(year_path):
                month_path = os.path.join(year_path, month_name)
                if not os.path.isdir(month_path):
                    continue
                try:
                    month = int(month_name)
                except ValueError:
                    # skip things like summary .xlsx files at the year root
                    continue

                for fname in os.listdir(month_path):
                    if "сутки" not in fname.lower():
                        continue
                    if not fname.lower().endswith(".xlsx"):
                        continue
                    full_path = os.path.join(month_path, fname)
                    result.append((station, full_path, year, month))

    return sorted(result, key=lambda x: (x[0], x[2], x[3], x[1]))


def parse_daily_file(station: str, path: str, year: int, month: int) -> List[Record]:
    """
    Read one daily Excel file and return a list of hourly records.

    We rely on the header layout observed in the sample:
    - technical header rows above
    - row with Russian descriptions like 'Среднее давление за интервал P1,бар'
      used as the header (header=5 in pandas, 0-based)
    """
    df = pd.read_excel(path, sheet_name=0, header=5)

    # Standardise expected column names by position, to be robust to minor text changes.
    rename_map = {}
    cols = list(df.columns)
    if len(cols) < 11:
        # Unexpected format, skip this file gracefully.
        return []

    rename_map[cols[0]] = "dt"
    rename_map[cols[1]] = "P1_bar"
    rename_map[cols[2]] = "T1_C"
    rename_map[cols[4]] = "V1_m3"
    rename_map[cols[6]] = "P2_bar"
    rename_map[cols[8]] = "T2_C"
    rename_map[cols[9]] = "V2_m3"
    rename_map[cols[10]] = "Q_Gcal"

    df = df.rename(columns=rename_map)

    # Keep only the columns we care about.
    keep_cols = ["dt", "P1_bar", "T1_C", "V1_m3", "P2_bar", "T2_C", "V2_m3", "Q_Gcal"]
    df = df[keep_cols]

    # Drop rows that are fully empty (usually at the bottom) or where dt is NaN.
    df = df.dropna(subset=["dt"])

    # Parse datetime; Excel stores them as strings like '01.12.2023  01:00'.
    df["dt"] = pd.to_datetime(df["dt"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["dt"])

    records: List[Record] = []
    for _, row in df.iterrows():
        records.append(
            Record(
                station=station,
                year=year,
                month=month,
                date=row["dt"],
                Q_Gcal=float(row["Q_Gcal"]) if pd.notna(row["Q_Gcal"]) else 0.0,
                V1_m3=float(row["V1_m3"]) if pd.notna(row["V1_m3"]) else 0.0,
                V2_m3=float(row["V2_m3"]) if pd.notna(row["V2_m3"]) else 0.0,
                T1_C=float(row["T1_C"]) if pd.notna(row["T1_C"]) else float("nan"),
                T2_C=float(row["T2_C"]) if pd.notna(row["T2_C"]) else float("nan"),
            )
        )

    return records


def aggregate(records: List[Record]) -> pd.DataFrame:
    """Aggregate all records to monthly and yearly statistics per station."""
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(
        [
            {
                "station": r.station,
                "year": r.year,
                "month": r.month,
                "date": r.date,
                "Q_Gcal": r.Q_Gcal,
                "V1_m3": r.V1_m3,
                "V2_m3": r.V2_m3,
                "T1_C": r.T1_C,
                "T2_C": r.T2_C,
            }
            for r in records
        ]
    )

    # Monthly aggregates
    monthly = (
        df.groupby(["station", "year", "month"])
        .agg(
            Q_Gcal_sum=("Q_Gcal", "sum"),
            V1_m3_sum=("V1_m3", "sum"),
            V2_m3_sum=("V2_m3", "sum"),
            T1_C_avg=("T1_C", "mean"),
            T2_C_avg=("T2_C", "mean"),
        )
        .reset_index()
        .sort_values(["station", "year", "month"])
    )

    # Yearly aggregates
    yearly = (
        df.groupby(["station", "year"])
        .agg(
            Q_Gcal_sum=("Q_Gcal", "sum"),
            V1_m3_sum=("V1_m3", "sum"),
            V2_m3_sum=("V2_m3", "sum"),
            T1_C_avg=("T1_C", "mean"),
            T2_C_avg=("T2_C", "mean"),
        )
        .reset_index()
        .sort_values(["station", "year"])
    )

    return monthly, yearly


def main() -> None:
    _ensure_local_lib()

    root = _project_root()
    data_dir = os.path.join(root, "Data")

    daily_files = find_daily_files(data_dir)
    print(f"Найдено суточных файлов: {len(daily_files)}")

    all_records: List[Record] = []
    for station, path, year, month in daily_files:
        try:
            recs = parse_daily_file(station, path, year, month)
        except Exception as exc:  # noqa: BLE001
            print(f"Ошибка при разборе файла {path}: {exc}")
            continue
        all_records.extend(recs)

    monthly, yearly = aggregate(all_records)

    # Save aggregated data to CSV files in the project root.
    monthly_path = os.path.join(root, "tns_monthly_summary.csv")
    yearly_path = os.path.join(root, "tns_yearly_summary.csv")
    monthly.to_csv(monthly_path, index=False)
    yearly.to_csv(yearly_path, index=False)

    print(f"Сохранен помесячный итог: {monthly_path}")
    print(f"Сохранен годовой итог: {yearly_path}")

    # Also show краткий вывод в консоль.
    print("\nГодовые итоги по станциям:")
    print(yearly.to_string(index=False))


if __name__ == "__main__":
    main()

