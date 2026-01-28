"""
Подготовка данных для прогнозирования аварий на трубах теплоснабжения.
Объединяет: операционные данные, данные об авариях, технические характеристики.
Сохраняет нормализованные данные в JSON для обучения нейросети.
"""
import os
import sys
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def _ensure_local_lib():
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib


class AccidentDataLoader:
    """Загрузка и обработка данных об авариях."""
    
    def __init__(self, data_dir: str = "Data"):
        self.data_dir = data_dir
        self.accidents = []
    
    def load_accidents(self) -> pd.DataFrame:
        """Загрузить все данные об авариях из Excel файлов."""
        stations = ["ТНС16", "ТНС30"]
        years = [2023, 2024, 2025]
        
        all_accidents = []
        
        for station in stations:
            for year in years:
                file_path = os.path.join(self.data_dir, station, f"{station} {year}.xlsx")
                if not os.path.exists(file_path):
                    continue
                
                try:
                    df = pd.read_excel(file_path, sheet_name=0)
                    
                    # Стандартизация столбцов (разные годы могут иметь разные названия)
                    df = self._standardize_columns(df)
                    
                    # Добавить метаданные
                    df['station'] = station
                    df['year'] = year
                    
                    all_accidents.append(df)
                    print(f"✅ Загружено {len(df)} аварий из {file_path}")
                    
                except Exception as e:
                    print(f"⚠️  Ошибка при загрузке {file_path}: {e}")
        
        if not all_accidents:
            return pd.DataFrame()
        
        # Объединить все данные
        accidents_df = pd.concat(all_accidents, ignore_index=True)
        
        # Обработать даты
        accidents_df = self._process_dates(accidents_df)
        
        # Очистить и стандартизировать
        accidents_df = self._clean_accidents(accidents_df)
        
        print(f"\n📊 Всего аварий загружено: {len(accidents_df)}")
        print(f"   По станциям: {accidents_df['station'].value_counts().to_dict()}")
        print(f"   По годам: {accidents_df['year'].value_counts().to_dict()}")
        
        return accidents_df
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Стандартизировать названия столбцов."""
        # Маппинг возможных названий столбцов
        column_mapping = {
            'Дата обнаружения': 'accident_date',
            'Характер повреждения': 'damage_type',
            'Фактическая дата устранения': 'repair_date',
            'Способ устранения дефекта': 'repair_method',
            'Причина дефекта': 'failure_cause',
            'Описание': 'description',
            'Отказавший элемент': 'failed_element',
        }
        
        # Переименовать столбцы
        df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})
        
        return df
    
    def _process_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Обработать даты в данных об авариях."""
        if 'accident_date' in df.columns:
            df['accident_date'] = pd.to_datetime(df['accident_date'], errors='coerce', dayfirst=True)
        
        if 'repair_date' in df.columns:
            df['repair_date'] = pd.to_datetime(df['repair_date'], errors='coerce', dayfirst=True)
        
        # Вычислить время ремонта
        if 'accident_date' in df.columns and 'repair_date' in df.columns:
            df['repair_duration_hours'] = (
                (df['repair_date'] - df['accident_date']).dt.total_seconds() / 3600
            )
        
        return df
    
    def _clean_accidents(self, df: pd.DataFrame) -> pd.DataFrame:
        """Очистить данные об авариях."""
        # Удалить строки без даты
        if 'accident_date' in df.columns:
            df = df.dropna(subset=['accident_date'])
        
        # Заполнить пропуски
        if 'damage_type' in df.columns:
            df['damage_type'] = df['damage_type'].fillna('Неизвестно')
        if 'failure_cause' in df.columns:
            df['failure_cause'] = df['failure_cause'].fillna('Неизвестно')
        
        return df


class TechnicalDataLoader:
    """Загрузка и обработка технических характеристик труб."""
    
    def __init__(self, data_dir: str = "Data"):
        self.data_dir = data_dir
    
    def load_technical_data(self) -> pd.DataFrame:
        """Загрузить технические характеристики из .xlsm файлов."""
        tech_files = {
            "ТНС16": "Data/ТНС16/Пл.12А.xlsm",
            "ТНС30": "Data/ТНС30/кв.Мончегорский.xlsm"
        }
        
        all_technical = []
        
        for station, file_path in tech_files.items():
            if not os.path.exists(file_path):
                continue
            
            try:
                # Читаем через openpyxl для более точного парсинга
                from openpyxl import load_workbook
                wb = load_workbook(file_path, data_only=True)
                ws = wb.active
                
                # Ищем строку с заголовками (обычно строка 8)
                headers = None
                data_start_row = None
                
                for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=20, values_only=True), 1):
                    if row and row[0] and '№ участков' in str(row[0]):
                        # Следующая строка - заголовки
                        next_row = list(ws.iter_rows(min_row=row_idx+1, max_row=row_idx+1, values_only=True))[0]
                        headers = next_row
                        data_start_row = row_idx + 2
                        break
                
                if not headers:
                    print(f"⚠️  Не найдены заголовки в {file_path}")
                    continue
                
                # Читаем данные
                technical_data = []
                for row in ws.iter_rows(min_row=data_start_row, max_row=ws.max_row, values_only=True):
                    if not row[0] or pd.isna(row[0]):  # Пропускаем пустые строки
                        continue
                    
                    # Парсим данные участка
                    segment_data = {
                        'station': station,
                        'segment_id': str(row[0]).strip(),
                        'diameter_supply_mm': self._extract_number(row[1]),
                        'wall_thickness_supply_mm': self._extract_number(row[2]),
                        'steel_grade_supply': str(row[3]).strip() if row[3] else None,
                        'gost_supply': str(row[4]).strip() if row[4] else None,
                        'diameter_return_mm': self._extract_number(row[5]),
                        'wall_thickness_return_mm': self._extract_number(row[6]),
                        'steel_grade_return': str(row[7]).strip() if row[7] else None,
                        'gost_return': str(row[8]).strip() if row[8] else None,
                    }
                    
                    technical_data.append(segment_data)
                
                if technical_data:
                    df = pd.DataFrame(technical_data)
                    all_technical.append(df)
                    print(f"✅ Загружено {len(df)} участков из {file_path}")
                
            except Exception as e:
                print(f"⚠️  Ошибка при загрузке {file_path}: {e}")
                import traceback
                traceback.print_exc()
        
        if not all_technical:
            return pd.DataFrame()
        
        technical_df = pd.concat(all_technical, ignore_index=True)
        print(f"\n📊 Всего участков загружено: {len(technical_df)}")
        
        return technical_df
    
    def _extract_number(self, value) -> Optional[float]:
        """Извлечь число из значения."""
        if pd.isna(value):
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None


class OperationalDataLoader:
    """Загрузка операционных данных (давление, температура, расход)."""
    
    def __init__(self, data_dir: str = "Data"):
        self.data_dir = data_dir
    
    def load_operational_data(self) -> pd.DataFrame:
        """Загрузить операционные данные из суточных файлов."""
        from analyze_tns import find_daily_files, parse_daily_file
        
        daily_files = find_daily_files(self.data_dir)
        print(f"\n📂 Найдено {len(daily_files)} суточных файлов")
        
        all_records = []
        for station, path, year, month in daily_files:
            try:
                recs = parse_daily_file(station, path, year, month)
                all_records.extend(recs)
            except Exception as exc:
                continue
        
        # Конвертируем в DataFrame - читаем напрямую из файлов для получения давлений
        print("   Чтение данных с давлениями...")
        all_data = []
        
        # Ограничим для тестирования (можно убрать для полной обработки)
        # daily_files = daily_files[:100]  # Для теста
        
        for idx, (station, path, year, month) in enumerate(daily_files):
            if (idx + 1) % 100 == 0:
                print(f"      Обработано {idx + 1}/{len(daily_files)} файлов...")
            try:
                df_file = pd.read_excel(path, sheet_name=0, header=5)
                if len(df_file.columns) < 11:
                    continue
                
                # Переименуем колонки
                cols = list(df_file.columns)
                df_file = df_file.rename(columns={
                    cols[0]: "dt",
                    cols[1]: "P1_bar",
                    cols[2]: "T1_C",
                    cols[4]: "V1_m3",
                    cols[6]: "P2_bar",
                    cols[8]: "T2_C",
                    cols[9]: "V2_m3",
                    cols[10]: "Q_Gcal",
                })
                
                # Обработка
                df_file = df_file[["dt", "P1_bar", "T1_C", "V1_m3", "P2_bar", "T2_C", "V2_m3", "Q_Gcal"]]
                df_file = df_file.dropna(subset=["dt"])
                df_file["dt"] = pd.to_datetime(df_file["dt"], dayfirst=True, errors="coerce")
                df_file = df_file.dropna(subset=["dt"])
                
                # Добавить метаданные
                df_file['station'] = station
                df_file['year'] = year
                df_file['month'] = month
                
                all_data.append(df_file)
            except Exception as e:
                continue
        
        if not all_data:
            return pd.DataFrame()
        
        df = pd.concat(all_data, ignore_index=True)
        df = df.rename(columns={'dt': 'datetime'})
        
        print(f"✅ Загружено {len(df)} операционных записей")
        return df


class AccidentPredictionDataPreparer:
    """Подготовка данных для прогнозирования аварий."""
    
    def __init__(self, prediction_horizons: List[int] = [24, 168, 720, 2160]):
        """
        Args:
            prediction_horizons: Горизонты предсказания в часах
            [24ч, 7 дней, 30 дней, 90 дней]
        """
        self.prediction_horizons = prediction_horizons
    
    def create_target_variable(self, 
                              operational_df: pd.DataFrame,
                              accidents_df: pd.DataFrame) -> pd.DataFrame:
        """
        Создать целевую переменную: будет ли авария в следующие N часов.
        """
        print("\n" + "="*80)
        print("СОЗДАНИЕ ЦЕЛЕВОЙ ПЕРЕМЕННОЙ")
        print("="*80)
        
        # Создать копию операционных данных
        df = operational_df.copy()
        df = df.sort_values('datetime').reset_index(drop=True)
        
        # Для каждого горизонта предсказания
        for horizon_hours in self.prediction_horizons:
            target_col = f'accident_in_next_{horizon_hours}h'
            df[target_col] = 0  # По умолчанию нет аварии
            
            # Для каждой аварии
            for _, accident in accidents_df.iterrows():
                accident_time = accident['accident_date']
                station = accident['station']
                
                # Найти все записи этой станции в окне [t - horizon, t]
                mask = (
                    (df['station'] == station) &
                    (df['datetime'] >= accident_time - timedelta(hours=horizon_hours)) &
                    (df['datetime'] < accident_time)
                )
                
                df.loc[mask, target_col] = 1
        
        # Статистика
        print(f"\n📊 Статистика целевых переменных:")
        for horizon_hours in self.prediction_horizons:
            target_col = f'accident_in_next_{horizon_hours}h'
            positive = df[target_col].sum()
            total = len(df)
            print(f"   {horizon_hours}ч: {positive} положительных из {total} ({100*positive/total:.2f}%)")
        
        return df
    
    def engineer_features(self, 
                         operational_df: pd.DataFrame,
                         technical_df: pd.DataFrame,
                         accidents_df: pd.DataFrame) -> pd.DataFrame:
        """Создать признаки для прогнозирования аварий."""
        print("\n" + "="*80)
        print("СОЗДАНИЕ ПРИЗНАКОВ")
        print("="*80)
        
        df = operational_df.copy()
        df = df.sort_values('datetime').reset_index(drop=True)
        
        # === ВРЕМЕННЫЕ ПРИЗНАКИ ===
        print("   [1/5] Временные признаки...")
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['day_of_month'] = df['datetime'].dt.day
        df['month'] = df['datetime'].dt.month
        df['year'] = df['datetime'].dt.year
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
        
        # Циклическое кодирование
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # === ОПЕРАЦИОННЫЕ ПРИЗНАКИ ===
        print("   [2/5] Операционные признаки...")
        df['delta_T'] = df['T1_C'] - df['T2_C']
        df['delta_P'] = df['P1_bar'] - df['P2_bar']
        df['V_diff'] = df['V1_m3'] - df['V2_m3']
        # Избегаем деления на ноль
        v1_safe = df['V1_m3'].copy()
        v1_safe[v1_safe == 0] = np.nan
        df['V_loss_percent'] = (df['V_diff'] / v1_safe * 100).fillna(0)
        
        # === ЛАГОВЫЕ ПРИЗНАКИ ===
        print("   [3/5] Лаговые признаки...")
        for col in ['P1_bar', 'T1_C', 'delta_T', 'V1_m3']:
            for lag in [1, 24, 168]:  # 1ч, 24ч, 7 дней
                df[f'{col}_lag{lag}h'] = df.groupby('station')[col].shift(lag)
        
        # === СКОЛЬЗЯЩИЕ СРЕДНИЕ ===
        print("   [4/5] Скользящие средние...")
        for col in ['P1_bar', 'T1_C', 'delta_T', 'V1_m3']:
            for window in [24, 168]:  # 24ч, 7 дней
                df[f'{col}_rolling_mean_{window}h'] = (
                    df.groupby('station')[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).mean())
                )
                df[f'{col}_rolling_std_{window}h'] = (
                    df.groupby('station')[col]
                    .transform(lambda x: x.rolling(window, min_periods=1).std())
                )
        
        # === ТЕХНИЧЕСКИЕ ПРИЗНАКИ ===
        print("   [5/5] Технические признаки...")
        if not technical_df.empty:
            # Упрощение: используем средние значения по станции
            tech_agg = technical_df.groupby('station').agg({
                'diameter_supply_mm': 'mean',
                'wall_thickness_supply_mm': 'mean',
            }).reset_index()
            
            df = df.merge(tech_agg, on='station', how='left', suffixes=('', '_tech'))
        else:
            df['diameter_supply_mm'] = None
            df['wall_thickness_supply_mm'] = None
        
        # === ИСТОРИЯ АВАРИЙ ===
        print("   [6/6] История аварий...")
        # Количество аварий за последние 30/90/180 дней
        for window_days in [30, 90, 180]:
            col_name = f'accidents_last_{window_days}days'
            df[col_name] = 0
            
            for station in df['station'].unique():
                station_accidents = accidents_df[
                    (accidents_df['station'] == station) &
                    (accidents_df['accident_date'].notna())
                ]
                
                station_mask = df['station'] == station
                for idx in df[station_mask].index:
                    dt = df.loc[idx, 'datetime']
                    window_start = dt - timedelta(days=window_days)
                    
                    count = len(station_accidents[
                        (station_accidents['accident_date'] >= window_start) &
                        (station_accidents['accident_date'] < dt)
                    ])
                    df.loc[idx, col_name] = count
        
        # Кодирование станции
        le_station = LabelEncoder()
        df['station_encoded'] = le_station.fit_transform(df['station'])
        
        print(f"\n✅ Создано {len(df.columns)} признаков")
        
        return df


def normalize_and_save_to_json(df: pd.DataFrame, 
                               output_dir: str = "data/accident_prediction",
                               target_cols: List[str] = None):
    """
    Нормализовать данные и сохранить в JSON.
    
    Args:
        df: DataFrame с признаками и целевыми переменными
        output_dir: Директория для сохранения
        target_cols: Список названий целевых столбцов
    """
    print("\n" + "="*80)
    print("НОРМАЛИЗАЦИЯ И СОХРАНЕНИЕ В JSON")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Разделить на признаки и цели
    if target_cols is None:
        target_cols = [col for col in df.columns if 'accident_in_next' in col]
    
    feature_cols = [col for col in df.columns 
                   if col not in target_cols 
                   and col not in ['datetime', 'station']]
    
    # Удалить столбцы с NaN (лаговые признаки в начале)
    df_clean = df.dropna(subset=feature_cols + target_cols)
    
    print(f"\n📊 Размер данных после очистки: {len(df_clean)} строк")
    print(f"   Признаков: {len(feature_cols)}")
    print(f"   Целевых переменных: {len(target_cols)}")
    
    # Нормализация признаков
    scaler = StandardScaler()
    X = df_clean[feature_cols].fillna(0).values
    X_scaled = scaler.fit_transform(X)
    
    # Сохранить нормализованные данные в JSON
    data_json = {
        'features': X_scaled.tolist(),
        'feature_names': feature_cols,
        'targets': df_clean[target_cols].values.tolist(),
        'target_names': target_cols,
        'metadata': {
            'n_samples': len(df_clean),
            'n_features': len(feature_cols),
            'n_targets': len(target_cols),
            'stations': df_clean['station'].unique().tolist(),
            'date_range': {
                'start': str(df_clean['datetime'].min()),
                'end': str(df_clean['datetime'].max())
            }
        }
    }
    
    # Сохранить JSON
    json_path = os.path.join(output_dir, 'normalized_data.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data_json, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Данные сохранены в: {json_path}")
    print(f"   Размер файла: {os.path.getsize(json_path) / 1024 / 1024:.2f} MB")
    
    # Сохранить scaler
    scaler_path = os.path.join(output_dir, 'feature_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    joblib.dump(feature_cols, os.path.join(output_dir, 'feature_cols.pkl'))
    
    print(f"✅ Scaler сохранен в: {scaler_path}")
    
    # Также сохранить полный DataFrame для анализа
    df_clean.to_csv(os.path.join(output_dir, 'full_data.csv'), index=False)
    print(f"✅ Полные данные сохранены в CSV")
    
    return json_path, scaler_path


def main():
    """Основной pipeline подготовки данных."""
    print("\n" + "🚀" * 40)
    print("ПОДГОТОВКА ДАННЫХ ДЛЯ ПРОГНОЗИРОВАНИЯ АВАРИЙ")
    print("🚀" * 40)
    
    # 1. Загрузить данные об авариях
    print("\n[1/6] Загрузка данных об авариях...")
    accident_loader = AccidentDataLoader()
    accidents_df = accident_loader.load_accidents()
    
    # 2. Загрузить технические характеристики
    print("\n[2/6] Загрузка технических характеристик...")
    tech_loader = TechnicalDataLoader()
    technical_df = tech_loader.load_technical_data()
    
    # 3. Загрузить операционные данные
    print("\n[3/6] Загрузка операционных данных...")
    op_loader = OperationalDataLoader()
    operational_df = op_loader.load_operational_data()
    
    # 4. Создать признаки
    print("\n[4/6] Создание признаков...")
    preparer = AccidentPredictionDataPreparer(
        prediction_horizons=[24, 168, 720, 2160]  # 24ч, 7д, 30д, 90д
    )
    features_df = preparer.engineer_features(
        operational_df, technical_df, accidents_df
    )
    
    # 5. Создать целевую переменную
    print("\n[5/6] Создание целевой переменной...")
    final_df = preparer.create_target_variable(features_df, accidents_df)
    
    # 6. Нормализовать и сохранить в JSON
    print("\n[6/6] Нормализация и сохранение...")
    target_cols = [col for col in final_df.columns if 'accident_in_next' in col]
    json_path, scaler_path = normalize_and_save_to_json(
        final_df, 
        target_cols=target_cols
    )
    
    print("\n" + "="*80)
    print("✅ ПОДГОТОВКА ДАННЫХ ЗАВЕРШЕНА!")
    print("="*80)
    print(f"\n📁 Результаты сохранены в: data/accident_prediction/")
    print(f"   • normalized_data.json - нормализованные данные для ML")
    print(f"   • feature_scaler.pkl - нормализатор признаков")
    print(f"   • full_data.csv - полные данные для анализа")


if __name__ == "__main__":
    main()
