"""
Изучение структуры данных для прогнозирования аварий.
Анализирует файлы с авариями, техническими характеристиками и операционными данными.
"""
import os
import sys
from pathlib import Path


def _ensure_local_lib():
    root = os.path.dirname(os.path.abspath(__file__))
    local_lib = os.path.join(root, ".venv_lib")
    if os.path.isdir(local_lib) and local_lib not in sys.path:
        sys.path.insert(0, local_lib)


_ensure_local_lib()

import pandas as pd
from openpyxl import load_workbook


def explore_accident_files():
    """Изучить структуру файлов с данными об авариях."""
    print("=" * 80)
    print("АНАЛИЗ ФАЙЛОВ С АВАРИЯМИ")
    print("=" * 80)
    
    stations = ["ТНС16", "ТНС30"]
    years = [2023, 2024, 2025]
    
    for station in stations:
        print(f"\n{'='*80}")
        print(f"СТАНЦИЯ: {station}")
        print(f"{'='*80}")
        
        for year in years:
            file_path = f"Data/{station}/{station} {year}.xlsx"
            if not os.path.exists(file_path):
                print(f"\n⚠️  Файл не найден: {file_path}")
                continue
            
            print(f"\n📄 Файл: {file_path}")
            try:
                # Попробуем прочитать как Excel
                df = pd.read_excel(file_path, sheet_name=None)
                print(f"   Листов в файле: {len(df)}")
                
                for sheet_name, sheet_df in df.items():
                    print(f"\n   📋 Лист: '{sheet_name}'")
                    print(f"      Размер: {sheet_df.shape[0]} строк × {sheet_df.shape[1]} столбцов")
                    print(f"      Столбцы: {list(sheet_df.columns)[:10]}...")
                    print(f"      Первые 3 строки:")
                    print(sheet_df.head(3).to_string())
                    print()
                
                # Также попробуем через openpyxl для более детального анализа
                wb = load_workbook(file_path, data_only=True)
                print(f"   📊 Структура через openpyxl:")
                for sheet_name in wb.sheetnames:
                    ws = wb[sheet_name]
                    print(f"      Лист '{sheet_name}': {ws.max_row} строк, {ws.max_column} столбцов")
                    # Покажем первые несколько строк
                    print(f"      Первые 5 строк:")
                    for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=5, values_only=True), 1):
                        print(f"        {row_idx}: {row[:10]}")
                
            except Exception as e:
                print(f"   ❌ Ошибка при чтении: {e}")


def explore_technical_files():
    """Изучить структуру файлов с техническими характеристиками."""
    print("\n" + "=" * 80)
    print("АНАЛИЗ ФАЙЛОВ С ТЕХНИЧЕСКИМИ ХАРАКТЕРИСТИКАМИ")
    print("=" * 80)
    
    tech_files = [
        "Data/ТНС16/Пл.12А.xlsm",
        "Data/ТНС30/кв.Мончегорский.xlsm"
    ]
    
    for file_path in tech_files:
        if not os.path.exists(file_path):
            print(f"\n⚠️  Файл не найден: {file_path}")
            continue
        
        print(f"\n📄 Файл: {file_path}")
        try:
            # .xlsm файлы могут содержать макросы, но данные читаются так же
            wb = load_workbook(file_path, data_only=True)
            print(f"   Листов в файле: {len(wb.sheetnames)}")
            
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                print(f"\n   📋 Лист: '{sheet_name}'")
                print(f"      Размер: {ws.max_row} строк × {ws.max_column} столбцов")
                
                # Покажем заголовки и первые данные
                print(f"      Первые 10 строк:")
                for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=10, values_only=True), 1):
                    if row_idx == 1:
                        print(f"        [Заголовки] {row[:15]}")
                    else:
                        print(f"        {row_idx}: {row[:15]}")
                
                # Попробуем через pandas
                try:
                    df = pd.read_excel(file_path, sheet_name=sheet_name)
                    print(f"\n      📊 Через pandas:")
                    print(f"         Размер: {df.shape}")
                    print(f"         Столбцы: {list(df.columns)}")
                    print(f"         Первые строки:")
                    print(df.head(3).to_string())
                except Exception as e:
                    print(f"      ⚠️  Pandas не смог прочитать: {e}")
                
        except Exception as e:
            print(f"   ❌ Ошибка при чтении: {e}")


def explore_operational_data_sample():
    """Изучить структуру операционных данных (пример из одного файла)."""
    print("\n" + "=" * 80)
    print("АНАЛИЗ ОПЕРАЦИОННЫХ ДАННЫХ (пример)")
    print("=" * 80)
    
    # Возьмем один файл для примера
    sample_file = "Data/ТНС16/2023/12/ТНС-16 сутки 01.12.2023.xlsx"
    
    if not os.path.exists(sample_file):
        print(f"⚠️  Файл не найден: {sample_file}")
        return
    
    print(f"\n📄 Пример файла: {sample_file}")
    try:
        wb = load_workbook(sample_file, data_only=True)
        print(f"   Листов: {len(wb.sheetnames)}")
        
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            print(f"\n   📋 Лист: '{sheet_name}'")
            print(f"      Размер: {ws.max_row} строк × {ws.max_column} столбцов")
            
            # Покажем структуру
            print(f"      Первые 10 строк:")
            for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=10, values_only=True), 1):
                print(f"        {row_idx}: {row[:10]}")
        
        # Также через pandas
        df = pd.read_excel(sample_file, sheet_name=0, header=5)
        print(f"\n   📊 Через pandas (header=5):")
        print(f"      Размер: {df.shape}")
        print(f"      Столбцы: {list(df.columns)}")
        print(f"      Первые 3 строки:")
        print(df.head(3).to_string())
        
    except Exception as e:
        print(f"   ❌ Ошибка: {e}")


def main():
    """Основная функция для изучения структуры данных."""
    print("\n" + "🔍" * 40)
    print("ИЗУЧЕНИЕ СТРУКТУРЫ ДАННЫХ ДЛЯ ПРОГНОЗИРОВАНИЯ АВАРИЙ")
    print("🔍" * 40)
    
    explore_accident_files()
    explore_technical_files()
    explore_operational_data_sample()
    
    print("\n" + "=" * 80)
    print("✅ Анализ структуры данных завершен!")
    print("=" * 80)


if __name__ == "__main__":
    main()
