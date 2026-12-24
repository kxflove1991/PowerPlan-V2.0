"""Load and expand export schedules into an hourly positive-MW series."""

from __future__ import annotations

from pathlib import Path
import calendar

import numpy as np
import pandas as pd


UNIT_TO_MW = {
    "mw": 1.0,
    "兆瓦": 1.0,
    "kw": 0.001,
    "千瓦": 0.001,
    "万千瓦": 10.0,
    "万kw": 10.0,
}


def _read_csv(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到外送曲线文件: {file_path}")
    return pd.read_csv(file_path, encoding="utf-8-sig")


def _hour_number(value: object, zero_based: bool) -> int:
    """Return zero-based hour; accepts HH:MM or numeric 0..23/1..24 labels."""
    text = str(value).strip()
    if ":" in text:
        hour = int(text.split(":", 1)[0])
        if not 0 <= hour <= 23:
            raise ValueError(f"无效小时标签: {value}")
        return hour
    number = int(float(text))
    if zero_based and 0 <= number <= 23:
        return number
    if not zero_based and 1 <= number <= 24:
        return number - 1
    raise ValueError(f"小时应为 1..24 或 HH:MM，得到 {value}")


def _monthly_profile(path: str | Path, year: int, unit: str) -> pd.Series:
    frame = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    if frame.shape != (24, 12):
        raise ValueError(f"月小时外送曲线应为 24 行×12 列，实际为 {frame.shape}")

    month_values = []
    for column in frame.columns:
        digits = "".join(ch for ch in str(column).strip() if ch.isdigit())
        if not digits:
            raise ValueError(f"无法从列名解析月份: {column}")
        month_values.append(int(digits))
    if sorted(month_values) != list(range(1, 13)):
        raise ValueError("月小时曲线列需完整覆盖 1 至 12 月")
    frame.columns = month_values
    frame = frame.reindex(sorted(frame.columns), axis=1)

    numeric_labels = all(str(value).strip().replace(".0", "").isdigit() for value in frame.index)
    zero_based = numeric_labels and any(int(float(value)) == 0 for value in frame.index)
    hours = [_hour_number(value, zero_based=zero_based) for value in frame.index]
    if sorted(hours) != list(range(24)):
        raise ValueError("月小时曲线行需完整覆盖 24 个小时且不能重复")
    frame.index = hours
    frame = frame.sort_index().apply(pd.to_numeric, errors="raise")

    unit_key = unit.strip().lower()
    if unit_key not in UNIT_TO_MW:
        raise ValueError(f"不支持的负荷单位 {unit!r}; 支持 MW、kW、万千瓦")
    values_mw = frame * UNIT_TO_MW[unit_key]
    if not np.isfinite(values_mw.to_numpy()).all() or (values_mw < 0).any().any():
        raise ValueError("外送曲线必须是有限的非负功率值")

    periods = 8784 if calendar.isleap(year) else 8760
    index = pd.date_range(f"{year}-01-01 00:00", periods=periods, freq="h")
    if calendar.isleap(year):
        index = index[~((index.month == 2) & (index.day == 29))]
    output = pd.Series(
        [values_mw.at[stamp.hour, stamp.month] for stamp in index],
        index=index,
        name="export_target_mw",
        dtype=float,
    )
    return output


def _hourly_profile(path: str | Path, year: int, config: dict, timezone: str) -> pd.Series:
    frame = _read_csv(path)
    time_col = config.get("time_column", "datetime")
    power_col = config.get("power_column", "export_mw")
    if time_col not in frame or power_col not in frame:
        raise ValueError(f"逐时外送曲线必须包含 {time_col!r} 与 {power_col!r}")
    index = pd.DatetimeIndex(pd.to_datetime(frame[time_col], errors="raise"))
    if index.tz is not None:
        index = index.tz_convert(timezone).tz_localize(None)
    values = pd.to_numeric(frame[power_col], errors="raise").to_numpy(dtype=float)
    sign = config.get("input_sign", "positive").lower()
    if sign == "negative":
        values = -values
    elif sign != "positive":
        raise ValueError("input_sign 只能是 positive 或 negative")

    unit_key = config.get("load_unit", "MW").strip().lower()
    if unit_key not in UNIT_TO_MW:
        raise ValueError(f"不支持的负荷单位 {unit_key!r}")
    series = pd.Series(values * UNIT_TO_MW[unit_key], index=index, name="export_target_mw")
    series = series.loc[series.index.year == year].sort_index()
    if series.index.has_duplicates:
        raise ValueError("逐时外送曲线时间戳有重复值")
    periods = 8784 if calendar.isleap(year) else 8760
    expected = pd.date_range(f"{year}-01-01", periods=periods, freq="h")
    if calendar.isleap(year):
        expected = expected[~((expected.month == 2) & (expected.day == 29))]
    series = series.reindex(expected)
    if series.isna().any():
        raise ValueError(f"逐时外送曲线缺少 {int(series.isna().sum())} 个目标年份小时")
    if not np.isfinite(series.to_numpy()).all() or (series < 0).any():
        raise ValueError("外送目标转换后必须是有限的非负 MW")
    return series


def load_export_profile(path: str | Path, config: dict, year: int, timezone: str) -> pd.Series:
    """Read a monthly template or hourly schedule and return 8760 positive MW values."""
    profile_format = config.get("format", "monthly_24x12").lower()
    if profile_format == "monthly_24x12":
        series = _monthly_profile(path, year, config.get("load_unit", "MW"))
    elif profile_format == "hourly":
        series = _hourly_profile(path, year, config, timezone)
    else:
        raise ValueError("export_profile.format 只能是 monthly_24x12 或 hourly")
    if len(series) != 8760:
        raise ValueError(f"目标年份应为 8760 小时，实际为 {len(series)}")
    return series

