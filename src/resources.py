"""PVGIS weather acquisition and hourly wind/PV availability modelling."""

from __future__ import annotations

from pathlib import Path
import json
import logging

import pandas as pd
import pvlib
from pvlib.location import Location
from pvlib.modelchain import ModelChain as PVModelChain
from pvlib.pvsystem import Array, FixedMount, PVSystem
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS
from windpowerlib import ModelChain as WindModelChain
from windpowerlib import WindTurbine

LOGGER = logging.getLogger(__name__)
REQUIRED_WEATHER = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
TURBINE_DIR = Path(__file__).resolve().parents[1] / "data" / "turbines"


def _expected_index(year: int) -> pd.DatetimeIndex:
    end = pd.Timestamp(year, 12, 31)
    periods = 8784 if end.is_leap_year else 8760
    index = pd.date_range(f"{year}-01-01", periods=periods, freq="h")
    return index[~((index.month == 2) & (index.day == 29))]


def _normalize_index(df: pd.DataFrame, year: int, timezone: str) -> pd.DataFrame:
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("天气数据索引必须是时间戳")
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    out.index = out.index.tz_convert(timezone).tz_localize(None)
    out = out.loc[out.index.year == year]
    out = out.loc[~((out.index.month == 2) & (out.index.day == 29))]
    out = out.sort_index()
    if out.index.has_duplicates:
        raise ValueError("天气数据存在重复时间戳")
    out = out.reindex(_expected_index(year))
    missing = [col for col in REQUIRED_WEATHER if col not in out]
    if missing:
        raise ValueError(f"天气数据缺少列: {missing}")
    if out[REQUIRED_WEATHER].isna().any().any():
        missing_count = int(out[REQUIRED_WEATHER].isna().sum().sum())
        raise ValueError(f"天气数据未完整覆盖目标年 8760 小时，缺失值数量={missing_count}")
    return out


def load_weather_csv(path: str | Path, year: int, timezone: str) -> pd.DataFrame:
    weather = pd.read_csv(path, index_col=0, parse_dates=True, comment="#")
    rename = {
        "G(h)": "ghi", "Gb(n)": "dni", "Gd(h)": "dhi",
        "T2m": "temp_air", "WS10m": "wind_speed", "SP": "pressure",
    }
    weather = weather.rename(columns=rename)
    missing = [col for col in REQUIRED_WEATHER if col not in weather]
    if missing:
        raise ValueError(f"本地天气 CSV 缺少列: {missing}")
    for col in REQUIRED_WEATHER + (["pressure"] if "pressure" in weather else []):
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    # A local weather file without a timezone is interpreted as local site time.
    if weather.index.tz is None:
        weather.index = weather.index.tz_localize(timezone)
    weather = _normalize_index(weather, year, timezone)
    if "pressure" not in weather:
        weather["pressure"] = 101325.0
    return weather


def fetch_pvgis_weather(resource_config: dict, timezone: str) -> tuple[pd.DataFrame, dict]:
    """Fetch a surrounding-year window so UTC-to-local conversion keeps all target hours."""
    year = int(resource_config["year"])
    # PVGIS supplies hourly records in UTC; adjacent years cover local Jan 1 and Dec 31.
    first_year = max(2005, year - 1)
    last_year = year + 1
    result = pvlib.iotools.get_pvgis_hourly(
        float(resource_config["latitude"]),
        float(resource_config["longitude"]),
        start=first_year,
        end=last_year,
        raddatabase=resource_config.get("database", "PVGIS-ERA5"),
        map_variables=True,
        timeout=60,
    )
    weather, metadata = result
    rename = {"SP": "pressure"}
    weather = weather.rename(columns=rename)
    if "pressure" not in weather:
        weather["pressure"] = 101325.0
    weather = _normalize_index(weather, year, timezone)
    weather.attrs["source_metadata"] = metadata
    return weather, metadata


def _simulate_pv(weather: pd.DataFrame, resource_config: dict) -> pd.Series:
    pv_config = resource_config.get("pv", {})
    tilt = float(pv_config.get("tilt_deg", abs(float(resource_config["latitude"]))))
    azimuth = float(pv_config.get("azimuth_deg", 180.0))
    dc_ac_ratio = float(pv_config.get("dc_ac_ratio", 1.2))
    inverter_eff = float(pv_config.get("inverter_efficiency", 0.96))
    losses_percent = float(pv_config.get("losses_percent", 14.0))
    location = Location(
        float(resource_config["latitude"]),
        float(resource_config["longitude"]),
        tz=resource_config.get("timezone", "Asia/Shanghai"),
    )
    # Model a 1 MW AC reference plant. The resulting series is capacity-independent p.u.
    array = Array(
        mount=FixedMount(surface_tilt=tilt, surface_azimuth=azimuth),
        module_parameters={"pdc0": 1_000_000.0 * dc_ac_ratio, "gamma_pdc": -0.004},
        temperature_model_parameters=TEMPERATURE_MODEL_PARAMETERS["sapm"]["open_rack_glass_glass"],
    )
    system = PVSystem(
        arrays=[array],
        inverter_parameters={
            "pdc0": 1_000_000.0 / inverter_eff,
            "eta_inv_nom": inverter_eff,
        },
        losses_parameters={"losses": losses_percent},
    )
    chain = PVModelChain(
        system,
        location,
        aoi_model="physical",
        spectral_model="no_loss",
        losses_model="pvwatts",
    )
    chain.run_model(weather[["ghi", "dni", "dhi", "temp_air", "wind_speed"]])
    ac_mw = pd.Series(chain.results.ac, index=weather.index, dtype=float).clip(lower=0) / 1_000_000
    return ac_mw.clip(0, 1).rename("SolarPower")


def _load_turbine_curve(turbine_type: str) -> tuple[pd.DataFrame, float]:
    nominal = {"custom_10mw": 10_000_000.0, "generic_2mw": 2_000_000.0}
    if turbine_type not in nominal:
        raise ValueError(f"不支持的风机类型: {turbine_type}")
    path = TURBINE_DIR / f"{turbine_type}.csv"
    curve = pd.read_csv(path, comment="#")
    if not {"wind_speed", "power"}.issubset(curve.columns):
        raise ValueError(f"风机功率曲线格式无效: {path}")
    return curve.rename(columns={"power": "value"}), nominal[turbine_type]


def _simulate_wind(weather: pd.DataFrame, wind_config: dict) -> pd.Series:
    turbine_type = wind_config.get("turbine_type", "custom_10mw")
    curve, nominal_power = _load_turbine_curve(turbine_type)
    hub_height = float(wind_config.get("hub_height_m", 120))
    measurement_height = float(wind_config.get("measurement_height_m", 10))
    roughness = float(wind_config.get("roughness_length_m", 0.05))
    pressure = weather.get("pressure", pd.Series(101325.0, index=weather.index))
    turbine = WindTurbine(
        hub_height=hub_height,
        nominal_power=nominal_power,
        power_curve=curve,
        power_coefficient_curve=None,
    )
    wind_input = pd.DataFrame(
        {
            ("wind_speed", measurement_height): weather["wind_speed"],
            # windpowerlib expects Kelvin for air temperature.
            ("temperature", 2): weather["temp_air"] + 273.15,
            ("roughness_length", 0): roughness,
            ("pressure", 0): pressure,
        },
        index=weather.index,
    )
    wind_input.columns = pd.MultiIndex.from_tuples(
        wind_input.columns, names=["variable_name", "height"]
    )
    chain = WindModelChain(
        turbine,
        wind_speed_model="logarithmic",
        temperature_model="linear_gradient",
        density_model="ideal_gas",
        power_output_model="power_curve",
        density_correction=bool(wind_config.get("density_correction", True)),
    )
    chain.run_model(wind_input)
    return (chain.power_output / nominal_power).clip(0, 1).rename("WindPower")


def simulate_availability(weather: pd.DataFrame, resource_config: dict) -> tuple[pd.DataFrame, dict]:
    pv = _simulate_pv(weather, resource_config)
    wind_config = resource_config.get("wind", {})
    wind = _simulate_wind(weather, wind_config)
    availability = pd.concat([wind, pv], axis=1)
    availability["GHI_Wm2"] = weather["ghi"]
    availability["WindSpeed10m_ms"] = weather["wind_speed"]
    availability["TempAir_C"] = weather["temp_air"]
    assessment = {
        "year": int(resource_config["year"]),
        "latitude": float(resource_config["latitude"]),
        "longitude": float(resource_config["longitude"]),
        "timezone": resource_config.get("timezone", "Asia/Shanghai"),
        "hours": int(len(weather)),
        "data_source": resource_config.get("database", "local weather CSV"),
        "solar": {
            "annual_irradiation_kwh_m2": float(weather["ghi"].sum() / 1000),
            "specific_generation_mwh_per_mw": float(pv.sum()),
            "capacity_factor": float(pv.mean()),
            "peak_pu": float(pv.max()),
        },
        "wind": {
            "mean_10m_wind_speed_ms": float(weather["wind_speed"].mean()),
            "specific_generation_mwh_per_mw": float(wind.sum()),
            "capacity_factor": float(wind.mean()),
            "peak_pu": float(wind.max()),
        },
        "assumptions": {
            "wind_hub_height_m": float(wind_config.get("hub_height_m", 120)),
            "wind_turbine_type": wind_config.get("turbine_type", "custom_10mw"),
            "wind_density_correction": bool(wind_config.get("density_correction", True)),
            "pv_tilt_deg": float(resource_config.get("pv", {}).get("tilt_deg", abs(float(resource_config["latitude"])))),
            "pv_azimuth_deg": float(resource_config.get("pv", {}).get("azimuth_deg", 180)),
        },
    }
    return availability, assessment


def load_availability_csv(path: str | Path, year: int, timezone: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "Datetime" in frame:
        index = pd.DatetimeIndex(pd.to_datetime(frame.pop("Datetime"), errors="raise"))
    elif "Date" in frame and "Time" in frame:
        date = frame.pop("Date").astype(str).str.strip()
        time = frame.pop("Time").astype(str).str.strip()
        # Some spreadsheet exports prefix hours with a day-like token (e.g. "2 10:00").
        time = time.str.replace(r"^\d+\s+(?=\d{1,2}:\d{2}$)", "", regex=True)
        index = pd.DatetimeIndex(
            pd.to_datetime(date + " " + time, format="mixed", errors="raise")
        )
    else:
        first = frame.columns[0]
        parsed = pd.to_datetime(frame[first], errors="coerce")
        if parsed.notna().all():
            index = pd.DatetimeIndex(parsed)
            frame = frame.drop(columns=[first])
        else:
            index = pd.date_range(f"{year}-01-01", periods=len(frame), freq="h")
    frame = frame.rename(
        columns={"wind_p_max_pu": "WindPower", "solar_p_max_pu": "SolarPower"}
    )
    for column in ("WindPower", "SolarPower"):
        if column not in frame:
            raise ValueError(f"已有风光出力 CSV 缺少列: {column}")
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame.index = index
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert(timezone).tz_localize(None)
    frame = frame.loc[frame.index.year == year]
    frame = frame.loc[~((frame.index.month == 2) & (frame.index.day == 29))]
    frame = frame.sort_index().reindex(_expected_index(year))
    if frame[["WindPower", "SolarPower"]].isna().any().any():
        raise ValueError("风光标幺出力需要完整覆盖目标年份的 8760 小时")
    if not frame[["WindPower", "SolarPower"]].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("风光标幺出力必须位于 [0,1]")
    return frame


def save_resource_outputs(
    weather: pd.DataFrame | None,
    availability: pd.DataFrame,
    assessment: dict,
    output_dir: str | Path,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if weather is not None:
        weather.to_csv(out / "raw_weather.csv", index_label="datetime")
    availability.to_csv(out / "renewable_availability.csv", index_label="datetime")
    (out / "resource_assessment.json").write_text(
        json.dumps(assessment, ensure_ascii=False, indent=2), encoding="utf-8"
    )

