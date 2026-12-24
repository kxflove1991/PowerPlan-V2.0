"""Command-line entry point for PowerPlan 2.0."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from src.load_profile import load_export_profile
from src.optimization import PowerPlanModel
from src.resources import (
    fetch_pvgis_weather,
    load_availability_csv,
    load_weather_csv,
    save_resource_outputs,
    simulate_availability,
)


ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("powerplan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PowerPlan 2.0 外送基地电源优化")
    parser.add_argument("--config", default="config/config.yaml", help="YAML 配置路径")
    parser.add_argument("--weather-csv", help="本地逐时天气 CSV；字段支持 G(h), Gb(n), Gd(h), T2m, WS10m")
    parser.add_argument("--availability-csv", help="已有风光标幺出力 CSV；传入后跳过资源模拟")
    parser.add_argument("--output-dir", help="覆盖 YAML 中的结果目录")
    parser.add_argument("--year", type=int, help="覆盖资源和外送曲线年份")
    parser.add_argument("--thermal-mode", choices=["fixed", "optimize"], help="覆盖火电配置模式")
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config_path = resolve_path(args.config)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    settings = config.setdefault("settings", {})
    timezone = settings.get("timezone", "Asia/Shanghai")
    resource_config = config["resource"]
    if args.year is not None:
        resource_config["year"] = args.year
    resource_config["timezone"] = timezone
    if args.thermal_mode is not None:
        config["constraints"]["thermal"]["mode"] = args.thermal_mode

    output_dir = resolve_path(args.output_dir or settings.get("results_dir", "results"))
    output_dir.mkdir(parents=True, exist_ok=True)
    year = int(resource_config["year"])

    weather = None
    if args.availability_csv:
        availability = load_availability_csv(resolve_path(args.availability_csv), year, timezone)
        assessment = {
            "year": year,
            "data_source": "user supplied per-unit availability CSV",
            "hours": len(availability),
            "solar": {
                "specific_generation_mwh_per_mw": float(availability["SolarPower"].sum()),
                "capacity_factor": float(availability["SolarPower"].mean()),
            },
            "wind": {
                "specific_generation_mwh_per_mw": float(availability["WindPower"].sum()),
                "capacity_factor": float(availability["WindPower"].mean()),
            },
            "resource_model": "precomputed p.u. profiles; raw resource weather unavailable",
        }
    else:
        if args.weather_csv:
            weather = load_weather_csv(resolve_path(args.weather_csv), year, timezone)
            source_metadata = {"source": "user supplied local weather CSV"}
        else:
            weather, source_metadata = fetch_pvgis_weather(resource_config, timezone)
        availability, assessment = simulate_availability(weather, resource_config)
        assessment["source_metadata"] = str(source_metadata)

    save_resource_outputs(weather, availability, assessment, output_dir)
    availability.to_csv(output_dir / "renewable_availability.csv", index_label="datetime")

    profile_config = config["export_profile"]
    profile_path = resolve_path(profile_config["path"])
    export_target = load_export_profile(profile_path, profile_config, year, timezone)
    inputs = pd.DataFrame(
        {
            "export_target_mw": export_target,
            "WindPower": availability["WindPower"],
            "SolarPower": availability["SolarPower"],
        },
        index=export_target.index,
    )
    if inputs.isna().any().any():
        raise ValueError("外送曲线与风光可用出力时间戳未对齐")
    inputs.to_csv(output_dir / "hourly_inputs.csv", index_label="datetime")

    model = PowerPlanModel(inputs, config)
    model.build()
    status = model.solve()
    result = model.export(output_dir)
    LOGGER.info("优化完成: %s", status)
    LOGGER.info(
        "结果摘要: %s",
        json.dumps(result["capacities_mw"], ensure_ascii=False),
    )


if __name__ == "__main__":
    main()

