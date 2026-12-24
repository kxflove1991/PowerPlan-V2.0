"""PyPSA expansion and dispatch model with integer thermal unit capacities."""

from __future__ import annotations

from pathlib import Path
import json
import math

import pandas as pd
import pypsa
import xarray as xr


def annuity(rate: float, lifetime: int) -> float:
    if lifetime <= 0:
        raise ValueError("项目寿命必须大于 0")
    if rate == 0:
        return 1.0 / lifetime
    return rate * (1 + rate) ** lifetime / ((1 + rate) ** lifetime - 1)


def _annual_capacity_cost(config: dict, technology: str) -> float:
    costs = config["costs"]
    item = costs[technology]
    crf = annuity(float(costs["discount_rate"]), int(costs["lifetime_years"]))
    if technology == "storage":
        return (
            float(item["power_capex_rmb_per_kw"]) * 1000 * crf
            + float(item["fixed_opex_rmb_per_kw_year"]) * 1000
        )
    return (
        float(item["capex_rmb_per_kw"]) * 1000 * crf
        + float(item["fixed_opex_rmb_per_kw_year"]) * 1000
    )


class PowerPlanModel:
    """Co-optimise renewable, thermal, storage capacity and hourly dispatch."""

    def __init__(self, hourly_inputs: pd.DataFrame, config: dict):
        self.data = hourly_inputs.copy()
        self.config = config
        self.network = pypsa.Network()
        self.solution_status = None
        if len(self.data) != 8760:
            raise ValueError(f"优化模型需要 8760 小时，收到 {len(self.data)}")
        required = {"export_target_mw", "WindPower", "SolarPower"}
        missing = required - set(self.data.columns)
        if missing:
            raise ValueError(f"逐时输入缺少字段: {sorted(missing)}")
        if self.data.index.has_duplicates or not self.data.index.is_monotonic_increasing:
            raise ValueError("逐时输入时间戳必须唯一且递增")
        for col in required:
            if self.data[col].isna().any():
                raise ValueError(f"逐时输入字段 {col} 不能有缺失值")
        if (self.data["export_target_mw"] < 0).any():
            raise ValueError("外送目标应为非负 MW")
        for col in ("WindPower", "SolarPower"):
            if not self.data[col].between(0, 1).all():
                raise ValueError(f"{col} 应为 [0,1] 内的标幺出力")

    def build(self) -> None:
        n = self.network
        n.set_snapshots(self.data.index)
        n.snapshot_weightings = pd.DataFrame(
            {"objective": 1.0, "generators": 1.0, "stores": 1.0},
            index=n.snapshots,
        )
        n.add("Bus", "Base_Bus")
        n.add("Bus", "Export_Bus")
        n.add("Bus", "Battery_Bus")
        n.add(
            "Load",
            "Export_Schedule",
            bus="Export_Bus",
            p_set=self.data["export_target_mw"],
        )

        transmission = self.config["constraints"]["transmission"]
        line_capacity = float(transmission["capacity_mw"])
        line_efficiency = float(transmission.get("efficiency", 1.0))
        if not 0 < line_efficiency <= 1:
            raise ValueError("输电效率必须在 (0,1] 范围内")
        n.add(
            "Link",
            "Transmission_Channel",
            bus0="Base_Bus",
            bus1="Export_Bus",
            p_nom=line_capacity / line_efficiency,
            efficiency=line_efficiency,
        )

        renewable = self.config["renewable_capacity"]
        for name, profile_col, cost_key in (
            ("Wind", "WindPower", "wind"),
            ("Solar", "SolarPower", "solar"),
        ):
            n.add(
                "Generator",
                name,
                bus="Base_Bus",
                p_nom_extendable=True,
                p_nom_min=float(renewable[f"{name.lower()}_min_mw"]),
                p_nom_max=float(renewable[f"{name.lower()}_max_mw"]),
                p_max_pu=self.data[profile_col],
                capital_cost=_annual_capacity_cost(self.config, cost_key),
                marginal_cost=0.0,
            )

        thermal = self.config["constraints"]["thermal"]
        self.thermal_mode = str(thermal.get("mode", "fixed")).lower()
        self.thermal_sizes = [int(size) for size in thermal.get("unit_sizes_mw", [660, 1000])]
        self.thermal_fixed_units = {
            int(size): int(count) for size, count in thermal.get("fixed_units", {}).items()
        }
        if not self.thermal_sizes or any(size <= 0 for size in self.thermal_sizes):
            raise ValueError("unit_sizes_mw 必須列出正整數 MW 機組容量")
        if set(self.thermal_fixed_units) - set(self.thermal_sizes):
            raise ValueError("fixed_units 中的机组容量必须出现在 unit_sizes_mw 中")
        if any(count < 0 for count in self.thermal_fixed_units.values()):
            raise ValueError("固定火电机组台数不能为负")
        if sum(count > 0 for count in self.thermal_fixed_units.values()) > 1:
            raise ValueError("固定火电配置只能选择一种机组容量，不能混用")
        thermal_capacity = sum(
            size * self.thermal_fixed_units.get(size, 0) for size in self.thermal_sizes
        )
        thermal_cost = self.config["costs"]["thermal"]
        thermal_capital_cost = _annual_capacity_cost(self.config, "thermal")
        if self.thermal_mode == "fixed":
            p_min = float(thermal.get("capacity_min_mw", 0))
            p_max = float(thermal.get("capacity_max_mw", float("inf")))
            if not p_min <= thermal_capacity <= p_max:
                raise ValueError(
                    f"固定火电容量 {thermal_capacity} MW 不在设定范围 [{p_min}, {p_max}] MW"
                )
            n.add(
                "Generator",
                "Thermal",
                bus="Base_Bus",
                p_nom=thermal_capacity,
                p_nom_extendable=False,
                capital_cost=thermal_capital_cost,
                marginal_cost=float(thermal_cost["fuel_rmb_per_mwh"]),
            )
        elif self.thermal_mode == "optimize":
            p_min = float(thermal.get("capacity_min_mw", 0))
            p_max = float(thermal.get("capacity_max_mw", line_capacity / line_efficiency))
            if not math.isfinite(p_max) or p_max < p_min:
                raise ValueError("火电优化模式需要有限且不小于下限的 capacity_max_mw")
            n.add(
                "Generator",
                "Thermal",
                bus="Base_Bus",
                p_nom_extendable=True,
                p_nom_min=p_min,
                p_nom_max=p_max,
                capital_cost=thermal_capital_cost,
                marginal_cost=float(thermal_cost["fuel_rmb_per_mwh"]),
            )
        else:
            raise ValueError("thermal.mode 只能是 fixed 或 optimize")

        storage = self.config["constraints"]["storage"]
        storage_cost = self.config["costs"]["storage"]
        eta_charge = float(storage_cost.get("charge_efficiency", 0.927))
        eta_discharge = float(storage_cost.get("discharge_efficiency", 0.927))
        if not (0 < eta_charge <= 1 and 0 < eta_discharge <= 1):
            raise ValueError("储能充、放电效率必须在 (0,1] 范围内")
        power_max = float(storage.get("power_max_mw", line_capacity))
        n.add(
            "Link",
            "Battery_Charge",
            bus0="Base_Bus",
            bus1="Battery_Bus",
            p_nom_extendable=True,
            p_nom_min=float(storage.get("power_min_mw", 0)),
            p_nom_max=power_max,
            efficiency=eta_charge,
        )
        n.add(
            "Link",
            "Battery_Discharge",
            bus0="Battery_Bus",
            bus1="Base_Bus",
            p_nom_extendable=True,
            p_nom_min=float(storage.get("power_min_mw", 0)),
            p_nom_max=power_max,
            efficiency=eta_discharge,
            capital_cost=_annual_capacity_cost(self.config, "storage"),
        )
        energy_capital_cost = (
            float(storage_cost["energy_capex_rmb_per_kwh"]) * 1000
            * annuity(
                float(self.config["costs"]["discount_rate"]),
                int(self.config["costs"]["lifetime_years"]),
            )
        )
        n.add(
            "Store",
            "Battery_Store",
            bus="Battery_Bus",
            e_nom_extendable=True,
            e_nom_min=float(storage.get("energy_min_mwh", 0)),
            e_nom_max=float(storage.get("energy_max_mwh", line_capacity * 4)),
            e_cyclic=True,
            capital_cost=energy_capital_cost,
        )

        penalties = self.config["costs"].get("penalties", {})
        n.add(
            "Generator",
            "Load_Shedding",
            bus="Export_Bus",
            p_nom=float(self.data["export_target_mw"].max()),
            marginal_cost=float(penalties.get("load_shedding_rmb_per_mwh", 100000)),
        )

    def _add_custom_constraints(self) -> None:
        network = self.network
        model = network.model
        constraints = self.config["constraints"]
        thermal = constraints["thermal"]
        storage = constraints["storage"]
        transmission = constraints["transmission"]

        generator_nom = model.variables["Generator-p_nom"]
        if self.thermal_mode == "optimize":
            thermal_nom = generator_nom.sel(name="Thermal")
            max_capacity = float(thermal["capacity_max_mw"])
            unit_sum = 0
            selected_types = []
            for size in self.thermal_sizes:
                max_units = int(math.floor(max_capacity / size))
                units = model.add_variables(
                    lower=0,
                    upper=max_units,
                    integer=True,
                    name=f"thermal_units_{size}_mw",
                )
                selected = model.add_variables(
                    binary=True,
                    name=f"thermal_type_{size}_mw_selected",
                )
                model.add_constraints(
                    units <= max_units * selected,
                    name=f"thermal_units_only_if_{size}_mw_selected",
                )
                selected_types.append(selected)
                unit_sum = unit_sum + size * units
            model.add_constraints(
                sum(selected_types) <= 1,
                name="thermal_select_at_most_one_unit_type",
            )
            model.add_constraints(
                thermal_nom == unit_sum,
                name="thermal_capacity_is_integer_unit_sum",
            )

        wind_nom = generator_nom.sel(name="Wind")
        solar_nom = generator_nom.sel(name="Solar")
        charge_nom = model.variables["Link-p_nom"].sel(name="Battery_Charge")
        discharge_nom = model.variables["Link-p_nom"].sel(name="Battery_Discharge")
        energy_nom = model.variables["Store-e_nom"].sel(name="Battery_Store")
        renewable_nom = wind_nom + solar_nom
        model.add_constraints(
            discharge_nom >= float(storage["min_power_to_renewable_ratio"]) * renewable_nom,
            name="storage_power_ratio_min",
        )
        model.add_constraints(
            discharge_nom <= float(storage["max_power_to_renewable_ratio"]) * renewable_nom,
            name="storage_power_ratio_max",
        )
        model.add_constraints(
            energy_nom >= float(storage["min_duration_hours"]) * discharge_nom,
            name="storage_duration_min",
        )
        model.add_constraints(
            energy_nom <= float(storage["max_duration_hours"]) * discharge_nom,
            name="storage_duration_max",
        )
        model.add_constraints(charge_nom == discharge_nom, name="storage_power_symmetry")

        gen_p = model.variables["Generator-p"]
        gen_dim = next(dim for dim in gen_p.dims if dim != "snapshot")
        wind_p = gen_p.sel({gen_dim: "Wind"})
        solar_p = gen_p.sel({gen_dim: "Solar"})
        shed_p = gen_p.sel({gen_dim: "Load_Shedding"})
        if bool(storage.get("renewable_charging_only", True)):
            link_p = model.variables["Link-p"]
            link_dim = next(dim for dim in link_p.dims if dim != "snapshot")
            battery_charge = link_p.sel({link_dim: "Battery_Charge"})
            model.add_constraints(
                battery_charge <= wind_p + solar_p,
                name="storage_charge_limited_to_renewable_generation",
            )
        weights = xr.DataArray(
            network.snapshot_weightings["generators"].to_numpy(),
            coords={"snapshot": network.snapshots},
            dims=["snapshot"],
        )
        total_target = float(self.data["export_target_mw"].sum())
        total_renewable = ((wind_p + solar_p) * weights).sum()
        model.add_constraints(
            total_renewable
            >= float(transmission.get("min_renewable_share", 0)) * total_target,
            name="minimum_renewable_energy_share",
        )
        max_shed_rate = float(transmission.get("max_load_shedding_rate", 0))
        model.add_constraints(
            (shed_p * weights).sum() <= max_shed_rate * total_target,
            name="maximum_unserved_energy",
        )

        wind_availability = xr.DataArray(
            self.data["WindPower"].to_numpy(),
            coords={"snapshot": network.snapshots},
            dims=["snapshot"],
        )
        solar_availability = xr.DataArray(
            self.data["SolarPower"].to_numpy(),
            coords={"snapshot": network.snapshots},
            dims=["snapshot"],
        )
        available = wind_nom * wind_availability + solar_nom * solar_availability
        curtailment = model.add_variables(
            lower=0,
            coords={"snapshot": network.snapshots},
            dims=["snapshot"],
            name="renewable_curtailment",
        )
        model.add_constraints(
            curtailment == available - wind_p - solar_p,
            name="renewable_curtailment_definition",
        )
        curtailed_total = (curtailment * weights).sum()
        available_total = (available * weights).sum()
        model.add_constraints(
            curtailed_total
            <= float(transmission.get("max_curtailment_rate", 1.0)) * available_total,
            name="maximum_renewable_curtailment",
        )
        curtail_penalty = float(
            self.config["costs"].get("penalties", {}).get("curtailment_rmb_per_mwh", 0)
        )
        if curtail_penalty:
            model.objective = model.objective + curtail_penalty * curtailed_total

        min_hours = float(transmission.get("min_utilization_hours", 0))
        if min_hours > 0:
            link_p = model.variables["Link-p"]
            link_dim = next(dim for dim in link_p.dims if dim != "snapshot")
            line_input = link_p.sel({link_dim: "Transmission_Channel"})
            efficiency = float(transmission.get("efficiency", 1.0))
            capacity = float(transmission["capacity_mw"])
            model.add_constraints(
                (line_input * weights).sum() * efficiency >= min_hours * capacity,
                name="minimum_transmission_utilization_hours",
            )

    def solve(self):
        self.network.optimize.create_model()
        self._add_custom_constraints()
        settings = self.config.get("settings", {})
        self.solution_status = self.network.optimize.solve_model(
            solver_name=settings.get("solver", "highs"),
            solver_options=settings.get("solver_options", {}),
        )
        status_text = (
            " ".join(str(part) for part in self.solution_status).lower()
            if isinstance(self.solution_status, tuple)
            else str(self.solution_status).lower()
        )
        if "optimal" not in status_text:
            raise RuntimeError(f"优化求解未达到最优状态: {self.solution_status}")
        return self.solution_status

    def export(self, output_dir: str | Path) -> dict:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        network = self.network
        weights = network.snapshot_weightings["generators"]
        generation = network.generators_t.p
        load = self.data["export_target_mw"]
        line_efficiency = float(
            self.config["constraints"]["transmission"].get("efficiency", 1.0)
        )
        line_input = network.links_t.p0["Transmission_Channel"]
        exported = line_input * line_efficiency
        wind_capacity = float(network.generators.at["Wind", "p_nom_opt"])
        solar_capacity = float(network.generators.at["Solar", "p_nom_opt"])
        thermal_capacity = float(network.generators.at["Thermal", "p_nom_opt"])
        storage_power = float(network.links.at["Battery_Discharge", "p_nom_opt"])
        storage_energy = float(network.stores.at["Battery_Store", "e_nom_opt"])

        dispatch = pd.DataFrame(
            {
                "export_target_mw": load,
                "export_actual_mw": exported,
                "unserved_mw": generation["Load_Shedding"],
                "wind_available_mw": wind_capacity * self.data["WindPower"],
                "solar_available_mw": solar_capacity * self.data["SolarPower"],
                "wind_generation_mw": generation["Wind"],
                "solar_generation_mw": generation["Solar"],
                "thermal_generation_mw": generation["Thermal"],
                "battery_charge_mw": network.links_t.p0["Battery_Charge"],
                "battery_discharge_mw": -network.links_t.p1["Battery_Discharge"],
                "battery_soc_mwh": network.stores_t.e["Battery_Store"],
            },
            index=self.data.index,
        )
        dispatch["curtailment_mw"] = (
            dispatch["wind_available_mw"]
            + dispatch["solar_available_mw"]
            - dispatch["wind_generation_mw"]
            - dispatch["solar_generation_mw"]
        ).clip(lower=0)
        dispatch.to_csv(out / "hourly_dispatch.csv", index_label="datetime")
        monthly = dispatch.drop(columns=["battery_soc_mwh"]).resample("MS").sum(numeric_only=True)
        monthly["battery_soc_mean_mwh"] = dispatch["battery_soc_mwh"].resample("MS").mean()
        monthly["battery_soc_min_mwh"] = dispatch["battery_soc_mwh"].resample("MS").min()
        monthly["battery_soc_max_mwh"] = dispatch["battery_soc_mwh"].resample("MS").max()
        monthly.to_csv(out / "monthly_summary.csv", index_label="month_start")

        energy = dispatch.drop(columns=["battery_soc_mwh"]).sum(numeric_only=True)
        target_mwh = float(load.sum())
        delivered_mwh = float(dispatch["export_actual_mw"].sum())
        capacity = float(self.config["constraints"]["transmission"]["capacity_mw"])
        available_re = float(
            (dispatch["wind_available_mw"] + dispatch["solar_available_mw"]).sum()
        )
        curtailed = float(dispatch["curtailment_mw"].sum())
        costs = self.config["costs"]
        crf = annuity(float(costs["discount_rate"]), int(costs["lifetime_years"]))

        def annual_cost(capacity_mw, entry, capex_key, opex_key):
            return capacity_mw * (
                float(entry[capex_key]) * 1000 * crf
                + float(entry[opex_key]) * 1000
            )

        cost_breakdown = {
            "wind_annualized_capex_and_fixed_opex_rmb": annual_cost(
                wind_capacity, costs["wind"], "capex_rmb_per_kw", "fixed_opex_rmb_per_kw_year"
            ),
            "solar_annualized_capex_and_fixed_opex_rmb": annual_cost(
                solar_capacity, costs["solar"], "capex_rmb_per_kw", "fixed_opex_rmb_per_kw_year"
            ),
            "thermal_annualized_capex_and_fixed_opex_rmb": annual_cost(
                thermal_capacity, costs["thermal"], "capex_rmb_per_kw", "fixed_opex_rmb_per_kw_year"
            ),
            "storage_power_annualized_cost_rmb": annual_cost(
                storage_power, costs["storage"], "power_capex_rmb_per_kw", "fixed_opex_rmb_per_kw_year"
            ),
            "storage_energy_annualized_capex_rmb": (
                storage_energy * float(costs["storage"]["energy_capex_rmb_per_kwh"]) * 1000 * crf
            ),
            "thermal_fuel_cost_rmb": float(
                (dispatch["thermal_generation_mw"] * weights).sum()
                * float(costs["thermal"]["fuel_rmb_per_mwh"])
            ),
            "load_shedding_penalty_rmb": float(
                (dispatch["unserved_mw"] * weights).sum()
                * float(costs.get("penalties", {}).get("load_shedding_rmb_per_mwh", 0))
            ),
            "curtailment_penalty_rmb": curtailed
            * float(costs.get("penalties", {}).get("curtailment_rmb_per_mwh", 0)),
        }
        total_cost = float(sum(cost_breakdown.values()))

        if self.thermal_mode == "fixed":
            unit_counts = {
                f"{size}_mw": int(self.thermal_fixed_units.get(size, 0))
                for size in self.thermal_sizes
            }
        else:
            unit_counts = {}
            for size in self.thermal_sizes:
                value = network.model.variables[f"thermal_units_{size}_mw"].solution
                unit_counts[f"{size}_mw"] = int(round(float(value)))

        renewable_generation = float(
            energy["wind_generation_mw"] + energy["solar_generation_mw"]
        )
        summary = {
            "solver_status": str(self.solution_status),
            "capacities_mw": {
                "wind": wind_capacity,
                "solar": solar_capacity,
                "thermal": thermal_capacity,
                "storage_power": storage_power,
                "storage_energy": storage_energy,
            },
            "thermal_units": unit_counts,
            "annual_energy_mwh": {
                "export_target": target_mwh,
                "export_delivered": delivered_mwh,
                "wind_generation": float(energy["wind_generation_mw"]),
                "solar_generation": float(energy["solar_generation_mw"]),
                "thermal_generation": float(energy["thermal_generation_mw"]),
                "storage_charge": float(energy["battery_charge_mw"]),
                "storage_discharge": float(energy["battery_discharge_mw"]),
                "renewable_available": available_re,
                "curtailment": curtailed,
                "unserved": float(energy["unserved_mw"]),
            },
            "metrics": {
                "transmission_utilization_hours": delivered_mwh / capacity if capacity else 0,
                "renewable_share_of_export_target": renewable_generation / target_mwh if target_mwh else 0,
                "curtailment_rate": curtailed / available_re if available_re else 0,
                "unserved_rate": float(energy["unserved_mw"]) / target_mwh if target_mwh else 0,
                "system_cost_rmb_per_mwh_delivered": total_cost / delivered_mwh if delivered_mwh else None,
            },
            "costs_annual_rmb": cost_breakdown,
            "model_scope": {
                "time_resolution": "hourly",
                "hours": int(len(dispatch)),
                "thermal_unit_sizes_mw": self.thermal_sizes,
                "thermal_commitment_constraints": False,
                "transmission_flow_is_receiving_end": True,
            },
        }
        (out / "optimization_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        unit_cost = summary["metrics"]["system_cost_rmb_per_mwh_delivered"]
        report = [
            "PowerPlan 2.0 年度电源配置结果",
            f"状态: {self.solution_status}",
            f"风电: {wind_capacity:.1f} MW",
            f"光伏: {solar_capacity:.1f} MW",
            f"火电: {thermal_capacity:.1f} MW; 机组台数 {unit_counts}",
            f"储能: {storage_power:.1f} MW / {storage_energy:.1f} MWh",
            f"外送电量: {delivered_mwh:,.1f} MWh",
            f"通道利用小时: {summary['metrics']['transmission_utilization_hours']:.1f} h",
            f"风光可用电量: {available_re:,.1f} MWh",
            f"弃电量/率: {curtailed:,.1f} MWh / {summary['metrics']['curtailment_rate']:.2%}",
            f"缺电量/率: {energy['unserved_mw']:,.1f} MWh / {summary['metrics']['unserved_rate']:.2%}",
            f"年化系统成本: {total_cost:,.0f} 元",
            f"单位外送成本: {unit_cost:.2f} 元/MWh" if unit_cost is not None else "单位外送成本: 无可交付电量",
        ]
        (out / "final_report.txt").write_text("\n".join(report), encoding="utf-8")
        return summary

