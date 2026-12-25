"""Hourly expansion and dispatch model for a renewable export base."""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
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


def _status_text(status) -> str:
    if isinstance(status, tuple):
        return " ".join(str(part) for part in status).lower()
    return str(status).lower()


class PowerPlanModel:
    """Co-optimise capacity, hourly dispatch, storage and thermal commitment."""

    def __init__(self, hourly_inputs: pd.DataFrame, config: dict):
        self.data = hourly_inputs.copy()
        self.config = config
        self.network = pypsa.Network()
        self.solution_status = None
        self.ratio_bounds_used: dict[str, float] | None = None
        self.green_cost_minimum_rmb: float | None = None
        self.green_cost_ceiling_rmb: float | None = None
        self.green_objective_value: float | None = None
        self.thermal_online_variables: dict[int, object] = {}
        self.thermal_start_variables: dict[int, object] = {}
        self.thermal_stop_variables: dict[int, object] = {}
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

        self._add_thermal_generator(line_capacity, line_efficiency)
        self._add_storage(line_capacity)
        penalties = self.config["costs"].get("penalties", {})
        n.add(
            "Generator",
            "Load_Shedding",
            bus="Export_Bus",
            p_nom=float(self.data["export_target_mw"].max()),
            marginal_cost=float(penalties.get("load_shedding_rmb_per_mwh", 100000)),
        )

    def _add_thermal_generator(self, line_capacity: float, line_efficiency: float) -> None:
        n = self.network
        thermal = self.config["constraints"]["thermal"]
        self.thermal_config = thermal
        self.thermal_mode = str(thermal.get("mode", "fixed")).lower()
        self.thermal_sizes = [int(size) for size in thermal.get("unit_sizes_mw", [660, 1000])]
        self.thermal_fixed_units = {
            int(size): int(count) for size, count in thermal.get("fixed_units", {}).items()
        }
        if not self.thermal_sizes or any(size <= 0 for size in self.thermal_sizes):
            raise ValueError("unit_sizes_mw 必須列出正整数 MW 机组容量")
        if set(self.thermal_fixed_units) - set(self.thermal_sizes):
            raise ValueError("fixed_units 中的机组容量必须出现在 unit_sizes_mw 中")
        if any(count < 0 for count in self.thermal_fixed_units.values()):
            raise ValueError("固定火电机组台数不能为负")
        if sum(count > 0 for count in self.thermal_fixed_units.values()) > 1:
            raise ValueError("固定火电配置只能选择一种机组容量，不能混用")

        fixed_capacity = sum(
            size * self.thermal_fixed_units.get(size, 0) for size in self.thermal_sizes
        )
        self.thermal_fixed_capacity = fixed_capacity
        thermal_cost = self.config["costs"]["thermal"]
        thermal_capital_cost = _annual_capacity_cost(self.config, "thermal")
        if self.thermal_mode == "fixed":
            minimum = float(thermal.get("capacity_min_mw", 0))
            maximum = float(thermal.get("capacity_max_mw", float("inf")))
            if not minimum <= fixed_capacity <= maximum:
                raise ValueError(
                    f"固定火电容量 {fixed_capacity} MW 不在设定范围 [{minimum}, {maximum}] MW"
                )
            capacity_options = {
                "p_nom": fixed_capacity,
                "p_nom_extendable": False,
            }
        elif self.thermal_mode == "optimize":
            minimum = float(thermal.get("capacity_min_mw", 0))
            maximum = float(thermal.get("capacity_max_mw", line_capacity / line_efficiency))
            if not math.isfinite(maximum) or maximum < minimum:
                raise ValueError("火电优化模式需要有限且不小于下限的 capacity_max_mw")
            capacity_options = {
                "p_nom_extendable": True,
                "p_nom_min": minimum,
                "p_nom_max": maximum,
            }
        else:
            raise ValueError("thermal.mode 只能是 fixed 或 optimize")

        n.add(
            "Generator",
            "Thermal",
            bus="Base_Bus",
            capital_cost=thermal_capital_cost,
            marginal_cost=float(thermal_cost["fuel_rmb_per_mwh"]),
            **capacity_options,
        )

    def _add_storage(self, line_capacity: float) -> None:
        n = self.network
        storage = self.config["constraints"]["storage"]
        storage_cost = self.config["costs"]["storage"]
        eta_charge = float(storage_cost.get("charge_efficiency", 0.927))
        eta_discharge = float(storage_cost.get("discharge_efficiency", 0.927))
        if not (0 < eta_charge <= 1 and 0 < eta_discharge <= 1):
            raise ValueError("储能充、放电效率必须在 (0,1] 范围内")
        self.eta_charge = eta_charge
        self.eta_discharge = eta_discharge
        power_min_ac = float(storage.get("power_min_mw", 0))
        power_max_ac = float(storage.get("power_max_mw", line_capacity))
        if power_min_ac < 0 or power_max_ac < power_min_ac:
            raise ValueError("储能功率上下限无效")

        # Storage power is expressed as AC power at the Base_Bus. PyPSA's
        # discharge Link p_nom is on its Battery_Bus input side.
        n.add(
            "Link",
            "Battery_Charge",
            bus0="Base_Bus",
            bus1="Battery_Bus",
            p_nom_extendable=True,
            p_nom_min=power_min_ac,
            p_nom_max=power_max_ac,
            efficiency=eta_charge,
        )
        n.add(
            "Link",
            "Battery_Discharge",
            bus0="Battery_Bus",
            bus1="Base_Bus",
            p_nom_extendable=True,
            p_nom_min=power_min_ac / eta_discharge,
            p_nom_max=power_max_ac / eta_discharge,
            efficiency=eta_discharge,
            capital_cost=_annual_capacity_cost(self.config, "storage") * eta_discharge,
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

    def _ratio_attempts(self) -> list[dict[str, float]]:
        storage = self.config["constraints"]["storage"]
        preference_min = float(storage.get("preferred_min_power_to_renewable_ratio", 0.15))
        preference_max = float(storage.get("preferred_max_power_to_renewable_ratio", 0.20))
        if not 0 <= preference_min <= preference_max:
            raise ValueError("储能偏好比例范围无效")
        enforce_min = bool(storage.get("enforce_min_power_to_renewable_ratio", False))
        base_min = preference_min if enforce_min else 0.0
        attempts = [{"min": base_min, "max": preference_max}]
        for item in storage.get("relaxation_steps", []):
            relaxed_min = float(item.get("min", base_min)) if enforce_min else 0.0
            relaxed_max = float(item["max"])
            if relaxed_max < preference_max or not 0 <= relaxed_min <= relaxed_max:
                raise ValueError("储能比例放宽档位必须不小于默认上限，且上下限有效")
            if relaxed_max > attempts[-1]["max"] or relaxed_min < attempts[-1]["min"]:
                attempts.append({"min": relaxed_min, "max": relaxed_max})
        return attempts

    def _add_custom_constraints(self) -> None:
        network = self.network
        model = network.model
        constraints = self.config["constraints"]
        thermal = constraints["thermal"]
        storage = constraints["storage"]
        transmission = constraints["transmission"]
        snapshots = network.snapshots

        generator_nom = model.variables["Generator-p_nom"]
        if self.thermal_mode == "optimize":
            thermal_nom = generator_nom.sel(name="Thermal")
            max_capacity = float(thermal["capacity_max_mw"])
            unit_sum = 0
            for size in self.thermal_sizes:
                max_units = int(math.floor(max_capacity / size))
                built = model.add_variables(
                    lower=0,
                    upper=max_units,
                    integer=True,
                    name=f"thermal_units_built_{size}_mw",
                )
                selected = model.add_variables(
                    binary=True,
                    name=f"thermal_type_{size}_mw_selected",
                )
                model.add_constraints(
                    built <= max_units * selected,
                    name=f"thermal_units_only_if_{size}_mw_selected",
                )
                self._built_units_by_size = getattr(self, "_built_units_by_size", {})
                self._built_units_by_size[size] = built
                self._thermal_selected_by_size = getattr(self, "_thermal_selected_by_size", {})
                self._thermal_selected_by_size[size] = selected
                unit_sum = unit_sum + size * built
            model.add_constraints(
                sum(self._thermal_selected_by_size.values()) <= 1,
                name="thermal_select_at_most_one_unit_type",
            )
            model.add_constraints(
                thermal_nom == unit_sum,
                name="thermal_capacity_is_integer_unit_sum",
            )
        else:
            thermal_nom = float(self.thermal_fixed_capacity)
            self._built_units_by_size = {
                size: int(self.thermal_fixed_units.get(size, 0))
                for size in self.thermal_sizes
            }

        thermal_operation = thermal.get("operation", {})
        self.thermal_commitment_enabled = bool(thermal_operation.get("enabled", True))
        self.thermal_online_variables = {}
        self.thermal_start_variables = {}
        self.thermal_stop_variables = {}
        if self.thermal_commitment_enabled:
            online_capacity = 0
            previous_online_capacity = 0
            startup_capacity = 0
            shutdown_capacity = 0
            start_cost = float(thermal_operation.get("startup_cost_rmb_per_unit", 0))
            stop_cost = float(thermal_operation.get("shutdown_cost_rmb_per_unit", 0))
            if start_cost < 0 or stop_cost < 0:
                raise ValueError("火电启停成本不能为负")

            for size in self.thermal_sizes:
                max_units = int(math.floor(float(thermal.get("capacity_max_mw", 8000)) / size))
                initial_online = int(
                    thermal_operation.get("initial_online_units", {}).get(size, 0)
                )
                if not 0 <= initial_online <= max_units:
                    raise ValueError(f"{size} MW 机组初始在线台数超出范围")
                online = model.add_variables(
                    lower=0,
                    upper=max_units,
                    integer=True,
                    coords={"snapshot": snapshots},
                    dims=["snapshot"],
                    name=f"thermal_units_online_{size}_mw",
                )
                start = model.add_variables(
                    lower=0,
                    upper=max_units,
                    coords={"snapshot": snapshots},
                    dims=["snapshot"],
                    name=f"thermal_units_start_{size}_mw",
                )
                stop = model.add_variables(
                    lower=0,
                    upper=max_units,
                    coords={"snapshot": snapshots},
                    dims=["snapshot"],
                    name=f"thermal_units_stop_{size}_mw",
                )
                transition_direction = model.add_variables(
                    binary=True,
                    coords={"snapshot": snapshots},
                    dims=["snapshot"],
                    name=f"thermal_transition_direction_{size}_mw",
                )
                built = self._built_units_by_size[size]
                if self.thermal_mode == "optimize":
                    model.add_constraints(
                        built >= initial_online,
                        name=f"thermal_built_gte_initial_online_{size}_mw",
                    )
                elif initial_online > int(built):
                    raise ValueError(
                        f"{size} MW 机组初始在线台数不能超过固定建设台数 {built}"
                    )
                model.add_constraints(online <= built, name=f"thermal_online_lte_built_{size}_mw")
                model.add_constraints(
                    start <= max_units * transition_direction,
                    name=f"thermal_start_direction_link_{size}_mw",
                )
                model.add_constraints(
                    stop <= max_units * (1 - transition_direction),
                    name=f"thermal_stop_direction_link_{size}_mw",
                )
                # Linopy shift(fill_value=<number>) can resolve the number as a
                # variable label. Slice the shifted expression to later hours
                # and state the first-hour transition explicitly.
                previous_online = online.shift(snapshot=1)
                model.add_constraints(
                    online.isel(snapshot=slice(1, None))
                    - previous_online.isel(snapshot=slice(1, None))
                    == start.isel(snapshot=slice(1, None))
                    - stop.isel(snapshot=slice(1, None)),
                    name=f"thermal_unit_transition_{size}_mw_later_hours",
                )
                model.add_constraints(
                    online.isel(snapshot=0) - initial_online
                    == start.isel(snapshot=0) - stop.isel(snapshot=0),
                    name=f"thermal_unit_transition_{size}_mw_first_hour",
                )
                min_up = int(thermal_operation.get("min_up_time_hours", 0))
                min_down = int(thermal_operation.get("min_down_time_hours", 0))
                if min_up < 0 or min_down < 0:
                    raise ValueError("火电最小启停时间不能为负")
                if min_up > 1:
                    model.add_constraints(
                        start.rolling(snapshot=min_up, min_periods=1).sum() <= online,
                        name=f"thermal_min_up_time_{size}_mw",
                    )
                if min_down > 1:
                    model.add_constraints(
                        stop.rolling(snapshot=min_down, min_periods=1).sum() <= built - online,
                        name=f"thermal_min_down_time_{size}_mw",
                    )
                self.thermal_online_variables[size] = online
                self.thermal_start_variables[size] = start
                self.thermal_stop_variables[size] = stop
                online_capacity = online_capacity + size * online
                previous_online_capacity = previous_online_capacity + size * previous_online
                startup_capacity = startup_capacity + size * start
                shutdown_capacity = shutdown_capacity + size * stop

            gen_p = model.variables["Generator-p"]
            gen_dim = next(dim for dim in gen_p.dims if dim != "snapshot")
            thermal_p = gen_p.sel({gen_dim: "Thermal"})
            min_stable = float(thermal_operation.get("minimum_stable_output_pu", thermal.get("minimum_stable_output_pu", 0)))
            if not 0 <= min_stable <= 1:
                raise ValueError("火电最小稳定出力比例必须在 [0,1]")
            model.add_constraints(
                thermal_p >= min_stable * online_capacity,
                name="thermal_minimum_stable_output",
            )
            model.add_constraints(
                thermal_p <= online_capacity,
                name="thermal_output_limited_by_online_units",
            )

            initial_dispatch = float(thermal_operation.get("initial_dispatch_mw", 0))
            if initial_dispatch < 0:
                raise ValueError("火电初始出力不能为负")
            previous_power = thermal_p.shift(snapshot=1)
            ramp_up = thermal_operation.get("ramp_up_pu_per_hour")
            ramp_down = thermal_operation.get("ramp_down_pu_per_hour")
            start_ramp = float(thermal_operation.get("start_ramp_pu", 1.0))
            stop_ramp = float(thermal_operation.get("stop_ramp_pu", 1.0))
            if not 0 <= start_ramp <= 1 or not 0 <= stop_ramp <= 1:
                raise ValueError("火电启停小时出力比例必须在 [0,1]")
            if ramp_up is not None:
                ramp_up = float(ramp_up)
                if ramp_up < 0:
                    raise ValueError("火电上爬坡率不能为负")
                up_limit = ramp_up * previous_online_capacity + start_ramp * startup_capacity
                model.add_constraints(
                    thermal_p.isel(snapshot=slice(1, None))
                    - previous_power.isel(snapshot=slice(1, None))
                    <= up_limit.isel(snapshot=slice(1, None)),
                    name="thermal_ramp_up_later_hours",
                )
                initial_capacity = sum(
                    size * int(thermal_operation.get("initial_online_units", {}).get(size, 0))
                    for size in self.thermal_sizes
                )
                model.add_constraints(
                    thermal_p.isel(snapshot=0) - initial_dispatch
                    <= ramp_up * initial_capacity
                    + start_ramp * startup_capacity.isel(snapshot=0),
                    name="thermal_ramp_up_first_hour",
                )
            if ramp_down is not None:
                ramp_down = float(ramp_down)
                if ramp_down < 0:
                    raise ValueError("火电下爬坡率不能为负")
                down_limit = ramp_down * online_capacity + stop_ramp * shutdown_capacity
                model.add_constraints(
                    previous_power.isel(snapshot=slice(1, None))
                    - thermal_p.isel(snapshot=slice(1, None))
                    <= down_limit.isel(snapshot=slice(1, None)),
                    name="thermal_ramp_down_later_hours",
                )
                model.add_constraints(
                    initial_dispatch - thermal_p.isel(snapshot=0)
                    <= ramp_down * online_capacity.isel(snapshot=0)
                    + stop_ramp * shutdown_capacity.isel(snapshot=0),
                    name="thermal_ramp_down_first_hour",
                )
            if start_cost:
                model.objective = model.objective + start_cost * sum(
                    variable.sum() for variable in self.thermal_start_variables.values()
                )
            if stop_cost:
                model.objective = model.objective + stop_cost * sum(
                    variable.sum() for variable in self.thermal_stop_variables.values()
                )

        wind_nom = generator_nom.sel(name="Wind")
        solar_nom = generator_nom.sel(name="Solar")
        link_p_nom = model.variables["Link-p_nom"]
        charge_nom = link_p_nom.sel(name="Battery_Charge")
        discharge_nom = link_p_nom.sel(name="Battery_Discharge")
        energy_nom = model.variables["Store-e_nom"].sel(name="Battery_Store")
        storage_power_ac = discharge_nom * self.eta_discharge
        renewable_nom = wind_nom + solar_nom

        ratio_bounds = self._active_ratio_bounds
        if bool(storage.get("enforce_min_power_to_renewable_ratio", False)):
            model.add_constraints(
                storage_power_ac >= ratio_bounds["min"] * renewable_nom,
                name="storage_power_ratio_min",
            )
        model.add_constraints(
            storage_power_ac <= ratio_bounds["max"] * renewable_nom,
            name="storage_power_ratio_max",
        )
        min_duration = float(storage.get("min_duration_hours", 4.0))
        max_duration = float(storage.get("max_duration_hours", min_duration))
        if min_duration < 0 or max_duration < min_duration:
            raise ValueError("储能时长范围无效")
        model.add_constraints(
            energy_nom >= min_duration * storage_power_ac,
            name="storage_duration_min",
        )
        model.add_constraints(
            energy_nom <= max_duration * storage_power_ac,
            name="storage_duration_max",
        )
        # Charge and discharge Link capacities use different bus-side units.
        model.add_constraints(
            charge_nom == storage_power_ac,
            name="storage_charge_discharge_ac_power_symmetry",
        )

        gen_p = model.variables["Generator-p"]
        gen_dim = next(dim for dim in gen_p.dims if dim != "snapshot")
        wind_p = gen_p.sel({gen_dim: "Wind"})
        solar_p = gen_p.sel({gen_dim: "Solar"})
        shed_p = gen_p.sel({gen_dim: "Load_Shedding"})
        link_p = model.variables["Link-p"]
        link_dim = next(dim for dim in link_p.dims if dim != "snapshot")
        battery_charge = link_p.sel({link_dim: "Battery_Charge"})
        battery_discharge_internal = link_p.sel({link_dim: "Battery_Discharge"})
        transmission_input = link_p.sel({link_dim: "Transmission_Channel"})

        if bool(storage.get("renewable_charging_only", True)):
            model.add_constraints(
                battery_charge <= wind_p + solar_p,
                name="storage_charge_limited_to_renewable_generation",
            )

        if bool(storage.get("enforce_charge_discharge_exclusivity", True)):
            charge_mode = model.add_variables(
                binary=True,
                coords={"snapshot": snapshots},
                dims=["snapshot"],
                name="battery_charging_mode",
            )
            power_max = float(storage.get("power_max_mw", transmission["capacity_mw"]))
            model.add_constraints(
                battery_charge <= power_max * charge_mode,
                name="battery_charge_mode_limit",
            )
            model.add_constraints(
                battery_discharge_internal
                <= (power_max / self.eta_discharge) * (1 - charge_mode),
                name="battery_discharge_mode_limit",
            )

        weights = xr.DataArray(
            network.snapshot_weightings["generators"].to_numpy(),
            coords={"snapshot": snapshots},
            dims=["snapshot"],
        )
        total_target = float(self.data["export_target_mw"].sum())
        total_renewable_generation = ((wind_p + solar_p) * weights).sum()

        renewable_direct_export = model.add_variables(
            lower=0,
            coords={"snapshot": snapshots},
            dims=["snapshot"],
            name="renewable_direct_export_base_mw",
        )
        renewable_charge = model.add_variables(
            lower=0,
            coords={"snapshot": snapshots},
            dims=["snapshot"],
            name="renewable_battery_charge_mw",
        )
        renewable_discharge_internal = model.add_variables(
            lower=0,
            coords={"snapshot": snapshots},
            dims=["snapshot"],
            name="renewable_battery_discharge_internal_mw",
        )
        renewable_soc = model.add_variables(
            lower=0,
            coords={"snapshot": snapshots},
            dims=["snapshot"],
            name="renewable_battery_soc_mwh",
        )
        store_e = model.variables["Store-e"].sel(name="Battery_Store")
        model.add_constraints(renewable_soc <= store_e, name="renewable_soc_lte_total_soc")
        model.add_constraints(renewable_charge <= battery_charge, name="renewable_charge_lte_total_charge")
        model.add_constraints(
            renewable_charge <= wind_p + solar_p,
            name="renewable_charge_lte_renewable_generation",
        )
        if bool(storage.get("renewable_charging_only", True)):
            model.add_constraints(
                renewable_charge == battery_charge,
                name="all_battery_charging_is_renewable_tagged",
            )
        model.add_constraints(
            renewable_direct_export + renewable_charge == wind_p + solar_p,
            name="renewable_generation_allocation",
        )
        model.add_constraints(
            renewable_discharge_internal <= battery_discharge_internal,
            name="renewable_discharge_lte_total_discharge",
        )
        model.add_constraints(
            renewable_direct_export + self.eta_discharge * renewable_discharge_internal
            <= transmission_input,
            name="renewable_delivery_lte_channel_flow",
        )
        previous_green_soc = renewable_soc.shift(snapshot=1)
        green_soc_balance = (
            renewable_soc - previous_green_soc
            == self.eta_charge * renewable_charge - renewable_discharge_internal
        )
        model.add_constraints(
            green_soc_balance.isel(snapshot=slice(1, None)),
            name="renewable_storage_energy_balance",
        )
        model.add_constraints(
            renewable_soc.isel(snapshot=0) - renewable_soc.isel(snapshot=-1)
            == self.eta_charge * renewable_charge.isel(snapshot=0)
            - renewable_discharge_internal.isel(snapshot=0),
            name="renewable_storage_cyclic_state",
        )

        line_efficiency = float(transmission.get("efficiency", 1.0))
        renewable_received = (
            (line_efficiency * (renewable_direct_export + self.eta_discharge * renewable_discharge_internal))
            * weights
        ).sum()
        share_basis = str(transmission.get("renewable_share_basis", "receiving_end")).lower()
        if share_basis not in {"generation", "receiving_end"}:
            raise ValueError("renewable_share_basis 只能是 generation 或 receiving_end")
        selected_green_energy = (
            total_renewable_generation if share_basis == "generation" else renewable_received
        )
        min_share = float(transmission.get("min_renewable_share", 0.50))
        if not 0 <= min_share <= 1:
            raise ValueError("最低风光占比必须在 [0,1]")
        model.add_constraints(
            selected_green_energy >= min_share * total_target,
            name=f"minimum_renewable_energy_share_{share_basis}",
        )

        max_shed_rate = float(transmission.get("max_load_shedding_rate", 0))
        if max_shed_rate < 0:
            raise ValueError("缺电率上限不能为负")
        if max_shed_rate == 0:
            model.add_constraints(shed_p == 0, name="hourly_zero_load_shedding")
        else:
            model.add_constraints(
                (shed_p * weights).sum() <= max_shed_rate * total_target,
                name="maximum_unserved_energy",
            )

        wind_availability = xr.DataArray(
            self.data["WindPower"].to_numpy(),
            coords={"snapshot": snapshots},
            dims=["snapshot"],
        )
        solar_availability = xr.DataArray(
            self.data["SolarPower"].to_numpy(),
            coords={"snapshot": snapshots},
            dims=["snapshot"],
        )
        available = wind_nom * wind_availability + solar_nom * solar_availability
        curtailment = model.add_variables(
            lower=0,
            coords={"snapshot": snapshots},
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
            model.add_constraints(
                (transmission_input * weights).sum() * line_efficiency
                >= min_hours * float(transmission["capacity_mw"]),
                name="minimum_transmission_utilization_hours",
            )

        self.green_energy_expression = selected_green_energy
        self.green_generation_expression = total_renewable_generation
        self.green_received_expression = renewable_received
        self.renewable_direct_export_variable = renewable_direct_export
        self.renewable_charge_variable = renewable_charge
        self.renewable_discharge_variable = renewable_discharge_internal
        self.renewable_soc_variable = renewable_soc
        self.cost_expression = model.objective.expression

    def solve(self):
        settings = self.config.get("settings", {})
        solver_name = settings.get("solver", "highs")
        solver_options = settings.get("solver_options", {})
        failures = []
        for attempt_index, bounds in enumerate(self._ratio_attempts()):
            self._active_ratio_bounds = bounds
            if attempt_index:
                self.network = pypsa.Network()
                self.build()
            self.network.optimize.create_model()
            self._add_custom_constraints()
            first_status = self.network.optimize.solve_model(
                solver_name=solver_name,
                solver_options=solver_options,
            )
            if "optimal" not in _status_text(first_status):
                failures.append(f"比例档 {bounds}: {first_status}")
                if "infeasible" in _status_text(first_status):
                    continue
                raise RuntimeError(f"优化求解未达到最优状态: {first_status}")

            self.ratio_bounds_used = bounds
            model = self.network.model
            minimum_cost = float(model.objective.value)
            self.green_cost_minimum_rmb = minimum_cost
            premium_pct = float(
                self.config["constraints"]["transmission"].get(
                    "green_cost_tolerance_percent", 0.0
                )
            )
            if premium_pct < 0:
                raise ValueError("提高绿电占比的可接受成本增幅不能为负")
            self.green_cost_ceiling_rmb = minimum_cost * (1 + premium_pct / 100)
            model.add_constraints(
                self.cost_expression <= self.green_cost_ceiling_rmb + 1e-5,
                name="green_maximization_cost_ceiling",
            )
            model.objective = -self.green_energy_expression
            green_status = self.network.optimize.solve_model(
                solver_name=solver_name,
                solver_options=solver_options,
            )
            if "optimal" not in _status_text(green_status):
                raise RuntimeError(
                    "最低成本方案已可行，但成本约束下的绿电优先重优化失败: "
                    f"{green_status}"
                )
            self.solution_status = green_status
            return self.solution_status

        detail = "; ".join(failures)
        raise RuntimeError(
            "在所有储能比例档位下均未找到可行解。已尝试: " + detail
        )

    def export(self, output_dir: str | Path) -> dict:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        network = self.network
        weights = network.snapshot_weightings["generators"]
        generation = network.generators_t.p
        load = self.data["export_target_mw"]
        transmission = self.config["constraints"]["transmission"]
        line_efficiency = float(transmission.get("efficiency", 1.0))
        line_input = network.links_t.p0["Transmission_Channel"]
        exported = line_input * line_efficiency
        wind_capacity = float(network.generators.at["Wind", "p_nom_opt"])
        solar_capacity = float(network.generators.at["Solar", "p_nom_opt"])
        thermal_capacity = float(network.generators.at["Thermal", "p_nom_opt"])
        storage_power_ac = float(network.links.at["Battery_Discharge", "p_nom_opt"]) * self.eta_discharge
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
                "renewable_direct_export_mw": self.renewable_direct_export_variable.solution,
                "renewable_battery_charge_mw": self.renewable_charge_variable.solution,
                "renewable_battery_discharge_mw": (
                    self.eta_discharge * self.renewable_discharge_variable.solution
                ),
                "renewable_battery_soc_mwh": self.renewable_soc_variable.solution,
            },
            index=self.data.index,
        )
        if self.thermal_commitment_enabled:
            for size in self.thermal_sizes:
                dispatch[f"thermal_online_units_{size}_mw"] = np.asarray(
                    self.thermal_online_variables[size].solution
                ).reshape(-1)
                dispatch[f"thermal_start_units_{size}_mw"] = np.asarray(
                    self.thermal_start_variables[size].solution
                ).reshape(-1)
                dispatch[f"thermal_stop_units_{size}_mw"] = np.asarray(
                    self.thermal_stop_variables[size].solution
                ).reshape(-1)

        dispatch["curtailment_mw"] = (
            dispatch["wind_available_mw"]
            + dispatch["solar_available_mw"]
            - dispatch["wind_generation_mw"]
            - dispatch["solar_generation_mw"]
        ).clip(lower=0)
        dispatch["renewable_received_mw"] = line_efficiency * (
            dispatch["renewable_direct_export_mw"]
            + dispatch["renewable_battery_discharge_mw"]
        )
        dispatch.to_csv(out / "hourly_dispatch.csv", index_label="datetime")
        monthly = dispatch.drop(columns=["battery_soc_mwh", "renewable_battery_soc_mwh"]).resample("MS").sum(numeric_only=True)
        monthly["battery_soc_mean_mwh"] = dispatch["battery_soc_mwh"].resample("MS").mean()
        monthly["battery_soc_min_mwh"] = dispatch["battery_soc_mwh"].resample("MS").min()
        monthly["battery_soc_max_mwh"] = dispatch["battery_soc_mwh"].resample("MS").max()
        monthly["renewable_battery_soc_mean_mwh"] = dispatch["renewable_battery_soc_mwh"].resample("MS").mean()
        monthly.to_csv(out / "monthly_summary.csv", index_label="month_start")

        energy = dispatch.drop(columns=["battery_soc_mwh", "renewable_battery_soc_mwh"]).sum(numeric_only=True)
        target_mwh = float(load.sum())
        delivered_mwh = float(dispatch["export_actual_mw"].sum())
        available_re = float(
            (dispatch["wind_available_mw"] + dispatch["solar_available_mw"]).sum()
        )
        curtailed = float(dispatch["curtailment_mw"].sum())
        renewable_generation = float(
            energy["wind_generation_mw"] + energy["solar_generation_mw"]
        )
        renewable_received_mwh = float(dispatch["renewable_received_mw"].sum())

        costs = self.config["costs"]
        crf = annuity(float(costs["discount_rate"]), int(costs["lifetime_years"]))

        def annual_cost(capacity_mw, entry, capex_key, opex_key):
            return capacity_mw * (
                float(entry[capex_key]) * 1000 * crf
                + float(entry[opex_key]) * 1000
            )

        start_cost_per_unit = float(
            self.thermal_config.get("operation", {}).get("startup_cost_rmb_per_unit", 0)
        )
        stop_cost_per_unit = float(
            self.thermal_config.get("operation", {}).get("shutdown_cost_rmb_per_unit", 0)
        )
        thermal_starts = sum(
            float(dispatch[f"thermal_start_units_{size}_mw"].sum())
            for size in self.thermal_sizes
        ) if self.thermal_commitment_enabled else 0.0
        thermal_stops = sum(
            float(dispatch[f"thermal_stop_units_{size}_mw"].sum())
            for size in self.thermal_sizes
        ) if self.thermal_commitment_enabled else 0.0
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
                storage_power_ac, costs["storage"], "power_capex_rmb_per_kw", "fixed_opex_rmb_per_kw_year"
            ),
            "storage_energy_annualized_capex_rmb": (
                storage_energy * float(costs["storage"]["energy_capex_rmb_per_kwh"]) * 1000 * crf
            ),
            "thermal_fuel_cost_rmb": float(
                (dispatch["thermal_generation_mw"] * weights).sum()
                * float(costs["thermal"]["fuel_rmb_per_mwh"])
            ),
            "thermal_startup_cost_rmb": thermal_starts * start_cost_per_unit,
            "thermal_shutdown_cost_rmb": thermal_stops * stop_cost_per_unit,
            "load_shedding_penalty_rmb": float(
                (dispatch["unserved_mw"] * weights).sum()
                * float(costs.get("penalties", {}).get("load_shedding_rmb_per_mwh", 0))
            ),
            "curtailment_penalty_rmb": curtailed
            * float(costs.get("penalties", {}).get("curtailment_rmb_per_mwh", 0)),
        }
        generation_system_cost = float(sum(cost_breakdown.values()))
        tariff = float(costs.get("transmission_tariff_rmb_per_mwh", 0))
        if tariff < 0:
            raise ValueError("输配电价不能为负")
        annual_tariff_cost = delivered_mwh * tariff
        landed_cost_per_mwh = (
            generation_system_cost / delivered_mwh + tariff if delivered_mwh else None
        )

        if self.thermal_mode == "fixed":
            unit_counts = {
                f"{size}_mw": int(self.thermal_fixed_units.get(size, 0))
                for size in self.thermal_sizes
            }
        else:
            unit_counts = {
                f"{size}_mw": int(round(float(self._built_units_by_size[size].solution)))
                for size in self.thermal_sizes
            }
        storage_ratio = storage_power_ac / (wind_capacity + solar_capacity) if wind_capacity + solar_capacity else 0.0
        ratio_preference = self.config["constraints"]["storage"]
        preferred_min = float(ratio_preference.get("preferred_min_power_to_renewable_ratio", 0.15))
        preferred_max = float(ratio_preference.get("preferred_max_power_to_renewable_ratio", 0.20))
        duration_hours = storage_energy / storage_power_ac if storage_power_ac else 0.0
        share_basis = str(transmission.get("renewable_share_basis", "receiving_end")).lower()
        summary = {
            "solver_status": str(self.solution_status),
            "capacities_mw": {
                "wind": wind_capacity,
                "solar": solar_capacity,
                "thermal": thermal_capacity,
                "storage_power_ac": storage_power_ac,
                "storage_energy_mwh": storage_energy,
                "storage_energy_to_power_hours": duration_hours,
                "storage_discharge_link_input_mw": storage_power_ac / self.eta_discharge,
            },
            "thermal_units": unit_counts,
            "annual_energy_mwh": {
                "export_target": target_mwh,
                "export_delivered": delivered_mwh,
                "wind_generation": float(energy["wind_generation_mw"]),
                "solar_generation": float(energy["solar_generation_mw"]),
                "thermal_generation": float(energy["thermal_generation_mw"]),
                "storage_charge": float(energy["battery_charge_mw"]),
                "storage_discharge_received_at_base": float(energy["battery_discharge_mw"]),
                "renewable_generation": renewable_generation,
                "renewable_received_at_export_bus": renewable_received_mwh,
                "renewable_available": available_re,
                "curtailment": curtailed,
                "unserved": float(energy["unserved_mw"]),
            },
            "metrics": {
                "transmission_utilization_hours": delivered_mwh / float(transmission["capacity_mw"])
                if float(transmission["capacity_mw"]) else 0,
                "renewable_share_basis_for_minimum": share_basis,
                "renewable_share_generation": renewable_generation / target_mwh if target_mwh else 0,
                "renewable_share_received_at_export": renewable_received_mwh / delivered_mwh if delivered_mwh else 0,
                "minimum_renewable_share": float(transmission.get("min_renewable_share", 0.50)),
                "storage_power_to_renewable_ratio": storage_ratio,
                "storage_preferred_ratio_min": preferred_min,
                "storage_preferred_ratio_max": preferred_max,
                "storage_ratio_band_used": self.ratio_bounds_used,
                "curtailment_rate": curtailed / available_re if available_re else 0,
                "unserved_rate": float(energy["unserved_mw"]) / target_mwh if target_mwh else 0,
                "generation_system_cost_rmb_per_mwh_delivered": generation_system_cost / delivered_mwh if delivered_mwh else None,
                "transmission_tariff_rmb_per_mwh": tariff,
                "landed_cost_rmb_per_mwh": landed_cost_per_mwh,
                "generation_cost_minimum_rmb": self.green_cost_minimum_rmb,
                "green_priority_cost_ceiling_rmb": self.green_cost_ceiling_rmb,
                "green_priority_cost_tolerance_percent": float(
                    transmission.get("green_cost_tolerance_percent", 0.0)
                ),
            },
            "costs_annual_rmb": cost_breakdown,
            "transmission_tariff_annual_rmb": annual_tariff_cost,
            "landed_annual_cost_rmb": generation_system_cost + annual_tariff_cost,
            "model_scope": {
                "time_resolution": "hourly",
                "hours": int(len(dispatch)),
                "thermal_unit_sizes_mw": self.thermal_sizes,
                "thermal_commitment_constraints": self.thermal_commitment_enabled,
                "transmission_flow_is_receiving_end": True,
                "transmission_capital_cost_included": False,
                "storage_power_is_base_bus_ac_output_mw": True,
            },
        }
        (out / "optimization_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        gen_cost_per_mwh = summary["metrics"]["generation_system_cost_rmb_per_mwh_delivered"]
        report = [
            "PowerPlan 2.0 年度电源配置结果",
            f"状态: {self.solution_status}",
            f"风电: {wind_capacity:.1f} MW",
            f"光伏: {solar_capacity:.1f} MW",
            f"火电: {thermal_capacity:.1f} MW; 机组台数 {unit_counts}",
            f"储能: {storage_power_ac:.1f} MW AC / {storage_energy:.1f} MWh; 时长 {duration_hours:.2f} h",
            f"外送电量: {delivered_mwh:,.1f} MWh",
            f"通道利用小时: {summary['metrics']['transmission_utilization_hours']:.1f} h",
            f"风光发电量口径占比: {summary['metrics']['renewable_share_generation']:.2%}",
            f"受端收到绿电口径占比: {summary['metrics']['renewable_share_received_at_export']:.2%}",
            f"储能风光装机功率比例: {storage_ratio:.2%}; 本次比例边界 {self.ratio_bounds_used}",
            f"弃电量/率: {curtailed:,.1f} MWh / {summary['metrics']['curtailment_rate']:.2%}",
            f"缺电量/率: {energy['unserved_mw']:,.1f} MWh / {summary['metrics']['unserved_rate']:.2%}",
            f"发电侧年成本: {generation_system_cost:,.0f} 元",
            f"输配电价: {tariff:.2f} 元/MWh; 年输配电费 {annual_tariff_cost:,.0f} 元",
            f"发电侧度电成本: {gen_cost_per_mwh:.2f} 元/MWh" if gen_cost_per_mwh is not None else "发电侧度电成本: 无可交付电量",
            f"受端落地电价: {landed_cost_per_mwh:.2f} 元/MWh" if landed_cost_per_mwh is not None else "受端落地电价: 无可交付电量",
        ]
        (out / "final_report.txt").write_text("\n".join(report), encoding="utf-8")
        return summary

