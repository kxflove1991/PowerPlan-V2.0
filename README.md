# PowerPlan 2.0

面向“西部新能源基地向东部按计划外送”的年度电源配置与经济性评估原型。模型把外送计划、风光资源可用出力、火电机组离散容量、储能和外送通道放进同一套逐小时调度优化中。

## 当前实现

- 外送曲线支持 24 小时 × 12 个月模板，也支持带时间戳的 8760 小时 CSV。内部统一使用正值 MW；逐时文件把外送功率记为负值时，可在配置中设 input_sign 为 negative。
- 24×12 曲线按月份和小时映射到全年。小时 1 表示 00:00–01:00，小时 24 表示 23:00–24:00；每月的日重复使用该月同一条日曲线。
- 风光输入支持已有标幺出力，也支持从 PVGIS 气象数据计算：光伏用 pvlib，风电用 windpowerlib。天气原始值、每 MW 可用出力和资源评估统计分别留档。
- PyPSA + Linopy 构建逐时扩容与调度模型。火电可设为固定台数，也可在范围内优化；每次只能选用 660 MW 或 1000 MW 一种机组，台数为整数。
- 输出风光、火电、储能逐时出力，储能荷电状态，外送目标与实际值，弃电、缺电、容量、年电量、利用小时和成本分项。
- 储能默认只由当小时风光发电充电，避免把火电充入储能后计为绿电。

## 安装与运行

在 Python 3.11 或 3.12 环境中安装 requirements.txt，再安装可用的 HiGHS 求解器依赖。运行：

    python main.py --config config/config.yaml

首次运行默认从 PVGIS 下载选定地点和年份的逐时辐照与气象数据；可通过 --weather-csv 传入本地天气数据，或通过 --availability-csv 直接传入风光标幺出力，避免下载。

## 输入文件

默认外送曲线为 data/load_data.csv，沿用 PowerPlan-V1.0 中的 24×12 月小时曲线作为起步数据。它的数值单位是 kW，峰值约 8 GW。你给出的曲线图片没有附精确数据表，正式测算前建议用调度部门原始数值替换此文件；图片读数不能代替正式计划数据。

月小时 CSV 要求：首列是小时标签（00:00 至 23:00），其余 12 列为 1 月至 12 月。可使用 load_unit 设为 MW、kW、万千瓦或万kW。小时标签也可以是 1 至 24。

逐时外送 CSV 要求有时间戳列和功率列；字段名可在 config 中指定。输入为负数时使用 input_sign: negative，程序会取反后转为内部正值 MW。

已有风光标幺出力 CSV 需含 WindPower 与 SolarPower，或 wind_p_max_pu 与 solar_p_max_pu。两列范围都必须在 0 到 1 之间，且时间戳覆盖目标年份 8760 小时。现有 PowerPlan-V1.0 的字段名可直接沿用。

## 关键配置

- resource.latitude/longitude/year：资源评估坐标和年份。
- export_profile：月小时或逐时外送曲线、单位和符号。
- constraints.transmission.capacity_mw：外送通道受端额定功率。
- constraints.thermal.mode：fixed 或 optimize。固定模式按一种机组容量给台数；优化模式在 660 MW 与 1000 MW 两类机组中择一，并按装机上下限求整数台数。
- constraints.storage：储能功率比例、能量时长范围及容量边界。
- costs：资本金和运维、燃料、储能成本；所有经济参数都应换成项目实际报价再用于决策。

## 输出目录

- results/hourly_inputs.csv：统一后的逐时外送目标与风光可用标幺出力。
- results/raw_weather.csv：天气输入原始列。
- results/renewable_availability.csv：风光标幺可用出力及气象参考列。
- results/resource_assessment.json：资源统计、模型参数和数据来源。
- results/hourly_dispatch.csv：逐时调度和能量平衡。
- results/monthly_summary.csv：月度电量、弃电和缺电汇总。
- results/optimization_summary.json 与 results/final_report.txt：最优容量、火电台数、通道利用小时与成本。

## 边界与下一步

这是规划层逐时容量优化，不是机组组合运行仿真。火电装机容量是整数台数，但当前火电出力没有启停、爬坡、最小连续运行时间和启停成本约束；这些约束需要在下一步增加机组级 UC/MILP 模型。储能也按聚合电站建模，不包含寿命衰减和备用服务。

PVGIS 是再分析资源数据源，适合初步资源评估，不能替代测风塔、测光站、项目校准和多气象年的不确定性分析。火电和新能源成本采用示例参数，不应当作项目结论。

成本统计包括风、光、火电和储能的年化投资、固定运维、火电燃料、缺电与弃电惩罚；当前没有计入外送通道新建投资，也不模拟通道检修和强迫停运。

