# 模型依赖与方法参考

- PyPSA 官方优化文档：<https://docs.pypsa.org/latest/user-guide/optimization/custom-constraints/>
- pvlib 的 PVGIS 小时数据接口：<https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.iotools.get_pvgis_hourly.html>
- windpowerlib ModelChain：<https://windpowerlib.readthedocs.io/en/stable/temp/windpowerlib.modelchain.ModelChain.html>
- windpowerlib 风机功率曲线输入格式：<https://windpowerlib.readthedocs.io/en/stable/temp/windpowerlib.wind_turbine.WindTurbine.html>

当前代码按 pvlib 0.13 及以上的 get_pvgis_hourly 返回值 (data, metadata) 编写。输入天气和出力的时间戳应对应配置中的站点时区。

