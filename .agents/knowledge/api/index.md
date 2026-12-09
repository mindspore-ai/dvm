# 融合算子优化的 API 索引

- [输入加载](input-loads.md)：用 `view_load` 读取规则布局，或用 `gather_load` 按索引读取。
- [融合算术与高精度除法](fused-arithmetic.md)：选择 FMA、FMS、Axpy 或除法接口，核对精度和设备条件。
- [Vector 显式分块](vector-tiling.md)：默认分块并行度偏低时，选择 `k.tile` 的轴和块长。
