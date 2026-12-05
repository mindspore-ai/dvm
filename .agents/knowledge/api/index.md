# 融合算子优化的 Python API 索引

从真实调用中要改变的成本或要保持的数值行为选择接口。新增条目应说明适用症状、Python 入口和最小验证方法。完整签名可查 [Python 类型声明](../../../python/dvm/_dvm_py.pyi)，使用装饰器时还需核对 [JitKernel 的参数绑定](../../../python/dvm/jit.py)。

## 数据读写与布局

- [构图与绑定](input-loads.md#构图与绑定) · 核对输入节点、缓冲区、偏移单位及绑定时机。
- [view_load](input-loads.md#view_load) · 按固定步长读取切片、转置和广播布局。
- [gather_load](input-loads.md#gather_load) · 按数据索引取值，核对设备、索引模式和输出形状。
- 调整输出物化或尝试原地写回时，核对 `store`、`set_store_inplace` 涉及的别名、返回对象及未写区域。[写回对照](../optimization/rewrite-catalog.md#原地与返回新张量的适配)

## 表达式与数值精度

- 改写 `sum`、`cast` 或 `bitcast` 时，分别确认归约轴、累加与输出类型、舍入位置及位模式。[数值契约](../rules/numeric-contract.md) · [归约舍入用例](../debug/kernel-diagnostics.md#归约后精度不对怎么定位首个差异)
- [FMA 与 FMS](fused-arithmetic.md#2-fma-与-fms) · 核对张量、标量参数和融合舍入语义。
- [Axpy](fused-arithmetic.md#3-axpy-兼容入口与指令选择) · 核对兼容入口及指令选择。
- [高精度除法](fused-arithmetic.md#4-显式高精度除法) · 根据设备和所需精度选择除法接口。

## 调度与产物核验

- [k.tile 参数](vector-tiling.md#选择参数) · 普通 Vector kernel 的默认并行度偏低时，核对轴范围、块数、块长及尾块条件。
- 改写前后使用 `dump()` 和 `das()` 对照图结构和生成指令。核对设备下发次数时另取固定调用次数的 profile。[产物诊断](../debug/kernel-diagnostics.md#融合后单次下发仍慢怎么定位)

**窗口包含跨 rank 操作时**，再查相应的集合通信原语。仓内 Python 用例用 `Tester("mix", comm=comm, ...)` 构建 `matmul → allreduce("sum") → reciprocal`，另有 `reducescatter → abs` 的用例。验证时先按各 rank 的输入重建参考输出，保留局部计算与跨 rank 归约之间的 dtype 和舍入点。判断性能还需对照实际任务和端到端耗时。[MatMul 与 AllReduce 用例](../../../tests/ut/comm/test_allreduce.py) · [ReduceScatter 用例](../../../tests/ut/comm/test_reducescatter.py)
