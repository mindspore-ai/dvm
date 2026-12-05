# 输入加载接口

输入已经连续时用 `load(shape, type)`。若消费者需要规则切片、转置或广播布局，用 [view_load](#view_load) 描述固定地址映射。索引由输入数据决定时，在支持的设备上考虑 [gather_load](#gather_load)。

## 构图与绑定

这些接口在构图时返回 `NDObject`，可供后续算术、归约或 `store` 使用。下面使用静态 `dvm.PyKernel("vector", "dev", device_id)`。构图后对各输入节点调用 `input(node, array, offset=0)`，然后依次 `codegen(None)`、`run()` 和 `output(store_node)`。独立包的设备 runner 从 host 数组复制连续字节，`offset` 是复制后相对于设备缓冲首地址的**元素**偏移。需要跨步读取时传入覆盖全部访问范围的连续源缓冲，避免传入仅包含逻辑元素数的非连续 host 视图。动态 `PyKernel` 的 `input` 会从绑定数组更新节点的形状，不能假设它仍保留构图时的逻辑形状。显式绑定的实现见 [RtKernelPy::Input](../../../src/pybind_api.cc)，通用构图示例见[应用开发指南](../../../docs/tutorial.md)。C++ 入口直接接收地址，或在代码生成阶段重定位。

仓内独立包的 [JitKernel](../../../python/dvm/jit.py) 通过索引登记 `load` 等形参。使用 `view_load` 或 `gather_load` 时按目标包装层核对绑定支持，必要时采用下面的显式 `PyKernel` 模式。

## view_load

Python 接口为 `k.view_load(shape, stride, type) -> NDObject`。C++ 对应[带 stride 的 Kernel::Load](../../../include/dvm.h)。

| 参数 | 含义 |
| --- | --- |
| `shape` | 消费者读取的逻辑形状。 |
| `stride` | 各逻辑轴的**元素**步长，按 `shape` 的轴顺序提供。零表示该轴重复读取同一地址。 |
| `type` | 源元素的 DVM 数据类型。 |

绑定地址是逻辑坐标全为零的地址。第 i 个逻辑位置的字节地址为 `base + itemsize * sum(i[d] * stride[d])`。使用设备指针接口时，若地址已包含视图偏移，从该地址计算。使用上述 `dev` runner 时，传完整连续源缓冲并用 `input` 的 offset 指定起点。匹配轴数并保证全部地址落在实存范围。合并轴、转置后展平或改变尾块大小时，重新证明地址等式。

| 连续源与目标 | 逻辑形状 | 元素步长 |
| --- | --- | --- |
| `[R, W]` 读取偶数列 | `[R, (W+1)//2]` | `[W, 2]` |
| `[R, H, K]` 交换后两轴 | `[R, K, H]` | `[H*K, 1, K]` |
| 同一源沿 K 整块分块再交换块轴和 H | `[R, K//T, H, T]` | `[H*K, T, K, 1]` |
| `[R, 4, W]` 读固定第 j 路，起点为 `j*W` | `[R, W]` | `[4*W, 1]` |
| `[W]` 向各行广播 | `[R, W]` | `[0, 1]` |
| `[R]` 为每行提供一项 | `[R, W]` | `[1, 0]` |
| `[R, H]` 跨整块和块内位置广播 | `[R, K//T, H, T]` | `[H, 0, 1, 0]` |

整块示例要求 T 为正且整除 K。参考 [NDViewLoad 的步长归一化](../../../src/ops.cc)和[视图加载测试](../../../tests/ut/test_view.py)。零步长的实际读流量取决于分块和缓冲复用，性能对照见[加载布局](../optimization/rewrite-catalog.md#如何用-view_load-减少切片和广播的物化)。

## gather_load

Python 接口为 `k.gather_load(shape, index, type, axis=0, gather_mode=0) -> NDObject`。C++ 对应[Kernel::GatherLoad](../../../include/dvm.h)，参数顺序为 `addr, shape, index, axis, type, gather_mode`。

| 参数 | 含义 |
| --- | --- |
| `shape` | 源数据的形状。读取指令从绑定首地址按逻辑连续布局寻址，接口没有源 stride 参数。 |
| `index` | 由 `global_access(index_shape, dvm.int32)` 创建的索引节点，另行绑定 int32 索引数组。 |
| `type` | 源元素类型。当前 C310 路径选择 16 或 32 位搬运，仓内用例覆盖 FP16、FP32 和 INT32。 |
| `axis` | 源形状中要读取的轴。默认 0，合法负轴按源 rank 转换。调用方应保证转换后在源 rank 内。 |
| `gather_mode` | `0`（`kElementGather`）按位置取值，`1`（`kSliceGather`）共享整组索引。 |

以 `[B, N]` 的数据沿轴 1 读取为例，逐位置模式使用 `[B, M]` 索引，输出与索引同形，各行可有不同索引。按相同 rank 和非索引轴匹配的布局使用。切片模式将该轴替换成整个索引形状，所以 `[M]` 得到 `[B, M]`，`[B, M]` 得到 `[B, B, M]`。

以下是显式构图片段。准备静态 `PyKernel` 时，`device_id` 为目标 C310 设备，`dtype` 是源的 DVM 类型，`indices` 和 `table` 都是连续 NumPy 数组。轴 1 逐位置模式要求这些输入分别为 int32 `[B, M]` 和源类型 `[B, N]`。

```python
k = dvm.PyKernel("vector", "dev", device_id)
index = k.global_access(indices.shape, dvm.int32)
values = k.gather_load(table.shape, index, dtype, axis=1, gather_mode=0)
out = k.store(values)
k.input(index, indices)
k.input(values, table)
k.codegen(None)
k.run()
result = k.output(out)
```

源码在非 C310 上拒绝 `GatherLoad`。C310 VM 对负索引加一次轴长，仍越界时对应位置置零。以现有框架接口为参照时仍应证明合法值域和越界语义一致。若源索引为 int64，先证明值能用 int32 表示再逐元素转换，并计入入口成本。逐行/切片形状和负索引见 [C310 用例](../../../tests/ut/test_gather_load.py)。设备限制见 [Kernel::GatherLoad](../../../src/dvm.cc)，形状推导见 [NDGatherLoad](../../../src/ops.cc)，执行语义见 [C310 VM](../../../src/vm_aiv_c310.cce)。编码、维度乘积与大表排查见[索引指令范围](../debug/kernel-diagnostics.md#c310-gather_load-小表正确而大表读错时查什么)。

**先用小输入确认模式。** 源表为 `[[10, 11, 12], [20, 21, 22]]`，沿轴 1 读取。逐位置模式传入 `[[2, 0], [1, 1]]`，应得到 `[[12, 10], [21, 21]]`，第二行的重复索引也应保留。切片模式传入共享列索引 `[2, 0]`，应得到 `[[12, 10], [22, 20]]`。可先用 NumPy 的 `take_along_axis` 和 `take` 生成预期值，再在目标设备重放。对应的设备用例为 [test_gather_load_add 和 test_gather_load_take_add](../../../tests/ut/test_gather_load.py)。
