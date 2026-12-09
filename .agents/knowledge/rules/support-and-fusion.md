# 融合能力的核验

## 融合白名单与可融合范围

先确定设备、DVM 与前端版本、KernelType、dtype、shape 和 stride，再分别检查单节点构图、相邻节点融合和前端路由。

| 融合边界 | 如何检查 |
| --- | --- |
| 单节点准入 | 当前手写 `GatherLoad` 仅支持 C310。核对[索引模式、轴和输出形状](../api/input-loads.md#gather_load)。 |
| Vector 归约接消费者 | Split/Eager 的普通区域合并先比较计算域，遇到归约输出跨区域时另查推测融合。见下方的归约对照。 |
| Cube 输出接 Vector | 对 MatMul 后接 bias、缩放或激活的窗口，用实际转置参数、batch、输入类型和消费者构图，核对输出精度与设备任务。 |
| 并列分支与阶段依赖 | 在 `parallel` kernel 中用 `parallel_add` 构造独立分支，在 `seq` kernel 中用 `seq_add` 描述顺序阶段。检查后续阶段读取的结果及阶段间的 workspace。 |
| VF 分区 | 确认目标路径已启用 VF，再核对分区资源、输入输出接口和外部依赖是否允许将节点放入同一分区。 |

以 `abs → sum → mul → add` 为例，仓内 Eager 用例用 `[428,16,8]` 沿最后一轴归约和 `[16,16,8000]` 沿中轴归约对照。`ReduceSpec` 检查依赖、归约轴位置与本地内存预算；`SpecFuse` 还要将归约 tile 与合并后操作的容量上限比较。在本分支的 Ascend950DT 上用 FP32 和 `eager` 重放，前一组的 dump 只有一段，`Mul` 直接读取 `Reduce`；后一组有两段，第一段写回归约结果，第二段加载后做乘加。业务输入可按同样的方法比较分段，再用设备计时核对写回成本。[区域合并与推测融合](../../../src/xkernel.cc) · [test_eager_reduce_post_fusion](../../../tests/ut/test_eager_fusion.py)

手写示例可用于缩小待查范围。要判断框架中同一表达是否进入 DVM，还要对照前端生成的图、wrapper 调用与设备时间线。遇到拒绝时记录命中的谓词；构图可行但实际发生回退时，按[后端路由](../debug/kernel-diagnostics.md#从编译产物诊断后端路由)定位。
