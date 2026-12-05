# 融合能力的核验

## 融合白名单与可融合范围

先确定目标设备、DVM 和前端版本、KernelType、dtype、shape 与 stride。依次核对单个算子能否构图、相邻节点能否合并、前端是否选择该路线。下面的用例各有自己的构图入口。

| 要判断的边界 | 源码或用例给出的判据 | 如何用于当前输入 |
| --- | --- | --- |
| 单节点准入 | `GatherLoad` 在构图时检查 C310。C310 上的用例分别验证按轴 take 和逐元素索引。[构图检查](../../../src/dvm.cc) · [模式与类型用例](../../../tests/ut/test_gather_load.py) | 先排除设备不匹配，再核对索引模式、dtype、轴与输出形状。 |
| Vector 归约接消费者 | Split 路线的 `GraphSpliter::VFuseCheck` 按生产者和消费者的计算域、边界节点和模式判断，部分分支还调用 `ReducePostCheck` 检查归约轴。[Split 实现](../../../src/gkernel.cc) | Eager 有独立用例。在 eager 和 eager:lazy 下，FP32 的 (428,16,8) 归约轴 2 与 (16,16,8000) 归约轴 1 的用例均检查数值，融合与停止融合来自用例注释。判断实际分段需看本次产物。[Eager 用例](../../../tests/ut/test_eager_fusion.py) |
| Cube 输出接 Vector | 手写示例用两个 FP16 输入做无转置 MatMul，在 FP32 表达式中加入 bias、缩放和 SiLU，覆盖 M/K/N 为 32/64/48。[Python 示例](../../../examples/04_matmul_post_fusion.py) | 换转置、batch、输入类型、输出消费者或前端时重新构图，检查输出精度和设备任务。 |
| 并列分支与阶段依赖 | `parallel_add` 可显式添加独立的 Vector 分支。顺序执行的 `seq_add` 用例中，第二阶段读取第一阶段结果。[Parallel 用例](../../../tests/ut/test_parallel_fusion.py) · [Sequence 用例](../../../tests/ut/test_sequence_fusion.py) | 自动切分另查 [Split 用例](../../../tests/ut/test_split_graph.py)。通过生成产物核对实际阶段、阶段间读写和 workspace。 |
| VF 分区 | `VfSplitPolicy::CanFuse` 同时检查分区资源、接口有效性与放置安全性。[分区实现](../../../src/vf_fusion.cc) · [VF 用例](../../../tests/ut/test_vf_fusion.py) | 核对目标模式和设备确实启用该 pass，再检查候选子图、外部消费者与生成的 VF。 |

手写示例可用于缩小待查范围。要判断框架中同一表达是否进入 DVM，还要对照前端生成的图、wrapper 调用与设备时间线。遇到拒绝时记录命中的谓词；构图可行但实际发生回退时，按[后端路由](../debug/kernel-diagnostics.md#从编译产物诊断后端路由)定位。
