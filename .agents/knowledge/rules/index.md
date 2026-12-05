# DVM 规则索引

构造候选时依次回答下面三个问题。新增规则写明受限对象、触发条件、源码或用例，以及条件不满足时受影响的行为。设备、KernelType 和特性兼容性的详细规则另见 [PR #66](https://github.com/mindspore-ai/dvm/pull/66)，使用其中的结论时核对目标版本。

## 目标签名与节点组合能否执行

先核对算子、dtype 与设备的组合，再核对 KernelType、前端入口及已启用特性。单节点可构图后，仍需检查相邻节点的计算域、依赖及融合 pass 的条件。

- 核对目标前端、构图类型、设备及配置后，按[融合条件](support-and-fusion.md#融合白名单与可融合范围)检查节点和生产者到消费者的组合边。
- 规则允许但实际走了回退路径时，查[产物与路由](../debug/kernel-diagnostics.md#从编译产物诊断后端路由)。

## 表达式改写需保持哪些数值行为

- 改动累加类型、舍入、量化或掩码前，按[数值与存储合同](numeric-contract.md)确定参考行为。
- 归约融合后出现首个差异时，查[中间舍入对照](../debug/kernel-diagnostics.md#归约后精度不对怎么定位首个差异)。

## 写回与重放时哪些状态对调用方可见

- 调整布局或原地写回时，用[存储与重放检查项](numeric-contract.md)核对别名、未写区域和绑定生命周期。
- 数据驱动的读取还需分别查[索引模式](../api/input-loads.md#gather_load)与[指令字段范围](../debug/kernel-diagnostics.md#c310-gather_load-小表正确而大表读错时查什么)。
