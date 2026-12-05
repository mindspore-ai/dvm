# DVM 调试索引

## 编译与设备执行

- 出现回退或融合不足时，先查[实际路由](kernel-diagnostics.md#从编译产物诊断后端路由)，再查 [VF 是否生效](kernel-diagnostics.md#如何确认手写归约实际生成了-vf)。
- 融合后单次下发仍慢，查[核内成本](kernel-diagnostics.md#融合后单次下发仍慢怎么定位)和[计数器判读](../optimization/perf-ceiling.md#用计数器定位成本)。
- 路线被拒绝或运行报错时，先[区分接口限制与执行失败](kernel-diagnostics.md#如何区分接口限制与编译或执行失败)；确认能力缺口后，查[提交需求所需的证据](kernel-diagnostics.md#确认接口或-lowering-缺失后如何提交能力需求)。

## 单算子结果错误

- 归约后精度不对，查[累加值、中间舍入与下游结果](kernel-diagnostics.md#归约后精度不对怎么定位首个差异)。
- gather 在小表正确、大表错误，查[索引指令范围](kernel-diagnostics.md#c310-gather_load-小表正确而大表读错时查什么)。

## 模型接入与整网表现

- 独立重放通过、真实模型失败，查[按首个差异选择对照](integration-diagnostics.md#按首个差异选择对照)。
- 局部变快但整网无收益，先查[局部收益与整网覆盖](integration-diagnostics.md#单算子变快后为什么整网没有收益)，再核对[真实阶段与调度工作量](integration-diagnostics.md#如何区分-ttft-与实际-prefill-工作量)；主机提交出现间隙时查[手写启动器](integration-diagnostics.md#如何定位手写启动器的主机提交开销)。
- 同形状输入仍有回退，查[滑动视图的偏移覆盖](integration-diagnostics.md#滑动视图形状相同时为何仍会因偏移不同而回退)。精度重放后性能波动，查[验证与计时的缓存状态](integration-diagnostics.md#精度验证改变缓存状态后如何测量性能)。
- prefill 和 decode 收益方向相反时，查[按阶段选择实现](integration-diagnostics.md#prefill-加速但-decode-回退时如何选择实现)。
