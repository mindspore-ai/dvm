# 数值、存储与图重放的验证条件

先记录原调用对返回值、可见存储和误差的要求。下列用例分别说明一种可检查的行为；精度阈值、重复索引写入顺序及地址生命周期应取自目标调用。

| 改写位置 | 已有依据与适用范围 | 对照时要保持的行为 |
| --- | --- | --- |
| 归约与中间 cast | `test_dyn_spec_rmsnorm_reloc` 的 vector:spec,dyn 输入为二维 FP16。参考表达先在 FP32 求均方和归一化，再转 FP16 乘 gamma，epsilon 为 1e-6。[动态 RMSNorm 用例](../../../tests/ut/test_spec_vector.py) | 固定轴、累加类型、舍入点、epsilon 和权重乘法位置。其他归约按其原始表达建立参照。[归约舍入实例](../debug/kernel-diagnostics.md#归约后精度不对怎么定位首个差异) |
| 量化与位复制 | C310 的 `test_block_qdq` 对三组块量化签名逐位比较，输入含负零。`test_bitcast` 以指定负零和 NaN 位模式检查等宽转换，并检查不同宽度时报错。[量化用例](../../../tests/ut/test_fp_quant.py) · [位转换用例](../../../tests/ut/test_bitcast.py) | 对严格复制比较位模式。对计算按约定误差、舍入网格、饱和和特殊值分别验证。 |
| 掩码与索引 | FP32 的 `greater → select` 用例以 NumPy 的选择结果为参照。C310 的 gather 测试以 int32 索引验证读取。[选择用例](../../../tests/ut/test_select.py) · [索引用例](../../../tests/ut/test_gather_load.py) | 替换选择时覆盖未选分支含非有限值的情形。另按产品语义检查空选、合法零槽、重复目标地址及写入顺序。 |
| 布局、别名与写回 | `test_store_inplace` 在 eager 下对 FP32 [64,128] 检查结果及 DAS 中的 store 地址。切片用例另覆盖步长与尾部。[原地用例](../../../tests/ut/test_eager_fusion.py) · [视图用例](../../../tests/ut/test_view.py) | 若调用方观察共享存储，重放时重建别名组，比较返回对象、被写切片和未写区。 |
| 重新绑定与重放 | `JitKernel.__call__` 每次调用绑定输入，在 dynamic 模式调用 codegen，再运行。上述动态 RMSNorm 用例交替绑定多组形状并更新 width。[Python 调用实现](../../../python/dvm/jit.py) · [重定位用例](../../../tests/ut/test_spec_vector.py) | 若产品还用框架图捕获，单独测旧地址换内容、新地址执行、随后重放旧图。DVM 的重新绑定用例只覆盖其自身调用路径。 |
