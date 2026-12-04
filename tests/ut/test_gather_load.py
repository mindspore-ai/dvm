# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

import numpy as np
import pytest

import dvm
from dvm.tester import Tester
from tests.mark_utils import arg_mark


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
@pytest.mark.parametrize("src_shape, index_shape, axis", [
    ((256, 512), (129,), 0),
    ((16, 128, 256), (9, 33), 1),
    ((8, 64, 64), (65,), -1),
    ((4, 16, 64, 32), (5, 7), 2),
    ((4, 8, 16, 128), (3, 4, 9), -2),
])
def test_gather_load_take_add(src_shape, index_shape, axis, dtype):
    t = Tester()
    if np.issubdtype(dtype, np.integer):
        x_np = np.random.randint(-7, 8, src_shape).astype(dtype)
        bias = 2
    else:
        x_np = np.random.normal(0, 1, src_shape).astype(dtype)
        bias = 0.25
    gather_axis = axis if axis >= 0 else len(src_shape) + axis
    index_np = np.random.randint(-src_shape[gather_axis], src_shape[gather_axis], index_shape).astype(np.int32)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis, gather_mode=1)
    z = t.add(y, bias)
    t.store_expect(z, np.take(x_np, index_np, axis=axis) + bias)
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.int32])
@pytest.mark.parametrize("src_shape, gather_size, axis", [
    ((256, 512), 129, 0),
    ((16, 128, 256), 33, 1),
    ((8, 64, 64), 65, -1),
    ((4, 16, 64, 32), 7, 2),
    ((4, 8, 16, 128), 9, -2),
])
def test_gather_load_add(src_shape, gather_size, axis, dtype):
    t = Tester()
    if np.issubdtype(dtype, np.integer):
        x_np = np.random.randint(-7, 8, src_shape).astype(dtype)
        bias = 2
    else:
        x_np = np.random.normal(0, 1, src_shape).astype(dtype)
        bias = 0.25
    gather_axis = axis if axis >= 0 else len(src_shape) + axis
    index_shape = list(src_shape)
    index_shape[gather_axis] = gather_size
    index_np = np.random.randint(-src_shape[gather_axis], src_shape[gather_axis], index_shape).astype(np.int32)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis)
    z = t.add(y, bias)
    t.store_expect(z, np.take_along_axis(x_np, index_np, axis=axis) + bias)
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("src_shape, index_np, axis, out_shape, dtype, tiles", [
    ((1, 7, 17), np.array([[1]], dtype=np.int32), 1, (7, 5, 3, 17), np.float16, [(1, 1, 3)]),
    ((1, 6, 64), np.array([0], dtype=np.int32), 1, (6, 5, 64), np.float32, [(1, 1, 3)]),
])
def test_gather_load_take_round_tile(src_shape, index_np, axis, out_shape, dtype, tiles):
    t = Tester()
    x_np = (np.arange(np.prod(src_shape)).reshape(src_shape) % 97).astype(dtype)
    x_np = (x_np / 10).astype(dtype)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis, gather_mode=1)
    y = t.broadcast(y, out_shape)
    z = t.add(y, 0.5)
    t.store_expect(z, np.broadcast_to(np.take(x_np, index_np, axis=axis), out_shape) + 0.5)
    for tile in tiles:
        t.tile(*tile)
    t.codegen()
    assert "gather_load" in t.das()
    assert "gather_mode(1)" in t.das()
    assert "rounds(" in t.das()
    assert t.run_check()


@arg_mark(plat_marks=['platform_ascend910b'], level_mark='level0', card_mark='onecard', essential_mark='essential')
@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad currently only supports C310")
@pytest.mark.parametrize("src_shape, index_np, axis, out_shape, dtype, tiles", [
    ((1, 7, 17), np.full((1, 1, 17), 1, dtype=np.int32), 1, (7, 5, 17), np.float16, [(1, 1, 3)]),
    ((1, 6, 64), np.zeros((1, 1, 64), dtype=np.int32), 1, (6, 5, 64), np.float32, [(1, 1, 3)]),
])
def test_gather_load_round_tile(src_shape, index_np, axis, out_shape, dtype, tiles):
    t = Tester()
    x_np = (np.arange(np.prod(src_shape)).reshape(src_shape) % 97).astype(dtype)
    x_np = (x_np / 10).astype(dtype)
    index_op = t.global_access(index_np)
    y = t.gather_load(x_np, index_op, axis=axis)
    y = t.broadcast(y, out_shape)
    z = t.add(y, 0.5)
    t.store_expect(z, np.broadcast_to(np.take_along_axis(x_np, index_np, axis=axis), out_shape) + 0.5)
    for tile in tiles:
        t.tile(*tile)
    t.codegen()
    assert "gather_load" in t.das()
    assert "rounds(" in t.das()
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("dtype, src_shape, index", [
    (np.float32, (7, 8), np.arange(8192, dtype=np.int32) % 7),
    (np.float16, (3, 7, 16381), [0, -1, 7, -8, 2]),
    (np.float32, (3, 7, 65535), [0, -1, 7, -8, 2]),
    (np.float16, (3, 7, 25), [0, -1, 7, -8, 2]),
    (np.float32, (3, 7, 25), [0, -1, 7, -8, 2]),
    (np.float16, (7, 1001), [-1]),
    (np.float32, (7, 1001), [7]),
    (np.float32, (7, 65535), [-1]),
    (np.float32, (1, 7, 8), np.resize([0, -1, 7, -8, 2], 3560)),
])
def test_gather_slice_shapes(dtype, src_shape, index):
    """Short/large rows, single-index outputs and invalid indices with automatic tiling."""
    dvm.Kernel.set_vf_fusion(0)
    t = Tester(use_pass_opt=True)
    src = (np.arange(np.prod(src_shape)) % 31).astype(dtype).reshape(src_shape)
    index = np.asarray(index, dtype=np.int32)
    axis = len(src_shape) - 2
    valid = (index >= -7) & (index < 7)
    expected = np.take(src, np.where(valid, index, 0), axis=axis) * valid[:, None]
    y = t.gather_load(src, t.global_access(index), axis=axis, gather_mode=1)
    t.store_expect(t.add(y, 1), expected + 1, 0)
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_gather_slice_shared_workspace(dtype):
    """Multidimensional indices, OOB and two live gathers."""
    t = Tester()
    t.set_passes("ReorderLoad")
    x = (np.arange(3 * 7 * 512).reshape(3, 7, 512) % 31).astype(dtype)
    index = np.resize(np.array([0, -1, 7, -8, 2, 2, -7], np.int32), (3, 43))
    valid = (index >= -7) & (index < 7)
    safe = np.where(valid, index, 0)
    expected = np.take(x, safe, axis=1) * valid[None, :, :, None]
    first = t.gather_load(x, t.global_access(index), axis=1, gather_mode=1)
    second = t.gather_load(x + 1, t.global_access(index), axis=1, gather_mode=1)
    bias = t.load(np.full(expected.shape, 2, dtype=dtype))
    result = t.add(t.add(first, second), bias)
    t.store_expect(result, expected * 2 + valid[None, :, :, None] + 2)
    for _ in range(2):
        assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_slice_index_rebind_bf16():
    t = Tester()
    t.set_passes("ReorderLoad")
    x = (np.arange(7 * 512).reshape(7, 512) % 31).astype(np.float32)
    index = np.arange(5, dtype=np.int32)
    index_op = t.global_access(index)
    y = t.gather_load(x, index_op, axis=0, dtype=dvm.DataType.bfloat16, gather_mode=1)
    out = t.store(t.add(y, 1))
    t.run()
    assert t.check(out, np.take(x, index, axis=0) + 1)
    # Rebinding indices after codegen must not retain a stale UB/GM index cache.
    index = np.array([-1, 3, 3, -7, 2], dtype=np.int32)
    t.input(index_op, index)
    t.run()
    assert t.check(out, np.take(x, index, axis=0) + 1)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_gather_slice_many_indices(dtype):
    """Short slices, many indices and subsequent operations using ordinary UB."""
    t = Tester()
    t.set_passes("ReorderLoad")
    inner = 8 if np.dtype(dtype).itemsize == 4 else 16
    outer, index_count = 65, 2305
    x = (np.arange(outer * 7 * inner).reshape(outer, 7, inner) % 31).astype(dtype)
    index = np.resize(np.array([0, -1, 7, -8, 2, -7], np.int32), index_count)
    valid = (index >= -7) & (index < 7)
    expected = np.take(x, np.where(valid, index, 0), axis=1) * valid[None, :, None]
    y = t.gather_load(x, t.global_access(index), axis=1, gather_mode=1)
    # Later SIMD operations may reuse ordinary UB borrowed by Gather's workspace.
    a = t.add(y, 1)
    b = t.mul(y, 2)
    t.store_expect(t.mul(a, b), (expected + 1) * (expected * 2))
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_many_loads():
    """Account for scratch descriptors in code UB and retire many loads safely."""
    # 320 loads exceed 32 KiB in reservation, but their actual instructions still fit.
    load_count = 320
    t = Tester()
    t.set_passes("ReorderLoad")
    x = np.arange(7 * 16, dtype=np.float32).reshape(7, 16)
    index = np.array([0, -1, 2, 3, 1, 2, -7, 4], np.int32)
    result = None
    expected = np.zeros((8, 16), np.float32)
    for i in range(load_count):
        y = t.gather_load(x + i, t.global_access(index), axis=0, gather_mode=1)
        result = y if result is None else t.add(result, y)
        expected += np.take(x + i, index, axis=0)
    t.store_expect(result, expected)
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_gather_shared_workspace_and_index(mode, dtype):
    t = Tester()
    t.set_passes("ReorderLoad")
    outer, gather, inner, count = 4, 19, 3, 1201
    src = (np.arange(outer * gather * inner) % 37).astype(dtype).reshape(outer, gather, inner)
    shape = (outer, count, inner) if mode == 0 else (count,)
    indices = np.resize(np.array([0, -1, 2, -19, -20, 19, 2147483647, -2147483648], np.int32), shape)
    shared = t.global_access(indices)
    first = t.gather_load(src, shared, axis=1, gather_mode=mode)
    second = t.gather_load(src + 5, shared, axis=1, gather_mode=mode)
    out = t.store(t.add(first, second))
    t.codegen()
    for index in [indices, np.roll(indices, 1).copy()]:
        t.input(shared, index)
        valid = (index >= -gather) & (index < gather)
        safe = np.where(valid, index, 0)
        if mode == 0:
            expected = np.take_along_axis(src, safe, axis=1)
        else:
            expected = np.take(src, safe, axis=1)
            valid = valid[None, :, None]
        t.run()
        assert t.check(out, (expected * 2 + 5) * valid)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_b16_large_element_offset():
    t = Tester()
    t.set_passes("ReorderLoad")
    src = (np.arange(75000) % 97).astype(np.float16).reshape(1, 25000, 3)
    index = np.resize(np.array([22000, -1, 24999, 0, -25001], np.int32), (1, 2901, 3))
    y = t.gather_load(src, t.global_access(index), axis=1)
    valid = index >= -25000
    expected = np.take_along_axis(src, np.where(valid, index, 0), axis=1) * valid
    t.store_expect(t.add(y, 1), expected + 1)
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_gather_element_index_rebind(dtype):
    inner = 137
    t = Tester()
    t.set_passes("ReorderLoad")
    src = (np.arange(3 * 7 * inner) % 37).astype(dtype).reshape(3, 7, inner)
    index = np.resize(np.array([0, -1, 7, -8, -7, 2147483647, -2147483648], np.int32), (3, 13, inner))
    index_op = t.global_access(index)
    y = t.gather_load(src, index_op, axis=1)
    out = t.store(t.add(y, 1))
    for data in [index, np.full_like(index, 7)]:
        t.input(index_op, data)
        valid = (data >= -7) & (data < 7)
        expected = np.take_along_axis(src, np.where(valid, data, 0), axis=1) * valid + 1
        t.run()
        assert t.check(out, expected)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("index_count, gather, extra_static_ops", [
    (20352, 8192, False),
    (20352, 8200, False),
    (8192, 192, True),
    (16384, 504, True),
])
def test_gather_element_source_sizes(index_count, gather, extra_static_ops):
    t = Tester()
    t.set_passes("ReorderLoad")
    src = np.arange(gather, dtype=np.float32).reshape(1, gather)
    index = (np.arange(index_count, dtype=np.int32) % gather).reshape(1, -1)
    y = t.gather_load(src, t.global_access(index), axis=1)
    if extra_static_ops:
        t.load(np.ones(index.shape, np.float32))  # A dead Load affects static workspace accounting.
    result = t.add(y, 1)
    expected = np.take_along_axis(src, index, axis=1) + 1
    t.store_expect(result, expected)
    if extra_static_ops:
        t.store_expect(result, expected)  # Both Stores share the same producer.
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_default_pipeline_shared_workspace():
    """Combine interleaved loads with Slice and Element Gather in the default pipeline."""
    t = Tester(use_pass_opt=True)
    values = (np.arange(1025 * 8) % 17).astype(np.float32).reshape(1, 1025, 8)
    prior = t.add(t.load(values), 2)
    src = np.arange(512 * 8, dtype=np.float32).reshape(1, 512, 8)
    index = np.resize(np.array([0, -1, 512, -513, 2], np.int32), 1025)
    valid = (index >= -512) & (index < 512)
    element_index = np.broadcast_to(index[None, :, None], values.shape).copy()
    first = t.gather_load(src, t.global_access(index), axis=1, gather_mode=1)
    second = t.gather_load(src + 5, t.global_access(element_index), axis=1)
    expected = (2 * np.take(src, np.where(valid, index, 0), axis=1) + 5) * valid[None, :, None]
    t.store_expect(t.add(prior, t.add(first, second)), values + 2 + expected)
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode", [0, 1])
def test_gather_dynamic_source_and_index_shapes(mode):
    t = Tester("vector:dyn", use_pass_opt=True)
    idx = t.global_access([-1], "int32")
    y = t.gather_load([-1], idx, dtype="float32", axis=-3, gather_mode=mode)
    output = t.store(t.add(y, 1))
    for outer, gather, count, a, b in [(2, 7, 5, 3, 5), (3, 11, 7, 5, 7)]:
        src = np.arange(outer * gather * a * b, dtype=np.float32).reshape(outer, gather, a, b)
        shape = (count,) if mode else (outer, count, a, b)
        index = (np.arange(np.prod(shape), dtype=np.int32) % gather).reshape(shape)
        t.input(y, src)
        t.input(idx, index)
        t.run()
        expected = np.take(src, index, axis=1) if mode else np.take_along_axis(src, index, axis=1)
        assert t.check(output, expected + 1)


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
def test_gather_element_layout_validation():
    src = np.arange(3 * 7 * 5, dtype=np.float32).reshape(3, 7, 5)
    t = Tester()
    t.set_passes("ReorderLoad")
    index = (np.arange(2 * 9 * 5, dtype=np.int32) % 7).reshape(2, 9, 5)
    y = t.gather_load(src, t.global_access(index), axis=1)
    t.store_expect(y, np.take_along_axis(src[:2], index, axis=1))
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("mode, src_shape, index_shape", [
    (0, (1, 0, 3), (1, 5, 3)),  # Empty source axis, nonempty output.
    (1, (1, 0, 3), (5,)),
    (0, (1, 7, 0), (1, 5, 0)),  # Empty inner dimension.
    (1, (1, 7, 3), (0,)),       # Empty index list.
])
def test_gather_empty(mode, src_shape, index_shape):
    t = Tester()
    index = np.full(index_shape, -1, np.int32)
    y = t.gather_load(np.zeros(src_shape, np.float32), t.global_access(index), axis=1, gather_mode=mode)
    out_shape = (1, index_shape[0], src_shape[-1]) if mode else index_shape
    t.store_expect(y, np.zeros(out_shape, np.float32))
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("inner", [5, 21845])
def test_gather_slice_different_inner_boundaries(inner):
    t = Tester(use_pass_opt=True)
    a = (np.arange(2 * 7 * 3 * inner) % 31).astype(np.float32).reshape(2, 7, 3, inner)
    b = (np.arange(2 * 5 * 7 * inner) % 37).astype(np.float32).reshape(2, 5, 7, inner)
    ia = np.array([0, -1, 2, 3, 4], np.int32)
    ib = np.array([0, -1, 2], np.int32)
    x = t.gather_load(a, t.global_access(ia), axis=1, gather_mode=1)
    y = t.gather_load(b, t.global_access(ib), axis=2, gather_mode=1)
    t.store_expect(t.add(x, y), np.take(a, ia, axis=1) + np.take(b, ib, axis=2))
    assert t.run_check()


@pytest.mark.skipif(dvm.Device.arch() != "AscendC310", reason="GatherLoad requires C310")
@pytest.mark.parametrize("shape", [(2, 5, 15), (150,)])
def test_gather_slice_reshape_inner_boundary(shape):
    t = Tester(use_pass_opt=True)
    src = np.arange(2 * 7 * 3 * 5, dtype=np.float32).reshape(2, 7, 3, 5)
    index = np.array([0, -1, 2, 3, 4], np.int32)
    y = t.gather_load(src, t.global_access(index), axis=1, gather_mode=1)
    out = t.reshape(y, shape)
    t.store_expect(t.add(out, 1), np.take(src, index, axis=1).reshape(shape) + 1)
    assert t.run_check()
