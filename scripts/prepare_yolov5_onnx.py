#!/usr/bin/env python3
"""Make an official YOLOv5 ONNX release file loadable by OpenCV 4.5 / 4.6.

Ubuntu 22.04 (Raspberry Pi) ships OpenCV 4.5 and Ubuntu 24.04 ships 4.6. Their
DNN module cannot read two things in the Ultralytics v7.0 ONNX files:

1. FP16 weights            -> converted to FP32
2. Split with sizes given  -> replaced by equivalent Slice nodes
   as an input tensor         (the Detect head splits xy / wh / scores)

The network computes exactly the same; only the encoding changes.

    python3 prepare_yolov5_onnx.py yolov5n_fp16.onnx yolov5n.onnx

Needs the "onnx" Python package (apt: python3-onnx).
"""

import sys

import numpy as np
import onnx
from onnx import AttributeProto, TensorProto, helper, numpy_helper


def _to_fp32(tensor):
    arr = numpy_helper.to_array(tensor).astype(np.float32)
    tensor.CopyFrom(numpy_helper.from_array(arr, tensor.name))


def fp16_to_fp32(graph):
    changed = 0
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT16:
            _to_fp32(init)
            changed += 1
    for node in graph.node:
        for attr in node.attribute:
            if node.op_type == 'Cast' and attr.name == 'to' and attr.i == TensorProto.FLOAT16:
                attr.i = TensorProto.FLOAT
                changed += 1
            elif attr.type == AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT16:
                _to_fp32(attr.t)
                changed += 1
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT
            changed += 1
    return changed


def _constant_values(graph):
    """Output name -> numpy value for Constant nodes and initializers."""
    values = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == 'Constant':
            for attr in node.attribute:
                if attr.name == 'value':
                    values[node.output[0]] = numpy_helper.to_array(attr.t)
    return values


def split_to_slices(graph):
    values = _constant_values(graph)
    new_nodes, replaced = [], 0
    for node in graph.node:
        if node.op_type != 'Split' or len(node.input) < 2 or node.input[1] not in values:
            new_nodes.append(node)
            continue
        sizes = [int(s) for s in values[node.input[1]].ravel()]
        axis = next((a.i for a in node.attribute if a.name == 'axis'), 0)
        start = 0
        for i, (out, size) in enumerate(zip(node.output, sizes)):
            names = [f'{node.name}/slice{i}_{k}' for k in ('starts', 'ends', 'axes')]
            for name, value in zip(names, (start, start + size, axis)):
                graph.initializer.append(
                    numpy_helper.from_array(np.array([value], dtype=np.int64), name))
            new_nodes.append(helper.make_node('Slice', [node.input[0], *names], [out],
                                              name=f'{node.name}/slice{i}'))
            start += size
        replaced += 1
    del graph.node[:]
    graph.node.extend(new_nodes)
    return replaced


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model = onnx.load(sys.argv[1])
    n16 = fp16_to_fp32(model.graph)
    nsplit = split_to_slices(model.graph)
    onnx.checker.check_model(model)
    onnx.save(model, sys.argv[2])
    print(f'{n16} FP16 items converted, {nsplit} Split nodes replaced -> {sys.argv[2]}')


if __name__ == '__main__':
    main()
