import argparse
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _convert_with_onnxconverter_common(
    model: onnx.ModelProto,
    keep_io_types: bool,
) -> onnx.ModelProto:
    """Preferred path: the maintained reference implementation.

    Lazily imported so the repo stays installable without the optional dependency.
    """
    try:
        from onnxconverter_common import float16
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "onnxconverter-common is not installed. "
            "Install it with `pip install onnxconverter-common`, "
            "or rerun with --converter fallback to use the built-in graph rewrite."
        ) from exc

    return float16.convert_float_to_float16(
        model,
        keep_io_types=keep_io_types,
        disable_shape_infer=False,
    )


def _convert_with_fallback(
    model: onnx.ModelProto,
    keep_io_types: bool,
) -> onnx.ModelProto:
    """Graph-level FP16 rewrite with no third-party dependency.

    Steps:
      1. Every FLOAT initializer and Constant tensor is cast to FLOAT16 in place.
      2. Every intermediate FLOAT value_info is retyped to FLOAT16.
      3. With --keep-io-types (default), the graph inputs/outputs stay FLOAT and a
         Cast node is inserted at each boundary, so callers keep feeding FP32 arrays.
         Without it, the graph inputs/outputs are retyped to FLOAT16 directly.

    Limitations: this does no operator block-listing and no overflow clamping, so it
    is only safe for small, numerically well-behaved graphs such as this TinyCNN.
    For production models prefer the onnxconverter-common path.
    """
    graph = model.graph

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))

    for node in graph.node:
        if node.op_type != "Constant":
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(attr.t).astype(np.float16)
                attr.t.CopyFrom(numpy_helper.from_array(arr, attr.t.name))

    for value_info in graph.value_info:
        if value_info.type.tensor_type.elem_type == TensorProto.FLOAT:
            value_info.type.tensor_type.elem_type = TensorProto.FLOAT16

    if not keep_io_types:
        for value_info in list(graph.input) + list(graph.output):
            if value_info.type.tensor_type.elem_type == TensorProto.FLOAT:
                value_info.type.tensor_type.elem_type = TensorProto.FLOAT16
        onnx.checker.check_model(model)
        return model

    input_casts = []
    for graph_input in graph.input:
        if graph_input.type.tensor_type.elem_type != TensorProto.FLOAT:
            continue
        fp16_name = f"{graph_input.name}_fp16"
        for node in graph.node:
            for i, name in enumerate(node.input):
                if name == graph_input.name:
                    node.input[i] = fp16_name
        input_casts.append(
            helper.make_node(
                "Cast",
                inputs=[graph_input.name],
                outputs=[fp16_name],
                to=TensorProto.FLOAT16,
                name=f"{graph_input.name}_cast_to_fp16",
            )
        )

    output_casts = []
    for graph_output in graph.output:
        if graph_output.type.tensor_type.elem_type != TensorProto.FLOAT:
            continue
        fp16_name = f"{graph_output.name}_fp16"
        for node in graph.node:
            for i, name in enumerate(node.output):
                if name == graph_output.name:
                    node.output[i] = fp16_name
        output_casts.append(
            helper.make_node(
                "Cast",
                inputs=[fp16_name],
                outputs=[graph_output.name],
                to=TensorProto.FLOAT,
                name=f"{graph_output.name}_cast_to_fp32",
            )
        )

    for cast in reversed(input_casts):
        graph.node.insert(0, cast)
    graph.node.extend(output_casts)

    onnx.checker.check_model(model)
    return model


def convert(
    in_onnx: str = "artifacts/model.onnx",
    out_onnx: str = "artifacts/model.fp16.onnx",
    keep_io_types: bool = True,
    converter: str = "auto",
) -> str:
    os.makedirs(os.path.dirname(out_onnx) or ".", exist_ok=True)
    model = onnx.load(in_onnx)

    used = converter
    if converter == "auto":
        try:
            converted = _convert_with_onnxconverter_common(model, keep_io_types=keep_io_types)
            used = "onnxconverter-common"
        except ImportError as exc:
            print(f"{exc}\nFalling back to built-in graph rewrite.")
            converted = _convert_with_fallback(model, keep_io_types=keep_io_types)
            used = "fallback"
    elif converter == "onnxconverter-common":
        converted = _convert_with_onnxconverter_common(model, keep_io_types=keep_io_types)
    elif converter == "fallback":
        converted = _convert_with_fallback(model, keep_io_types=keep_io_types)
    else:
        raise ValueError(f"Unsupported converter: {converter}")

    onnx.save(converted, out_onnx)
    print(
        f"FP16 model saved to {out_onnx} "
        f"(converter={used}, keep_io_types={keep_io_types})"
    )
    return out_onnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert an FP32 ONNX model to FP16.")
    parser.add_argument("--in-onnx", default="artifacts/model.onnx")
    parser.add_argument("--out-onnx", default="artifacts/model.fp16.onnx")
    parser.add_argument(
        "--keep-io-types",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep FP32 graph inputs/outputs and cast at the boundary.",
    )
    parser.add_argument(
        "--converter",
        choices=["auto", "onnxconverter-common", "fallback"],
        default="auto",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert(
        in_onnx=args.in_onnx,
        out_onnx=args.out_onnx,
        keep_io_types=args.keep_io_types,
        converter=args.converter,
    )
