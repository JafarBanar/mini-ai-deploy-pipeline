import argparse
import os
import tempfile

import numpy as np
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from torch.utils.data import DataLoader

try:
    from .datasets import build_eval_dataset  # type: ignore[attr-defined]
except ImportError:
    from datasets import build_eval_dataset


_QUANT_FORMATS = {
    "qdq": QuantFormat.QDQ,
    "qoperator": QuantFormat.QOperator,
}

_QUANT_TYPES = {
    "int8": QuantType.QInt8,
    "uint8": QuantType.QUInt8,
}

_CALIBRATION_METHODS = {
    "minmax": CalibrationMethod.MinMax,
    "entropy": CalibrationMethod.Entropy,
    "percentile": CalibrationMethod.Percentile,
}


class DatasetCalibrationDataReader(CalibrationDataReader):
    """Feeds real validation samples to the ONNX Runtime static quantizer.

    Static quantization needs activation ranges, and activation ranges can only be
    observed by running the FP32 graph on representative inputs. This reader replays
    the same evaluation dataset used by `accuracy_compare.py`, so calibration data and
    accuracy measurement stay on the same distribution.
    """

    def __init__(self, dataset, input_name: str, batch_size: int = 1) -> None:
        self._dataset = dataset
        self._input_name = input_name
        self._batch_size = batch_size
        self._iter = None
        self.rewind()

    def rewind(self) -> None:
        loader = DataLoader(self._dataset, batch_size=self._batch_size, shuffle=False)
        self._iter = iter(
            [{self._input_name: x.numpy().astype(np.float32)} for x, _ in loader]
        )

    def get_next(self) -> dict | None:
        if self._iter is None:
            return None
        return next(self._iter, None)


def _graph_input_name(onnx_path: str) -> str:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    return sess.get_inputs()[0].name


def _resolve_dataset_meta(
    checkpoint_path: str,
    dataset: str | None,
    data_dir: str | None,
    num_classes: int | None,
) -> tuple[str, str, int]:
    if dataset is not None and data_dir is not None and num_classes is not None:
        return dataset, data_dir, num_classes
    if not os.path.exists(checkpoint_path):
        return dataset or "synthetic", data_dir or "artifacts/data", num_classes or 10
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    return (
        dataset or str(ckpt.get("dataset", "synthetic")),
        data_dir or str(ckpt.get("data_dir", "artifacts/data")),
        num_classes or int(ckpt.get("num_classes", 10)),
    )


def quantize(
    in_onnx: str = "artifacts/model.onnx",
    out_onnx: str = "artifacts/model.int8.static.onnx",
    checkpoint_path: str = "artifacts/model.pt",
    dataset: str | None = None,
    data_dir: str | None = None,
    num_classes: int | None = None,
    calib_samples: int = 256,
    calib_batch_size: int = 1,
    calib_method: str = "minmax",
    quant_format: str = "qdq",
    activation_type: str = "uint8",
    weight_type: str = "int8",
    per_channel: bool = True,
    reduce_range: bool = False,
    exclude_nodes: list[str] | None = None,
    seed: int = 7,
    download: bool = True,
    preprocess: bool = True,
) -> str:
    os.makedirs(os.path.dirname(out_onnx) or ".", exist_ok=True)

    dataset_kind, dataset_dir, resolved_classes = _resolve_dataset_meta(
        checkpoint_path=checkpoint_path,
        dataset=dataset,
        data_dir=data_dir,
        num_classes=num_classes,
    )

    calib_ds = build_eval_dataset(
        dataset=dataset_kind,
        num_classes=resolved_classes,
        seed=seed,
        val_samples=calib_samples,
        data_dir=dataset_dir,
        download=download,
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_input = in_onnx
        if preprocess:
            prepped = os.path.join(tmp_dir, "model.preprocessed.onnx")
            try:
                from onnxruntime.quantization.shape_inference import quant_pre_process

                quant_pre_process(input_model_path=in_onnx, output_model_path=prepped)
                model_input = prepped
            except Exception as exc:  # pragma: no cover - depends on ORT build
                print(f"quant_pre_process unavailable, using raw model: {exc}")

        reader = DatasetCalibrationDataReader(
            dataset=calib_ds,
            input_name=_graph_input_name(model_input),
            batch_size=calib_batch_size,
        )

        quantize_static(
            model_input=model_input,
            model_output=out_onnx,
            calibration_data_reader=reader,
            quant_format=_QUANT_FORMATS[quant_format],
            activation_type=_QUANT_TYPES[activation_type],
            weight_type=_QUANT_TYPES[weight_type],
            per_channel=per_channel,
            reduce_range=reduce_range,
            calibrate_method=_CALIBRATION_METHODS[calib_method],
            nodes_to_exclude=list(exclude_nodes or []),
        )

    print(
        f"Static INT8 model saved to {out_onnx} "
        f"(format={quant_format}, calib_samples={calib_samples}, "
        f"per_channel={per_channel}, dataset={dataset_kind}, "
        f"excluded={list(exclude_nodes or []) or 'none'})"
    )
    return out_onnx


def _parse_str_list(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create calibration-based (static) INT8 ONNX model."
    )
    parser.add_argument("--in-onnx", default="artifacts/model.onnx")
    parser.add_argument("--out-onnx", default="artifacts/model.int8.static.onnx")
    parser.add_argument("--checkpoint", default="artifacts/model.pt")
    parser.add_argument("--dataset", choices=["synthetic", "cifar10"], default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--calib-samples", type=int, default=256)
    parser.add_argument("--calib-batch-size", type=int, default=1)
    parser.add_argument("--calib-method", choices=sorted(_CALIBRATION_METHODS), default="minmax")
    parser.add_argument("--quant-format", choices=sorted(_QUANT_FORMATS), default="qdq")
    parser.add_argument("--activation-type", choices=sorted(_QUANT_TYPES), default="uint8")
    parser.add_argument("--weight-type", choices=sorted(_QUANT_TYPES), default="int8")
    parser.add_argument("--per-channel", action="store_true")
    parser.add_argument("--reduce-range", action="store_true")
    parser.add_argument(
        "--exclude-nodes",
        default="",
        help=(
            "Comma-separated ONNX node names to keep in FP32 (mixed precision). "
            "Use this for layers a sensitivity sweep shows are quantization-sensitive, "
            "typically the first conv and the final classifier."
        ),
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--preprocess", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    quantize(
        in_onnx=args.in_onnx,
        out_onnx=args.out_onnx,
        checkpoint_path=args.checkpoint,
        dataset=args.dataset,
        data_dir=args.data_dir,
        num_classes=args.num_classes,
        calib_samples=args.calib_samples,
        calib_batch_size=args.calib_batch_size,
        calib_method=args.calib_method,
        quant_format=args.quant_format,
        activation_type=args.activation_type,
        weight_type=args.weight_type,
        per_channel=args.per_channel,
        reduce_range=args.reduce_range,
        exclude_nodes=_parse_str_list(args.exclude_nodes),
        seed=args.seed,
        download=args.download,
        preprocess=args.preprocess,
    )
