from dataclasses import dataclass

import numpy as np
import torch

DTYPE_NUMPY2TORCH = {
    np.int8: torch.int8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.bool_: torch.bool,
    np.uint8: torch.uint8,
    np.double: torch.double,
}

DTYPE_TORCH2NUMPY = {
    torch.int8: np.int8,
    torch.int16: np.int16,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.bool: np.bool_,
    torch.uint8: np.uint8,
    torch.double: np.double,
}

DTYPE_TORCH2STR = {
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.float64: "float64",
    torch.bool: "bool",
    torch.uint8: "uint8",
    torch.double: "double",
}

DTYPE_STR2NUMPY = {
    "int": np.int32,
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "uint8": np.uint8,
    "float": np.float32,
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "double": np.double,
}

DTYPE_ONNX_STR2NUMPY = {
    "tensor(int)": np.int32,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(float32)": np.float32,
    "tensor(float64)": np.float64,
    "tensor(double)": np.double,
}


@dataclass(init=True)
class DataType:
    _numpy: np.dtype
    _torch: torch.dtype

    @staticmethod
    def from_numpy(t: np.dtype):
        return DataType(_numpy=t, _torch=DTYPE_NUMPY2TORCH.get(t))

    @staticmethod
    def from_torch(t: torch.dtype):
        return DataType(_numpy=DTYPE_TORCH2NUMPY.get(t), _torch=t)

    @staticmethod
    def from_str(t: str):
        np_type = DTYPE_STR2NUMPY.get(t)
        return DataType(_numpy=np_type, _torch=DTYPE_NUMPY2TORCH.get(np_type))

    @staticmethod
    def from_onnx(t: str):
        np_type = DTYPE_ONNX_STR2NUMPY.get(t)
        return DataType(_numpy=np_type, _torch=DTYPE_NUMPY2TORCH.get(np_type))

    def numpy(self):
        return self._numpy

    def torch(self):
        return self._torch

    def __str__(self) -> str:
        return DTYPE_TORCH2STR.get(self._torch)

    def __eq__(self, __value: object) -> bool:
        assert hasattr(__value, "_numpy") and hasattr(__value, "_torch")
        return (self._numpy == __value._numpy) and (self._torch == __value._torch)
