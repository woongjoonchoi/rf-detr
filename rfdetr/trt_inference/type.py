import logging
from pathlib import Path
import platform
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, Tuple

import attrs
import numpy as np
import tensorrt as trt
import torch
from cuda import cuda
from loguru import logger

from .cpuinfo import get_cpu_info


def str2enum(s: str, enum_type: Enum):
    ret: Optional[enum_type] = None
    if s != None:
        for name, mode in enum_type.__members__.items():
            if name.lower() == s.strip().lower():
                ret = mode
    return ret


class InputType(Enum):
    IMAGE = auto()


@dataclass
class FormatExt:
    TORCH = ".pt"
    ONNX = ".onnx"
    TENSORRT = ".engine"


class ModelFormat(Enum):
    TORCH = auto()
    TORCHSCRIPT = auto()
    ONNX = auto()
    TENSORRT = auto()
    JAX = auto()

    @staticmethod
    def ext(fmt):
        if fmt == ModelFormat.TORCH:
            return ".pt"
        elif fmt == ModelFormat.TORCHSCRIPT:
            return ".torchscript"
        elif fmt == ModelFormat.ONNX:
            return ".onnx"
        elif fmt == ModelFormat.TENSORRT:
            return ".engine"
        raise RuntimeError(f"Invalid model format: {fmt}")


class LogLevel(Enum):
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL

    @staticmethod
    def tensorrt(level):
        if level == LogLevel.DEBUG:
            return trt.Logger.VERBOSE

        if level == LogLevel.INFO:
            return trt.Logger.INFO

        if level == LogLevel.WARNING:
            return trt.Logger.WARNING

        if level == LogLevel.ERROR:
            return trt.Logger.ERROR

        if level == LogLevel.CRITICAL:
            return trt.Logger.INTERNAL_ERROR


class CommandType(Enum):
    EXPORT = auto()
    BENCHMARK = auto()
    TEST = auto()
    EVAL = auto()

class NMSPlugin(Enum):
    ORT_NMS = auto()
    TRT_EfficientNMS = auto()
    NONE = auto()


class ImageDataOrder(Enum):
    HWC = auto()
    CHW = auto()


class ImagePixelOrder(Enum):
    RGB = auto()
    BGR = auto()

class DeviceType(Enum):
    CPU = "cpu"
    GPU = "cuda"

class ImageFormat(Enum):
    JPG = auto()
    PNG = auto()
    GIF = auto()
    BMP = auto()

    @staticmethod
    def from_str(s: str):
        if s.lower() == "jpg" or s.lower() == "jpeg":
            return ImageFormat.JPG
        if s.lower() == "png":
            return ImageFormat.PNG
        if s.lower() == "gif":
            return ImageFormat.GIF
        if s.lower() == "bmp":
            return ImageFormat.BMP
        raise RuntimeError(f"Invalid image format: {s}")

    @staticmethod
    def to_str(fmt):
        if fmt == ImageFormat.JPG:
            return "jpg"
        elif fmt == ImageFormat.PNG:
            return "png"
        elif fmt == ImageFormat.GIF:
            return "gif"
        elif fmt == ImageFormat.BMP:
            return "bmp"
        raise RuntimeError(f"Invalid image format: {fmt}")

    @staticmethod
    def from_path(path: str):
        return ImageFormat.from_str(Path(path).suffix[1:])

    @staticmethod
    def list():
        return [ImageFormat.JPG, ImageFormat.PNG, ImageFormat.GIF, ImageFormat.BMP]

    @staticmethod
    def list_exts():
        return [".jpg", ".jpeg", ".png", ".gif", ".bmp"]

    def __eq__(self, __value: object) -> bool:
        assert hasattr(__value, "_value_")
        return self._value_ == __value._value_

class ImageExt(Enum):
    JPG = ".jpg"
    PNG = ".png"
    GIF = ".gif"


@dataclass
class GpuArchVersion:
    PASCAL_60 = (6, 0)
    PASCAL_61 = (6, 1)
    TURING_70 = (7, 0)
    TURING_75 = (7, 5)
    AMPERE_80 = (8, 0)
    AMPERE_86 = (8, 6)
    AMPERE_89 = (8, 9)
    HOPPER_90 = (9, 0)


@attrs.define
class EngineDevice:
    device_str: str = DeviceType.CPU.name.lower()
    mode: DeviceType = DeviceType.CPU
    id: int = -1
    device_model: str = None
    gpu_arch_version: Optional[Tuple[int, int]] = None

    gpu_count: Optional[int] = None
    cuda_major_version: Optional[int] = None
    cuda_minor_version: Optional[int] = None

    def __hash__(self):
        return hash(self.device_str)

    def __attrs_post_init__(self):
        dev = str(self.device_str).strip().upper().replace("CUDA:", "")
        if dev == DeviceType.CPU.name:
            self.mode = DeviceType.CPU
        else:
            try:
                id = int(dev)
                self.mode = DeviceType.GPU
                self.id = id
            except:
                logger.warning(f"Invalid device id: {dev}")

        if self.mode == DeviceType.GPU:
            self.device_model = torch.cuda.get_device_name(self.torch())
            self.gpu_arch_version = torch.cuda.get_device_capability(self.torch())

            err, ver = cuda.cuDriverGetVersion()
            if err == cuda.CUresult.CUDA_SUCCESS:
                self.cuda_major_version = int(ver / 1000)
                self.cuda_minor_version = int((ver % 1000) / 10)

            err, count = cuda.cuDeviceGetCount()
            if err == cuda.CUresult.CUDA_SUCCESS:
                self.gpu_count = count
        else:
            self.device_model = platform.processor()

            cpuinfo = get_cpu_info()
            self.device_model = (
                cpuinfo["brand_raw"] if "brand_raw" in cpuinfo else "CPU"
            )

    def torch(self):
        if self.mode is DeviceType.CPU:
            return torch.device(device=self.mode.value)
        return torch.device(type=self.mode.value, index=self.id)

    def __str__(self) -> str:
        if self.mode is DeviceType.CPU:
            return DeviceType.CPU.name.lower()
        else:
            return f"cuda:{self.id}"

    def is_gpu(self) -> bool:
        return self.mode is DeviceType.GPU

    def is_cpu(self) -> bool:
        return self.mode is DeviceType.CPU

class BoxFormat(Enum):
    XYXY = auto()
    XYWH = auto()

    @staticmethod
    def code(f):
        if f == BoxFormat.XYXY:
            return 0
        else:
            return 1

class PrecisionMode(Enum):
    FP32 = auto()
    ORT_FP16 = auto()
    ORT_BF16 = auto()
    TRT_FP16 = auto()
    TRT_INT8 = auto()