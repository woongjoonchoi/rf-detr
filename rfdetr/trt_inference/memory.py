from dataclasses import dataclass
from typing import Tuple

import cupy as cp
import cupyx as cpx
import numpy as np
import torch
from torch.utils.dlpack import from_dlpack, to_dlpack

# from nitro.core.common.dtype import DataType

from .dtype import DataType
from .type import EngineDevice

MEMORY_ORDER = "C"


@dataclass(init=True)
class MemoryMapping:
    _hostmem: np.ndarray
    devmem: cp.ndarray
    nbytes: int
    dtype: DataType
    shape: Tuple[int, ...]
    device: EngineDevice

    @staticmethod
    def create(shape: Tuple[int, ...], dtype: DataType, device: EngineDevice):
        assert device.is_gpu()

        with cp.cuda.Device(device.id), cp.cuda.Stream(non_blocking=True):
            hostmem = cpx.empty_pinned(
                shape=shape, dtype=dtype.numpy(), order=MEMORY_ORDER
            )
            devmem = cp.empty(shape=shape, dtype=dtype.numpy(), order=MEMORY_ORDER)

        return MemoryMapping(
            _hostmem=hostmem,
            devmem=devmem,
            nbytes=hostmem.nbytes,
            dtype=dtype,
            shape=shape,
            device=device,
        )

    def dev2tensor(self) -> torch.Tensor:
        return from_dlpack(self.devmem.toDlpack())

    def _tensor2dev(self, data: torch.Tensor, stream: cp.cuda.Stream):
        dlpack_tensor = to_dlpack(data)
        arr = cp.from_dlpack(dlpack_tensor)

        cp.copyto(
            self.devmem.ravel(order=MEMORY_ORDER)[: arr.size],
            arr.ravel(order=MEMORY_ORDER),
            casting="safe",
        )

        """
        Above impl is 43.9% faster than below one
        cp.copyto(
            self.devmem.ravel(order=MEMORY_ORDER)[: arr.size],
            arr.ravel(order=MEMORY_ORDER),
            casting="safe",
        )
        """

    def tensor2dev(self, data: torch.Tensor, stream: cp.cuda.Stream = None):
        assert data.device == self.device.torch()
        assert data.dtype == self.dtype.torch()
        assert data.nbytes <= self.nbytes

        if not stream:
            with cp.cuda.Device(self.device.id), cp.cuda.Stream(non_blocking=True):
                self._tensor2dev(data, stream)
        else:
            self._tensor2dev(data, stream)

    def host2dev(self, stream: cp.cuda.Stream):
        host_ptr = self._hostmem.ctypes.data
        self.devmem.data.copy_from_host_async(host_ptr, self.nbytes, stream)

    def dev2host(self, stream: cp.cuda.Stream):
        host_ptr = self._hostmem.ctypes.data
        self.devmem.data.copy_to_host_async(host_ptr, self.nbytes, stream)

    @property
    def host(self):
        return self._hostmem

    @host.setter
    def host(self, arr: np.ndarray):
        if arr.size > self._hostmem.size:
            raise ValueError(
                f"Tried to fit an array of size {arr.size} into host memory of size {self._hostmem.size}"
            )
        np.copyto(
            self._hostmem.ravel(order=MEMORY_ORDER)[: arr.size],
            arr.flat,
            casting="safe",
        )

    def __str__(self):
        return f"Host:\n{self.host}\nDevice:\n{self.devmem}\nSize:\n{self.nbytes}\n"

    def __repr__(self):
        return self.__str__()
