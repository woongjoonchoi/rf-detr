from abc import abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cupy as cp
import numpy as np
import tensorrt as trt
import torch
from loguru import logger

from .type import EngineDevice, LogLevel
from .time import  create_timestamp_ms
from .dtype import DataType
from .time import Time, Timer, TimeUnit

from .memory import MemoryMapping

from .plugin import *



@dataclass(init=True)
class IOBinding:
    name: str
    dtype: DataType
    shape: Tuple
    size: int
    mapping: MemoryMapping

    @staticmethod
    def create(trt_binding, trt_engine, device: EngineDevice):
        name = str(trt_binding)
        shape = tuple(trt_engine.get_tensor_shape(trt_binding))
        size = trt.volume(shape)
        if trt_engine.has_implicit_batch_dimension:
            size *= trt_engine.max_batch_size
        dtype = DataType.from_numpy(
            trt.nptype(trt_engine.get_tensor_dtype(trt_binding))
        )
        mapping = MemoryMapping.create(shape=shape, dtype=dtype, device=device)
        return IOBinding(
            name=name, dtype=dtype, shape=shape, size=size, mapping=mapping
        )


@dataclass(init=True)
class TRTSession:
    inputs: List[IOBinding]
    outputs: List[IOBinding]
    device: EngineDevice

    engine: any
    execution_context: any

    cuda_device: cp.cuda.Device
    cuda_stream: cp.cuda.Stream

    def acquire_context(self):
        return self.inputs, self.outputs, self.cuda_stream

    @staticmethod
    def create(
        model_path: str,
        device: EngineDevice,
        max_threads=1,
        log_level=LogLevel.ERROR,
        profile=False,
    ):
        assert device.is_gpu()

        session: Optional[TRTSession] = None

        if profile:
            ts = create_timestamp_ms()

        trt_model = None
        with open(model_path, "rb") as f:
            trt_model = f.read()

        if trt_model is None:
            raise RuntimeError(f"Failed to load TensorRT model: {model_path}")

        with cp.cuda.Device(device.id) as dev:
            trt_logger = trt.Logger(LogLevel.tensorrt(log_level))
            trt.init_libnvinfer_plugins(trt_logger, namespace="")

            trt_engine = None

            with trt.Runtime(trt_logger) as runtime:
                runtime.max_threads = max_threads
                trt_engine = runtime.deserialize_cuda_engine(trt_model)

            if trt_engine is None:
                raise RuntimeError(f"Failed to init TensorRT engine: {model_path}")

            logger.info(
                f"TensorRT engine started with max threads: {runtime.max_threads}"
            )

            inputs: List[IOBinding] = []
            outputs: List[IOBinding] = []
            

            for trt_binding in trt_engine:
                print(trt_binding)
                io_binding = IOBinding.create(
                    trt_binding=trt_binding,
                    trt_engine=trt_engine,
                    device=device,
                )
                if (
                    trt_engine.get_tensor_mode(io_binding.name)
                    == trt.TensorIOMode.INPUT
                ):
                    inputs.append(io_binding)
                else:
                    outputs.append(io_binding)

                cuda_stream = cp.cuda.Stream(null=False, non_blocking=True, ptds=False)
                # trt_engine.create_execution_context()
            session = TRTSession(
                inputs=inputs,
                outputs=outputs,
                cuda_device=dev,
                cuda_stream=cuda_stream,
                device=device,
                engine=trt_engine,
                execution_context=trt_engine.create_execution_context(),
            )

            if profile:
                logger.info(f"Model loaded: {create_timestamp_ms() - ts} ms")
            
            
        return session


class TRTInferencer:
    _session: TRTSession
    _device: EngineDevice
    _profile: bool
    _max_threads: int

    def __init__(
        self,
        model_path: str,
        device: EngineDevice,
        preheat_count=5,
        max_threads=1,
        profile=False,
        log_level=LogLevel.ERROR,
    ):
        self._device = device
        self._session = TRTSession.create(
            model_path=model_path,
            device=device,
            max_threads=max_threads,
            log_level=log_level,
            profile=profile,
        )

        self._profile = profile
        self._max_threads = max_threads

        self.dryrun(count=preheat_count)

    @abstractmethod
    def run(self, batch):
        raise NotImplementedError()

    @property
    def device(self):
        return self._device

    @property
    def session(self):
        return self._session

    def _feed_input(
        self,
        inputs: List[torch.Tensor],
        mappings: List[IOBinding],
        stream: cp.cuda.Stream,
    ):
        
        assert len(inputs) == len(mappings)
        for batch, mmap in zip(inputs, mappings):
            mmap.mapping.tensor2dev(batch, stream)

    def _feed_output(self, mappings: List[IOBinding]) -> List[torch.Tensor]:
        outputs: List[torch.Tensor] = []
        for mmap in mappings:
            outputs.append(mmap.mapping.dev2tensor())
        return outputs

    def _execute_model(
        self,
        input_mappings: List[IOBinding],
        output_mappings: List[IOBinding],
        stream: cp.cuda.Stream,
    ):
        ptrs = list(
            node.mapping.devmem.data.ptr for node in input_mappings + output_mappings
        )

        for i in range(self.session.engine.num_io_tensors):
            self._session.execution_context.set_tensor_address(
                self.session.engine.get_tensor_name(i), ptrs[i]
            )

        # Run inference.
        self._session.execution_context.execute_async_v3(
            stream_handle=stream.ptr,
        )
        stream.synchronize()

        outputs = self._feed_output(output_mappings)

        return outputs

    def inference(self, inputs: List[torch.Tensor]):
        input_mappings = self._session.inputs
        output_mappings = self._session.outputs
        cuda_stream = self._session.cuda_stream

        outputs = None

        with self._session.cuda_device, cuda_stream:
            self._feed_input(inputs, input_mappings, cuda_stream)
            outputs = self._execute_model(input_mappings, output_mappings, cuda_stream)
        assert outputs != None
        return outputs

    def dryrun(self, count: int = 10) -> List[Time]:
        sample_inputs: List[torch.Tensor] = []
        for input_meta in self._session.inputs:
            sample_inputs.append(
                torch.randn(
                    size=input_meta.shape,
                    dtype=input_meta.dtype.torch(),
                    device=self.device.torch(),
                    requires_grad=False,
                )
            )

        infer_times_ms: List[Time] = []
        for _ in range(count):
            with Timer() as timer:
                self.inference(sample_inputs)
            infer_times_ms.append(timer.measure())

        return infer_times_ms

    def benchmark(self, count=10, time_unit=TimeUnit.MILLI):
        infer_times = self.dryrun(count=count)
        infer_times_ms = [x.convert(unit=time_unit) for x in infer_times]

        return (
            np.mean(infer_times_ms),
            np.median(infer_times_ms),
            np.std(infer_times_ms),
        )
