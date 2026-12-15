"""Fixed-shape TensorRT Actor inference on the Jetson GPU."""

from pathlib import Path
from threading import Lock

import numpy as np


class TensorRtActor:
    """Run one fixed-size FP32 observation and return the exported scalar."""

    def __init__(self, engine_path, expected_tensorrt_version, expected_cuda_version,
                 expected_device_model, *, input_name='observation', output_name='mean',
                 observation_dim=264):
        import tensorrt as trt
        from cuda.bindings import runtime as cu

        self.cu = cu
        self._lock = Lock()
        self._stream = None
        self._buffers = {}
        self._closed = False
        self.logger = trt.Logger(trt.Logger.ERROR)
        if trt.__version__ != expected_tensorrt_version:
            raise ValueError('TensorRT runtime differs from engine build version')
        actual_cuda = self._check(cu.cudaRuntimeGetVersion())
        if actual_cuda != expected_cuda_version:
            raise ValueError('CUDA runtime differs from engine build version')
        actual_model = Path('/proc/device-tree/model').read_bytes().split(b'\0', 1)[0].decode()
        if actual_model != expected_device_model:
            raise ValueError('GPU engine was built for a different device model')
        if self._check(cu.cudaGetDeviceCount()) < 1:
            raise RuntimeError('TensorRT requires an available CUDA device')
        self._input_name = input_name
        self._output_name = output_name
        self._input_shape = (1, observation_dim)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise ValueError('TensorRT engine deserialization failed')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise ValueError('TensorRT execution context creation failed')
        shapes = {input_name: self._input_shape, output_name: (1, 1)}
        modes = {input_name: trt.TensorIOMode.INPUT, output_name: trt.TensorIOMode.OUTPUT}
        if output_name == 'mean':
            shapes['log_std'] = (1, 1)
            modes['log_std'] = trt.TensorIOMode.OUTPUT
        names = {self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)}
        if names != set(shapes):
            raise ValueError('TensorRT engine I/O names differ from Actor contract')
        for name, shape in shapes.items():
            if (tuple(self.engine.get_tensor_shape(name)) != shape
                    or self.engine.get_tensor_dtype(name) != trt.DataType.FLOAT
                    or self.engine.get_tensor_mode(name) != modes[name]):
                raise ValueError('TensorRT engine I/O shape or dtype differs from Actor contract')
        self._output = np.empty((1, 1), dtype=np.float32)
        try:
            self._stream = self._check(cu.cudaStreamCreate())
            for name, shape in shapes.items():
                ptr = self._check(cu.cudaMalloc(int(np.prod(shape)) * 4))
                self._buffers[name] = ptr
                if not self.context.set_tensor_address(name, int(ptr)):
                    raise RuntimeError('TensorRT failed to bind ' + name)
        except Exception:
            self.close()
            raise

    def _check(self, result):
        code = result[0] if isinstance(result, tuple) else result
        if code != self.cu.cudaError_t.cudaSuccess:
            raise RuntimeError('CUDA runtime error: ' + str(code))
        return result[1] if isinstance(result, tuple) and len(result) > 1 else None

    def predict(self, observation):
        obs = np.ascontiguousarray(observation, dtype=np.float32).reshape(self._input_shape)
        with self._lock:
            if self._closed:
                raise RuntimeError('TensorRT actor is closed')
            self._check(self.cu.cudaMemcpy(
                int(self._buffers[self._input_name]), int(obs.ctypes.data), obs.nbytes,
                self.cu.cudaMemcpyKind.cudaMemcpyHostToDevice))
            if not self.context.execute_async_v3(int(self._stream)):
                raise RuntimeError('TensorRT execution failed')
            self._check(self.cu.cudaStreamSynchronize(self._stream))
            self._check(self.cu.cudaMemcpy(
                int(self._output.ctypes.data), int(self._buffers[self._output_name]), self._output.nbytes,
                self.cu.cudaMemcpyKind.cudaMemcpyDeviceToHost))
            return float(self._output[0, 0])

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._stream is not None:
                self._check(self.cu.cudaStreamSynchronize(self._stream))
            for ptr in self._buffers.values():
                self._check(self.cu.cudaFree(int(ptr)))
            self._buffers.clear()
            if self._stream is not None:
                self._check(self.cu.cudaStreamDestroy(self._stream))
                self._stream = None
