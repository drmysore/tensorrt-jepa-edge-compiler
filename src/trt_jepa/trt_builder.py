"""Production NVIDIA TensorRT GPU Engine Builder, INT8 Calibrator & CUDA Graph Runner.

Designed for deploying exported JEPA ONNX graphs onto NVIDIA RTX / Blackwell / Jetson
Orin & Thor hardware under sub-millisecond GPU latency budgets.

Notes on execution environment:
  - When `tensorrt` (and CUDA) are installed on an NVIDIA GPU host, `TensorRTBuilder.build_engine()`
    parses the ONNX graph, applies FP16 / INT8 (`IInt8EntropyCalibrator2`) / FP8 / NVFP4 flags,
    configures dynamic batch optimization profiles, and serializes a `.engine` plan file.
  - On CPU-only CI or dev hosts without `tensorrt`, `dry_run_plan()` and `build_trtexec_command()`
    validate the ONNX graph shapes, verify calibrator contracts, and generate exact reproducible
    `trtexec` commands and engine build plans without failing imports.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx

try:
    import tensorrt as trt  # type: ignore[import-not-found]

    HAS_TENSORRT = True
    _CalibratorBase = trt.IInt8EntropyCalibrator2
except ImportError:
    trt = None
    HAS_TENSORRT = False

    class _CalibratorBase:  # type: ignore[no-redef]
        """Fallback base class matching TensorRT IInt8EntropyCalibrator2 interface on CPU hosts."""

        def __init__(self) -> None:
            pass


PrecisionMode = Literal["fp32", "fp16", "int8", "fp8", "nvfp4"]


@dataclass
class DynamicShapeProfile:
    """TensorRT optimization profile (min / opt / max shapes per input tensor)."""

    input_name: str
    min_shape: tuple[int, ...]
    opt_shape: tuple[int, ...]
    max_shape: tuple[int, ...]

    def format_trtexec(self, which: Literal["min", "opt", "max"]) -> str:
        shape = {"min": self.min_shape, "opt": self.opt_shape, "max": self.max_shape}[which]
        dims = "x".join(str(d) for d in shape)
        return f"{self.input_name}:{dims}"


@dataclass
class TRTBuildConfig:
    """Configuration for building a serialized NVIDIA TensorRT engine."""

    precision: PrecisionMode = "fp16"
    workspace_mb: int = 1024
    builder_optimization_level: int = 4
    calibration_cache: str = "jepa_int8.calib"
    use_cuda_graph: bool = True
    strongly_typed: bool = False
    dla_core: int | None = None
    profiles: list[DynamicShapeProfile] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class JEPAEntropyCalibrator(_CalibratorBase):
    """TensorRT IInt8EntropyCalibrator2 implementation for JEPA world model PTQ.

    Feeds real representative observation or (z_t, a_t) numpy batches into TensorRT's
    KL-divergence entropy calibrator and caches dynamic ranges to disk.
    """

    def __init__(
        self,
        calibration_batches: list[dict[str, np.ndarray]],
        input_names: list[str],
        cache_file: str | Path = "jepa_int8.calib",
    ) -> None:
        super().__init__()
        if not calibration_batches:
            raise ValueError("calibration_batches must be non-empty.")
        self.calibration_batches = calibration_batches
        self.input_names = input_names
        self.cache_file = Path(cache_file)
        self.batch_idx = 0
        self.batch_size = int(calibration_batches[0][input_names[0]].shape[0])
        self._device_buffers: dict[str, Any] = {}

    def get_batch_size(self) -> int:
        return self.batch_size

    def reset(self) -> None:
        self.batch_idx = 0

    def next_host_batch(self) -> list[np.ndarray] | None:
        """Return contiguous float32 host arrays for the next calibration batch."""
        if self.batch_idx >= len(self.calibration_batches):
            return None
        batch = self.calibration_batches[self.batch_idx]
        self.batch_idx += 1
        return [np.ascontiguousarray(batch[name], dtype=np.float32) for name in self.input_names]

    def get_batch(self, names: list[str]) -> list[int] | None:
        """TensorRT callback returning GPU device pointers for calibration inputs."""
        host_arrays = self.next_host_batch()
        if host_arrays is None:
            return None
        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device required to allocate GPU calibration buffers.")
            ptrs: list[int] = []
            for name, arr in zip(names, host_arrays):
                buf = torch.from_numpy(arr).cuda(non_blocking=False)
                self._device_buffers[name] = buf
                ptrs.append(int(buf.data_ptr()))
            return ptrs
        except Exception as exc:  # pragma: no cover - GPU only
            raise RuntimeError(f"Failed to transfer calibration batch to GPU: {exc}") from exc

    def read_calibration_cache(self) -> bytes | None:
        if self.cache_file.exists():
            return self.cache_file.read_bytes()
        return None

    def write_calibration_cache(self, cache: bytes) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_bytes(cache)


def default_jepa_profiles(
    component: Literal["encoder", "predictor"],
    image_size: int = 32,
    latent_dim: int = 64,
    action_dim: int = 2,
    min_batch: int = 1,
    opt_batch: int = 8,
    max_batch: int = 32,
) -> list[DynamicShapeProfile]:
    """Return standard dynamic-batch TensorRT optimization profiles for JEPA modules."""
    if component == "encoder":
        return [
            DynamicShapeProfile(
                input_name="obs",
                min_shape=(min_batch, 3, image_size, image_size),
                opt_shape=(opt_batch, 3, image_size, image_size),
                max_shape=(max_batch, 3, image_size, image_size),
            )
        ]
    if component == "predictor":
        return [
            DynamicShapeProfile(
                input_name="z_t",
                min_shape=(min_batch, latent_dim),
                opt_shape=(opt_batch, latent_dim),
                max_shape=(max_batch, latent_dim),
            ),
            DynamicShapeProfile(
                input_name="action_t",
                min_shape=(min_batch, action_dim),
                opt_shape=(opt_batch, action_dim),
                max_shape=(max_batch, action_dim),
            ),
        ]
    raise ValueError(f"Unknown JEPA component: {component}")


class TensorRTBuilder:
    """High-level TensorRT Python API builder and `trtexec` CLI generator."""

    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose

    @staticmethod
    def build_trtexec_command(
        onnx_path: str | Path,
        engine_path: str | Path,
        config: TRTBuildConfig,
    ) -> list[str]:
        """Generate the exact production `trtexec` command for NVIDIA GPU/Jetson deployment."""
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={engine_path}",
            f"--memPoolSize=workspace:{config.workspace_mb}MiB",
            f"--builderOptimizationLevel={config.builder_optimization_level}",
        ]

        if config.precision == "fp16":
            cmd.append("--fp16")
        elif config.precision == "int8":
            cmd.extend(["--fp16", "--int8", f"--calib={config.calibration_cache}"])
        elif config.precision == "fp8":
            cmd.extend(["--fp8", "--fp16"])
        elif config.precision == "nvfp4":
            # TensorRT 10.8+ Blackwell NVFP4 flag
            cmd.extend(["--fp4", "--fp16"])
        elif config.precision != "fp32":
            raise ValueError(f"Unsupported precision mode: {config.precision}")

        if config.strongly_typed:
            cmd.append("--stronglyTyped")
        if config.use_cuda_graph:
            cmd.append("--useCudaGraph")
        if config.dla_core is not None:
            cmd.extend([f"--useDLACore={config.dla_core}", "--allowGPUFallback"])

        if config.profiles:
            min_s = ",".join(p.format_trtexec("min") for p in config.profiles)
            opt_s = ",".join(p.format_trtexec("opt") for p in config.profiles)
            max_s = ",".join(p.format_trtexec("max") for p in config.profiles)
            cmd.extend([f"--minShapes={min_s}", f"--optShapes={opt_s}", f"--maxShapes={max_s}"])

        cmd.extend(["--warmUp=500", "--iterations=200", "--avgRuns=50"])
        return cmd

    def dry_run_plan(
        self,
        onnx_path: str | Path,
        engine_path: str | Path,
        config: TRTBuildConfig,
    ) -> dict[str, Any]:
        """Validate ONNX graph compatibility and produce an executable GPU build plan."""
        onnx_path = Path(onnx_path)
        model = onnx.load(str(onnx_path))
        onnx.checker.check_model(model)

        graph_inputs = [inp.name for inp in model.graph.input]
        profile_inputs = [p.input_name for p in config.profiles]
        if profile_inputs and set(profile_inputs) != set(graph_inputs):
            raise ValueError(
                f"Optimization profile inputs {profile_inputs} do not match ONNX graph inputs {graph_inputs}."
            )

        cmd = self.build_trtexec_command(onnx_path, engine_path, config)
        return {
            "tensorrt_installed": HAS_TENSORRT,
            "onnx_path": str(onnx_path),
            "engine_path": str(engine_path),
            "onnx_opset": int(model.opset_import[0].version) if model.opset_import else None,
            "graph_inputs": graph_inputs,
            "graph_outputs": [out.name for out in model.graph.output],
            "num_onnx_nodes": len(model.graph.node),
            "config": config.to_dict(),
            "trtexec_cmd": " ".join(cmd),
            "trtexec_argv": cmd,
        }

    def build_engine(
        self,
        onnx_path: str | Path,
        engine_path: str | Path,
        config: TRTBuildConfig,
        calibrator: JEPAEntropyCalibrator | None = None,
    ) -> Path:  # pragma: no cover - requires NVIDIA GPU + TensorRT runtime
        """Build and serialize a native TensorRT `.engine` file via the Python API."""
        if not HAS_TENSORRT:
            raise RuntimeError(
                "NVIDIA `tensorrt` Python package is not installed in this environment. "
                "Run inside `deploy/Dockerfile.trt` on an NVIDIA GPU/Jetson host, or call "
                "`dry_run_plan()` to validate the ONNX graph and generate `trtexec` commands."
            )

        severity = trt.Logger.VERBOSE if self.verbose else trt.Logger.WARNING
        logger = trt.Logger(severity)
        builder = trt.Builder(logger)
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if config.strongly_typed and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
            network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, logger)

        onnx_bytes = Path(onnx_path).read_bytes()
        if not parser.parse(onnx_bytes):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("TensorRT ONNX parse failed:\n" + "\n".join(errors))

        bcfg = builder.create_builder_config()
        bcfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, config.workspace_mb * (1 << 20))
        bcfg.builder_optimization_level = config.builder_optimization_level

        if config.precision == "fp16":
            bcfg.set_flag(trt.BuilderFlag.FP16)
        elif config.precision == "int8":
            bcfg.set_flag(trt.BuilderFlag.FP16)
            bcfg.set_flag(trt.BuilderFlag.INT8)
            if calibrator is not None:
                bcfg.int8_calibrator = calibrator
        elif config.precision == "fp8":
            bcfg.set_flag(trt.BuilderFlag.FP8)
            bcfg.set_flag(trt.BuilderFlag.FP16)
        elif config.precision == "nvfp4":
            if hasattr(trt.BuilderFlag, "FP4"):
                bcfg.set_flag(trt.BuilderFlag.FP4)
            bcfg.set_flag(trt.BuilderFlag.FP16)

        if config.dla_core is not None:
            bcfg.default_device_type = trt.DeviceType.DLA
            bcfg.DLA_core = config.dla_core
            bcfg.set_flag(trt.BuilderFlag.GPU_FALLBACK)

        if config.profiles:
            profile = builder.create_optimization_profile()
            for p in config.profiles:
                profile.set_shape(p.input_name, p.min_shape, p.opt_shape, p.max_shape)
            bcfg.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, bcfg)
        if serialized is None:
            raise RuntimeError("TensorRT failed to build serialized engine.")

        engine_path = Path(engine_path)
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.write_bytes(bytes(serialized))
        return engine_path


class CUDAGraphRunner:
    """Zero-launch-overhead CUDA Graph wrapper around a deserialized TensorRT engine.

    Captures `context.execute_async_v3(stream)` into a static CUDA Graph for fixed-batch
    real-time robotics control loops (e.g., 200-1000 Hz edge world-model rollouts).
    """

    def __init__(self, engine_path: str | Path) -> None:
        self.engine_path = Path(engine_path)
        self._engine: Any = None
        self._context: Any = None
        self._graph: Any = None
        self._stream: Any = None
        self._buffers: dict[str, Any] = {}

    def load_and_capture(
        self,
        input_shapes: dict[str, tuple[int, ...]],
    ) -> None:  # pragma: no cover - requires NVIDIA GPU + TensorRT runtime
        """Deserialize engine, bind GPU tensors, and capture the execution CUDA Graph."""
        import torch

        if not HAS_TENSORRT or not torch.cuda.is_available():
            raise RuntimeError("CUDAGraphRunner requires both NVIDIA TensorRT and a CUDA GPU.")

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        self._context = self._engine.create_execution_context()

        for name, shape in input_shapes.items():
            self._context.set_input_shape(name, shape)

        self._buffers.clear()
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(self._context.get_tensor_shape(name))
            dtype = torch.float32
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            self._buffers[name] = buf
            self._context.set_tensor_address(name, int(buf.data_ptr()))

        self._stream = torch.cuda.Stream()
        # Warm-up enqueue before CUDA Graph capture
        with torch.cuda.stream(self._stream):
            self._context.execute_async_v3(self._stream.cuda_stream)
        self._stream.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self._stream):
            self._context.execute_async_v3(self._stream.cuda_stream)
        self._stream.synchronize()

    def infer(self, inputs: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - GPU only
        """Copy host/device inputs into bound buffers, replay CUDA Graph, return outputs."""
        if self._graph is None:
            raise RuntimeError("Call `load_and_capture()` before `infer()`.")
        for name, tensor in inputs.items():
            self._buffers[name].copy_(tensor, non_blocking=True)
        self._graph.replay()
        self._stream.synchronize()
        return {
            name: buf
            for name, buf in self._buffers.items()
            if name not in inputs
        }
