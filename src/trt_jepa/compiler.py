"""PyTorch -> ONNX export, ONNX Runtime graph optimization, and multi-backend benchmarking.

Provides:
  - Validated ONNX export (`onnx.checker.check_model`) with dynamic batch axes and static shapes
  - ONNX Runtime graph optimization (`ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL`) with node-count
    and operator fusion inspection (Conv + BatchNorm + Act fusion)
  - Numerical parity verification between PyTorch FP32 and ONNX Runtime (< 1e-4)
  - Latency & throughput benchmarking (p50/p95/p99 ms, FPS) across batch sizes B in {1, 8, 32}
    comparing PyTorch Eager, TorchScript Traced, ORT Unoptimized, ORT Fused, and ORT INT8.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import os
from pathlib import Path
import time
import warnings
from typing import Any, Callable, Sequence

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


@dataclass
class ONNXGraphStats:
    path: str
    file_size_bytes: int
    file_size_mb: float
    num_nodes: int
    num_initializers: int
    op_counts: dict[str, int]
    input_names: list[str]
    output_names: list[str]
    has_unfused_batchnorm: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FusionReport:
    component: str
    raw_nodes: int
    optimized_nodes: int
    nodes_eliminated: int
    reduction_pct: float
    raw_op_counts: dict[str, int]
    optimized_op_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ParityReport:
    max_abs_err: float
    mean_abs_err: float
    cosine_sim: float
    passed: bool
    atol: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LatencyStats:
    backend: str
    component: str
    batch_size: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    fps: float
    batches_per_sec: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configure_single_thread_runtime() -> None:
    """Pin PyTorch and OpenMP threads to 1 for reproducible CPU benchmarking."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(1)


def create_ort_session(
    onnx_path: str | Path,
    opt_level: str = "all",
    optimized_model_filepath: str | Path | None = None,
    intra_op_threads: int = 1,
    inter_op_threads: int = 1,
) -> ort.InferenceSession:
    """Create a deterministic CPU ONNX Runtime session with explicit graph opt level."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = intra_op_threads
    so.inter_op_num_threads = inter_op_threads
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    level_map = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    }
    if opt_level not in level_map:
        raise ValueError(f"Unknown opt_level '{opt_level}'. Expected one of {list(level_map)}")
    so.graph_optimization_level = level_map[opt_level]

    if optimized_model_filepath is not None:
        so.optimized_model_filepath = str(optimized_model_filepath)

    # Silence verbose ORT optimization warnings during serialization
    so.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])


def export_to_onnx(
    model: nn.Module,
    dummy_inputs: torch.Tensor | tuple[torch.Tensor, ...],
    output_path: str | Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_batch: bool = True,
    constant_folding: bool = True,
    opset_version: int = 17,
) -> ONNXGraphStats:
    """Export a PyTorch module to ONNX and validate it via `onnx.checker.check_model`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_eval = model.eval()

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch:
        dynamic_axes = {name: {0: "batch_size"} for name in input_names + output_names}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        torch.onnx.export(
            model_eval,
            dummy_inputs,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=constant_folding,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    return inspect_onnx_graph(output_path)


def inspect_onnx_graph(onnx_path: str | Path) -> ONNXGraphStats:
    """Inspect an ONNX graph's node count, op histogram, and serialized footprint."""
    onnx_path = Path(onnx_path)
    model = onnx.load(str(onnx_path))
    graph = model.graph
    op_counts = dict(sorted(Counter(node.op_type for node in graph.node).items()))
    size_bytes = onnx_path.stat().st_size
    return ONNXGraphStats(
        path=str(onnx_path),
        file_size_bytes=size_bytes,
        file_size_mb=round(size_bytes / (1024 * 1024), 4),
        num_nodes=len(graph.node),
        num_initializers=len(graph.initializer),
        op_counts=op_counts,
        input_names=[inp.name for inp in graph.input],
        output_names=[out.name for out in graph.output],
        has_unfused_batchnorm=("BatchNormalization" in op_counts),
    )


def optimize_onnx_graph(
    raw_onnx_path: str | Path,
    optimized_onnx_path: str | Path,
    component: str = "model",
) -> FusionReport:
    """Run ONNX Runtime `ORT_ENABLE_ALL` graph optimization and measure node reduction."""
    raw_stats = inspect_onnx_graph(raw_onnx_path)
    optimized_onnx_path = Path(optimized_onnx_path)
    optimized_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    _ = create_ort_session(
        raw_onnx_path,
        opt_level="all",
        optimized_model_filepath=optimized_onnx_path,
        intra_op_threads=1,
        inter_op_threads=1,
    )
    opt_stats = inspect_onnx_graph(optimized_onnx_path)
    eliminated = raw_stats.num_nodes - opt_stats.num_nodes
    reduction_pct = 100.0 * eliminated / max(raw_stats.num_nodes, 1)
    return FusionReport(
        component=component,
        raw_nodes=raw_stats.num_nodes,
        optimized_nodes=opt_stats.num_nodes,
        nodes_eliminated=eliminated,
        reduction_pct=round(reduction_pct, 2),
        raw_op_counts=raw_stats.op_counts,
        optimized_op_counts=opt_stats.op_counts,
    )


def verify_numerical_parity(
    pt_model: nn.Module,
    ort_session: ort.InferenceSession,
    pt_inputs: tuple[torch.Tensor, ...],
    ort_feed: dict[str, np.ndarray],
    atol: float = 1e-4,
) -> ParityReport:
    """Compare PyTorch FP32 outputs against ONNX Runtime outputs."""
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(*pt_inputs).detach().cpu().numpy()
    ort_out = ort_session.run(None, ort_feed)[0]

    diff = np.abs(pt_out - ort_out)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    flat_pt = pt_out.reshape(-1).astype(np.float64)
    flat_ort = ort_out.reshape(-1).astype(np.float64)
    cos = float(
        np.dot(flat_pt, flat_ort) / (np.linalg.norm(flat_pt) * np.linalg.norm(flat_ort) + 1e-12)
    )
    return ParityReport(
        max_abs_err=max_abs,
        mean_abs_err=mean_abs,
        cosine_sim=cos,
        passed=(max_abs < atol),
        atol=atol,
    )


def benchmark_callable(
    fn: Callable[[], Any],
    backend: str,
    component: str,
    batch_size: int,
    warmup: int = 12,
    iters: int = 60,
) -> LatencyStats:
    """Measure real wall-clock p50/p95/p99 latency (ms) and throughput (FPS)."""
    for _ in range(warmup):
        fn()

    times_ms = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms[i] = (time.perf_counter() - t0) * 1000.0

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    p99 = float(np.percentile(times_ms, 99))
    mean = float(np.mean(times_ms))
    batches_per_sec = 1000.0 / max(p50, 1e-6)
    fps = batches_per_sec * batch_size

    return LatencyStats(
        backend=backend,
        component=component,
        batch_size=batch_size,
        p50_ms=round(p50, 4),
        p95_ms=round(p95, 4),
        p99_ms=round(p99, 4),
        mean_ms=round(mean, 4),
        fps=round(fps, 1),
        batches_per_sec=round(batches_per_sec, 1),
    )


def compile_and_benchmark_suite(
    encoder: nn.Module,
    predictor: nn.Module,
    export_dir: str | Path,
    enc_int8_path: str | Path | None = None,
    pred_int8_path: str | Path | None = None,
    batch_sizes: Sequence[int] = (1, 8, 32),
    image_size: int = 32,
    latent_dim: int = 64,
    action_dim: int = 2,
    warmup: int = 10,
    iters: int = 50,
) -> dict[str, Any]:
    """Export, optimize, verify parity, and benchmark all JEPA deployment backends."""
    configure_single_thread_runtime()
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    encoder = encoder.eval()
    predictor = predictor.eval()

    dummy_obs = torch.randn(1, 3, image_size, image_size)
    dummy_z = torch.randn(1, latent_dim)
    dummy_a = torch.randn(1, action_dim)

    # 1. Export unfused (raw Conv+BN+Act) + folded dynamic-batch + static B=1 ONNX models
    enc_raw_path = export_dir / "encoder_raw.onnx"
    enc_dyn_path = export_dir / "encoder_fp32.onnx"
    enc_static_path = export_dir / "encoder_static_b1.onnx"
    enc_opt_path = export_dir / "encoder_ort_fused.onnx"

    pred_raw_path = export_dir / "predictor_raw.onnx"
    pred_dyn_path = export_dir / "predictor_fp32.onnx"
    pred_static_path = export_dir / "predictor_static_b1.onnx"
    pred_opt_path = export_dir / "predictor_ort_fused.onnx"

    enc_raw_stats = export_to_onnx(
        encoder, dummy_obs, enc_raw_path, ["obs"], ["latent"], dynamic_batch=True, constant_folding=False
    )
    enc_dyn_stats = export_to_onnx(
        encoder, dummy_obs, enc_dyn_path, ["obs"], ["latent"], dynamic_batch=True, constant_folding=True
    )
    enc_static_stats = export_to_onnx(
        encoder, dummy_obs, enc_static_path, ["obs"], ["latent"], dynamic_batch=False, constant_folding=True
    )

    pred_raw_stats = export_to_onnx(
        predictor, (dummy_z, dummy_a), pred_raw_path, ["z_t", "action_t"], ["z_next"],
        dynamic_batch=True, constant_folding=False,
    )
    pred_dyn_stats = export_to_onnx(
        predictor, (dummy_z, dummy_a), pred_dyn_path, ["z_t", "action_t"], ["z_next"],
        dynamic_batch=True, constant_folding=True,
    )
    pred_static_stats = export_to_onnx(
        predictor, (dummy_z, dummy_a), pred_static_path, ["z_t", "action_t"], ["z_next"],
        dynamic_batch=False, constant_folding=True,
    )

    # 2. Run ORT_ENABLE_ALL graph fusion and record node reduction
    enc_fusion = optimize_onnx_graph(enc_raw_path, enc_opt_path, component="encoder")
    pred_fusion = optimize_onnx_graph(pred_raw_path, pred_opt_path, component="predictor")

    # 3. Create sessions for benchmarking
    sess_enc_unopt = create_ort_session(enc_raw_path, opt_level="disable")
    sess_enc_fused = create_ort_session(enc_raw_path, opt_level="all")
    sess_pred_unopt = create_ort_session(pred_raw_path, opt_level="disable")
    sess_pred_fused = create_ort_session(pred_raw_path, opt_level="all")

    sess_enc_int8 = create_ort_session(enc_int8_path, opt_level="all") if enc_int8_path else None
    sess_pred_int8 = create_ort_session(pred_int8_path, opt_level="all") if pred_int8_path else None

    # 4. Numerical parity verification (B=1 and B=8)
    test_obs_b8 = torch.randn(8, 3, image_size, image_size)
    test_z_b8 = torch.randn(8, latent_dim)
    test_a_b8 = torch.randn(8, action_dim)
    parity = {
        "encoder_b1": verify_numerical_parity(
            encoder, sess_enc_fused, (dummy_obs,), {"obs": dummy_obs.numpy()}
        ).to_dict(),
        "encoder_b8": verify_numerical_parity(
            encoder, sess_enc_fused, (test_obs_b8,), {"obs": test_obs_b8.numpy()}
        ).to_dict(),
        "predictor_b1": verify_numerical_parity(
            predictor, sess_pred_fused, (dummy_z, dummy_a),
            {"z_t": dummy_z.numpy(), "action_t": dummy_a.numpy()},
        ).to_dict(),
        "predictor_b8": verify_numerical_parity(
            predictor, sess_pred_fused, (test_z_b8, test_a_b8),
            {"z_t": test_z_b8.numpy(), "action_t": test_a_b8.numpy()},
        ).to_dict(),
    }

    # 5. TorchScript traced modules (compatible across PyTorch 2.1 through 2.16+)
    trace_fn = getattr(torch.jit, "trace", None) or torch.jit._trace.trace
    freeze_fn = getattr(torch.jit, "freeze", None) or torch.jit._freeze.freeze
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        ts_encoder = freeze_fn(trace_fn(encoder, dummy_obs).eval())
        ts_predictor = freeze_fn(trace_fn(predictor, (dummy_z, dummy_a)).eval())

    # 6. Benchmark across batch sizes
    latencies: list[dict[str, Any]] = []
    for b in batch_sizes:
        # Scale iterations slightly for larger batch sizes to keep runtime crisp
        b_iters = iters if b == 1 else (max(30, iters // 2) if b == 8 else max(20, iters // 3))
        obs_t = torch.randn(b, 3, image_size, image_size)
        z_t = torch.randn(b, latent_dim)
        a_t = torch.randn(b, action_dim)
        obs_np = obs_t.numpy()
        z_np = z_t.numpy()
        a_np = a_t.numpy()

        def _run_pt_enc() -> None:
            with torch.no_grad():
                encoder(obs_t)

        def _run_pt_pred() -> None:
            with torch.no_grad():
                predictor(z_t, a_t)

        def _run_pt_step() -> None:
            with torch.no_grad():
                z = encoder(obs_t)
                predictor(z, a_t)

        def _run_ts_enc() -> None:
            with torch.no_grad():
                ts_encoder(obs_t)

        def _run_ts_pred() -> None:
            with torch.no_grad():
                ts_predictor(z_t, a_t)

        def _run_ts_step() -> None:
            with torch.no_grad():
                z = ts_encoder(obs_t)
                ts_predictor(z, a_t)

        def _run_ort_unopt_enc() -> None:
            sess_enc_unopt.run(None, {"obs": obs_np})

        def _run_ort_unopt_pred() -> None:
            sess_pred_unopt.run(None, {"z_t": z_np, "action_t": a_np})

        def _run_ort_unopt_step() -> None:
            z = sess_enc_unopt.run(None, {"obs": obs_np})[0]
            sess_pred_unopt.run(None, {"z_t": z, "action_t": a_np})

        def _run_ort_fused_enc() -> None:
            sess_enc_fused.run(None, {"obs": obs_np})

        def _run_ort_fused_pred() -> None:
            sess_pred_fused.run(None, {"z_t": z_np, "action_t": a_np})

        def _run_ort_fused_step() -> None:
            z = sess_enc_fused.run(None, {"obs": obs_np})[0]
            sess_pred_fused.run(None, {"z_t": z, "action_t": a_np})

        backend_fns: list[tuple[str, str, Callable[[], Any]]] = [
            ("pytorch_eager_fp32", "encoder", _run_pt_enc),
            ("pytorch_eager_fp32", "predictor", _run_pt_pred),
            ("pytorch_eager_fp32", "jepa_step", _run_pt_step),
            ("torchscript_traced_fp32", "encoder", _run_ts_enc),
            ("torchscript_traced_fp32", "predictor", _run_ts_pred),
            ("torchscript_traced_fp32", "jepa_step", _run_ts_step),
            ("ort_unoptimized_fp32", "encoder", _run_ort_unopt_enc),
            ("ort_unoptimized_fp32", "predictor", _run_ort_unopt_pred),
            ("ort_unoptimized_fp32", "jepa_step", _run_ort_unopt_step),
            ("ort_fused_fp32", "encoder", _run_ort_fused_enc),
            ("ort_fused_fp32", "predictor", _run_ort_fused_pred),
            ("ort_fused_fp32", "jepa_step", _run_ort_fused_step),
        ]

        if sess_enc_int8 is not None and sess_pred_int8 is not None:
            def _run_ort_int8_enc() -> None:
                sess_enc_int8.run(None, {"obs": obs_np})

            def _run_ort_int8_pred() -> None:
                sess_pred_int8.run(None, {"z_t": z_np, "action_t": a_np})

            def _run_ort_int8_step() -> None:
                z = sess_enc_int8.run(None, {"obs": obs_np})[0]
                sess_pred_int8.run(None, {"z_t": z, "action_t": a_np})

            backend_fns.extend([
                ("ort_quantized_int8", "encoder", _run_ort_int8_enc),
                ("ort_quantized_int8", "predictor", _run_ort_int8_pred),
                ("ort_quantized_int8", "jepa_step", _run_ort_int8_step),
            ])

        for backend_name, comp_name, fn in backend_fns:
            stats = benchmark_callable(fn, backend_name, comp_name, b, warmup=warmup, iters=b_iters)
            latencies.append(stats.to_dict())

    return {
        "exports": {
            "encoder_raw": enc_raw_stats.to_dict(),
            "encoder_fp32_dynamic": enc_dyn_stats.to_dict(),
            "encoder_fp32_static_b1": enc_static_stats.to_dict(),
            "predictor_raw": pred_raw_stats.to_dict(),
            "predictor_fp32_dynamic": pred_dyn_stats.to_dict(),
            "predictor_fp32_static_b1": pred_static_stats.to_dict(),
        },
        "fusion": {
            "encoder": enc_fusion.to_dict(),
            "predictor": pred_fusion.to_dict(),
        },
        "parity": parity,
        "latencies": latencies,
    }
