"""Quantization engine for JEPA World Models: real ONNX Runtime INT8 + precision frontier.

Implements:
  1. Real ONNX Runtime quantization:
     - Dynamic INT8 quantization (`quantize_dynamic`)
     - Static calibrated QDQ INT8 quantization (`quantize_static` with `CalibrationDataReader`
       and `quant_pre_process`)
  2. Mathematically faithful fake-quantization & error-sensitivity profiler across:
     - FP32 (32.0 bits/param baseline)
     - FP16 (16.0 bits/param IEEE 754 binary16)
     - FP8 E4M3FN per-tensor & per-channel (8.0 bits/param OCP FP8, max=448.0)
     - INT8 symmetric per-channel & asymmetric per-tensor (8.0 bits/param)
     - NVFP4 (NVIDIA Blackwell TensorRT 2026: 4-bit E2M1 codebook with block-16 FP8 E4M3
       microscaling factors + FP32 per-tensor global scale, 4.5 effective bits/param)
  3. Downstream physical & rollout sensitivity profiling:
     - Model footprint (MB) and compression ratio
     - Latent embedding cosine similarity & relative L2 drift
     - Multi-step latent rollout drift at horizons H in {1, 5, 10}
     - Physical Ridge probe R^2 preservation (encoded z_t and rolled-out z_{t+5})
     - Per-layer mixed-precision sensitivity ranking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Sequence

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
import torch.nn as nn

from trt_jepa.compiler import create_ort_session
from trt_jepa.env import PlanarPuckDataset
from trt_jepa.model import JEPAWorldModel, PhysicalProbe, fuse_conv_bn_in_module

# OCP FP8 E4M3FN max finite representable magnitude
FP8_E4M3_MAX: float = 448.0

# Exact NVIDIA Blackwell NVFP4 4-bit E2M1 positive codebook (plus mirrored negatives -> 16 states)
NVFP4_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
NVFP4_E2M1_MAX: float = 6.0


# ---------------------------------------------------------------------------
# 1. Real ONNX Runtime INT8 Quantization (Dynamic & Static Calibrated QDQ)
# ---------------------------------------------------------------------------


class DictCalibrationDataReader(CalibrationDataReader):
    """ONNX Runtime CalibrationDataReader backed by a list of numpy feed dicts."""

    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self._samples = samples
        self._iter = iter(self._samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._samples)


def quantize_onnx_dynamic_int8(
    input_onnx: str | Path,
    output_onnx: str | Path,
    weight_type: QuantType = QuantType.QUInt8,
) -> dict[str, Any]:
    """Run real ONNX Runtime dynamic INT8 quantization with pre-processing."""
    input_onnx = Path(input_onnx)
    output_onnx = Path(output_onnx)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = Path(tmpdir) / "preprocessed.onnx"
        quant_pre_process(str(input_onnx), str(prep_path), skip_symbolic_shape=False)
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(output_onnx),
            weight_type=weight_type,
        )

    onnx_model = onnx.load(str(output_onnx))
    onnx.checker.check_model(onnx_model)
    in_size = input_onnx.stat().st_size
    out_size = output_onnx.stat().st_size
    return {
        "input_path": str(input_onnx),
        "output_path": str(output_onnx),
        "input_mb": round(in_size / (1024 * 1024), 4),
        "output_mb": round(out_size / (1024 * 1024), 4),
        "compression_ratio": round(in_size / max(out_size, 1), 3),
        "num_nodes": len(onnx_model.graph.node),
    }


def quantize_onnx_static_int8(
    input_onnx: str | Path,
    output_onnx: str | Path,
    calibration_samples: list[dict[str, np.ndarray]],
    quant_format: QuantFormat = QuantFormat.QDQ,
    activation_type: QuantType = QuantType.QUInt8,
    weight_type: QuantType = QuantType.QInt8,
    calibrate_method: CalibrationMethod = CalibrationMethod.MinMax,
    per_channel: bool = True,
) -> dict[str, Any]:
    """Run real ONNX Runtime static calibrated QDQ INT8 quantization."""
    input_onnx = Path(input_onnx)
    output_onnx = Path(output_onnx)
    output_onnx.parent.mkdir(parents=True, exist_ok=True)

    reader = DictCalibrationDataReader(calibration_samples)
    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = Path(tmpdir) / "preprocessed.onnx"
        quant_pre_process(str(input_onnx), str(prep_path), skip_symbolic_shape=False)
        quantize_static(
            model_input=str(prep_path),
            model_output=str(output_onnx),
            calibration_data_reader=reader,
            quant_format=quant_format,
            activation_type=activation_type,
            weight_type=weight_type,
            calibrate_method=calibrate_method,
            per_channel=per_channel,
        )

    onnx_model = onnx.load(str(output_onnx))
    onnx.checker.check_model(onnx_model)
    in_size = input_onnx.stat().st_size
    out_size = output_onnx.stat().st_size
    return {
        "input_path": str(input_onnx),
        "output_path": str(output_onnx),
        "input_mb": round(in_size / (1024 * 1024), 4),
        "output_mb": round(out_size / (1024 * 1024), 4),
        "compression_ratio": round(in_size / max(out_size, 1), 3),
        "num_nodes": len(onnx_model.graph.node),
        "calibration_batches": len(calibration_samples),
    }


# ---------------------------------------------------------------------------
# 2. Mathematically Faithful Quantization Primitives (FP16, FP8, INT8, NVFP4)
# ---------------------------------------------------------------------------


def quantize_dequantize_fp16(x: torch.Tensor) -> torch.Tensor:
    """IEEE 754 binary16 round-trip quantization."""
    return x.to(torch.float16).to(torch.float32)


def quantize_dequantize_fp8_e4m3(
    x: torch.Tensor,
    per_channel: bool = False,
    channel_axis: int = 0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """OCP FP8 E4M3FN fake-quantization (1 sign, 4 exp, 3 mantissa, max=448.0)."""
    if per_channel and x.ndim >= 2:
        reduce_dims = tuple(d for d in range(x.ndim) if d != channel_axis)
        amax = x.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=eps)
    else:
        amax = x.abs().amax().clamp(min=eps)

    scale = amax / FP8_E4M3_MAX
    scaled = (x / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    q = scaled.to(torch.float8_e4m3fn).to(torch.float32)
    return q * scale


def quantize_dequantize_int8(
    x: torch.Tensor,
    symmetric: bool = True,
    per_channel: bool = False,
    channel_axis: int = 0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """INT8 symmetric ([-127, 127]) or asymmetric ([0, 255] with zero-point) fake-quantization."""
    if per_channel and x.ndim >= 2:
        reduce_dims = tuple(d for d in range(x.ndim) if d != channel_axis)
    else:
        reduce_dims = None

    if symmetric:
        if reduce_dims is not None:
            amax = x.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=eps)
        else:
            amax = x.abs().amax().clamp(min=eps)
        scale = amax / 127.0
        q = torch.round(x / scale).clamp(-127.0, 127.0)
        return q * scale

    # Asymmetric affine quantization to uint8 [0, 255]
    if reduce_dims is not None:
        x_min = x.amin(dim=reduce_dims, keepdim=True)
        x_max = x.amax(dim=reduce_dims, keepdim=True)
    else:
        x_min = x.amin()
        x_max = x.amax()
    # Ensure 0 is representable (standard TensorRT/ORT affine range)
    x_min = torch.minimum(x_min, torch.zeros_like(x_min))
    x_max = torch.maximum(x_max, torch.zeros_like(x_max))
    scale = (x_max - x_min).clamp(min=eps) / 255.0
    zp = torch.round(-x_min / scale).clamp(0.0, 255.0)
    q = torch.round(x / scale + zp).clamp(0.0, 255.0)
    return (q - zp) * scale


def _nearest_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Round arbitrary float32 tensor values to exact 4-bit E2M1 grid points."""
    sign = torch.sign(x)
    ax = x.abs().clamp(max=NVFP4_E2M1_MAX)
    codebook = NVFP4_E2M1_POS.to(device=x.device, dtype=x.dtype)
    # Compute distance to all 8 non-negative E2M1 levels
    idx = torch.argmin((ax.unsqueeze(-1) - codebook).abs(), dim=-1)
    q_mag = codebook[idx]
    return torch.where(q_mag == 0.0, q_mag, sign * q_mag)


def quantize_dequantize_nvfp4(
    x: torch.Tensor,
    block_size: int = 16,
    eps: float = 1e-12,
) -> torch.Tensor:
    """NVIDIA Blackwell TensorRT 2026 NVFP4 fake-quantization.

    Format specification:
      - Element payload: 4-bit E2M1 floating-point ({+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6})
      - Microscaling block: 16 contiguous elements along the inner/reduction dimension
      - Per-block scale: 8-bit FP8 E4M3FN positive scale (0.5 bits/element overhead)
      - Per-tensor global scale: FP32 scalar aligning block scales into FP8 E4M3 range
      - Total effective footprint: 4.5 bits/element (~7.1x compression over FP32)
    """
    orig_shape = x.shape
    if x.numel() == 0:
        return x.clone()

    # Flatten into (num_rows, inner_dim) so block-16 aligns along inner reduction axis
    if x.ndim == 1:
        mat = x.unsqueeze(0)
    elif x.ndim == 4:
        # Conv2d weight (C_out, C_in, kH, kW) -> block along (C_in * kH * kW)
        # or Conv2d activation (B, C, H, W) -> move C last to block along channels
        mat = x.reshape(orig_shape[0], -1)
    else:
        mat = x.reshape(-1, orig_shape[-1])

    rows, cols = mat.shape
    pad = (block_size - (cols % block_size)) % block_size
    if pad > 0:
        mat_padded = torch.nn.functional.pad(mat, (0, pad), value=0.0)
    else:
        mat_padded = mat

    blocks = mat_padded.reshape(rows, -1, block_size)

    # Second-level FP32 per-tensor global scale maps max block scale onto FP8_E4M3_MAX
    tensor_amax = blocks.abs().amax().clamp(min=eps)
    s_tensor = tensor_amax / (NVFP4_E2M1_MAX * FP8_E4M3_MAX)

    # First-level per-block scale quantized to FP8 E4M3FN
    block_amax = blocks.abs().amax(dim=-1, keepdim=True)
    raw_block_scale = (block_amax / (NVFP4_E2M1_MAX * s_tensor)).clamp(max=FP8_E4M3_MAX)
    # Non-zero blocks get minimum positive FP8 subnormal/normal floor to avoid div-by-zero
    s_block_fp8 = raw_block_scale.to(torch.float8_e4m3fn).to(torch.float32)

    eff_scale = s_tensor * s_block_fp8
    safe_scale = torch.where(eff_scale > 0.0, eff_scale, torch.ones_like(eff_scale))
    normalized = torch.where(eff_scale > 0.0, blocks / safe_scale, torch.zeros_like(blocks))
    q_blocks = _nearest_e2m1(normalized) * eff_scale

    out = q_blocks.reshape(rows, cols + pad)[:, :cols]
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 3. Model-Level Precision Simulation & Footprint Calculator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PrecisionConfig:
    name: str
    label: str
    weight_scheme: str
    act_scheme: str
    bits_per_param: float


PRECISION_CONFIGS: dict[str, PrecisionConfig] = {
    "fp32": PrecisionConfig("fp32", "FP32 (Baseline)", "fp32", "fp32", 32.0),
    "fp16": PrecisionConfig("fp16", "FP16 (W16A16)", "fp16", "fp16", 16.0),
    "fp8_e4m3_per_tensor": PrecisionConfig(
        "fp8_e4m3_per_tensor", "FP8 E4M3 (Per-Tensor)", "fp8_tensor", "fp8_tensor", 8.0
    ),
    "fp8_e4m3_per_channel": PrecisionConfig(
        "fp8_e4m3_per_channel", "FP8 E4M3 (Per-Channel)", "fp8_channel", "fp8_tensor", 8.0
    ),
    "int8_sym_per_channel": PrecisionConfig(
        "int8_sym_per_channel", "INT8 (Sym W / Asym A)", "int8_sym_channel", "int8_asym_tensor", 8.0
    ),
    "int8_asym_per_tensor": PrecisionConfig(
        "int8_asym_per_tensor", "INT8 (Asym Per-Tensor)", "int8_asym_tensor", "int8_asym_tensor", 8.0
    ),
    "nvfp4_w4a8": PrecisionConfig(
        "nvfp4_w4a8", "NVFP4 W4A8 (Block-16 FP8 Scale)", "nvfp4_block16", "fp8_tensor", 4.5
    ),
    "nvfp4_w4a4": PrecisionConfig(
        "nvfp4_w4a4", "NVFP4 W4A4 (Blackwell E2M1)", "nvfp4_block16", "nvfp4_block16", 4.5
    ),
}


def _apply_tensor_quant(x: torch.Tensor, scheme: str, is_weight: bool) -> torch.Tensor:
    if scheme == "fp32":
        return x
    if scheme == "fp16":
        return quantize_dequantize_fp16(x)
    if scheme == "fp8_tensor":
        return quantize_dequantize_fp8_e4m3(x, per_channel=False)
    if scheme == "fp8_channel":
        return quantize_dequantize_fp8_e4m3(x, per_channel=is_weight, channel_axis=0)
    if scheme == "int8_sym_channel":
        return quantize_dequantize_int8(x, symmetric=True, per_channel=is_weight, channel_axis=0)
    if scheme == "int8_asym_tensor":
        return quantize_dequantize_int8(x, symmetric=False, per_channel=False)
    if scheme == "nvfp4_block16":
        return quantize_dequantize_nvfp4(x, block_size=16)
    raise ValueError(f"Unknown quantization scheme: {scheme}")


def compute_model_footprint(model: JEPAWorldModel, config: PrecisionConfig) -> dict[str, float]:
    """Compute exact parameter + quantization scale metadata footprint in MB."""
    fused = fuse_conv_bn_in_module(model)
    deploy_modules = [fused.encoder, fused.predictor]

    fp32_bytes = 0.0
    quant_bytes = 0.0
    total_params = 0

    for root in deploy_modules:
        for m in root.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w_numel = m.weight.numel()
                b_numel = m.bias.numel() if m.bias is not None else 0
                total_params += w_numel + b_numel
                fp32_bytes += (w_numel + b_numel) * 4.0

                # Biases remain in FP16/FP32 in TensorRT (FP16 for <=16-bit formats, FP32 for FP32)
                bias_bytes = b_numel * (4.0 if config.name == "fp32" else 2.0)

                if config.weight_scheme == "nvfp4_block16":
                    # 4 bits/element E2M1 + 8 bits FP8 E4M3 scale per 16 elements + 4-byte global FP32 scale
                    num_blocks = int(np.ceil(w_numel / 16.0))
                    w_bytes = w_numel * 0.5 + num_blocks * 1.0 + 4.0
                elif config.weight_scheme in ("fp8_channel", "int8_sym_channel"):
                    # 1 byte/weight + 4-byte FP32 scale per output channel
                    out_ch = m.weight.shape[0]
                    w_bytes = w_numel * 1.0 + out_ch * 4.0
                elif config.weight_scheme in ("fp8_tensor", "int8_asym_tensor"):
                    # 1 byte/weight + tensor scale (+ zero-point)
                    w_bytes = w_numel * 1.0 + 8.0
                elif config.weight_scheme == "fp16":
                    w_bytes = w_numel * 2.0
                else:
                    w_bytes = w_numel * 4.0

                quant_bytes += w_bytes + bias_bytes

    fp32_mb = fp32_bytes / (1024 * 1024)
    quant_mb = quant_bytes / (1024 * 1024)
    eff_bits = (quant_bytes * 8.0) / max(total_params, 1)
    return {
        "total_params": int(total_params),
        "fp32_mb": round(fp32_mb, 4),
        "footprint_mb": round(quant_mb, 4),
        "compression_ratio": round(fp32_bytes / max(quant_bytes, 1.0), 3),
        "effective_bits_per_param": round(eff_bits, 3),
    }


def apply_fake_quantization(
    world_model: JEPAWorldModel,
    config: PrecisionConfig,
    layer_filter: str | None = None,
) -> tuple[JEPAWorldModel, list[Any]]:
    """Fuse Conv+BN and apply weight + activation fake-quantization to a deep copy.

    If `layer_filter` is set, only the matching named module is quantized (for per-layer
    sensitivity profiling). Returns `(quantized_model, hook_handles)`.
    """
    q_model = fuse_conv_bn_in_module(world_model).eval()
    handles: list[Any] = []

    if config.name == "fp32":
        return q_model, handles

    for prefix, submod in [("encoder", q_model.encoder), ("predictor", q_model.predictor)]:
        for name, m in submod.named_modules():
            full_name = f"{prefix}.{name}"
            if not isinstance(m, (nn.Conv2d, nn.Linear)):
                continue
            if layer_filter is not None and full_name != layer_filter:
                continue

            with torch.no_grad():
                m.weight.data.copy_(_apply_tensor_quant(m.weight.data, config.weight_scheme, is_weight=True))
                if m.bias is not None and config.weight_scheme != "fp32":
                    m.bias.data.copy_(quantize_dequantize_fp16(m.bias.data))

            if config.act_scheme != "fp32":
                act_scheme = config.act_scheme

                def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], _s: str = act_scheme) -> tuple[torch.Tensor, ...]:
                    x = inputs[0]
                    return (_apply_tensor_quant(x, _s, is_weight=False),) + inputs[1:]

                handles.append(m.register_forward_pre_hook(_pre_hook))

    return q_model, handles


# ---------------------------------------------------------------------------
# 4. Quantization Frontier & Multi-Step Rollout Sensitivity Profiler
# ---------------------------------------------------------------------------


def _cosine_and_l2(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float, float]:
    """Compute mean per-sample cosine similarity, L2 drift, and relative L2 drift."""
    ref2d = ref.reshape(-1, ref.shape[-1]).astype(np.float64)
    app2d = approx.reshape(-1, approx.shape[-1]).astype(np.float64)
    dot = np.sum(ref2d * app2d, axis=-1)
    n_ref = np.linalg.norm(ref2d, axis=-1) + 1e-12
    n_app = np.linalg.norm(app2d, axis=-1) + 1e-12
    cos = float(np.mean(dot / (n_ref * n_app)))
    diff_norm = np.linalg.norm(ref2d - app2d, axis=-1)
    l2 = float(np.mean(diff_norm))
    rel_l2 = float(np.mean(diff_norm / n_ref))
    return cos, l2, rel_l2


@dataclass
class QuantizationMetrics:
    scheme: str
    label: str
    footprint_mb: float
    compression_ratio: float
    effective_bits_per_param: float
    latent_cosine_sim: float
    latent_l2_drift: float
    latent_rel_l2_drift: float
    rollout_cosine_h1: float
    rollout_cosine_h5: float
    rollout_cosine_h10: float
    rollout_rel_l2_h1: float
    rollout_rel_l2_h5: float
    rollout_rel_l2_h10: float
    probe_r2_overall: float
    probe_r2_position: float
    probe_r2_velocity: float
    probe_r2_rollout_h5: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_world_model_precision(
    fp32_model: JEPAWorldModel,
    test_dataset: PlanarPuckDataset,
    probe: PhysicalProbe,
    config: PrecisionConfig,
    ref_cache: dict[str, np.ndarray] | None = None,
) -> QuantizationMetrics:
    """Evaluate a precision scheme on latent fidelity, H=1/5/10 rollouts, and probe R^2."""
    obs_all = test_dataset.obs       # (N, T+1, 3, 32, 32)
    actions = test_dataset.actions   # (N, T, 2)
    states = test_dataset.states     # (N, T+1, 4)
    n, t_plus_1 = obs_all.shape[0], obs_all.shape[1]
    horizon = min(10, actions.shape[1])

    obs_flat = obs_all.reshape(n * t_plus_1, *obs_all.shape[2:])
    states_flat = states.reshape(n * t_plus_1, states.shape[-1]).numpy()

    if ref_cache is None:
        fp32_model.eval()
        with torch.no_grad():
            z_ref_flat = fp32_model.encode(obs_flat).numpy()
            z0_ref = fp32_model.encode(obs_all[:, 0])
            roll_ref = fp32_model.rollout_latent(z0_ref, actions[:, :horizon]).numpy()
    else:
        z_ref_flat = ref_cache["z_ref_flat"]
        roll_ref = ref_cache["roll_ref"]

    q_model, handles = apply_fake_quantization(fp32_model, config)
    try:
        with torch.no_grad():
            z_q_flat = q_model.encode(obs_flat).numpy()
            z0_q = q_model.encode(obs_all[:, 0])
            roll_q = q_model.rollout_latent(z0_q, actions[:, :horizon]).numpy()
    finally:
        for h in handles:
            h.remove()

    fp_info = compute_model_footprint(fp32_model, config)
    lat_cos, lat_l2, lat_rel = _cosine_and_l2(z_ref_flat, z_q_flat)

    c1, _, r1 = _cosine_and_l2(roll_ref[:, 0], roll_q[:, 0])
    h5_idx = min(4, horizon - 1)
    h10_idx = min(9, horizon - 1)
    c5, _, r5 = _cosine_and_l2(roll_ref[:, h5_idx], roll_q[:, h5_idx])
    c10, _, r10 = _cosine_and_l2(roll_ref[:, h10_idx], roll_q[:, h10_idx])

    probe_enc = probe.evaluate_r2(z_q_flat, states_flat)
    probe_h5 = probe.evaluate_r2(roll_q[:, h5_idx], states[:, h5_idx + 1].numpy())

    return QuantizationMetrics(
        scheme=config.name,
        label=config.label,
        footprint_mb=fp_info["footprint_mb"],
        compression_ratio=fp_info["compression_ratio"],
        effective_bits_per_param=fp_info["effective_bits_per_param"],
        latent_cosine_sim=round(lat_cos, 6),
        latent_l2_drift=round(lat_l2, 6),
        latent_rel_l2_drift=round(lat_rel, 6),
        rollout_cosine_h1=round(c1, 6),
        rollout_cosine_h5=round(c5, 6),
        rollout_cosine_h10=round(c10, 6),
        rollout_rel_l2_h1=round(r1, 6),
        rollout_rel_l2_h5=round(r5, 6),
        rollout_rel_l2_h10=round(r10, 6),
        probe_r2_overall=round(probe_enc["r2_overall"], 5),
        probe_r2_position=round(probe_enc["r2_position"], 5),
        probe_r2_velocity=round(probe_enc["r2_velocity"], 5),
        probe_r2_rollout_h5=round(probe_h5["r2_overall"], 5),
    )


def evaluate_ort_int8_models(
    fp32_model: JEPAWorldModel,
    enc_int8_path: str | Path,
    pred_int8_path: str | Path,
    test_dataset: PlanarPuckDataset,
    probe: PhysicalProbe,
    ref_cache: dict[str, np.ndarray],
) -> QuantizationMetrics:
    """Evaluate real serialized ONNX Runtime INT8 models on the exact same metrics."""
    obs_all = test_dataset.obs
    actions = test_dataset.actions
    states = test_dataset.states
    n, t_plus_1 = obs_all.shape[0], obs_all.shape[1]
    horizon = min(10, actions.shape[1])

    obs_flat_np = obs_all.reshape(n * t_plus_1, *obs_all.shape[2:]).numpy()
    states_flat = states.reshape(n * t_plus_1, states.shape[-1]).numpy()

    sess_enc = create_ort_session(enc_int8_path, opt_level="all")
    sess_pred = create_ort_session(pred_int8_path, opt_level="all")

    z_q_flat = sess_enc.run(None, {"obs": obs_flat_np})[0]
    z_cur = sess_enc.run(None, {"obs": obs_all[:, 0].numpy()})[0]
    roll_list = []
    for t in range(horizon):
        z_cur = sess_pred.run(None, {"z_t": z_cur, "action_t": actions[:, t].numpy()})[0]
        roll_list.append(z_cur)
    roll_q = np.stack(roll_list, axis=1)

    total_int8_bytes = Path(enc_int8_path).stat().st_size + Path(pred_int8_path).stat().st_size
    fp32_info = compute_model_footprint(fp32_model, PRECISION_CONFIGS["fp32"])
    fp32_bytes = fp32_info["fp32_mb"] * 1024 * 1024

    lat_cos, lat_l2, lat_rel = _cosine_and_l2(ref_cache["z_ref_flat"], z_q_flat)
    c1, _, r1 = _cosine_and_l2(ref_cache["roll_ref"][:, 0], roll_q[:, 0])
    h5_idx = min(4, horizon - 1)
    h10_idx = min(9, horizon - 1)
    c5, _, r5 = _cosine_and_l2(ref_cache["roll_ref"][:, h5_idx], roll_q[:, h5_idx])
    c10, _, r10 = _cosine_and_l2(ref_cache["roll_ref"][:, h10_idx], roll_q[:, h10_idx])

    probe_enc = probe.evaluate_r2(z_q_flat, states_flat)
    probe_h5 = probe.evaluate_r2(roll_q[:, h5_idx], states[:, h5_idx + 1].numpy())

    return QuantizationMetrics(
        scheme="ort_static_int8",
        label="ORT Static QDQ INT8 (Real)",
        footprint_mb=round(total_int8_bytes / (1024 * 1024), 4),
        compression_ratio=round(fp32_bytes / max(total_int8_bytes, 1), 3),
        effective_bits_per_param=round((total_int8_bytes * 8.0) / max(fp32_info["total_params"], 1), 3),
        latent_cosine_sim=round(lat_cos, 6),
        latent_l2_drift=round(lat_l2, 6),
        latent_rel_l2_drift=round(lat_rel, 6),
        rollout_cosine_h1=round(c1, 6),
        rollout_cosine_h5=round(c5, 6),
        rollout_cosine_h10=round(c10, 6),
        rollout_rel_l2_h1=round(r1, 6),
        rollout_rel_l2_h5=round(r5, 6),
        rollout_rel_l2_h10=round(r10, 6),
        probe_r2_overall=round(probe_enc["r2_overall"], 5),
        probe_r2_position=round(probe_enc["r2_position"], 5),
        probe_r2_velocity=round(probe_enc["r2_velocity"], 5),
        probe_r2_rollout_h5=round(probe_h5["r2_overall"], 5),
    )


def profile_layer_sensitivity(
    fp32_model: JEPAWorldModel,
    test_dataset: PlanarPuckDataset,
    scheme: str = "nvfp4_w4a4",
) -> list[dict[str, Any]]:
    """Measure per-layer quantization sensitivity by quantizing one layer at a time."""
    cfg = PRECISION_CONFIGS[scheme]
    obs0 = test_dataset.obs[:, 0]
    act0 = test_dataset.actions[:, 0]
    fp32_model.eval()
    with torch.no_grad():
        z_ref = fp32_model.encode(obs0)
        z1_ref = fp32_model.predict(z_ref, act0).numpy()

    fused_ref = fuse_conv_bn_in_module(fp32_model)
    layer_names: list[str] = []
    for prefix, submod in [("encoder", fused_ref.encoder), ("predictor", fused_ref.predictor)]:
        for name, m in submod.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                layer_names.append(f"{prefix}.{name}")

    results = []
    for lname in layer_names:
        q_model, handles = apply_fake_quantization(fp32_model, cfg, layer_filter=lname)
        try:
            with torch.no_grad():
                z_q = q_model.encode(obs0)
                z1_q = q_model.predict(z_q, act0).numpy()
        finally:
            for h in handles:
                h.remove()
        cos, l2, rel_l2 = _cosine_and_l2(z1_ref, z1_q)
        results.append({
            "layer": lname,
            "scheme": scheme,
            "step_cosine_sim": round(cos, 6),
            "step_l2_drift": round(l2, 6),
            "step_rel_l2_drift": round(rel_l2, 6),
        })

    results.sort(key=lambda r: r["step_rel_l2_drift"], reverse=True)
    return results


def profile_quantization_frontier(
    fp32_model: JEPAWorldModel,
    test_dataset: PlanarPuckDataset,
    probe: PhysicalProbe,
    enc_int8_path: str | Path | None = None,
    pred_int8_path: str | Path | None = None,
    schemes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run full precision sweep across FP32, FP16, FP8 E4M3, INT8, ORT INT8, and NVFP4."""
    obs_all = test_dataset.obs
    actions = test_dataset.actions
    n, t_plus_1 = obs_all.shape[0], obs_all.shape[1]
    horizon = min(10, actions.shape[1])
    obs_flat = obs_all.reshape(n * t_plus_1, *obs_all.shape[2:])

    fp32_model.eval()
    with torch.no_grad():
        z_ref_flat = fp32_model.encode(obs_flat).numpy()
        z0_ref = fp32_model.encode(obs_all[:, 0])
        roll_ref = fp32_model.rollout_latent(z0_ref, actions[:, :horizon]).numpy()
    ref_cache = {"z_ref_flat": z_ref_flat, "roll_ref": roll_ref}

    selected = list(schemes) if schemes is not None else list(PRECISION_CONFIGS.keys())
    frontier: list[dict[str, Any]] = []
    for name in selected:
        metrics = evaluate_world_model_precision(
            fp32_model, test_dataset, probe, PRECISION_CONFIGS[name], ref_cache=ref_cache
        )
        frontier.append(metrics.to_dict())

    if enc_int8_path is not None and pred_int8_path is not None:
        ort_metrics = evaluate_ort_int8_models(
            fp32_model, enc_int8_path, pred_int8_path, test_dataset, probe, ref_cache=ref_cache
        )
        frontier.append(ort_metrics.to_dict())

    layer_sensitivity = profile_layer_sensitivity(fp32_model, test_dataset, scheme="nvfp4_w4a4")
    return {
        "frontier": frontier,
        "layer_sensitivity_nvfp4": layer_sensitivity,
    }
