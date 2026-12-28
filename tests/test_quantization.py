"""Tests for FP16/FP8/INT8/NVFP4 quantization math, compression ratios, and ORT INT8 calibration."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import onnx
import torch

from trt_jepa.compiler import configure_single_thread_runtime, create_ort_session, export_to_onnx
from trt_jepa.env import generate_dataset
from trt_jepa.model import JEPAWorldModel, PhysicalProbe
from trt_jepa.quantize import (
    NVFP4_E2M1_POS,
    PRECISION_CONFIGS,
    _nearest_e2m1,
    compute_model_footprint,
    profile_quantization_frontier,
    quantize_dequantize_fp8_e4m3,
    quantize_dequantize_fp16,
    quantize_dequantize_int8,
    quantize_dequantize_nvfp4,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
)

configure_single_thread_runtime()


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    return float(torch.dot(af, bf) / (torch.norm(af) * torch.norm(bf) + 1e-12))


def test_fp16_fp8_int8_quantization_fidelity() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.5

    w_fp16 = quantize_dequantize_fp16(w)
    w_fp8_t = quantize_dequantize_fp8_e4m3(w, per_channel=False)
    w_fp8_c = quantize_dequantize_fp8_e4m3(w, per_channel=True, channel_axis=0)
    w_int8_s = quantize_dequantize_int8(w, symmetric=True, per_channel=True, channel_axis=0)
    w_int8_a = quantize_dequantize_int8(w, symmetric=False, per_channel=False)

    assert _cos_sim(w, w_fp16) > 0.9999
    assert _cos_sim(w, w_fp8_c) > 0.995
    assert _cos_sim(w, w_fp8_t) > 0.994
    assert _cos_sim(w, w_int8_s) > 0.998
    assert _cos_sim(w, w_int8_a) > 0.995

    # Per-channel should have lower or equal MSE than per-tensor on heteroscedastic channels
    scales = torch.linspace(0.05, 5.0, 64).unsqueeze(1)
    w_het = w * scales
    err_t = torch.mean((w_het - quantize_dequantize_fp8_e4m3(w_het, per_channel=False)) ** 2).item()
    err_c = torch.mean((w_het - quantize_dequantize_fp8_e4m3(w_het, per_channel=True)) ** 2).item()
    assert err_c < err_t


def test_nvfp4_e2m1_codebook_and_block16_quantizer() -> None:
    # Verify exact E2M1 grid mapping
    vals = torch.tensor([-7.0, -3.6, -1.24, -0.1, 0.0, 0.26, 1.74, 4.9, 6.0, 9.0])
    q = _nearest_e2m1(vals)
    valid = torch.cat([-NVFP4_E2M1_POS, NVFP4_E2M1_POS])
    for v in q:
        assert torch.any(torch.isclose(v, valid)), f"Value {v} not in E2M1 grid"

    # Non-multiple-of-16 shape (e.g. Conv2d 32x3x3x3 -> inner=27) & all-zero safety
    torch.manual_seed(1)
    w_conv = torch.randn(32, 3, 3, 3)
    w_q = quantize_dequantize_nvfp4(w_conv, block_size=16)
    assert w_q.shape == w_conv.shape
    assert not torch.isnan(w_q).any()
    assert _cos_sim(w_conv, w_q) > 0.97

    zeros = torch.zeros(4, 19)
    z_q = quantize_dequantize_nvfp4(zeros, block_size=16)
    assert torch.all(z_q == 0.0)


def test_model_footprint_compression_ratios() -> None:
    model = JEPAWorldModel(base_channels=32, predictor_hidden=256, predictor_blocks=3)
    fp32 = compute_model_footprint(model, PRECISION_CONFIGS["fp32"])
    fp16 = compute_model_footprint(model, PRECISION_CONFIGS["fp16"])
    fp8 = compute_model_footprint(model, PRECISION_CONFIGS["fp8_e4m3_per_channel"])
    int8 = compute_model_footprint(model, PRECISION_CONFIGS["int8_sym_per_channel"])
    nvfp4 = compute_model_footprint(model, PRECISION_CONFIGS["nvfp4_w4a4"])

    assert 1.95 <= fp16["compression_ratio"] <= 2.05
    assert 3.85 <= fp8["compression_ratio"] <= 4.05
    assert 3.85 <= int8["compression_ratio"] <= 4.05
    assert 6.50 <= nvfp4["compression_ratio"] <= 7.20
    assert nvfp4["footprint_mb"] < int8["footprint_mb"] < fp16["footprint_mb"] < fp32["footprint_mb"]


def test_ort_dynamic_and_static_int8_calibration(tmp_path: Path) -> None:
    torch.manual_seed(42)
    ds = generate_dataset(num_trajectories=16, horizon=6, image_size=32, seed=42)
    model = JEPAWorldModel(base_channels=16, predictor_hidden=64, predictor_blocks=2).eval()

    enc_fp32 = tmp_path / "enc_fp32.onnx"
    pred_fp32 = tmp_path / "pred_fp32.onnx"
    enc_dyn = tmp_path / "enc_dyn.onnx"
    enc_sta = tmp_path / "enc_sta.onnx"
    pred_sta = tmp_path / "pred_sta.onnx"

    export_to_onnx(model.encoder, ds.obs[:1, 0], enc_fp32, ["obs"], ["latent"], dynamic_batch=True)
    with torch.no_grad():
        z0 = model.encode(ds.obs[:, 0])
    export_to_onnx(
        model.predictor, (z0[:1], ds.actions[:1, 0]), pred_fp32, ["z_t", "action_t"], ["z_next"],
        dynamic_batch=True,
    )

    dyn_info = quantize_onnx_dynamic_int8(enc_fp32, enc_dyn)
    assert dyn_info["compression_ratio"] > 1.5
    onnx.checker.check_model(onnx.load(str(enc_dyn)))

    enc_calib = [{"obs": ds.obs[i : i + 4, 0].numpy()} for i in range(0, 12, 4)]
    pred_calib = [
        {"z_t": z0[i : i + 4].numpy(), "action_t": ds.actions[i : i + 4, 0].numpy()}
        for i in range(0, 12, 4)
    ]
    sta_enc_info = quantize_onnx_static_int8(enc_fp32, enc_sta, enc_calib)
    sta_pred_info = quantize_onnx_static_int8(pred_fp32, pred_sta, pred_calib)

    assert sta_enc_info["compression_ratio"] > 2.0
    assert sta_pred_info["compression_ratio"] > 2.0

    sess = create_ort_session(enc_sta, opt_level="all")
    out = sess.run(None, {"obs": ds.obs[:4, 0].numpy()})[0]
    assert out.shape == (4, 64)

    # End-to-end frontier profiler smoke test
    probe = PhysicalProbe().fit(z0.numpy(), ds.states[:, 0].numpy())
    report = profile_quantization_frontier(
        model, ds, probe, enc_int8_path=enc_sta, pred_int8_path=pred_sta,
        schemes=("fp32", "fp16", "fp8_e4m3_per_channel", "nvfp4_w4a4"),
    )
    schemes_seen = [r["scheme"] for r in report["frontier"]]
    assert "ort_static_int8" in schemes_seen
    assert "nvfp4_w4a4" in schemes_seen
    assert len(report["layer_sensitivity_nvfp4"]) > 0
