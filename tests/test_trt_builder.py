"""Tests for NVIDIA TensorRT GPU builder dry-run planning, calibrator, and trtexec CLI."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pytest
import torch

from trt_jepa.compiler import configure_single_thread_runtime, export_to_onnx
from trt_jepa.model import JEPAWorldModel
from trt_jepa.trt_builder import (
    CUDAGraphRunner,
    DynamicShapeProfile,
    HAS_TENSORRT,
    JEPAEntropyCalibrator,
    TRTBuildConfig,
    TensorRTBuilder,
    default_jepa_profiles,
)

configure_single_thread_runtime()


def test_trtexec_command_generation_all_precisions() -> None:
    profiles = default_jepa_profiles("encoder")
    for prec, expected_flag in [
        ("fp32", "--onnx="),
        ("fp16", "--fp16"),
        ("int8", "--int8"),
        ("fp8", "--fp8"),
        ("nvfp4", "--fp4"),
    ]:
        cfg = TRTBuildConfig(
            precision=prec,  # type: ignore[arg-type]
            workspace_mb=512,
            profiles=profiles,
            use_cuda_graph=True,
            dla_core=0 if prec == "int8" else None,
        )
        cmd = TensorRTBuilder.build_trtexec_command("enc.onnx", f"enc_{prec}.engine", cfg)
        joined = " ".join(cmd)
        assert expected_flag in joined
        assert "--useCudaGraph" in joined
        assert "--minShapes=obs:1x3x32x32" in joined
        assert "--optShapes=obs:8x3x32x32" in joined
        assert "--maxShapes=obs:32x3x32x32" in joined
        if prec == "int8":
            assert "--useDLACore=0" in joined


def test_entropy_calibrator_host_iteration_and_cache(tmp_path: Path) -> None:
    batches = [
        {"obs": np.random.randn(4, 3, 32, 32).astype(np.float32)},
        {"obs": np.random.randn(4, 3, 32, 32).astype(np.float32)},
    ]
    cache_path = tmp_path / "jepa.calib"
    cal = JEPAEntropyCalibrator(batches, input_names=["obs"], cache_file=cache_path)
    assert cal.get_batch_size() == 4
    assert cal.read_calibration_cache() is None

    b0 = cal.next_host_batch()
    b1 = cal.next_host_batch()
    b2 = cal.next_host_batch()
    assert b0 is not None and b0[0].shape == (4, 3, 32, 32)
    assert b1 is not None and b2 is None

    cal.write_calibration_cache(b"TRT-CALIB-DATA")
    assert cal.read_calibration_cache() == b"TRT-CALIB-DATA"


def test_trt_builder_dry_run_plan_and_mismatch_validation(tmp_path: Path) -> None:
    model = JEPAWorldModel(base_channels=16, predictor_hidden=64, predictor_blocks=1).eval()
    pred_onnx = tmp_path / "predictor.onnx"
    export_to_onnx(
        model.predictor,
        (torch.randn(1, 64), torch.randn(1, 2)),
        pred_onnx,
        ["z_t", "action_t"],
        ["z_next"],
        dynamic_batch=True,
    )

    builder = TensorRTBuilder()
    cfg = TRTBuildConfig(precision="fp8", profiles=default_jepa_profiles("predictor"))
    plan = builder.dry_run_plan(pred_onnx, tmp_path / "pred_fp8.engine", cfg)
    assert plan["graph_inputs"] == ["z_t", "action_t"]
    assert plan["graph_outputs"] == ["z_next"]
    assert "--fp8" in plan["trtexec_cmd"]
    assert "z_t:1x64,action_t:1x2" in plan["trtexec_cmd"]

    # Mismatched profile input names must fail cleanly
    bad_cfg = TRTBuildConfig(
        precision="fp16",
        profiles=[DynamicShapeProfile("wrong_input", (1, 64), (8, 64), (32, 64))],
    )
    with pytest.raises(ValueError, match="do not match ONNX graph inputs"):
        builder.dry_run_plan(pred_onnx, tmp_path / "bad.engine", bad_cfg)


def test_cpu_host_guards_for_trt_build_and_cuda_graph(tmp_path: Path) -> None:
    if not HAS_TENSORRT:
        builder = TensorRTBuilder()
        with pytest.raises(RuntimeError, match="not installed"):
            builder.build_engine(tmp_path / "a.onnx", tmp_path / "a.engine", TRTBuildConfig())

        runner = CUDAGraphRunner(tmp_path / "a.engine")
        with pytest.raises(RuntimeError, match="requires both NVIDIA TensorRT"):
            runner.load_and_capture({"obs": (1, 3, 32, 32)})
