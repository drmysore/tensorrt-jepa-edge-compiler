"""Tests for JEPA world model architecture, Conv+BN fusion, ONNX export, and ORT parity."""

from __future__ import annotations

import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"

import onnx
import pytest
import torch

from trt_jepa.compiler import (
    configure_single_thread_runtime,
    create_ort_session,
    export_to_onnx,
    inspect_onnx_graph,
    optimize_onnx_graph,
    verify_numerical_parity,
)
from trt_jepa.env import generate_dataset
from trt_jepa.model import (
    JEPAWorldModel,
    PhysicalProbe,
    fuse_conv_bn_in_module,
    train_jepa_world_model,
)

configure_single_thread_runtime()


def test_env_dataset_shapes_and_determinism() -> None:
    ds1 = generate_dataset(num_trajectories=10, horizon=6, image_size=32, seed=7)
    ds2 = generate_dataset(num_trajectories=10, horizon=6, image_size=32, seed=7)
    assert ds1.obs.shape == (10, 7, 3, 32, 32)
    assert ds1.actions.shape == (10, 6, 2)
    assert ds1.states.shape == (10, 7, 4)
    assert torch.allclose(ds1.obs, ds2.obs)
    assert float(ds1.obs.min()) >= 0.0 and float(ds1.obs.max()) <= 1.0


def test_conv_bn_fusion_numerical_equivalence() -> None:
    torch.manual_seed(0)
    model = JEPAWorldModel(base_channels=16, predictor_hidden=64, predictor_blocks=2)
    # Run one forward in train mode so BN running stats are non-trivial
    model.train()
    x_tr = torch.randn(16, 3, 32, 32)
    _ = model.encode(x_tr)
    model.eval()

    fused = fuse_conv_bn_in_module(model)
    x_te = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        z_raw = model.encode(x_te)
        z_fused = fused.encode(x_te)
    assert torch.max(torch.abs(z_raw - z_fused)).item() < 1e-5


def test_short_training_and_physical_probe() -> None:
    ds = generate_dataset(num_trajectories=48, horizon=6, image_size=32, seed=11)
    model = JEPAWorldModel(base_channels=12, predictor_hidden=64, predictor_blocks=1)
    hist = train_jepa_world_model(model, ds, epochs=6, batch_size=32, lr=4e-3, seed=11)
    assert len(hist.loss_curve) == 6
    assert hist.loss_curve[-1] < hist.loss_curve[0]

    with torch.no_grad():
        obs_all = ds.obs.reshape(-1, *ds.obs.shape[2:])
        st_all = ds.states.reshape(-1, 4).numpy()
        z = model.encode(obs_all).numpy()
    probe = PhysicalProbe(ridge_alpha=1e-2).fit(z, st_all)
    eval_res = probe.evaluate_r2(z, st_all)
    assert eval_res["r2_position"] > 0.70
    assert eval_res["r2_overall"] > 0.55


def test_onnx_export_checker_fusion_and_parity(tmp_path: Path) -> None:
    torch.manual_seed(42)
    model = JEPAWorldModel(base_channels=16, predictor_hidden=64, predictor_blocks=2)
    # Populate BN running stats
    model.train()
    _ = model.encode(torch.randn(12, 3, 32, 32))
    model.eval()

    dummy_obs = torch.randn(1, 3, 32, 32)
    dummy_z = torch.randn(1, 64)
    dummy_a = torch.randn(1, 2)

    enc_raw = tmp_path / "enc_raw.onnx"
    enc_opt = tmp_path / "enc_opt.onnx"
    enc_static = tmp_path / "enc_static.onnx"
    pred_dyn = tmp_path / "pred_dyn.onnx"

    raw_stats = export_to_onnx(
        model.encoder, dummy_obs, enc_raw, ["obs"], ["latent"],
        dynamic_batch=True, constant_folding=False,
    )
    assert raw_stats.has_unfused_batchnorm is True
    onnx.checker.check_model(onnx.load(str(enc_raw)))

    # Static batch=1 export
    static_stats = export_to_onnx(
        model.encoder, dummy_obs, enc_static, ["obs"], ["latent"],
        dynamic_batch=False, constant_folding=True,
    )
    assert static_stats.num_nodes > 0
    onnx.checker.check_model(onnx.load(str(enc_static)))

    # ORT_ENABLE_ALL graph fusion eliminates BatchNormalization and reduces node count
    fusion_rep = optimize_onnx_graph(enc_raw, enc_opt, component="encoder")
    assert fusion_rep.optimized_nodes < fusion_rep.raw_nodes
    assert fusion_rep.nodes_eliminated >= 4
    assert "BatchNormalization" not in fusion_rep.optimized_op_counts

    # Export predictor
    export_to_onnx(
        model.predictor, (dummy_z, dummy_a), pred_dyn, ["z_t", "action_t"], ["z_next"],
        dynamic_batch=True, constant_folding=True,
    )
    pred_stats = inspect_onnx_graph(pred_dyn)
    assert pred_stats.input_names == ["z_t", "action_t"]
    assert pred_stats.output_names == ["z_next"]

    # Numerical parity PyTorch vs ONNX Runtime (< 1e-4) across B=1 and B=8
    sess_enc = create_ort_session(enc_raw, opt_level="all")
    sess_pred = create_ort_session(pred_dyn, opt_level="all")

    for b in (1, 8):
        obs_b = torch.randn(b, 3, 32, 32)
        p_enc = verify_numerical_parity(model.encoder, sess_enc, (obs_b,), {"obs": obs_b.numpy()}, atol=1e-4)
        assert p_enc.passed, f"Encoder parity failed at B={b}: {p_enc}"
        assert p_enc.max_abs_err < 1e-4

        z_b = torch.randn(b, 64)
        a_b = torch.randn(b, 2)
        p_pred = verify_numerical_parity(
            model.predictor, sess_pred, (z_b, a_b), {"z_t": z_b.numpy(), "action_t": a_b.numpy()}, atol=1e-4
        )
        assert p_pred.passed, f"Predictor parity failed at B={b}: {p_pred}"
        assert p_pred.max_abs_err < 1e-4
