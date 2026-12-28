#!/usr/bin/env python3
"""Reproducible End-to-End Benchmark Suite for TensorRT & ONNX JEPA Edge Compiler.

Runs genuinely on CPU (single-threaded for deterministic, zero-contention timing):
  1. Generates synthetic 2D continuous-control pixel rollouts (train & test splits).
  2. Trains the TensorRT-friendly JEPA World Model (CNN Encoder + Residual MLP Predictor).
  3. Fits a held-out Ridge physical probe z_t -> (x, y, vx, vy).
  4. Exports validated ONNX graphs (dynamic batch & static B=1), runs ORT graph fusion
     (`ORT_DISABLE_ALL` vs `ORT_ENABLE_ALL`), and runs real ORT Dynamic + Static QDQ INT8
     quantization with real calibration observations/latents.
  5. Benchmarks real p50/p95/p99 latency & FPS across batch sizes B in {1, 8, 32} for:
       - PyTorch Eager FP32
       - TorchScript Traced FP32
       - ONNX Runtime Unoptimized FP32
       - ONNX Runtime Fused FP32
       - ONNX Runtime Quantized INT8
  6. Profiles the full quantization precision frontier (FP32, FP16, FP8 E4M3, INT8,
     real ORT Static QDQ INT8, NVIDIA Blackwell NVFP4 W4A8 & W4A4) on footprint,
     latent cosine similarity, H=1/5/10 rollout drift, and downstream physical probe R^2.
  7. Validates NVIDIA TensorRT GPU build plans (`dry_run_plan` + `trtexec` commands).
  8. Saves all real measurements to `results/metrics.json` and generates 2 high-res figures:
       - `results/runtime_latency_and_fusion.png`
       - `results/quantization_precision_frontier.png`
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

# Strictly pin CPU threading BEFORE importing torch/numpy/ort
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import torch

from trt_jepa.compiler import (
    compile_and_benchmark_suite,
    configure_single_thread_runtime,
    export_to_onnx,
)
from trt_jepa.env import generate_dataset
from trt_jepa.model import JEPAWorldModel, PhysicalProbe, train_jepa_world_model
from trt_jepa.quantize import (
    profile_quantization_frontier,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
)
from trt_jepa.trt_builder import (
    TRTBuildConfig,
    TensorRTBuilder,
    default_jepa_profiles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


def _set_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f9fafb",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })


def plot_runtime_latency_and_fusion(metrics: dict[str, Any], out_path: Path) -> None:
    """Generate Figure 1: Latency p50/p95 across backends/batches + ORT Graph Fusion."""
    _set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    lat_rows = metrics["benchmark"]["latencies"]
    backends = [
        ("pytorch_eager_fp32", "PyTorch Eager FP32", "#475569"),
        ("torchscript_traced_fp32", "TorchScript FP32", "#2563eb"),
        ("ort_unoptimized_fp32", "ORT Unopt FP32", "#f59e0b"),
        ("ort_fused_fp32", "ORT Fused FP32", "#0d9488"),
        ("ort_quantized_int8", "ORT Static INT8", "#7c3aed"),
    ]
    batch_sizes = [1, 8, 32]

    def _lookup(backend: str, comp: str, b: int) -> dict[str, Any]:
        for row in lat_rows:
            if row["backend"] == backend and row["component"] == comp and row["batch_size"] == b:
                return row
        raise KeyError((backend, comp, b))

    # Panel A: Full JEPA Step (Encoder + Predictor) latency p50 with p95 whisker across batch sizes
    ax = axes[0]
    x = np.arange(len(batch_sizes))
    width = 0.155
    for idx, (bkey, blabel, color) in enumerate(backends):
        p50s = [_lookup(bkey, "jepa_step", b)["p50_ms"] for b in batch_sizes]
        p95s = [_lookup(bkey, "jepa_step", b)["p95_ms"] for b in batch_sizes]
        err_hi = [max(0.0, hi - mid) for mid, hi in zip(p50s, p95s)]
        offset = (idx - (len(backends) - 1) / 2.0) * width
        bars = ax.bar(
            x + offset,
            p50s,
            width=width * 0.92,
            label=blabel,
            color=color,
            edgecolor="#1e293b",
            linewidth=0.5,
            yerr=[np.zeros(len(p50s)), err_hi],
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#0f172a"},
        )
        for bar, val, hi in zip(bars, p50s, p95s):
            txt = f"{val:.2f}" if val < 10 else f"{val:.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(val, hi) + 0.35,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.0,
                rotation=90,
                color="#0f172a",
            )

    ax.axhline(5.0, color="#dc2626", linestyle=":", linewidth=1.3, label="5.0 ms Edge Budget (200 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B = {b}" for b in batch_sizes])
    ax.set_ylabel("Latency (ms, p50 bar + p95 cap)")
    ax.set_title("A. JEPA Step Latency (Encoder + Predictor)")
    ax.set_ylim(0, max(r["p95_ms"] for r in lat_rows if r["component"] == "jepa_step") * 1.28)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel B: Speedup vs PyTorch Eager FP32 across batch sizes (JEPA Step)
    ax = axes[1]
    for bkey, blabel, color in backends[1:]:
        speedups = [
            _lookup("pytorch_eager_fp32", "jepa_step", b)["p50_ms"]
            / max(_lookup(bkey, "jepa_step", b)["p50_ms"], 1e-6)
            for b in batch_sizes
        ]
        ax.plot(batch_sizes, speedups, marker="o", linewidth=2.2, markersize=6.5, label=blabel, color=color)
        for bx, sp in zip(batch_sizes, speedups):
            dy = 7
            if bx == 8 and bkey == "ort_quantized_int8":
                dy = -13
            elif bx == 8 and bkey == "ort_fused_fp32":
                dy = 8
            elif bx == 8 and bkey == "ort_unoptimized_fp32":
                dy = -12
            ax.annotate(f"{sp:.2f}x", (bx, sp), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=8.0, color=color, fontweight="bold")
    ax.axhline(1.0, color="#475569", linestyle="--", linewidth=1.1, label="PyTorch Eager (1.00x)")
    ax.set_xticks(batch_sizes)
    ax.set_xticklabels([f"B={b}" for b in batch_sizes])
    ax.set_xlabel("Batch Size")
    ax.set_ylabel("Speedup over PyTorch Eager FP32 (x)")
    ax.set_title("B. Runtime Speedup Scaling (1-Thread CPU)")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel C: ONNX Runtime Graph Optimization (Node Count Reduction: Conv+BN+Act Fusion)
    ax = axes[2]
    fusion = metrics["benchmark"]["fusion"]
    comps = ["Vision Encoder\n(Conv-BN-ReLU)", "Action Predictor\n(Residual MLP)"]
    raw_counts = [fusion["encoder"]["raw_nodes"], fusion["predictor"]["raw_nodes"]]
    opt_counts = [fusion["encoder"]["optimized_nodes"], fusion["predictor"]["optimized_nodes"]]
    cx = np.arange(len(comps))
    bw = 0.32
    b1 = ax.bar(cx - bw / 2, raw_counts, width=bw, label="ORT_DISABLE_ALL (Raw)", color="#f59e0b", edgecolor="#1e293b", linewidth=0.6)
    b2 = ax.bar(cx + bw / 2, opt_counts, width=bw, label="ORT_ENABLE_ALL (Fused)", color="#0d9488", edgecolor="#1e293b", linewidth=0.6)
    for bar, v in zip(b1, raw_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    for bar, v, red in zip(
        b2, opt_counts, [fusion["encoder"]["reduction_pct"], fusion["predictor"]["reduction_pct"]]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.6,
            f"{v}\n(-{red:.0f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=8.8,
            color="#0f766e",
        )
    ax.set_xticks(cx)
    ax.set_xticklabels(comps)
    ax.set_ylabel("ONNX Graph Node Count")
    ax.set_title("C. Graph Fusion (Conv+BN+Act Folding)")
    ax.set_ylim(0, max(raw_counts) * 1.28)
    ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "TensorRT / ONNX Edge Compiler: Real Single-Thread CPU Runtime Latency & Graph Optimization",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def plot_quantization_precision_frontier(metrics: dict[str, Any], out_path: Path) -> None:
    """Generate Figure 2: Memory footprint vs cosine similarity, multi-step rollout drift, and R^2."""
    _set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.3), dpi=220)

    frontier = metrics["quantization"]["frontier"]
    short_names = {
        "fp32": "FP32",
        "fp16": "FP16",
        "fp8_e4m3_per_tensor": "FP8-T",
        "fp8_e4m3_per_channel": "FP8-C",
        "int8_sym_per_channel": "INT8-Sym",
        "int8_asym_per_tensor": "INT8-Asym",
        "ort_static_int8": "ORT-INT8*",
        "nvfp4_w4a8": "NVFP4\nW4A8",
        "nvfp4_w4a4": "NVFP4\nW4A4",
    }
    palette = {
        "fp32": "#334155",
        "fp16": "#2563eb",
        "fp8_e4m3_per_tensor": "#0891b2",
        "fp8_e4m3_per_channel": "#0d9488",
        "int8_sym_per_channel": "#16a34a",
        "int8_asym_per_tensor": "#ca8a04",
        "ort_static_int8": "#7c3aed",
        "nvfp4_w4a8": "#ea580c",
        "nvfp4_w4a4": "#dc2626",
    }

    # Panel A: Footprint (MB) vs Latent Cosine Similarity & Probe R^2 (Pareto Frontier)
    ax = axes[0]
    r2_vals = [r["probe_r2_overall"] for r in frontier]
    y_min = max(0.0, min(r2_vals) - 0.045)
    y_max = min(1.015, max(r2_vals) + 0.045)
    x_max = max(r["footprint_mb"] for r in frontier) * 1.18

    # Non-overlapping callout target positions (data coordinates) with clean leader arrows
    by_scheme = {r["scheme"]: r for r in frontier}
    callout_xy: dict[str, tuple[float, float]] = {
        "fp32": (1.82, max(r2_vals) - 0.032),
        "fp16": (1.28, max(r2_vals) + 0.015),
        "int8_sym_per_channel": (0.06, max(r2_vals) + 0.022),
        "ort_static_int8": (1.02, max(r2_vals) - 0.035),
        "fp8_e4m3_per_channel": (1.02, max(r2_vals) - 0.082),
        "fp8_e4m3_per_tensor": (0.06, max(r2_vals) - 0.055),
        "nvfp4_w4a8": (0.62, by_scheme["nvfp4_w4a8"]["probe_r2_overall"] - 0.005),
        "nvfp4_w4a4": (0.62, by_scheme["nvfp4_w4a4"]["probe_r2_overall"] + 0.012),
    }

    for row in frontier:
        s = row["scheme"]
        mb = row["footprint_mb"]
        r2 = row["probe_r2_overall"]
        cos = row["latent_cosine_sim"]
        c = palette.get(s, "#334155")
        marker = "*" if s == "ort_static_int8" else ("D" if "nvfp4" in s else "o")
        ms = 145 if marker == "*" else 85
        ax.scatter(mb, r2, s=ms, color=c, marker=marker, edgecolor="#0f172a", linewidth=0.8, zorder=4)

        if s not in callout_xy:
            continue
        tx, ty = callout_xy[s]
        ax.annotate(
            f"{short_names.get(s, s).replace(chr(10), ' ')} (cos={cos:.4f})",
            xy=(mb, r2),
            xytext=(tx, ty),
            fontsize=7.3,
            color="#0f172a",
            fontweight="bold" if s in ("fp32", "ort_static_int8", "nvfp4_w4a8", "nvfp4_w4a4") else "normal",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.85, "shrinkA": 2, "shrinkB": 4},
            bbox={"boxstyle": "round,pad=0.18", "fc": "#ffffff", "ec": "#e2e8f0", "alpha": 0.9},
            zorder=5,
        )
    ax.set_xlabel("Model Footprint (MB, lower is better)")
    ax.set_ylabel("Physical Linear Probe $R^2$ (higher is better)")
    ax.set_title("A. Precision-Compression Pareto Frontier")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0.0, x_max)

    # Panel B: Multi-Step Open-Loop Latent Rollout Relative L2 Drift (H = 1, 5, 10)
    ax = axes[1]
    selected_roll = [
        "fp16",
        "fp8_e4m3_per_channel",
        "int8_sym_per_channel",
        "ort_static_int8",
        "nvfp4_w4a8",
        "nvfp4_w4a4",
    ]
    row_by_scheme = {r["scheme"]: r for r in frontier}
    horizons = [1, 5, 10]
    for s in selected_roll:
        if s not in row_by_scheme:
            continue
        r = row_by_scheme[s]
        drifts = [r["rollout_rel_l2_h1"], r["rollout_rel_l2_h5"], r["rollout_rel_l2_h10"]]
        ls = "--" if s == "ort_static_int8" else "-"
        mk = "*" if s == "ort_static_int8" else ("D" if "nvfp4" in s else "o")
        ax.plot(
            horizons,
            drifts,
            marker=mk,
            linestyle=ls,
            linewidth=2.1,
            markersize=7.0 if mk != "*" else 9.5,
            color=palette[s],
            label=short_names[s].replace("\n", " "),
        )
    ax.set_xticks(horizons)
    ax.set_xticklabels(["H = 1", "H = 5", "H = 10"])
    ax.set_xlabel("Open-Loop Latent Rollout Horizon")
    ax.set_ylabel("Relative L2 Drift vs FP32 Rollout")
    ax.set_title("B. Multi-Step Latent Rollout Drift")
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel C: Compression Ratio & Downstream Rollout Probe R^2 (H=5)
    ax = axes[2]
    order = [
        "fp32",
        "fp16",
        "fp8_e4m3_per_channel",
        "int8_sym_per_channel",
        "ort_static_int8",
        "nvfp4_w4a8",
        "nvfp4_w4a4",
    ]
    rows_ord = [row_by_scheme[s] for s in order if s in row_by_scheme]
    labels = [short_names[r["scheme"]] for r in rows_ord]
    comp_ratios = [r["compression_ratio"] for r in rows_ord]
    r2_enc = [r["probe_r2_overall"] for r in rows_ord]
    r2_h5 = [r["probe_r2_rollout_h5"] for r in rows_ord]

    xi = np.arange(len(rows_ord))
    bar_colors = [palette[r["scheme"]] for r in rows_ord]
    bars = ax.bar(xi, comp_ratios, width=0.52, color=bar_colors, alpha=0.82, edgecolor="#1e293b", linewidth=0.6)
    for bar, cr in zip(bars, comp_ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cr + 0.14,
            f"{cr:.1f}x",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Weight Compression Ratio vs FP32 (x)")
    ax.set_ylim(0, max(comp_ratios) * 1.24)
    ax.set_title("C. Compression Ratio vs Probe $R^2$ Retention")

    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(xi, r2_enc, color="#0f172a", marker="o", linewidth=1.8, markersize=5.5, label="Encoded $z_t$ $R^2$")
    ax2.plot(xi, r2_h5, color="#dc2626", marker="s", linestyle="--", linewidth=1.8, markersize=5.0, label="Rollout $z_{t+5}$ $R^2$")
    ax2.set_ylabel("Physical Probe $R^2$", color="#0f172a")
    ax2.set_ylim(max(0.0, min(r2_h5) - 0.12), 1.04)
    ax2.legend(fontsize=7.8, loc="lower right")

    fig.suptitle(
        "JEPA World-Model Quantization Precision Frontier: FP32 → FP16 → FP8 E4M3 → INT8 → Blackwell NVFP4",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=220)
    plt.close(fig)


def main() -> None:
    t_global = time.perf_counter()
    configure_single_thread_runtime()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Generating synthetic 2D continuous-control pixel rollout datasets...")
    train_ds = generate_dataset(num_trajectories=150, horizon=10, image_size=32, seed=42)
    test_ds = generate_dataset(num_trajectories=50, horizon=10, image_size=32, seed=1337)

    print("[2/6] Training TensorRT-friendly JEPA World Model (Conv-BN-ReLU Encoder + Residual Predictor)...")
    model = JEPAWorldModel(
        in_channels=3,
        latent_dim=64,
        action_dim=2,
        base_channels=24,
        predictor_hidden=192,
        predictor_blocks=3,
        activation="relu",
    )
    history = train_jepa_world_model(
        model,
        train_ds,
        epochs=16,
        batch_size=64,
        lr=3e-3,
        ema_momentum=0.95,
        seed=42,
    )
    print(
        f"      Trained {history.epochs} epochs in {history.train_seconds:.2f}s "
        f"(pred_loss={history.final_pred_loss:.4f}, var_loss={history.final_var_loss:.4f})"
    )

    # Fit physical Ridge probe on train latents, evaluate on held-out test trajectories
    model.eval()
    with torch.no_grad():
        tr_obs = train_ds.obs.reshape(-1, *train_ds.obs.shape[2:])
        tr_st = train_ds.states.reshape(-1, 4).numpy()
        tr_z = model.encode(tr_obs).numpy()

        te_obs = test_ds.obs.reshape(-1, *test_ds.obs.shape[2:])
        te_st = test_ds.states.reshape(-1, 4).numpy()
        te_z = model.encode(te_obs).numpy()

    probe = PhysicalProbe(ridge_alpha=1e-2).fit(tr_z, tr_st)
    fp32_probe_metrics = probe.evaluate_r2(te_z, te_st)
    print(
        f"      Held-out FP32 Physical Probe R^2: overall={fp32_probe_metrics['r2_overall']:.4f} "
        f"(pos={fp32_probe_metrics['r2_position']:.4f}, vel={fp32_probe_metrics['r2_velocity']:.4f})"
    )

    # Export ONNX + run real ORT quantization in temporary build workspace (so huge binaries stay out of git)
    with tempfile.TemporaryDirectory(prefix="trt_jepa_build_") as tmp_str:
        build_dir = Path(tmp_str)

        print("[3/6] Exporting ONNX graphs & running real ONNX Runtime INT8 quantization...")
        dummy_obs = torch.randn(1, 3, 32, 32)
        dummy_z = torch.randn(1, 64)
        dummy_a = torch.randn(1, 2)

        enc_fp32_path = build_dir / "encoder_fp32.onnx"
        pred_fp32_path = build_dir / "predictor_fp32.onnx"
        export_to_onnx(model.encoder, dummy_obs, enc_fp32_path, ["obs"], ["latent"], dynamic_batch=True, constant_folding=True)
        export_to_onnx(
            model.predictor, (dummy_z, dummy_a), pred_fp32_path, ["z_t", "action_t"], ["z_next"],
            dynamic_batch=True, constant_folding=True,
        )

        # Build real calibration sets from training trajectories
        calib_obs = train_ds.obs[:32, 0]  # 32 real observations
        enc_calib_samples = [{"obs": calib_obs[i : i + 4].numpy()} for i in range(0, 32, 4)]
        with torch.no_grad():
            calib_z = model.encode(calib_obs).numpy()
        calib_a = train_ds.actions[:32, 0].numpy()
        pred_calib_samples = [
            {"z_t": calib_z[i : i + 4], "action_t": calib_a[i : i + 4]} for i in range(0, 32, 4)
        ]

        enc_dyn_int8_path = build_dir / "encoder_int8_dynamic.onnx"
        pred_dyn_int8_path = build_dir / "predictor_int8_dynamic.onnx"
        enc_sta_int8_path = build_dir / "encoder_int8_static_qdq.onnx"
        pred_sta_int8_path = build_dir / "predictor_int8_static_qdq.onnx"

        ort_dyn_enc = quantize_onnx_dynamic_int8(enc_fp32_path, enc_dyn_int8_path)
        ort_dyn_pred = quantize_onnx_dynamic_int8(pred_fp32_path, pred_dyn_int8_path)
        ort_sta_enc = quantize_onnx_static_int8(enc_fp32_path, enc_sta_int8_path, enc_calib_samples)
        ort_sta_pred = quantize_onnx_static_int8(pred_fp32_path, pred_sta_int8_path, pred_calib_samples)
        print(
            f"      ORT Static QDQ INT8: encoder {ort_sta_enc['input_mb']:.2f}MB -> {ort_sta_enc['output_mb']:.2f}MB "
            f"({ort_sta_enc['compression_ratio']:.2f}x), predictor {ort_sta_pred['input_mb']:.2f}MB -> "
            f"{ort_sta_pred['output_mb']:.2f}MB ({ort_sta_pred['compression_ratio']:.2f}x)"
        )

        print("[4/6] Benchmarking PyTorch Eager, TorchScript, ORT Unopt, ORT Fused, and ORT INT8 (B=1,8,32)...")
        bench_results = compile_and_benchmark_suite(
            encoder=model.encoder,
            predictor=model.predictor,
            export_dir=build_dir,
            enc_int8_path=enc_sta_int8_path,
            pred_int8_path=pred_sta_int8_path,
            batch_sizes=(1, 8, 32),
            warmup=10,
            iters=45,
        )

        print("[5/6] Profiling quantization precision frontier (FP32 -> FP16 -> FP8 -> INT8 -> Blackwell NVFP4)...")
        quant_results = profile_quantization_frontier(
            fp32_model=model,
            test_dataset=test_ds,
            probe=probe,
            enc_int8_path=enc_sta_int8_path,
            pred_int8_path=pred_sta_int8_path,
        )

        # Validate TensorRT GPU deployment plans (dry-run on CPU, executable on NVIDIA GPU)
        trt_builder = TensorRTBuilder()
        trt_plans: dict[str, Any] = {}
        for prec in ("fp16", "int8", "fp8", "nvfp4"):
            enc_cfg = TRTBuildConfig(
                precision=prec,  # type: ignore[arg-type]
                profiles=default_jepa_profiles("encoder"),
                use_cuda_graph=True,
            )
            pred_cfg = TRTBuildConfig(
                precision=prec,  # type: ignore[arg-type]
                profiles=default_jepa_profiles("predictor"),
                use_cuda_graph=True,
            )
            enc_plan = trt_builder.dry_run_plan(
                enc_fp32_path, f"artifacts/engines/encoder_{prec}.engine", enc_cfg
            )
            pred_plan = trt_builder.dry_run_plan(
                pred_fp32_path, f"artifacts/engines/predictor_{prec}.engine", pred_cfg
            )
            trt_plans[prec] = {
                "encoder": enc_plan["trtexec_cmd"].replace(str(enc_fp32_path), "artifacts/onnx/encoder_fp32.onnx"),
                "predictor": pred_plan["trtexec_cmd"].replace(str(pred_fp32_path), "artifacts/onnx/predictor_fp32.onnx"),
            }

    total_sec = time.perf_counter() - t_global

    metrics: dict[str, Any] = {
        "environment": {
            "execution_mode": "CPU (1-thread pinned; TensorRT GPU plans validated in dry-run mode)",
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "onnx_version": onnx.__version__,
            "onnxruntime_version": ort.__version__,
            "ort_providers": ort.get_available_providers(),
            "cuda_available": torch.cuda.is_available(),
            "num_threads": 1,
            "total_experiment_seconds": round(total_sec, 2),
        },
        "model": {
            "architecture": "ConvBNReLU VisionEncoder (3x32x32 -> 64) + ResidualMLP ActionPredictor (64+2 -> 64)",
            "parameter_counts": model.parameter_counts(),
            "training": {
                "epochs": history.epochs,
                "train_seconds": round(history.train_seconds, 2),
                "final_pred_loss": round(history.final_pred_loss, 5),
                "final_var_loss": round(history.final_var_loss, 5),
                "final_cov_loss": round(history.final_cov_loss, 5),
                "fp32_heldout_probe": {k: round(v, 5) for k, v in fp32_probe_metrics.items()},
            },
        },
        "ort_quantization_artifacts": {
            "encoder_dynamic_int8": ort_dyn_enc,
            "predictor_dynamic_int8": ort_dyn_pred,
            "encoder_static_qdq_int8": ort_sta_enc,
            "predictor_static_qdq_int8": ort_sta_pred,
        },
        "benchmark": bench_results,
        "quantization": quant_results,
        "tensorrt_gpu_deployment_plans": trt_plans,
    }

    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print("[6/6] Rendering high-resolution matplotlib figures...")
    fig1_path = RESULTS_DIR / "runtime_latency_and_fusion.png"
    fig2_path = RESULTS_DIR / "quantization_precision_frontier.png"
    plot_runtime_latency_and_fusion(metrics, fig1_path)
    plot_quantization_precision_frontier(metrics, fig2_path)

    print(f"\nCompleted full pipeline in {total_sec:.2f}s!")
    print(f"Saved metrics -> {metrics_path}")
    print(f"Saved plot 1  -> {fig1_path}")
    print(f"Saved plot 2  -> {fig2_path}")


if __name__ == "__main__":
    main()
