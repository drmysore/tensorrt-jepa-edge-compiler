#!/usr/bin/env bash
# Production NVIDIA TensorRT Engine Build Script for JEPA World Models
# Targets NVIDIA RTX / Blackwell / Jetson Orin & Thor GPUs via `trtexec`.
#
# Usage:
#   ./deploy/build_trt_engines.sh [EXPORT_DIR] [ENGINE_DIR] [PRECISION]
# Example:
#   ./deploy/build_trt_engines.sh artifacts/onnx artifacts/engines fp16
#   ./deploy/build_trt_engines.sh artifacts/onnx artifacts/engines int8
#   ./deploy/build_trt_engines.sh artifacts/onnx artifacts/engines fp8
#   ./deploy/build_trt_engines.sh artifacts/onnx artifacts/engines nvfp4

set -euo pipefail

EXPORT_DIR="${1:-artifacts/onnx}"
ENGINE_DIR="${2:-artifacts/engines}"
PRECISION="${3:-fp16}"
WORKSPACE_MIB="${WORKSPACE_MIB:-1024}"
OPT_LEVEL="${OPT_LEVEL:-4}"

mkdir -p "${ENGINE_DIR}"

PRECISION_FLAGS=()
case "${PRECISION}" in
  fp32)
    PRECISION_FLAGS=()
    ;;
  fp16)
    PRECISION_FLAGS=(--fp16)
    ;;
  int8)
    PRECISION_FLAGS=(--fp16 --int8 --calib="${ENGINE_DIR}/jepa_int8.calib")
    ;;
  fp8)
    PRECISION_FLAGS=(--fp8 --fp16)
    ;;
  nvfp4)
    # NVIDIA TensorRT 10.8+ Blackwell NVFP4 (E2M1 + block-16 FP8 E4M3 scales)
    PRECISION_FLAGS=(--fp4 --fp16)
    ;;
  *)
    echo "Unsupported PRECISION='${PRECISION}'. Expected one of: fp32, fp16, int8, fp8, nvfp4" >&2
    exit 1
    ;;
esac

echo "[1/2] Building TensorRT ${PRECISION^^} engine for JEPA Vision Encoder..."
trtexec \
  --onnx="${EXPORT_DIR}/encoder_fp32.onnx" \
  --saveEngine="${ENGINE_DIR}/encoder_${PRECISION}.engine" \
  --memPoolSize="workspace:${WORKSPACE_MIB}MiB" \
  --builderOptimizationLevel="${OPT_LEVEL}" \
  "${PRECISION_FLAGS[@]}" \
  --minShapes="obs:1x3x32x32" \
  --optShapes="obs:8x3x32x32" \
  --maxShapes="obs:32x3x32x32" \
  --useCudaGraph \
  --exportProfile="${ENGINE_DIR}/encoder_${PRECISION}_profile.json" \
  --exportLayerInfo="${ENGINE_DIR}/encoder_${PRECISION}_layers.json" \
  --warmUp=500 \
  --iterations=300 \
  --avgRuns=50

echo "[2/2] Building TensorRT ${PRECISION^^} engine for JEPA Action-Conditioned Predictor..."
trtexec \
  --onnx="${EXPORT_DIR}/predictor_fp32.onnx" \
  --saveEngine="${ENGINE_DIR}/predictor_${PRECISION}.engine" \
  --memPoolSize="workspace:${WORKSPACE_MIB}MiB" \
  --builderOptimizationLevel="${OPT_LEVEL}" \
  "${PRECISION_FLAGS[@]}" \
  --minShapes="z_t:1x64,action_t:1x2" \
  --optShapes="z_t:8x64,action_t:8x2" \
  --maxShapes="z_t:32x64,action_t:32x2" \
  --useCudaGraph \
  --exportProfile="${ENGINE_DIR}/predictor_${PRECISION}_profile.json" \
  --exportLayerInfo="${ENGINE_DIR}/predictor_${PRECISION}_layers.json" \
  --warmUp=500 \
  --iterations=300 \
  --avgRuns=50

echo "Done! Serialized engines and profiling reports written to ${ENGINE_DIR}/"
