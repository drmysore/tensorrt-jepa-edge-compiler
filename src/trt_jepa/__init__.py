"""TensorRT & ONNX Edge Compiler for Real-Time JEPA World Models."""

from trt_jepa.env import PlanarPuckDataset, PlanarPuckEnv, generate_dataset
from trt_jepa.model import (
    ActionConditionedPredictor,
    ConvBNAct,
    JEPAEncoder,
    JEPAWorldModel,
    PhysicalProbe,
    ResidualMLPBlock,
    train_jepa_world_model,
)

__version__ = "0.1.0"

__all__ = [
    "ActionConditionedPredictor",
    "ConvBNAct",
    "JEPAEncoder",
    "JEPAWorldModel",
    "PhysicalProbe",
    "PlanarPuckDataset",
    "PlanarPuckEnv",
    "ResidualMLPBlock",
    "generate_dataset",
    "train_jepa_world_model",
]
