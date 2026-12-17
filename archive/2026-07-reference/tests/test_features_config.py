from pathlib import Path

import torch
from torch import nn

from roaddm.config import load_config
from roaddm.features import FeatureCollector


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Conv2d(3, 5, 1)

    def forward(self, x):
        return self.block(x)


def test_feature_collector_removes_hooks():
    model = ToyModel()
    with FeatureCollector(model, ["block"]) as collector:
        model(torch.randn(2, 3, 4, 4))
        assert collector.outputs["block"].shape == (2, 5, 4, 4)
    before = dict(collector.outputs)
    model(torch.randn(2, 3, 4, 4))
    assert collector.outputs == before


def test_load_decoder_config():
    config = load_config(Path("configs/decoder.yaml"))
    assert config["decoder"]["num_classes"] == 7
    assert config["training"]["iterations"] == 5000
