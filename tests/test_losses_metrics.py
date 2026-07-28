import numpy as np
import torch

from roaddm.losses import RoadDMLoss
from roaddm.metrics import evaluate_binary


def test_combined_loss_backward():
    outputs = {
        "mask_logits": torch.randn(2, 4, 8, 8, requires_grad=True),
        "class_logits": torch.randn(2, 4, 8, requires_grad=True),
    }
    masks = torch.randint(0, 2, (2, 4, 8, 8)).float()
    classes = torch.randint(0, 7, (2, 4))
    losses = RoadDMLoss()(outputs, masks, classes)
    assert set(losses) == {"loss", "loss_dice", "loss_bce", "loss_ce"}
    losses["loss"].backward()
    assert outputs["mask_logits"].grad is not None
    assert outputs["class_logits"].grad is not None


def test_binary_metrics_perfect_prediction():
    target = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    probability = np.array([[0.1, 0.9], [0.8, 0.2]])
    metrics = evaluate_binary(target, probability)
    assert metrics["pixel_accuracy"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["average_precision"] == 1.0
