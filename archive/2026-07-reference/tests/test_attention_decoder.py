import torch

from roaddm.attention import (
    DynamicFocusAwarePositionalQuery,
    HighResolutionCrossAttention,
)
from roaddm.decoder import RoadDecoder


def test_dfpq_shape_and_gradient():
    module = DynamicFocusAwarePositionalQuery(hidden_dim=32, num_queries=4)
    attention = torch.randn(2, 4, 64, requires_grad=True)
    position = torch.randn(2, 64, 32)
    output = module(attention, position)
    assert output.shape == (2, 4, 32)
    output.mean().backward()
    assert attention.grad is not None


def test_hrca_sparse_attention():
    module = HighResolutionCrossAttention(hidden_dim=32, topk_ratio=0.25, min_topk=2)
    query = torch.randn(2, 4, 32)
    key = torch.randn(2, 20, 32)
    value = torch.randn(2, 20, 32)
    context, attention = module(query, key, value)
    assert context.shape == (2, 4, 32)
    assert attention.shape == (2, 4, 20)
    assert torch.allclose(attention.sum(-1), torch.ones(2, 4), atol=1e-5)
    assert (attention > 0).sum(-1).max().item() <= 5


def test_road_decoder_forward_and_predict():
    decoder = RoadDecoder(
        in_channels=[8, 16, 32],
        hidden_dim=32,
        num_queries=4,
        num_classes=7,
        num_layers=2,
        num_heads=4,
        topk_ratio=0.25,
    )
    features = [
        torch.randn(2, 8, 16, 16),
        torch.randn(2, 16, 8, 8),
        torch.randn(2, 32, 4, 4),
    ]
    attention = torch.randn(2, 12, 16, 16)
    outputs = decoder(features, attention)
    assert outputs["mask_logits"].shape == (2, 4, 16, 16)
    assert outputs["class_logits"].shape == (2, 4, 8)
    mask, category = decoder.predict_mask(features, attention)
    assert mask.shape == (2, 16, 16)
    assert category.shape == (2,)
