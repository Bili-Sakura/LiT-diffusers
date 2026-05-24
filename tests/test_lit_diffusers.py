import sys
from pathlib import Path

import pytest

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

torch = pytest.importorskip("torch")

from diffusers.models.transformers import LiTC2ITransformer2DModel, LiTT2ITransformer2DModel


def test_lit_c2i_transformer_forward():
    model = LiTC2ITransformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        depth=2,
        num_heads=2,
        num_classes=10,
    )
    latents = torch.randn(2, 4, 8, 8)
    timesteps = torch.tensor([999, 500])
    class_labels = torch.tensor([1, 2])
    output = model(latents, timesteps, class_labels)
    assert output.sample.shape == (2, 8, 8, 8)


def test_lit_t2i_transformer_forward():
    model = LiTT2ITransformer2DModel(
        sample_size=8,
        patch_size=2,
        in_channels=4,
        hidden_size=32,
        depth=1,
        num_heads=2,
        caption_channels=16,
        model_max_length=8,
        fp32_attention=False,
        pred_sigma=False,
    )
    latents = torch.randn(1, 4, 8, 8)
    timesteps = torch.tensor([999])
    encoder_hidden_states = torch.randn(1, 8, 16)
    encoder_attention_mask = torch.ones(1, 8, dtype=torch.long)
    output = model(
        latents,
        timesteps,
        encoder_hidden_states,
        encoder_attention_mask=encoder_attention_mask,
    )
    assert output.sample.shape == (1, 4, 8, 8)
