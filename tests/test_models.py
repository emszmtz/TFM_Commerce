"""Tests de los modelos: shapes de salida y flujo de gradiente."""
import pytest
import torch

from tgflow.models import build_model


@pytest.mark.parametrize("name", ["tgcn", "static_gcn", "gru", "mlp"])
def test_forward_y_gradiente(name, cfg, bundle):
    model = build_model(name, cfg, bundle.F, bundle.S, bundle.window)
    xb, ab, yb, ypb, _ = next(iter(bundle.train))
    out = model(xb, ab)
    assert out.shape == yb.shape                      # [B, N, S]
    loss = torch.nn.functional.mse_loss(out, yb)
    loss.backward()
    grad = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad > 0                                   # el gradiente fluye


def test_tgcn_aprende_un_batch(cfg, bundle):
    """El TGCN reduce sustancialmente la perdida al sobreajustar un batch."""
    model = build_model("tgcn", cfg, bundle.F, bundle.S, bundle.window)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    xb, ab, yb, *_ = next(iter(bundle.train))
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(xb, ab), yb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]
