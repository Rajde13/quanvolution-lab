"""The exported heads and front-end parameters must reproduce the PyTorch models."""

import base64

import pytest
import torch
from synthetic import synthetic

from quanvlab import export
from quanvlab.circuits import CircuitSpec
from quanvlab.export import frontend_params, head_to_onnx, onnx_logits, sample_indices
from quanvlab.frontends import FRONTENDS, build_frontend
from quanvlab.heads import build_head
from quanvlab.quanv import Quanvolution, patchify


@pytest.mark.parametrize("head_name", ["linear", "cnn"])
@pytest.mark.parametrize("n_filters", [1, 2])
def test_onnx_head_matches_pytorch(tmp_path, head_name, n_filters):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    head = build_head(head_name, 4 * n_filters)
    x = torch.rand(20, 4 * n_filters, 14, 14) * 2 - 1
    head_to_onnx(head, 4 * n_filters, tmp_path / "head.onnx")
    with torch.no_grad():
        assert torch.allclose(onnx_logits(tmp_path / "head.onnx", x), head(x), atol=1e-4, rtol=0)


@pytest.mark.parametrize("name", FRONTENDS)
def test_exported_params_rebuild_the_features(name):
    """Recompute each front-end from its exported parameters alone, the way the browser does."""
    x = torch.rand(3, 28, 28)
    frontend = build_frontend(name, seed=0, n_filters=2)
    params = frontend_params(frontend)
    patches = patchify(x)
    if name == "raw":
        out = patches
    elif "specs" in params:
        specs = [CircuitSpec.from_dict(s) for s in params["specs"]]
        out = Quanvolution(specs, trainable=False)(x).permute(0, 2, 3, 1)
    else:
        z = patches @ torch.tensor(params["w"]).T + torch.tensor(params["b"])
        out = torch.cos(z) if name == "c_random" else torch.relu(z)
    with torch.no_grad():
        assert torch.allclose(out.permute(0, 3, 1, 2), frontend(x), atol=1e-5)


def test_sample_indices_take_two_per_class():
    y = torch.arange(10).repeat(5)
    assert y[sample_indices(y)].tolist() == [c for c in range(10) for _ in range(2)]


def test_samples_decode_to_the_test_images(monkeypatch):
    test = synthetic(20, seed=0)
    monkeypatch.setattr(export, "load", lambda name, train: test)
    out = export.samples()
    assert [s["label"] for s in out["mnist"]] == [str(d) for d in range(10)]
    assert out["fashion"][9]["label"] == "Ankle boot"
    pixels = torch.tensor(list(base64.b64decode(out["mnist"][3]["pixels"]))).reshape(28, 28) / 255
    assert torch.allclose(pixels, test.x[3], atol=0.5 / 255 + 1e-6)
