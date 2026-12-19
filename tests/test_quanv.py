import torch

from quanvlab import sim_torch as st
from quanvlab.circuits import random_spec
from quanvlab.quanv import Quanvolution, extract_features, patchify


def test_patchify_order_is_tl_tr_bl_br():
    img = torch.arange(16.0).reshape(1, 4, 4)
    p = patchify(img)
    assert p.shape == (1, 2, 2, 4)
    assert p[0, 0, 0].tolist() == [0, 1, 4, 5]
    assert p[0, 1, 1].tolist() == [10, 11, 14, 15]


def test_layer_matches_simulator_patch_by_patch():
    specs = [random_spec(1, 2, "ring"), random_spec(2, 1, "all")]
    layer = Quanvolution(specs, dtype=torch.complex128)
    imgs = torch.rand(3, 28, 28, dtype=torch.float64)
    out = layer(imgs)
    assert out.shape == (3, 8, 14, 14)
    patch = patchify(imgs)[2, 5, 9]
    for f, spec in enumerate(specs):
        expected = st.expvals(spec, patch[None])[0]
        torch.testing.assert_close(out[2, 4 * f : 4 * f + 4, 5, 9], expected)


def test_trainable_layer_learns_and_exports():
    spec = random_spec(3, 1, "ring")
    layer = Quanvolution([spec], trainable=True)
    opt = torch.optim.SGD(layer.parameters(), lr=0.1)
    imgs = torch.rand(4, 28, 28)
    before = layer(imgs).mean().item()
    for _ in range(5):
        opt.zero_grad()
        layer(imgs).mean().backward()
        opt.step()
    assert layer(imgs).mean().item() < before
    exported = layer.current_specs()[0]
    assert exported.params() != spec.params()
    assert [o.gate for o in exported.ops] == [o.gate for o in spec.ops]


def test_extract_features_batches_consistently():
    specs = [random_spec(0, 1, "ring")]
    imgs = torch.rand(10, 28, 28)
    a = extract_features(imgs, specs, batch_size=3, device="cpu")
    b = Quanvolution(specs)(imgs)
    torch.testing.assert_close(a, b)
