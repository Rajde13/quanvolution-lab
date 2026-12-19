"""The PyTorch simulator against PennyLane (independent ground truth) and against physics sanity checks."""

import numpy as np
import pytest
import torch

from quanvlab import sim_pennylane as pl
from quanvlab import sim_torch as st
from quanvlab.circuits import ENTANGLERS, random_spec

RNG = np.random.default_rng(1234)
N_PARITY = 200


def _random_cases(n):
    for i in range(n):
        spec = random_spec(
            seed=i, depth=int(RNG.integers(1, 5)), entangler=ENTANGLERS[int(RNG.integers(3))]
        )
        yield spec, RNG.uniform(0, 1, size=4)


@pytest.mark.parametrize("spec,patch", list(_random_cases(N_PARITY)))
def test_expvals_match_pennylane(spec, patch):
    ours = st.expvals(spec, torch.tensor(patch)[None])[0].numpy()
    np.testing.assert_allclose(ours, pl.expvals(spec, patch), atol=1e-6)


@pytest.mark.parametrize("spec,patch", list(_random_cases(20)))
def test_gate_by_gate_matches_unitary_and_pennylane_state(spec, patch):
    final = st.run_steps(spec, torch.tensor(patch))[-1].numpy()
    fast = (st.encode(torch.tensor(patch)[None]) @ st.circuit_unitary(spec).T)[0].numpy()
    np.testing.assert_allclose(final, fast, atol=1e-10)
    np.testing.assert_allclose(final, pl.state(spec, patch), atol=1e-6)


@pytest.mark.parametrize("p,r", [(0.01, 0.0), (0.05, 0.0), (0.0, 0.03), (0.02, 0.02)])
def test_noise_matches_pennylane_default_mixed(p, r):
    for spec, patch in _random_cases(5):
        ours = st.noisy_probs(spec, torch.tensor(patch)[None], depolarizing=p, readout=r)[0].numpy()
        np.testing.assert_allclose(ours, pl.noisy_probs(spec, patch, p, r), atol=1e-6)


def test_zero_noise_equals_pure():
    spec = random_spec(5, depth=3, entangler="all")
    patches = torch.rand(64, 4, dtype=torch.float64)
    np.testing.assert_allclose(
        st.noisy_probs(spec, patches).numpy(), st.probs(spec, patches).numpy(), atol=1e-12
    )


def test_unitary_is_unitary_and_probs_normalised():
    spec = random_spec(9, depth=4, entangler="ring")
    u = st.circuit_unitary(spec)
    torch.testing.assert_close(u @ u.conj().T, torch.eye(16, dtype=u.dtype), atol=1e-12, rtol=0)
    p = st.probs(spec, torch.rand(128, 4, dtype=torch.float64))
    torch.testing.assert_close(p.sum(1), torch.ones(128, dtype=p.dtype))


def test_identity_circuit_gives_cos_pi_x():
    """With no ops, <Z_w> = cos(pi x_w): the encoding alone."""
    spec = random_spec(0, depth=1, entangler="none").with_params([0.0] * 4)
    x = torch.rand(32, 4, dtype=torch.float64)
    torch.testing.assert_close(st.expvals(spec, x), torch.cos(torch.pi * x))


def test_shot_estimates_are_unbiased_and_shrink():
    spec = random_spec(2, depth=2, entangler="ring")
    patch = torch.rand(1, 4, dtype=torch.float64)
    p = st.probs(spec, patch).repeat(4000, 1)
    exact = st.expvals_from_probs(p[:1])[0]
    g = torch.Generator().manual_seed(0)
    est_100 = st.sample_expvals(p, 100, g)
    est_10k = st.sample_expvals(p, 10_000, g)
    assert torch.allclose(est_10k.mean(0), exact, atol=3e-3)
    assert (est_10k.std(0) < est_100.std(0)).all()
    counts = st.sample_counts(p, 100, g)
    assert torch.equal(counts.sum(1), torch.full((4000,), 100.0, dtype=counts.dtype))


def test_gradients_flow_to_circuit_params():
    spec = random_spec(4, depth=2, entangler="ring")
    params = torch.tensor(spec.params(), requires_grad=True)
    out = st.expvals(spec, torch.rand(16, 4, dtype=torch.float64), params=params)
    out.sum().backward()
    assert params.grad is not None and params.grad.abs().sum() > 0


def test_parameter_shift_agrees_with_autograd():
    spec = random_spec(11, depth=1, entangler="ring")
    patch = torch.rand(1, 4, dtype=torch.float64)
    params = torch.tensor(spec.params(), dtype=torch.float64, requires_grad=True)
    st.expvals(spec, patch, params=params)[0, 0].backward()
    shift = []
    for k in range(spec.n_params):
        plus, minus = params.detach().clone(), params.detach().clone()
        plus[k] += np.pi / 2
        minus[k] -= np.pi / 2
        f = lambda th: st.expvals(spec, patch, params=th)[0, 0]  # noqa: E731
        shift.append(float((f(plus) - f(minus)) / 2))
    np.testing.assert_allclose(params.grad.numpy(), shift, atol=1e-10)


def test_meyer_wallach_bounds():
    product = st.encode(torch.rand(8, 4, dtype=torch.float64))
    assert torch.allclose(
        st.meyer_wallach(product), torch.zeros(8, dtype=torch.float64), atol=1e-12
    )
    ghz = torch.zeros(1, 16, dtype=torch.complex128)
    ghz[0, 0] = ghz[0, 15] = 2**-0.5
    assert torch.allclose(st.meyer_wallach(ghz), torch.ones(1, dtype=torch.float64))
    assert st.entangling_capability(random_spec(0, 1, "none")) < 1e-12
    assert st.entangling_capability(random_spec(0, 2, "all")) > 0.05


def test_float32_path_close_to_float64():
    spec = random_spec(6, depth=3, entangler="all")
    x = torch.rand(256, 4)
    lo = st.expvals(spec, x, dtype=torch.complex64)
    hi = st.expvals(spec, x.double())
    assert lo.dtype == torch.float32
    torch.testing.assert_close(lo.double(), hi, atol=1e-5, rtol=0)
