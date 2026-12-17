"""Only the optimizer owner may grant a temporary sampling window."""

import pytest

from probing.ext import torch as ext
from probing.profiling.torch_probe import TorchProbe, TorchProbeConfig


def make_probe(**options):
    probe = TorchProbe(
        TorchProbeConfig(enabled=True, rate=0.05, layer_rate=0.4, **options)
    )
    probe.finalize_discovery()
    return probe


def test_temporary_rates_do_not_change_persistent_config(monkeypatch):
    opt = object()
    assert ext.optimizer_probe(opt) is None
    probe = make_probe(backward=True)
    monkeypatch.setitem(ext.hooks, opt, probe)
    assert ext.optimizer_probe(opt) is probe
    state = probe.sampling_state()
    with pytest.raises(ArithmeticError):
        with probe.sampling_window(state, rate=0.2, layer_rate=0.8) as granted:
            assert granted
            assert (probe.rate, probe.layer_rate) == (0.2, 0.8)
            assert probe.config.backward and probe.config.rate == 0.05
            with probe.sampling_window(probe.sampling_state(), rate=0.5) as nested:
                assert not nested
            raise ArithmeticError()
    assert probe.sampling_state() == state


def test_later_operator_update_wins():
    probe = make_probe()
    state = probe.sampling_state()
    with probe.sampling_window(state, rate=0.1) as granted:
        assert granted and probe.layer_rate == 0.4
        probe.set_sampling_mode("0.3:0.6")
    assert (probe.rate, probe.layer_rate) == (0.3, 0.6)
    with probe.sampling_window(state, rate=0.1) as granted:
        assert not granted


def test_adaptive_controller_keeps_layer_density_and_owns_rate():
    probe = make_probe(adaptive_rate=True)
    with probe.sampling_window(probe.sampling_state(), rate=0.5) as granted:
        assert not granted
    ctrl = probe._adaptive_controller
    for i in range(25):
        ctrl.record(1 if i % 5 == 0 else 2, is_shadow=i % 5 == 0, sampled=False)
    ctrl.maybe_adjust(probe)
    assert (probe.rate, probe.layer_rate) == (0.025, 0.4)


def test_no_sampling_during_discovery_or_invalid_request():
    probe = TorchProbe()
    with probe.sampling_window(probe.sampling_state(), rate=0.5) as granted:
        assert not granted
    for r in (0, -1, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            with probe.sampling_window(probe.sampling_state(), rate=r):
                pass


def test_high_overhead_never_increases_a_rate_below_floor():
    probe = make_probe(adaptive_rate=True)
    probe.set_sampling_mode("0.001:0.4")
    ctrl = probe._adaptive_controller
    ctrl._rate_floor = 0.01
    for i in range(25):
        ctrl.record(1 if i % 5 == 0 else 2, is_shadow=i % 5 == 0, sampled=False)
    ctrl.maybe_adjust(probe)
    assert (probe.rate, probe.layer_rate) == (0.001, 0.4)
