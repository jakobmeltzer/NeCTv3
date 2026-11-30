import numpy as np

from experiments.attenuation_validation.continuous_scan.acquisition import acquisition_arrays, midpoint_subangles, validate_acquisition
from experiments.attenuation_validation.continuous_scan.config import continuous_scan_config
from experiments.attenuation_validation.continuous_scan.projections import intensity_average_log


def test_continuous_acquisition_is_unwrapped_contiguous_and_constant_speed():
    cfg=continuous_scan_config();arrays=acquisition_arrays(cfg);report=validate_acquisition(cfg,arrays)
    assert report["projection_count"]==360
    assert report["revolutions"]==12
    assert np.isclose(report["exposure_width_deg"],12)
    assert np.allclose(arrays["starts_tigre_unwrapped_rad"][1:],arrays["stops_tigre_unwrapped_rad"][:-1])
    assert np.allclose(arrays["starts_nect_unwrapped_rad"]-arrays["starts_tigre_unwrapped_rad"],np.pi)


def test_midpoint_rule_handles_interval_crossing_two_pi():
    start=np.asarray([2*np.pi-.1]);stop=np.asarray([2*np.pi+.3]);angles=midpoint_subangles(start,stop,4)
    assert np.all(np.diff(angles[0])>0)
    assert np.allclose(angles[0],[2*np.pi-.05,2*np.pi+.05,2*np.pi+.15,2*np.pi+.25])


def test_intensity_average_is_not_log_average_and_k1_is_identity():
    values=np.asarray([[[.1]],[[1.2]]],dtype=np.float32)
    physical=float(intensity_average_log(values,axis=0)[0,0])
    expected=-np.log(np.mean(np.exp(-values[:,0,0])))
    assert np.isclose(physical,expected)
    assert not np.isclose(physical,float(values.mean()))
    assert np.allclose(intensity_average_log(values[:1],axis=0),values[0])


def test_torch_combiner_respects_projection_normalization():
    import pytest
    torch=pytest.importorskip("torch")
    from nect.forward_model import combine_continuous_log_projections
    physical=torch.tensor([[.2,.8],[1.1,.3]],dtype=torch.float64)
    pmin=.05;prange=1.7;normalized=(physical-pmin)/prange
    combined=combine_continuous_log_projections(normalized,prange,"intensity")
    expected=(-torch.log(torch.mean(torch.exp(-physical),dim=0))-pmin)/prange
    assert torch.allclose(combined,expected)
    assert torch.allclose(combine_continuous_log_projections(normalized,prange,"legacy_log"),normalized.mean(0))


def test_two_pass_continuous_gradient_matches_live_graph_gradient():
    import pytest
    torch=pytest.importorskip("torch")
    from nect.forward_model import combine_continuous_log_projections
    weights=torch.tensor([[.7,-.2],[.4,1.1],[1.3,.3],[.2,.8]],dtype=torch.float64)
    target=torch.tensor([.25,.55],dtype=torch.float64)
    live_parameter=torch.tensor([.6,-.1],dtype=torch.float64,requires_grad=True)
    live_subangles=weights*live_parameter
    live_prediction=combine_continuous_log_projections(live_subangles,1.7,"intensity")
    ((live_prediction-target)**2).mean().backward();live_gradient=live_parameter.grad.clone()

    replay_parameter=torch.tensor([.6,-.1],dtype=torch.float64,requires_grad=True)
    detached_subangles=(weights*replay_parameter).detach().requires_grad_(True)
    detached_prediction=combine_continuous_log_projections(detached_subangles,1.7,"intensity")
    ((detached_prediction-target)**2).mean().backward();subangle_gradient=detached_subangles.grad.detach()
    replay_parameter.grad=None
    for index in range(len(weights)):
        instantaneous=weights[index]*replay_parameter
        (instantaneous*subangle_gradient[index]).sum().backward()
    assert torch.allclose(replay_parameter.grad,live_gradient,rtol=1e-10,atol=1e-12)
