from experiments.attenuation_validation.continuous_scan.sensitivity_config import sensitivity_config


def test_k8_30_changes_only_accumulation_steps_from_pilot_training():
    cfg=sensitivity_config("k8_30epochs")
    assert cfg["sensitivity_experiment"]["accumulation_steps"]==8
    assert cfg["dynamic_reconstruction"]["epochs"]==30
    assert cfg["dynamic_reconstruction"]["continuous_forward_model"]=="intensity"
    assert cfg["dynamic_reconstruction"]["memvstime"] is True


def test_k4_90_is_fresh_and_uses_requested_epoch_budget():
    cfg=sensitivity_config("k4_90epochs")
    assert cfg["sensitivity_experiment"]["accumulation_steps"]==4
    assert cfg["sensitivity_experiment"]["fresh_initialization"] is True
    assert cfg["dynamic_reconstruction"]["epochs"]==90
    assert cfg["dynamic_reconstruction"]["continuous_forward_model"]=="intensity"
