import numpy as np

from experiments.attenuation_validation.continuous_scan.golden_angle_acquisition import build_schedule,validate_schedule
from experiments.attenuation_validation.continuous_scan.golden_angle_config import golden_angle_config


def test_modified_schedule_is_physical_and_matches_formula():
    cfg=golden_angle_config("modified_golden_angle");arrays=build_schedule(cfg);report=validate_schedule(cfg,arrays)
    assert all(report["checks"].values());assert len(arrays["starts_tigre_unwrapped_rad"])==360
    assert report["minimum_dead_angle_deg"]>1.4
    assert np.all(np.diff(arrays["timestamps_seconds"])>0)
    assert np.all(arrays["starts_tigre_unwrapped_rad"][1:]>=arrays["stops_tigre_unwrapped_rad"][:-1])
    assert np.isclose(np.degrees(arrays["revolution_offsets_rad"][1]),12/((1+np.sqrt(5))/2))


def test_uniform_and_golden_are_matched_except_trigger_offsets():
    uniform=golden_angle_config("uniform_control");golden=golden_angle_config("modified_golden_angle")
    ua,ga=build_schedule(uniform),build_schedule(golden)
    for key in ["num_projections","num_revolutions","duration_seconds","exposure_width_rad","angular_velocity_rad_s"]:assert uniform["acquisition"][key]==golden["acquisition"][key]
    assert np.allclose(ua["stops_tigre_unwrapped_rad"]-ua["starts_tigre_unwrapped_rad"],ga["stops_tigre_unwrapped_rad"]-ga["starts_tigre_unwrapped_rad"])
    assert float(ua["common_scan_duration_seconds"])==float(ga["common_scan_duration_seconds"])


def test_explicit_stops_equal_inferred_stops_for_contiguous_schedule():
    starts=np.arange(12,dtype=float)*np.deg2rad(12);explicit=starts+np.deg2rad(12)
    inferred=np.r_[starts[1:],starts[-1]+(starts[-1]-starts[-2])]
    assert np.allclose(explicit,inferred)


def test_dataset_prefers_explicit_exposure_end_over_next_trigger():
    import torch
    from nect.data import NeCTDataset
    dataset=NeCTDataset.__new__(NeCTDataset);dataset.config=type("C",(),{"continous_scanning":True})()
    dataset.angles=torch.tensor([0.0,0.2]);dataset.exposure_end_angles=torch.tensor([0.1,0.3]);dataset.timesteps=torch.tensor([0.25,0.75]);dataset._get=lambda index:torch.tensor([index])
    _,start,stop,time=dataset[0]
    assert torch.isclose(start,torch.tensor(0.0));assert torch.isclose(stop,torch.tensor(0.1));assert torch.isclose(time,torch.tensor(0.25))
