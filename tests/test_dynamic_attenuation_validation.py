import numpy as np
from pathlib import Path

from experiments.attenuation_validation.dynamic_config import dynamic_experiment_config
from experiments.attenuation_validation.dynamic_phantom import _run_ibip, state_index_for_time
from experiments.attenuation_validation.dynamic_projections import acquisition_arrays, acquisition_trajectory
from experiments.attenuation_validation.dynamic_timing import audit_state_projection_timing
from experiments.attenuation_validation.improved_acquisition import detector_coverage, improved_acquisition_config


def test_acquisition_alignment_and_angle_mapping():
    cfg = dynamic_experiment_config(num_projections=12, num_revolutions=3, epochs=1, stored_states=5)
    times, tigre, nect = acquisition_arrays(cfg)
    assert len(times) == len(tigre) == len(nect) == 12
    assert np.all(np.diff(times) > 0)
    assert np.max(np.abs(np.angle(np.exp(1j * (nect - tigre - np.pi))))) < 2e-6


def test_discrete_state_lookup_is_right_continuous():
    states = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    assert state_index_for_time(states, 0.0) == 0
    assert state_index_for_time(states, 0.49) == 1
    assert state_index_for_time(states, 0.5) == 2
    assert state_index_for_time(states, 1.0) == 4


def test_ibip_current_api_and_result_field_are_supported():
    class Result:
        im_seq = np.array([[0, 1], [-1, 2]])

    class Simulations:
        @staticmethod
        def ibip(**kwargs):
            return Result()

    class PS:
        simulations = Simulations()
        filters = object()

    sequence, implementation, field = _run_ibip(
        PS(), np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool), 10
    )
    assert np.array_equal(sequence, Result.im_seq)
    assert implementation == "porespy.simulations.ibip"
    assert field == "im_seq"


def test_original_timing_gives_only_one_projection_to_final_state(tmp_path: Path):
    gt = tmp_path / "ground_truth"; proj = tmp_path / "projections"
    gt.mkdir(); proj.mkdir()
    state_times = np.linspace(0, 1, 41, dtype=np.float32)
    timestamps = np.linspace(0, 1, 720, dtype=np.float32)
    indices = np.clip(np.searchsorted(state_times, timestamps, side="right") - 1, 0, 40)
    np.save(gt / "state_times_normalized.npy", state_times)
    np.save(gt / "saturation.npy", np.linspace(0, 0.9, 41, dtype=np.float32))
    np.save(proj / "timestamps_normalized.npy", timestamps)
    np.save(proj / "angles_tigre_rad.npy", np.mod(np.linspace(0, 8*np.pi, 720, endpoint=False), 2*np.pi))
    np.save(proj / "ground_truth_state_indices.npy", indices)
    report = audit_state_projection_timing(tmp_path)
    assert report["projection_counts_per_state"] == [18] * 39 + [17, 1]
    assert report["final_state_only_at_last_event"] is True


def test_improved_acquisition_uses_verified_hybrid_golden_trajectory():
    cfg = improved_acquisition_config()
    times, wrapped, nect, unwrapped = acquisition_trajectory(cfg)
    matrix = wrapped.astype(np.float64).reshape(24, 30)
    delta = 2 * np.pi / 30
    phi = (1 + np.sqrt(5)) / 2
    assert len(times) == len(wrapped) == len(nect) == len(unwrapped) == 720
    assert np.array_equal(times, np.linspace(0, 1, 720, dtype=np.float32))
    assert np.all(np.diff(unwrapped) > 0)
    assert len(np.unique(np.round(wrapped, 10))) == 720
    assert np.max(np.abs(np.angle(np.exp(1j * (np.diff(matrix, axis=1) - delta))))) < 2e-6
    assert np.max(np.abs(np.angle(np.exp(1j * (matrix[:, 0] - np.mod(np.arange(24) * delta / phi, delta)))))) < 2e-6
    assert np.max(np.abs(np.angle(np.exp(1j * (nect - wrapped - np.pi))))) < 2e-6


def test_larger_detector_covers_full_physical_volume():
    cfg = improved_acquisition_config()
    _, angles, _, _ = acquisition_trajectory(cfg)
    improved = detector_coverage(cfg, angles)
    old = dict(cfg)
    old["geometry"] = dict(cfg["geometry"], nDetector_hw=[65, 65])
    original = detector_coverage(old, angles)
    assert improved["all_corners_covered_at_all_angles"] is True
    assert improved["minimum_detector_margin_mm"] > 25
    assert original["all_corners_covered_at_all_angles"] is False
