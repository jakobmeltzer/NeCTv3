import numpy as np

from experiments.attenuation_validation.dynamic_config import dynamic_experiment_config
from experiments.attenuation_validation.dynamic_phantom import _run_ibip, state_index_for_time
from experiments.attenuation_validation.dynamic_projections import acquisition_arrays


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
