# Inherited continuous-scanning audit

## Confirmed behavior

- Public API: `reconstruct_continious_scan` (inherited misspelling). It supports MixedCubes through `enc_arc="mixedcubes"`.
- Every dataset item supplies `(projection, angle_start, angle_stop, timestep)`. The interval is inferred as `angles[i]` to `angles[i+1]`; the last stop is linearly extrapolated. Wrapped angles are therefore unsafe across `2*pi`. The pilot supplies chronological unwrapped starts.
- Explicit timestamps are preserved, normalized only when their maximum exceeds one. The same single projection timestamp is used for every sub-angle, so the object is assumed static during each exposure.
- Sub-angles are midpoint-rule positions over the inferred interval.
- `memvstime=True` selects the time-efficient trainer (K live graphs, one backward); false selects the two-pass activation-memory-efficient trainer. `"batch"` is another two-pass implementation that clones projector geometry tensors.

## Confirmed physical discrepancy

The inherited trainers called `apply_forward_model(..., accumulation_steps=K)` for each sub-angle and summed the results. `apply_forward_model` returns a log line integral divided by K. The result was therefore the arithmetic mean of log projections, not the log of the mean transmitted intensity derived in Chapter 5.

NeCT scales input log projections as `y=(p-p_min)/range`. For instantaneous normalized predictions `y_k`, physical transmission averaging reduces exactly to

`y_fly = -log(mean(exp(-range*y_k))) / range`.

The offset `p_min` cancels. The implementation now exposes `continuous_forward_model="intensity"` while retaining `"legacy_log"` for comparison. Both time- and memory-efficient trainers use exact gradients of the selected combination.

## Normalization caveat

For a single `.npy` stack, NeCT stores `dataset.maximum` as the post-offset projection range and `dataset.minimum` as the physical minimum. Directory-backed datasets retain global physical extrema. The corrected combiner handles both representations. The pilot uses a single physical log-projection stack with zero-valued background rays and `channel_order="NHW"`.

## Scope and assumptions

- The correction addresses angular intensity integration only; it does not add photon noise, scatter, polychromatic effects, or within-exposure object evolution.
- Stage A uses an analytic asymmetric attenuation field evaluated by NeCT's CUDA ray sampler and an independent TIGRE intensity-averaged reference.
- Stage B evaluates the invasion state at each exposure midpoint and holds it fixed for all quadrature sub-angles.
- K controls numerical midpoint accuracy, not detector exposure duration or photon count.
