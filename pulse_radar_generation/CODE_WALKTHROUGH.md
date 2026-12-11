# Code walkthrough: pulse radar generation

This guide walks through the code in this folder: the order in which things run, what each file and function does, how the data flows, and where to change things. For what the radar is and why it is built this way, read [README.md](README.md) first.

Line numbers refer to `matlab/pulsed_radar_rd.m` as committed; they shift as the file is edited.

---

## 1. Order of execution

```
 python_generator/apply_to_repo.sh        (once) pulse-Doppler radar.py + dataset.py into scripts/landing_sim
        │
 scripts/generate_sensor_dataset.py       (repository generator, Python) → dataset/
        │   calibration_metadata.mat : RadarNear / RadarFar parameters, Conventions
        │   ground_truth/gt_NNNN.mat : aircraft pose, radar_near_scatterers, radar_far_scatterers
        ▼
 scripts/generate_rd_maps.sh near|far N   starts N MATLAB sessions
        └─ matlab/generate_rd_maps.m      worker k: chunks of 10 frames, skips frames already done
             └─ matlab/pulsed_radar_rd.m  one call per chunk → dataset/radar_<mode>_rd/radar_<mode>_rd_NNNN.mat
        ▼
 scripts/show_sample.py                   reads a frame (load_frame) and draws the previews
 scripts/package_dataset.sh               full dataset → release parts < 2 GB
```

The validation run is separate. It calls `pulsed_radar_rd` with no frame list, which runs the 8 comparison frames and writes `results/`.

## 2. Python side: `python_generator/`

The repository's generator works at **detection level**. It does not make waveforms. Two of its files are changed for the pulse-Doppler radar; `apply_to_repo.sh` copies them in, and `landing_sim_pulse_doppler.patch` holds the same change as a diff.

### `landing_sim/sensors/radar.py`
| Piece | What it does |
|---|---|
| `RadarConfig.pulse_width_s` | new parameter: Near 0.2 µs, Far 2.5 µs. `__post_init__` derives `duty_cycle = τ·PRF`, `peak_power_w = P_avg / duty`, `blind_range = c·τ/2` |
| `RadarConfig.eclipsing(r)` | fraction f of the echo received outside the transmit windows [0, τ] and [PRI, PRI+τ]; the SNR is multiplied by f². Used for targets and for clutter |
| `NEAR_MODE()` / `FAR_MODE()` | the two radar configurations (bandwidth, PRF, CPI, gains, losses, pulse width) |
| `Radar.scan()` | for each scatterer: radar equation × beam pattern × air loss × multipath × motion loss × eclipsing gives the SNR; clutter gives the CNR; a random draw against the CFAR threshold decides detection. It also stores **every** scatterer in `last_scatterers` (22 columns, `SCATTERER_COLUMNS`) |
| `Radar.capture()` | writes `last_scatterers` to ground truth as `radar_near_scatterers` / `radar_far_scatterers`. **This is MATLAB's input** |
| `Radar.calibration()` | writes the parameters to `calibration_metadata.mat`, adding `PulseWidth_s`, `PeakPower_W`, `DutyCycle`, `BlindRange_m` and `ClutterSpread_mps` |

The scatterer table has these columns: object id and scatterer index, world position, velocity, the **RCS drawn for this frame**, range, azimuth, elevation, range rate, the ground-reflection coefficient Γ, each SNR term in dB, CNR, and the detected flag. MATLAB uses position, velocity, RCS and Γ to make the echoes. The SNR terms are kept only for the comparison.

No extra random numbers are drawn, so the camera, LiDAR and every other output stays bit-identical for the same seed.

### `landing_sim/dataset.py`
This file adds calibration conventions that MATLAB reads instead of hard-coding them:

- `RadarTime`: detections describe the frame time, which is the centre of the CPI.
- `GroundZ_m`: ground height.
- `RunwayAsphalt_m`: the runway rectangle (x0, x1, half width), used to decide asphalt or grass clutter.

## 3. MATLAB: `matlab/pulsed_radar_rd.m`

`results = pulsed_radar_rd(datasetDir, frames, 'Name', value, ...)`. With no arguments it runs Near mode on the 8 validation frames.

### 3.1 Setup (lines ~47–150)
1. **Options** (`inputParser`):

   | Option | Default | Meaning |
   |---|---|---|
   | `Mode` | `'near'` | `'near'` or `'far'` |
   | `SaveMap` | true | write the map files |
   | `OutDir` | `results/` | where logs and CSVs go |
   | `Clutter` | true | include ground clutter |
   | `ClutterAzStep` | 0.05° near, 0.1° far | clutter patch spacing |
   | `CfarGuard`, `CfarTrain` | [2 1], [12 1] | CFAR guard and training cells (range, Doppler) |
   | `CfarPfaScale` | 1/50 | design Pfa ÷ dataset Pfa |
   | `SidelobeGateDb` | [40 25] | sidelobe-gating thresholds |
   | `MinReportRange` | blind zone + 30 m | detections closer than this are dropped |
   | `SaveRangeDecim` | 1 near, 2 far | range decimation of the saved map |
   | `EclipseTest`, `MotionTest`, `CnrPoints`, `CnrChecks`, `SaveIQ` | | self-tests and extras |

2. **Parameters:** `calibration_metadata.mat` → `P = meta.RadarNear` or `meta.RadarFar`. `waveform_params(P, c)` builds `W`: fc, λ, B, PRF, N pulses, τ, fs, samples per PRI, pulse length in samples, gains, NF, losses and resolutions. `fs = round(2B/PRF)·PRF`, because the Toolbox needs a whole number of samples per PRI.
3. **Antenna and clutter constants** go into `G` and `CLt`: Gaussian beam constant 12.04, cos^1.5 scan loss, air and rain loss, γ and Doppler spread per surface, the runway rectangle. The receive beam centres `azB` are half a beamwidth apart.
4. **Toolbox objects built once:**
   - `make_waveform`: `phased.LinearFMWaveform`.
   - `getMatchedFilter` × `taylorwin(…, -30)`: the weighted matched filter `mfw`.
   - `phased.ReceiverPreamp`: measures the noise power per sample, `sig2n`.
   - `phased.RangeDopplerResponse`: matched filter plus Taylor −60 dB Doppler FFT.
   - `phased.CFARDetector2D`: OS-CFAR, rank 75 % of the training cells.

### 3.2 Per frame (the `for fr = frames` loop, lines ~154–345)

| Step | Code | What happens |
|---|---|---|
| 1. Read | `gt = load(gt_NNNN.mat)` | scatterers `S`. Rows with Python SNR below `MinSnrDb` (−20 dB) are dropped, because they cannot change the map |
| 2. Geometry | `sensor_pose`, `rel`, `R`, `az`, `el`, `vr` | radar position and orientation; range, angles and range rate of each scatterer, checked against Python's values (differences ≈ 1e−14); `vrw` = range rate wrapped into ±vu (Far aliasing) |
| 3. Antenna | `txDb`, `rxElDb`, `aTx`, `aRx`, `wT = beam_weights(...)` | TX pattern for the direct and the ground-reflected ray, RX element and elevation pattern, air loss, system loss; `wT` = weight of every scatterer in every receive beam |
| 4. Echoes | `simulate_echoes(...)` | **pulse loop** (1600 or 160 pulses): `Transmitter` → `TwoRayChannel` out (direct + reflected) → TX pattern per ray → `RadarTarget` (Python's RCS) → `TwoRayChannel` back → RX pattern per ray. `Platform` objects move radar and targets one PRI per pulse, with the CPI centred on the frame time. Each scatterer's echo is kept separately (`E{k}`), so beams can weight it later |
| 5. Clutter | `clutter_cube(...)` → `ground_patches`, `patch_slowtime` | patches on rings of constant delay; σ0 = γ·sin(grazing), with γ from the surface (asphalt inside the runway rectangle, grass elsewhere); Rayleigh amplitude; exact two-way phase over the CPI for the moving radar plus the surface's own spread. Patches of one ring are summed per beam into `Cl(row, pulse, beam)` |
| 6. Beams | `form_beam(b, ...)` | for each beam: noise (`sig2n`) + clutter (impulses filtered with the pulse) + objects × beam weight. `X(1:L,:) = 0` blanks the receiver during transmission (eclipsing) |
| 7. Map | `rdr(Xb, mfw)` | matched filter + Doppler FFT, normalised by the noise level (`noiseRows`, see the note below) → `PW(range, Doppler, beam)` |
| 8. CFAR | `cfar(pwb, cells)`, `cluster_peaks` | only cells 10 dB above noise are tested (`CfarPreDb`); hits are clustered into peaks per beam |
| 9. Merge | `merge_beams(detB, PW, azB)` | the same cell in neighbouring beams counts as one detection; azimuth from a parabola through the 3 beam powers in dB |
| 10. Cleanup | range limits, `sidelobe_gate(...)` | drops detections outside `[minRep, MaxRange]` and sidelobes of much stronger detections |
| 11. Labels | object loop, `ground_clutter_hits(...)` | each detection gets `truth_id`: object id if within 2 range cells, 3 Doppler cells (circular) and 3° of a scatterer; −1 if on the stationary-ground Doppler of its direction; otherwise 0 |
| 12. Checks | `isolated`, `measure_snr`, `cnr_check` | SNR of isolated scatterers measured from the IQ (no clutter, own beam) and the clutter level in object cells, both compared with Python → `results/*.csv` |
| 13. Save | `M = struct(...)`, `save(..., '-v7')` | map = maximum over beams (`pwMax`, `bMax`), Far decimated ×2 in range (maximum of each pair), detections, labels, waveform. v7 format so `scipy.io.loadmat` can read it |

After the loop, the report writes the object, scatterer and clutter tables (`writetable`), prints the summary statistics, and `plot_maps` draws the maps to `results/matlab_pulsed[_far]_rd.png`.

**Note on `noiseRows`.** The Toolbox matched-filter output is zero for the last pulse length of rows. The noise reference must therefore avoid those rows, or the dB scale is wrong. In Far mode the PRI is almost filled by the window, so the noise level comes from a separate noise-only cube instead.

### 3.3 Helper functions

| Function | Purpose |
|---|---|
| `waveform_params`, `make_waveform` | waveform struct `W`; `LinearFMWaveform` |
| `simulate_cpi` | the same pulse loop, returning one summed IQ cube (used by self-tests) |
| `simulate_echoes` | pulse loop keeping each scatterer's echo separately, with only the rows it can reach (range migration margin `mig`) |
| `beam_weights` | Gaussian receive-beam amplitude for each direction and beam |
| `form_beam` | noise + clutter + weighted echoes, then receiver blanking |
| `ground_patches` | patch positions, surface, RCS, amplitude (TX/RX patterns, air loss), random amplitude and spread |
| `patch_slowtime` | exact slow-time phase history of patches for the moving radar |
| `clutter_cube` | all clutter rings summed into each beam |
| `cnr_check` | clutter-to-noise ratio in one object's cell over K draws (validation) |
| `merge_beams` | joins detections across beams, interpolates azimuth |
| `sidelobe_gate` | removes Doppler and range sidelobes of strong detections |
| `ground_clutter_hits` | marks unmatched detections that lie on the stationary-ground Doppler |
| `clutter_points` | clutter at Python's runway and grass test points (`'CnrPoints', true`) |
| `eclipse_test` | single target swept through the blind zone: IQ loss vs the f² formula |
| `motion_test` | single fast target, windowed vs unwindowed processing: motion loss |
| `plot_maps` | validation figure |
| `sensor_pose`, `el_beam_off`, `object_names`, … | small utilities (same pose convention as the Python generator: X forward, Y left, Z up, +pitch = nose down) |

## 4. Other MATLAB files

- **`generate_rd_maps.m`** `(mode, worker, nWorkers, frames, datasetDir)`:
  - lists the frames from `ground_truth/` and cuts them into chunks of 10;
  - worker k takes chunks k, k+N, …;
  - skips frames whose map exists;
  - calls `pulsed_radar_rd(..., 'OutDir', logs/frames_AAAA_BBBB, 'EclipseTest', false, 'CnrChecks', 0)` inside try/catch, so one bad chunk does not stop the worker. It prints "done in … s" or "FAILED".
- **`cfar_noise_calibration.m`**: runs the same waveform, windows and OS-CFAR on 30 noise-only maps and prints the measured false-alarm rate for several design Pfa values. This is where `CfarPfaScale = 1/50` comes from.
- **`crosscheck_radar_nonideal.m`**: checks the Python model's non-ideal terms against Toolbox functions on the cases exported by `scripts/export_radar_cases.py`: rain (`radareqsnr`, ITU-R P.838), beam pattern, multipath (`TwoRayChannel`), clutter (`surfclutterrcs`), and the SNR/CNR/SINR of real frame objects. It writes `results/crosschecks/matlab_nonideal_log.txt` and `matlab_nonideal.json`.

## 5. Scripts

| Script | Notes |
|---|---|
| `generate_rd_maps.sh <mode> <N>` | `nohup matlab -batch "rehash toolboxreset; generate_rd_maps(mode, k, N)"` for k = 1..N, 20 s apart. Set `MATLAB=/path/to/matlab` if it is not at the default path. Restartable |
| `export_clutter_points.py [DATASET] [FRAMES]` | Python's `ConstantGammaClutter.cnr` at 172 runway and grass points → `results/clutter_points.csv` (input for `'CnrPoints', true`) |
| `export_radar_cases.py` | frame cases for `crosscheck_radar_nonideal` → `results/crosschecks/radar_nonideal_cases.json` |
| `show_sample.py [FRAMES] [--data DIR]` | `load_frame(data_dir, frame)` returns every sensor of a frame as numpy arrays; `preview()` draws camera + Near + Far maps with labels. Wraps the label range rates into the Far map's ±33 m/s |
| `plot_pulsed_figures.py` | figures `docs/fig_pulsed_rd.*` and `docs/fig_pulsed_checks.*` from the saved maps and `results/` |
| `package_dataset.sh [OUT]` | tar + `split -b 1900M` of the core data, camera, Near maps and Far maps; writes `SHA256SUMS`. Leaves out `radar_near_iq/` (old FMCW data). Reassemble with `cat dataset_<group>.tar.part_* \| tar -x` |

## 6. Where to change things

| To change… | Edit |
|---|---|
| pulse width, PRF, bandwidth, CPI, power, gains | `NEAR_MODE()` / `FAR_MODE()` in `python_generator/landing_sim/sensors/radar.py`, apply, regenerate the Python dataset. MATLAB reads the new values automatically |
| clutter γ or spread per surface, runway size | `ConstantGammaClutter` in `radar.py` (written to the calibration) |
| receive-beam spacing or width | `azB` and `rxBw` in `pulsed_radar_rd.m` setup (beamwidth comes from the calibration) |
| CFAR window or Pfa | `'CfarGuard'`, `'CfarTrain'`, `'CfarPfaScale'` options; re-run `cfar_noise_calibration` |
| windows (range −30 dB, Doppler −60 dB) | `taylorwin` and `RangeDopplerResponse` lines in the setup |
| label tolerances | object loop (2 range cells, 3 Doppler cells, 3°) and `ground_clutter_hits` (2 Doppler cells) |
| saved fields | the `M = struct(...)` block near the end of the frame loop |

**Keep consistent:** the eclipsing formula exists in three places: Python `RadarConfig.eclipsing`, `crosscheck_radar_nonideal.m` (`eclipse_db`) and the receiver blanking in `form_beam`. Change all of them together, then re-run the 8-frame validation (`pulsed_radar_rd`, and `pulsed_radar_rd([], [], 'Mode', 'far')`) and compare with `results/`.
