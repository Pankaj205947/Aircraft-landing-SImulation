# Pulse-Doppler radar: waveform, echo simulation and range-Doppler maps

This document records the change from an FMCW to a pulse-Doppler radar. It covers the waveform design, the code that changed, how each frame's echoes and range-Doppler map are produced, and how the result was checked.

Paths are relative to the repository root; `matlab/…`, `scripts/…` and `results/…` rows marked "this folder" are in `experiments/pulsed_radar_rd/`. The overview for readers is [../README.md](../README.md).

Dates: 2026-12-08 (pulsed waveform, ground bounce, same RCS in both tools), 2026-12-09 (ground clutter with separate runway and grass reflectivity, receive beams, CFAR for clutter, one map per frame; Far mode at signal level; sidelobe gating and detection labels; maps for all 945 frames).

Status: the signal-level maps of **both radar modes** contain every effect the detection-level dataset models: noise, RCS fluctuation, beam pattern, air loss, multipath, eclipsing, motion loss, ground clutter and CFAR. Every CFAR detection in a map is labelled (object id, ground clutter or false alarm). All parameter values and their Table 3 status are in [RADAR_PARAMETERS.md](../../../docs/RADAR_PARAMETERS.md).

---

## 1. Why the change

An FMCW radar transmits all the time (100 % duty cycle). That needs separate transmit and receive antennas, and transmitter leakage limits the receiver's sensitivity. The client's radar transmits pulses and listens in between, so the simulation now models a **pulse-Doppler** radar with a pulsed linear-FM (LFM) waveform.

The average power, bandwidth, PRF and CPI stay the same. So the energy on target, range resolution, velocity resolution and ambiguities are unchanged. What is new:

- **Peak power** = average power ÷ duty cycle.
- **Blind zone:** the receiver is off while a pulse is being transmitted. Echoes from closer than c·τ/2 are lost completely or in part (*eclipsing*).
- **Pulse compression:** a matched filter on each pulse turns the long LFM pulse back into a 3 m range cell.

## 2. Waveform design

| | Formula | Near (1 NM, ±60°) | Far (20 NM, ±4°) |
|---|---|---|---|
| Bandwidth B → range resolution | ΔR = c/2B | 50 MHz → 3.0 m | 83.7 MHz → 1.79 m |
| PRF → unambiguous range | R_u = c/2·PRF | 20 kHz → 7.5 km | 4 kHz → 37.5 km |
| PRF → unambiguous velocity | v_u = λ·PRF/4 | ±167 m/s | ±33 m/s (approach speed is aliased) |
| CPI → velocity resolution, pulses | Δv = λ/2T | 80 ms → 0.21 m/s, 1600 pulses | 40 ms → 0.42 m/s, 160 pulses |
| **Pulse width τ** | | **0.2 µs** | **2.5 µs** |
| Duty cycle | τ·PRF | 0.4 % | 1 % |
| Peak power | P_avg / duty | 7.5 W (P_avg 0.03 W) | 2 kW (P_avg 20 W) |
| Pulse compression gain | τ·B | 10 | 209 |
| **Blind zone** | c·τ/2 | **30 m** | **375 m** |

The client accepted the pulse widths as long as Table 3 is still met, and it is: the pulse width changes none of the Table 3 values. Range resolution comes from the bandwidth, velocity resolution from the CPI, and the energy is unchanged. See [RADAR_PARAMETERS.md](../../../docs/RADAR_PARAMETERS.md), Section 1. A shorter pulse shrinks the blind zone but needs a higher peak power for the same energy. In the flare, the PAPI lights are about 60 m away in Near mode, so the Near pulse must stay well under 0.4 µs. Far mode loses targets closer than 375 m, which is acceptable because Near mode covers that region.

## 3. What changed in the code

**Python generator (`scripts/landing_sim/`)**
- `RadarConfig` has a new parameter, `pulse_width_s`. The derived values are `duty_cycle`, `peak_power_w` and `blind_range`.
- `RadarConfig.eclipsing(r)`: the receiver is off during [0, τ] and [PRI, PRI+τ]. An echo arriving at t₀ = 2R/c keeps only the fraction *f* of its pulse that falls outside those windows, so the **SNR is multiplied by f²**. This applies to target echoes and to ground clutter.
- `Radar.scan` records every scatterer inside the radar's window, detected or not. It is written to ground truth as `radar_near_scatterers` / `radar_far_scatterers`, with 22 columns: position, velocity, the **RCS drawn for this frame**, the **ground reflection coefficient Γ**, each SNR term, and whether it was detected. The column names are in `calibration_metadata.mat → RadarScattererColumns`.
- New calibration fields: `PulseWidth_s`, `PeakPower_W`, `DutyCycle`, `BlindRange_m`. New conventions: `RadarTime` (detections describe the frame time = **centre of the CPI**) and `GroundZ_m`.
- No new random numbers are drawn, so the camera, LiDAR and every other random stream are unchanged.

- Calibration also stores `ClutterSpread_mps` (asphalt, grass) and `Conventions.RunwayAsphalt_m` (x0, x1, half width), so MATLAB builds the same runway / grass clutter without hard-coded numbers.
- `scripts/export_clutter_points.py` (this folder): Python's CNR at 172 test points on the runway and on the grass (8 frames), for the clutter check.

**MATLAB**
- New: `matlab/pulsed_radar_rd.m` (this experiment folder), the pulse-Doppler signal-level simulation described below.
- New: `matlab/cfar_noise_calibration.m`, which measures the CFAR false-alarm rate on noise-only maps.
- `crosscheck_radar_nonideal.m` now includes eclipsing (`eclipse_db`) in its end-to-end SNR and clutter checks.

## 4. How each frame's echoes and range-Doppler map are made

```
INPUT (from the dataset)       gt_NNNN.mat: aircraft pose + velocity, radar_near_scatterers
                               calibration_metadata.mat: waveform, gains, losses, T_body, ground height,
                               clutter gamma + spread per surface, runway rectangle

OBJECTS, for each pulse m = 1 … 1600 (one every 50 µs; the CPI is centred on the frame time)
  LinearFMWaveform → Transmitter (7.5 W peak)
  → TwoRayChannel radar → scatterers      (direct + ground-reflected ray, Γ from the dataset)
  → × TX antenna pattern for each ray
  → RadarTarget (RCS = the value Python drew for this frame)
  → TwoRayChannel scatterers → radar       (2 rays again: 4 paths per scatterer)
  → × RX element / elevation pattern, air/rain loss, system loss   (echo of each scatterer kept)

GROUND CLUTTER, once per frame
  ground patches every 0.05° × 1.5 m out to 1942 m (~3 million patches)
  σ0 = γ·sin(grazing): runway asphalt γ = −32 dB, grass γ = −20 dB (by where the patch lies)
  random (Rayleigh) amplitude, exact phase for the moving radar, own motion 0.05 / 0.25 m/s

RECEIVE BEAMS: 121 beams, −60…+60°, 1° apart, 2° wide; for each beam
  receiver noise + clutter + objects, each weighted by the beam pattern
  → receiver OFF while transmitting (blind zone)
  → RangeDopplerResponse('Matched filter') (pulse compression + Doppler FFT, Taylor windows)
  → CFARDetector2D (ordered statistic, training along range) → clusters
DETECTIONS: hits in neighbouring beams merged, azimuth from the beam powers, sidelobes of much
  stronger detections dropped, reported 60–1852 m; each labelled object id / −1 ground clutter / 0 false alarm
SAVE dataset/radar_near_rd/radar_near_rd_NNNN.mat   (one map per frame)
  rd_map_db [1236 range × 1600 Doppler] = maximum over the beams, rd_beam_az_deg (beam of each cell),
  cfar_detections [range, range rate, azimuth, peak dB, truth_id], scatterer_labels (object → cell)
COMPARE with the Python detections and with Python's clutter level (CNR)
```

Design choices:
- **No ray tracing.** The scene is known, so each object is a set of point scatterers (1 to 12 per object, the same ones Python uses). Targets and airport scenery are both included.
- **Same random draw.** MATLAB uses the RCS value Python drew for each scatterer and frame, so the two tools can be compared frame by frame, not only on average.
- **Same instant.** Both tools describe the centre of the 80 ms CPI.
- **Runway and grass clutter are separate.** Each ground patch gets the γ of the surface it lies on, so the runway edge shows up as a 12 dB step in the clutter.
  - MATLAB's `ConstantGammaClutter` has one γ for all the ground, so it could not do this; the clutter is built from patches instead.
  - The patches are 0.05° apart, so every range-Doppler cell holds several of them.
- **Receive beams.** Objects at the same range and speed but different angles are now separated. Each detection also gets an azimuth.
  - The saved map is the maximum over the beams. That is one map per frame, as the client asked.
  - The map also stores which beam gave each cell.
- **Elevation beams only inside the ±15° field of view.** Ground far below the field of view (the "altitude line", the strongest clutter in an approach) comes in only through the edge of the lowest beam.
- **CFAR for clutter.**
  - From a moving aircraft the ground clutter is a ridge only 1–2 Doppler bins wide. CFAR therefore takes its reference cells along range in the same Doppler column, and uses the 75th percentile (ordered statistic), which tolerates clutter edges.
  - The design Pfa is set to 2e-10. Map cells next to each other are correlated, and on noise-only maps (`cfar_noise_calibration.m`) this setting gives the dataset's 1e-8.
  - Nothing is reported closer than the blind zone + 30 m (Near 60 m, Far 405 m): the receiver is partly off there, and the ground echo changes faster than CFAR can follow. The Python dataset has 12 real Near detections inside 60 m out of 37,188 (0.03 %).
  - **Sidelobe gating.** Training along range cannot see the Doppler sidelobes of a very strong echo. A detection is dropped when one ≥ 40 dB stronger sits in the same range cell, or one ≥ 25 dB stronger in the same Doppler column within c·τ/2. In Far mode, where objects reach 80–100 dB SNR, this cut the stray detections in frame 337 from 179 to 18 without changing any object decision.
- **Detection labels.** Each CFAR detection gets `truth_id`. It is the object id if the detection is within 2 range cells, 3 Doppler cells and 3° of one of the object's scatterers. It is −1 (ground clutter) if it sits on the Doppler of stationary ground in its direction, and 0 otherwise (false alarm). The stray detections are almost all real ground returns: the radar is low over a flat airfield, and the strongest grass patches rise above the CFAR threshold. A real radar would see them too, so they stay in the map, labelled.
- **Far mode** uses the same code (`'Mode', 'far'`): 9 beams over ±4°, 160 pulses, patches 0.1° × 0.9 m out to 37 km. The Doppler axis spans ±33 m/s, so the ~70 m/s approach speed appears aliased, as in Python's Far detections. The saved Far map has one row per 1.79 m range cell (maximum of the 2 samples in it), so it is 20,693 × 160.
- **Windows.** Range uses a Taylor −30 dB matched filter, Doppler a Taylor −60 dB window.

## 5. Results (8 frames from approach to rollout: 337, 398, 450, 459, 480, 520, 650, 700)

| Check | Near | Far |
|---|---|---|
| Existing checks after the change | `validate_sensor_models.py` 14/14 (re-run 2026-12-09), `crosscheck_radar_equation` 5/5, `crosscheck_radar_nonideal` 15/15 (2 informational) | same |
| Dataset regenerated with the new calibration fields | radar output bit-identical (frame 450 scatterer table compared) | same |
| Geometry: MATLAB vs Python | identical (differences ≈ 1e−14) | identical |
| Receiver noise: ReceiverPreamp vs k·T0·F·fs | 1.265e-12 vs 1.266e-12 W per sample | 1.684e-12 vs 1.684e-12 W |
| **Detected or missed, per object** (clutter in both) | **87 of 87 the same** | **42 of 43 the same**. The one difference is debris on the runway at 712 m, where Python's signal-to-clutter ratio is only 4 dB (borderline) |
| Azimuth of detections (beam interpolation) | median error 0.05°, 95 % within 0.74° (84 objects) | median 0.02°, 95 % within 0.66° (40 objects) |
| SNR of isolated scatterers (Python SNR > 15 dB, no clutter) | 153 scatterers: mean +0.9 dB, rms 1.3 dB, max 5.1 dB. The larger gaps are in ground-bounce nulls (the null moves during the 80 ms, and the IQ averages it) | 20 scatterers: mean +0.4 dB, rms 0.4 dB, max 0.5 dB |
| **Ground clutter, object cells** (beam on the object, 8 draws) | 199 cells, median **+0.26 dB**, rms 1.7 dB, 94 % within 3 dB | grass 167 cells: median **−1.0 dB**, 87 % within 3 dB. Runway debris at 1.7–2 km: +4 to +7 dB, because the 2° beam (60–70 m there) is wider than the runway, so the MATLAB cell also holds grass while Python uses the surface under the object only |
| Ground clutter, runway vs grass test points (172, Near) | grass: median **+0.2 dB**, rms 1.5 dB, 95 % within 3 dB. Runway: median **−0.6 dB**, rms 2.3 dB, 82 % within 3 dB | — |
| CFAR detections not on an object | 110 in 8 frames: **99 ground clutter** (labelled −1), **11 false alarms** (1.4 per frame; Python: 2.2 per frame) | 157 in 8 frames: **152 ground clutter**, **5 false alarms** (0.6 per frame; Python: 0.5) |
| Blind-zone self-test (static target, receiver blanked) | IQ loss = Python f² within 0.11 dB from 0.2 to 2 pulse lengths; 0.8 dB at 0.1 pulse length | shape of the loss within 0.1 dB of f², plus a constant +1.05 dB that is also present outside the blind zone (the unblanked reference target reads 1 dB low) |
| Motion loss: single target, unweighted processing | 35 m/s → 1.0 dB (Python 1.4 dB), 70 m/s → 3.5 dB (Python 3.3 dB) | — |

Notes:
- **How the clutter CFAR was tuned.** The first version, cell-averaging CFAR with a square training window, gave about 450 stray detections per frame, almost all on the clutter ridge. Three changes, each checked on the maps, brought that down to 3–57 per frame:
  1. reference cells along range;
  2. elevation beams limited to the field of view;
  3. the calibrated design Pfa.

  Sidelobe gating (mostly Far) and the ground-clutter label were added afterwards.
- **Moving targets off the clutter ridge.** For a moving vehicle (2 Far cells), Python's clutter is 25 dB higher than MATLAB's. Python's clutter leakage assumes unwindowed Doppler sidelobes, while the map uses a −60 dB Taylor window. Both values are far below the vehicle's SNR, so detection decisions do not change; the Python value is conservative.
- **Runway clutter scatters more than grass.** Asphalt moves less (0.05 m/s, under one Doppler bin), so its clutter sits in a single bin. That makes it more sensitive to the Doppler window and to the 8-draw average. The median agrees within 0.6 dB.
- **Windowing changes the motion loss.** With the −60 dB Taylor Doppler window, a target closing at 70 m/s loses only about 1.0 dB, against 3.5 dB without a window. The Python model describes unweighted processing. If the real radar uses a window, the dataset is about 1–2.5 dB pessimistic for fast closing targets.

## 6. Cost

| | Python dataset (detection level) | MATLAB map, Near | MATLAB map, Far |
|---|---|---|---|
| Time per frame (one session) | about 0.02 s (both modes) | 2.5–4 min: objects 42–134 s, clutter ~62 s, 121 beam maps + CFAR ~40 s | 1.5–3 min: objects 20–110 s, clutter ~25 s, 9 beam maps + CFAR ~15 s |
| Memory | small | about 4 GB | about 2–3 GB |
| Data per frame | 0.04 MB | 8.6 MB | ~16 MB |
| All 945 frames | ~10 min | ~24 h with 4 sessions in parallel (~6 min per frame each, sharing the CPU) | ~16 h with 4 sessions |

The full run uses `experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh <mode> <sessions>`: plain MATLAB sessions, no Parallel Computing Toolbox needed. Each session takes chunks of 10 frames, and frames whose map already exists are skipped, so an interrupted run is simply started again. Logs and per-chunk comparison CSVs go to `dataset/radar_<mode>_rd/logs/`. On this 32 GB machine, 4 Near sessions leave about 5 GB free, so Far runs after Near.

## 7. How to run

```bash
python3 scripts/generate_sensor_dataset.py            # dataset with radar_*_scatterers (about 10 min)
python3 scripts/validate_sensor_models.py             # 14 checks
python3 scripts/export_radar_cases.py                 # input for crosscheck_radar_nonideal
```
```matlab
% from experiments/pulsed_radar_rd/matlab/ (R2020a inside matlabroot: run "rehash toolboxreset" once after adding files)
crosscheck_radar_equation
crosscheck_radar_nonideal
pulsed_radar_rd                                       % 8 frames, writes dataset/radar_near_rd/ + results/matlab_pulsed_*
pulsed_radar_rd([], [], 'Mode', 'far')               % Far mode: dataset/radar_far_rd/ + results/matlab_pulsed_far_*
pulsed_radar_rd([], 300:10:700)                       % any frames
pulsed_radar_rd([], [], 'MotionTest', true)           % also the single-target motion / window test
pulsed_radar_rd([], [], 'Clutter', false)             % without ground clutter (earlier behaviour)
cfar_noise_calibration                                % CFAR false-alarm rate on noise-only maps
```
```bash
python3 experiments/pulsed_radar_rd/scripts/export_clutter_points.py              # Python CNR at runway / grass test points
```
```matlab
pulsed_radar_rd([], [], 'CnrPoints', true)            % MATLAB clutter at the same points
```
All frames (restartable; see Section 6):
```bash
experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh near 4                    # 4 MATLAB sessions -> dataset/radar_near_rd/
experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh far 4                     # -> dataset/radar_far_rd/
```
Read a map in Python:
```python
m = scipy.io.loadmat("dataset/radar_near_rd/radar_near_rd_0450.mat", squeeze_me=True)
m["rd_map_db"]            # [range x Doppler] dB over noise; axes rd_range_axis_m, rd_velocity_axis_mps
m["cfar_detections"]      # [range_m, range_rate_mps, az_deg, peak_db, truth_id]; truth_id -1 = ground clutter, 0 = false alarm
m["scatterer_labels"]     # every scatterer: obj_id, scat_idx, range, range rate, az, el, range_bin, doppler_bin, Python SNR, CNR
```
A frame without any scatterer in the radar's window has no map file.

## 8. Next steps

1. **Far mode velocity ambiguity:** staggered PRFs would resolve the ±33 m/s aliasing (Python's Far detections are aliased the same way, so the two stay consistent).
2. **Optional:** a clutter-map CFAR to suppress the labelled ground-clutter detections, if the downstream task wants fewer of them; elevation beams as separate maps; a mixed-surface clutter cell in Python (beam wider than the runway at long range).
3. **Client decisions:** see [RADAR_PARAMETERS.md](../../../docs/RADAR_PARAMETERS.md), Section 7 (power factor 0.7, velocity resolution, max velocity, measurement noise, trace depth).

## Files

| File | Content |
|---|---|
| `scripts/landing_sim/sensors/radar.py` | `pulse_width_s`, `eclipsing()`, scatterer export |
| `scripts/landing_sim/dataset.py` | `RadarTime`, `GroundZ_m`, `RunwayAsphalt_m` conventions |
| `scripts/export_clutter_points.py` (this folder) | Python CNR at runway / grass test points → `results/clutter_points.csv` |
| `matlab/cfar_noise_calibration.m` | CFAR false-alarm rate on noise-only maps |
| `matlab/generate_rd_maps.m`, `experiments/pulsed_radar_rd/scripts/generate_rd_maps.sh` | maps for all frames, several MATLAB sessions, restartable |
| `results/matlab_pulsed_far_{log.txt, objects, scatterers, clutter, eclipsing}.csv`, `matlab_pulsed_far_rd.png` | Far-mode 8-frame validation |
| `results/matlab_pulsed_clutter.csv` | per object cell: CNR IQ vs Python |
| `results/matlab_pulsed_clutter_points.csv`, `matlab_pulsed_clutter_points_log.txt` | runway / grass test points: CNR IQ vs Python |
| `docs/RADAR_PARAMETERS.md` | every parameter, formula, and Table 3 status |
| `scripts/export_radar_cases.py` | eclipsing term in the frame cases |
| `matlab/pulsed_radar_rd.m` (this experiment folder) | pulse-Doppler signal-level simulation, self-tests, maps |
| `matlab/crosscheck_radar_nonideal.m` | `eclipse_db` in checks J1–J3 |
| `results/matlab_pulsed_log.txt` | full log of the 8-frame run |
| `results/matlab_pulsed_objects.csv` | per object: Python vs IQ detection |
| `results/matlab_pulsed_scatterers.csv` | per isolated scatterer: SNR IQ vs Python |
| `results/matlab_pulsed_eclipsing.csv`, `matlab_pulsed_motion_test.csv` | self-tests |
| `docs/pulsed_radar_slides.tex/.pdf` | presentation slides |
| `scripts/plot_pulsed_figures.py` | redraws `docs/fig_pulsed_rd.pdf` and `docs/fig_pulsed_checks.pdf` from the saved maps |
