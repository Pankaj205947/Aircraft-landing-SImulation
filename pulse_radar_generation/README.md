# Pulse radar generation: signal-level range-Doppler maps

This folder is self-contained: all code, results, documents and sample data for the pulse-Doppler radar part of the aircraft-landing dataset. Nothing outside this folder was changed. A line-by-line guide to the code is in [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md).

This work adds **signal-level radar data** to the aircraft-landing dataset. For every one of the 945 frames, and for both radar modes (Near and Far), it simulates the radar echoes pulse by pulse, processes them like a real pulse-Doppler radar, and saves:

- the range-Doppler map;
- the CFAR detections, each labelled with the truth.

This README tells the full story:

- how the echoes are made;
- which tool does which step;
- what signal processing is applied;
- every parameter used (PRF, CPI, pulse width, …);
- how the result was checked;
- how to read the data.

![frame 450, flare](samples/preview_0450.png)
*Frame 450 (flare, 11 m above the runway). Left: camera. Middle: Near radar map. Right: Far radar map. Green circles are the true scatterer positions; markers are the CFAR detections, coloured by their truth label.*

---

## 1. The big picture: what is Python, what is MATLAB

The dataset is produced in two stages. Python simulates the scene and all sensors at detection level. MATLAB then simulates the radar again, at signal level, for the same frames and the same random draws.

```
 ┌──────────────────────────── PYTHON 3.9 (numpy, scipy, OpenCV) ─────────────────────────────┐
 │ Gazebo world file (runway_world.sdf) ──► scene: runway, buildings, lights, vehicles, debris │
 │ Scripted landing trajectory (same as the Gazebo C++ plugin), wind, turbulence, 10 Hz       │
 │   ├─ Camera 1080p        : own OpenCV renderer (lighting, haze, blur, distortion, noise)   │
 │   ├─ LiDAR 32 layers     : ray casting, range noise, weather losses                        │
 │   ├─ Radar Near / Far    : radar equation + statistical detection  → detection lists       │
 │   │                        also writes every scatterer: position, velocity, RCS drawn      │
 │   │                        for this frame, ground-reflection coefficient                   │
 │   └─ Ground truth        : poses, boxes, labels, radar association                         │
 └───────────────────────────────────────────┬────────────────────────────────────────────────┘
                                             │  calibration_metadata.mat  +  gt_NNNN.mat
                                             ▼
 ┌──────────────── MATLAB R2020a + Phased Array System Toolbox (this experiment) ─────────────┐
 │ pulse-by-pulse echoes  → ground clutter → receive beams → receiver noise + blanking        │
 │ → matched filter + Doppler FFT → 2-D CFAR → sidelobe gating → truth labels                 │
 │ → radar_near_rd_NNNN.mat / radar_far_rd_NNNN.mat   (one map per frame and mode)            │
 └────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Part of the dataset | Tool | Level of realism |
|---|---|---|
| Flight path, weather, scene | Python (our code), scene taken from the Gazebo SDF world | deterministic, seed 42 |
| Camera images | Python + OpenCV (own procedural renderer) | not photorealistic |
| LiDAR point clouds | Python (ray casting) | geometric + noise model |
| Radar detection lists (`radar_near/`, `radar_far/`) | Python: radar equation, statistical detection | detection level (no waveforms) |
| **Radar range-Doppler maps (`radar_near_rd/`, `radar_far_rd/`)** | **MATLAB R2020a, Phased Array System Toolbox + our code** | **signal level: real IQ echoes and real processing** |
| Ground truth | Python | exact |
| 3-D visualisation of the flight | Gazebo Classic + C++ plugin (same trajectory) | visual only |

Both radar levels use the **same parameters**: MATLAB reads them from `calibration_metadata.mat`, which Python writes. They also use the **same random draws**: MATLAB uses the RCS value Python drew for each scatterer in each frame. So the two can be compared frame by frame.

## 2. Radar parameters

The values come from the client specification "Table 3: RTX Radar Sensor Configuration Parameters" (9 GHz). The waveform is **pulse-Doppler with a pulsed linear-FM (chirp) waveform**. FMCW was ruled out by the client. The full parameter list, with the Table 3 status of each value, is in [`docs/RADAR_PARAMETERS.md`](docs/RADAR_PARAMETERS.md).

| Parameter | Formula | Near mode | Far mode |
|---|---|---|---|
| Carrier frequency / wavelength | λ = c/f | 9 GHz / 3.33 cm | 9 GHz / 3.33 cm |
| Coverage | | 1 NM (1852 m), ±60° az, ±15° el | 20 NM (37 040 m), ±4° az, ±7° el |
| Chirp bandwidth B | | 50 MHz | 83.7 MHz |
| Range resolution | c/2B | 3.0 m | 1.79 m |
| Pulse width τ | | 0.2 µs | 2.5 µs |
| PRF / PRI | | 20 kHz / 50 µs | 4 kHz / 250 µs |
| Duty cycle | τ·PRF | 0.4 % | 1 % |
| CPI (one map) | | 80 ms | 40 ms |
| Pulses per CPI | PRF·CPI | 1600 | 160 |
| Velocity resolution | λ/(2·CPI) | 0.21 m/s | 0.42 m/s |
| Unambiguous velocity | ±λ·PRF/4 | ±166.6 m/s | ±33.3 m/s (approach speed ~70 m/s is **aliased**) |
| Unambiguous range | c/(2·PRF) | 7.5 km | 37.5 km |
| Blind zone (receiver off during the pulse) | c·τ/2 | 30 m | 375 m |
| Average / peak power | P_peak = P_avg/duty | 0.03 W / 7.5 W | 20 W / 2 kW |
| Pulse-compression gain | τ·B | 10 | 209 |
| TX beam / gain | | 120° × 30° / 8.6 dBi | 8° × 14° / 23.7 dBi |
| RX beams / gain | | 2° × 8° / 32.1 dBi | 2° × 3.5° / 35.7 dBi |
| Noise figure / system loss | | 5 dB / 6 dB | 4 dB / 8 dB |
| ADC sample rate fs | | 100 MHz (= 2B) | 167.48 MHz (2B rounded to whole samples per PRI) |
| Samples per PRI / per pulse | | 5000 / 20 | 41 870 / 419 |
| Receive beams (digital) | | 121, −60…+60°, 1° apart, 2° wide | 9, −4…+4°, 1° apart, 2° wide |
| Elevation beams | | 8° wide, 4° apart, inside ±15° | 3.5° wide, inside ±7° |
| Map size saved | range × Doppler | 1236 × 1600 (1.5 m × 0.21 m/s) | 20 693 × 160 (1.79 m × 0.42 m/s) |
| Detections reported from | blind zone + min(blind zone, 30 m) | 60 m | 405 m |
| Frame rate | | 10 Hz (one CPI per frame, centred on the frame time) | 10 Hz |

## 3. How the echoes are made (step by step)

Each frame is handled independently. The inputs come from the dataset:

- the aircraft position and velocity;
- the list of radar scatterers: every object is 1–12 point scatterers, at the same points Python uses. Each has a world position, velocity, this frame's RCS value and the ground-reflection coefficient Γ.

The CPI is centred on the frame time, and all positions are moved forward by one PRI per pulse.

### 3.1 Transmit pulse
`phased.LinearFMWaveform` makes the up-chirp (bandwidth B, width τ, at the PRF). `phased.Transmitter` scales it to the peak power.

### 3.2 Propagation with ground bounce: two-ray model
`phased.TwoRayChannel` carries the pulse from the radar to each scatterer. Each leg has two rays:

- the **direct ray**;
- the **ray reflected off the ground**, with the reflection coefficient Γ of the surface under the scatterer: asphalt 0.9, grass 0.6, reduced by surface roughness.

The way back goes through a second `TwoRayChannel`, so every scatterer has **4 paths** (direct-direct, direct-bounce, bounce-direct, bounce-bounce). Their interference creates the real multipath lobes and nulls. `phased.Platform` moves the radar and the scatterers during the CPI, so the delay and Doppler of every path change from pulse to pulse exactly as in reality. This is also where **range and Doppler migration** (motion loss) come from.

### 3.3 Reflection by the target
`phased.RadarTarget` reflects the pulse with the RCS value Python drew for that scatterer in that frame. The fluctuation model is Swerling 1, or Swerling 3 for vehicles and NAVAIDs, correlated from frame to frame. The transmit antenna pattern is applied per ray (Gaussian beam with cosine scan roll-off), and the air and rain loss is added.

### 3.4 Ground clutter (our MATLAB code)
The ground itself also returns echoes. MATLAB's built-in clutter model uses a single reflectivity for the whole ground. We need the **runway (asphalt) and the grass to be different**, so the clutter is built from small ground patches:

- **Patch grid:** Near 0.05° × 1.5 m, about 3 million patches out to 1.94 km. Far 0.1° × 0.9 m, about 7 million out to 37 km.
- **Constant-gamma model:** σ0 = γ·sin(grazing angle). Patch RCS = σ0 × patch area.
  - Runway: γ = −32 dB, inside x 0…3200 m, |y| ≤ 30 m.
  - Grass: γ = −20 dB, everywhere else.
- **Amplitude:** random (Rayleigh), seeded with the frame number, so the speckle is reproducible.
- **Phase history:** exact for the moving aircraft, so the clutter ends up at the right Doppler for its direction. That gives the typical diagonal "clutter ridge" seen in the maps.
- **Intrinsic Doppler spread:** asphalt 0.05 m/s; grass 0.25 m/s, which models grass moving in the wind.

### 3.5 Receive beams and receiver
- **Digital receive beamforming:** 121 azimuth beams (Near) or 9 (Far). Every echo (object or clutter patch) is weighted by each beam's pattern. Elevation beams cover only the field of view, so the strong ground return straight below the aircraft (the "altitude line") enters only through the edge of the lowest beam.
- **Receiver noise:** thermal noise k·T0·F·fs from `phased.ReceiverPreamp`, giving 1.27e-12 W per sample for Near and 1.68e-12 W for Far.
- **Blanking:** the receiver is **switched off while the transmitter is on**. Echoes from inside the blind zone are lost completely or partly. This is called eclipsing.

The result, for each beam, is a raw **IQ data cube**: fast time (range samples) × slow time (pulses).

## 4. Signal processing

For every receive beam:

1. **Pulse compression and Doppler processing:** `phased.RangeDopplerResponse` applies, per pulse, a matched filter to the chirp with a Taylor −30 dB range taper. It then runs an FFT across the 1600 (or 160) pulses with a Taylor −60 dB Doppler window. The output is a **range × Doppler map** in power over noise.
2. **2-D CFAR detection:** `phased.CFARDetector2D`, ordered-statistic (OS) CFAR at the 75th percentile.
   - Guard cells: 2 (range) × 1 (Doppler). Training cells: 12 × 1.
   - The training cells run along range in the same Doppler column. The clutter ridge is only 1–2 Doppler bins wide, so a square window would mix clutter and noise.
   - Design Pfa: 2e-10. Neighbouring map cells are correlated, and on noise-only maps (`matlab/cfar_noise_calibration.m`) this design value gives the dataset's real Pfa of **1e-8 per cell**.
3. **Clustering and beam merging:** connected hits form one detection. Detections in neighbouring beams are merged, and the azimuth is estimated from a parabola through the beam powers.
4. **Sidelobe gating:** a detection is dropped if another one in the same range cell is ≥ 40 dB stronger (a Doppler sidelobe), or one in the same Doppler column within c·τ/2 is ≥ 25 dB stronger (a range sidelobe). This matters mainly in Far mode, where strong objects reach 80–100 dB SNR.
5. **Minimum range:** nothing is reported before blind zone + 30 m (Near 60 m, Far 405 m). Inside that range the receiver is partly off and the ground echo changes faster than CFAR can follow.
6. **Truth label for every detection (`truth_id`):**
   - **Object id** (1–99 runway targets, ≥ 100 airport scenery) if the detection lies within 2 range cells, 3 Doppler cells and 3° of one of that object's scatterers.
   - **−1 = ground clutter** if it sits on the Doppler of stationary ground in its direction (±2 cells).
   - **0 = false alarm** otherwise (thermal noise).
7. **Saving:** the beam maps are combined into **one map per frame**, the maximum over the beams, and the beam that gave each cell is stored. The Far map is stored at one row per 1.79 m range cell (maximum of the 2 samples in it, so no peak is lost).

### Phased Array System Toolbox functions used

| Toolbox object | Role |
|---|---|
| `phased.LinearFMWaveform` | pulsed chirp: B, τ, PRF; also gives the matched filter |
| `phased.Transmitter` | peak power |
| `phased.Platform` | motion of the radar (aircraft) and of every scatterer during the CPI |
| `phased.TwoRayChannel` | propagation with delay, Doppler, path loss and ground bounce (direct + reflected ray), used out and back |
| `phased.RadarTarget` | reflection with the per-frame RCS (input port, so Python's draw is used) |
| `phased.ReceiverPreamp` | thermal receiver noise (noise figure, sample rate) |
| `phased.RangeDopplerResponse` | matched filter + Doppler FFT, with Taylor windows |
| `phased.CFARDetector2D` | 2-D ordered-statistic CFAR |
| `taylorwin` (Signal Processing Toolbox) | range and Doppler tapers |

Written by us in MATLAB: the ground-clutter patch model (runway/grass), the antenna patterns and digital receive beams, receiver blanking, beam merging and azimuth estimation, sidelobe gating, truth labelling and the self-tests.

## 5. What is in each map file

`radar_near_rd_NNNN.mat` / `radar_far_rd_NNNN.mat`: MATLAB v7 format, readable with `scipy.io.loadmat`.

| Variable | Size (Near / Far) | Meaning |
|---|---|---|
| `rd_map_db` | 1236 × 1600 / 20 693 × 160, single | range-Doppler map, **dB over noise**, maximum over the receive beams |
| `rd_beam_az_deg` | same size, int8 | azimuth of the beam that gave each cell |
| `rd_range_axis_m`, `rd_velocity_axis_mps` | vectors | axes. Velocity = range rate, **negative = closing** |
| `cfar_detections` | N × 5 | `range_m, range_rate_mps, az_deg, peak_db, truth_id` |
| `scatterer_labels` | M × 10 | every scatterer in the window: `obj_id, scat_idx, range_m, range_rate_mps, az_deg, el_deg, range_bin, doppler_bin, python_snr_db, python_cnr_db` |
| `waveform` | struct | fc, λ, B, PRF, N pulses, τ, fs, gains, NF, losses, resolutions |
| `beam_az_deg`, `frame_idx`, `timestamp`, `radar_mode`, `note`, `truth_id_note` | | metadata |

**Far mode velocity aliasing:** the Far map covers only ±33.3 m/s, so the ~70 m/s closing speed of the runway scene is **aliased**. `scatterer_labels.range_rate_mps` holds the **true** range rate. To find it on the map, wrap it (`v_map = mod(v + vu, 2·vu) − vu`, with vu = λ·PRF/4) or use the `doppler_bin` column. `cfar_detections.range_rate_mps` is the aliased value, as a real radar would measure it.

### Reading a frame in Python

```python
import scipy.io as sio
m = sio.loadmat("samples/radar_near_rd/radar_near_rd_0450.mat", squeeze_me=True)
rd   = m["rd_map_db"]                     # (1236, 1600) dB over noise
r, v = m["rd_range_axis_m"], m["rd_velocity_axis_mps"]
det  = m["cfar_detections"]               # columns: range, range rate, az, peak dB, truth_id
objects = det[det[:, 4] > 0]              # detections of real objects
clutter = det[det[:, 4] == -1]            # ground-clutter detections
```

`scripts/show_sample.py` has a `load_frame()` that loads every sensor for a frame, and it draws the preview images shown here.

## 6. Results

### Full dataset (945 frames per mode, all generated and checked)

| | Near | Far |
|---|---|---|
| Maps | 945, all finite, all labelled | 945, all finite, all labelled |
| CFAR detections | 38 189 | 41 400 |
| on objects / scenery | 28 529 | 22 078 |
| ground clutter (`truth_id = −1`) | 7 006 | 18 678 |
| false alarms (`truth_id = 0`) | 2 654 (2.8 per frame) | 644 (0.7 per frame) |
| Expected thermal false alarms (Pfa 1e-8) | 2.2 per frame | 0.5 per frame |
| Generation time | ~24 h (4 MATLAB sessions in parallel) | ~17 h (4 sessions) |
| Size | 7.8 GB (8.6 MB per frame) | 12 GB (13 MB per frame) |

Ground-clutter detections are real returns from the grass and runway. A radar this low over a flat airfield sees them too, so they are kept in the maps and labelled rather than removed.

### Validation: MATLAB signal level vs Python detection level
The check uses 8 frames from approach to rollout (337, 398, 450, 459, 480, 520, 650, 700). Full logs are in [`results/`](results/).

| Check | Near | Far |
|---|---|---|
| Same detected / missed decision per object (clutter in both) | **87 of 87** | **42 of 43** (the one difference is runway debris at 712 m with only 4 dB signal-to-clutter, a borderline case) |
| SNR of isolated scatterers, MATLAB − Python | 153 scatterers: mean +0.9 dB, rms 1.3 dB | 20 scatterers: mean +0.4 dB, rms 0.4 dB |
| Azimuth error of detections | median 0.05°, 95 % within 0.74° | median 0.02°, 95 % within 0.66° |
| Ground clutter level in object cells | median +0.3 dB, 94 % within 3 dB | grass median −1.0 dB, 87 % within 3 dB |
| Receiver noise: ReceiverPreamp vs k·T0·F·fs | 1.265e-12 vs 1.266e-12 W | 1.684e-12 vs 1.684e-12 W |
| Blind-zone self-test: IQ loss vs formula f² | within 0.11 dB | shape within 0.1 dB |

The Python models themselves are checked against closed-form theory by `scripts/validate_sensor_models.py` (14 of 14 checks pass).

![validation checks](docs/fig_pulsed_checks.png)

## 7. Samples in this folder

The full dataset (about 25 GB) is too large for the repository. [`samples/`](samples/) holds **4 complete frames** with the same folder layout as the full dataset, so code written for the samples runs unchanged on the full data:

| Frame | Phase | Aircraft position | Preview |
|---|---|---|---|
| 150 | approach | 1.96 km before the threshold, 123 m high | [preview_0150.png](samples/preview_0150.png) |
| 337 | short final | 670 m before the threshold, 52 m high | [preview_0337.png](samples/preview_0337.png) |
| 450 | flare | 112 m past the threshold, 11 m high | [preview_0450.png](samples/preview_0450.png) |
| 650 | rollout | on the runway, ~49 m/s | [preview_0650.png](samples/preview_0650.png) |

Per frame: `camera/frame_NNNN.png`, `lidar/lidar_NNNN.mat`, `radar_near/` + `radar_far/` (detection lists), `radar_near_rd/` + `radar_far_rd/` (maps), `ground_truth/gt_NNNN.mat`. Also `calibration_metadata.mat` and `dataset_summary.json`.

## 8. How to reproduce

Requirements:

- Python 3.9 with numpy, scipy, opencv and matplotlib;
- MATLAB R2020a or later with the Phased Array System Toolbox and the Signal Processing Toolbox.

No Parallel Computing Toolbox is needed. Run from the repository root.

**Step 0, once: switch the generator to the pulse-Doppler radar.** The repository's Python generator is kept unchanged. The pulse-Doppler version of its two radar files (pulse width, blind zone, eclipsing, export of every radar scatterer for MATLAB) is in [`python_generator/`](python_generator/):

```bash
pulse_radar_generation/python_generator/apply_to_repo.sh     # copies radar.py + dataset.py into scripts/landing_sim
# (or: git apply pulse_radar_generation/python_generator/landing_sim_pulse_doppler.patch;  undo: git checkout -- scripts/landing_sim)
```

**Step 1: Python dataset and checks.**

```bash
python3 scripts/generate_sensor_dataset.py              # Python dataset, 945 frames (~10 min) -> dataset/
python3 scripts/validate_sensor_models.py               # model checks against theory (14 checks)
python3 pulse_radar_generation/scripts/export_clutter_points.py   # Python clutter at test points
python3 pulse_radar_generation/scripts/export_radar_cases.py      # inputs for crosscheck_radar_nonideal
```

**Step 2: MATLAB signal level** (R2020a installed inside matlabroot: run `rehash toolboxreset` once after adding files).

```matlab
cd pulse_radar_generation/matlab
pulsed_radar_rd                                  % 8 validation frames, Near -> results/matlab_pulsed_*
pulsed_radar_rd([], [], 'Mode', 'far')           % same for Far -> results/matlab_pulsed_far_*
pulsed_radar_rd([], [], 'CnrPoints', true)       % clutter check at runway / grass test points
cfar_noise_calibration                           % CFAR false-alarm rate on noise-only maps
crosscheck_radar_nonideal                        % rain, beam, multipath, clutter, SINR vs Toolbox -> results/crosschecks/
```

**Step 3: all frames, previews, release packages.**

```bash
# All 945 frames: N MATLAB sessions in parallel (Near ~4 GB RAM each), restartable
pulse_radar_generation/scripts/generate_rd_maps.sh near 4
pulse_radar_generation/scripts/generate_rd_maps.sh far 4
python3 pulse_radar_generation/scripts/show_sample.py              # previews of the samples
python3 pulse_radar_generation/scripts/plot_pulsed_figures.py      # figures in docs/
pulse_radar_generation/scripts/package_dataset.sh                  # full dataset -> dataset_release/ parts < 2 GB
```

Time per frame: Near 2.5–4 min, Far 1.5–3 min (one session). Noise and clutter are seeded with the frame number, so a rerun gives the same maps.

## 9. Limits of the model

- One ground bounce only (two-ray model). Reflections off building walls are not modelled. Table 3 asks for a trace depth of 3.
- Objects are point scatterers (1–12 per object), not full electromagnetic models.
- Ground clutter has no multipath of its own. Elevation beams are not saved as separate maps; each echo uses its nearest elevation beam.
- The −60 dB Doppler window reduces motion loss compared with the Python model, which assumes unwindowed processing. For fast closing targets the Python detection lists are therefore about 1–2.5 dB pessimistic compared with the maps.
- Open points with the client (power factor 0.7, velocity resolution, maximum velocity, measurement noise) are listed in [`docs/RADAR_PARAMETERS.md`](docs/RADAR_PARAMETERS.md), Section 7.

## 10. Files

| Path | Content |
|---|---|
| `README.md` | this overview |
| `CODE_WALKTHROUGH.md` | guide through the code: what each function does, data flow, where to change things |
| `matlab/pulsed_radar_rd.m` | the signal-level simulation: echoes, clutter, beams, processing, CFAR, labels, maps, self-tests |
| `matlab/generate_rd_maps.m` | runs `pulsed_radar_rd` over all frames in chunks of 10 (one worker of N) |
| `matlab/cfar_noise_calibration.m` | measures the CFAR false-alarm rate on noise-only maps |
| `matlab/crosscheck_radar_nonideal.m` | rain, beam pattern, multipath, clutter and SINR of the Python model against Toolbox functions |
| `python_generator/` | pulse-Doppler versions of `scripts/landing_sim/sensors/radar.py` and `dataset.py`, `apply_to_repo.sh`, the same change as a patch |
| `scripts/generate_rd_maps.sh` | starts N MATLAB workers; logs in `dataset/radar_<mode>_rd/logs/` |
| `scripts/export_clutter_points.py` | Python's clutter level at runway / grass test points, for the clutter check |
| `scripts/export_radar_cases.py` | radar cases from real frames for `crosscheck_radar_nonideal` |
| `scripts/show_sample.py` | loads a frame (`load_frame`) and draws the previews |
| `scripts/plot_pulsed_figures.py` | figures for the docs and slides |
| `scripts/package_dataset.sh` | splits the full dataset into parts < 2 GB with checksums, for GitHub Releases |
| `results/` | 8-frame validation of the maps: logs, per-object / per-scatterer / clutter CSVs, eclipsing test, map images |
| `results/crosschecks/` | Python model checks re-run with the pulse-Doppler radar, and the Toolbox cross-checks |
| `docs/PULSED_RADAR.md` | detailed design notes (why pulsed, design choices, tuning history) |
| `docs/RADAR_PARAMETERS.md` | every radar parameter, its formula and its Table 3 status; open client points |
| `docs/pulsed_radar_slides.pdf` | 7-slide summary of the signal-level maps |
| `docs/radar_*_slides.pdf` | earlier slides: radar modelling, Toolbox cross-checks, FMCW signal-level check |
| `samples/` | 4 complete frames + previews |
