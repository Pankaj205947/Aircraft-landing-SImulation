# Aircraft Landing Multi-Sensor Dataset Generator

This simulator produces a synchronized dataset of an aircraft landing on runway 09R. The flight covers a 3 km ILS approach, the flare, touchdown, and the rollout to a stop. It is recorded at 10 Hz by four sensors:

| Sensor | Model |
|---|---|
| RGB camera | 1920×1080, 70° HFOV, procedural rasteriser of the airport geometry with haze, vignetting, blur and noise |
| LiDAR | 32 channels (−25° to +10°), 1024 azimuth samples over ±60°, 250 m range, rolling-shutter ray casting |
| Radar, Near mode | 9 GHz, 1 Nm (1852 m), ±60° az / ±15° el |
| Radar, Far mode | 9 GHz, 20 Nm (37.04 km), ±4° az / ±7° el |
| Ground truth | aircraft pose and velocity, target states, 2D/3D boxes, radar detection to target association |

The dataset is produced by a standalone Python generator, so Gazebo is **not** needed to create it. The Gazebo world, aircraft plugin and MATLAB tools are included for visualization and independent cross-checks.

**Signal-level radar (range-Doppler maps for every frame, both radar modes):** see **[`experiments/pulsed_radar_rd/`](experiments/pulsed_radar_rd/README.md)**. It explains how the echoes are simulated in MATLAB (pulsed LFM, two-ray ground bounce, runway/grass clutter, digital beams, matched filter, Doppler FFT, 2-D CFAR), lists every parameter (PRF, CPI, pulse width, …) and has 4 complete sample frames of the dataset.

---

## 1. Quick start (Python only)

Requirements: Python 3.9 or newer on Linux, macOS or Windows.

```bash
git clone <this-repo-url>
cd <repo>
python3 -m pip install -r requirements.txt

# Smoke test: 20 frames in about 10 s
python3 scripts/generate_sensor_dataset.py --out /tmp/ds_test --max-frames 20

# Full landing: 945 frames, about 10 min on a desktop CPU, about 4.3 GB (mostly camera PNGs)
python3 scripts/generate_sensor_dataset.py

# Check the sensor models against closed-form theory: 14 checks, about 5 s
python3 scripts/validate_sensor_models.py
```

The full dataset is written to `./dataset/`. All scripts resolve paths relative to their own location, so you can run them from any folder.

### Generator options

| Option | Effect |
|---|---|
| `--out DIR` | Output folder. The default is `./dataset`. |
| `--seed N` | Random seed. The default is 42. The same seed always produces the same dataset. |
| `--max-frames N` | Stop after N frames. The default, 0, runs the full landing plus 20 frames after the stop. |
| `--nominal-flight` | No wind, turbulence or tracking errors, and targets at fixed positions. This is an exact replay of the Gazebo plugin trajectory. |
| `--rain-rate MM_H` | Rain rate in mm/h for radar attenuation. The default comes from the randomized scenario. |
| `--visibility-km KM` | Camera haze visibility in km. |
| `--overlay` | Draws boxes and a HUD on the camera images. Use it for visualization only. Training data should stay clean. |
| `--no-camera-effects` | Clean synthetic images with no haze, blur or noise. |
| `--no-motion-loss` | Turns off the radar range and Doppler migration loss. |
| `--lidar-az N` | LiDAR azimuth samples per channel. The default is 1024. |

### Optional extras

```bash
# Render a dataset to a 5-panel dashboard video (MP4)
python3 scripts/export_dashboard_video.py dataset dashboard.mp4

# Raw LiDAR receiver waveforms (APD/ADC full-waveform data) for selected frames, written to dataset/lidar_waveform/
python3 scripts/export_lidar_waveforms.py --frames 450 650
```

---

## 2. Dataset layout

```
dataset/
├── calibration_metadata.mat     sensor intrinsics/extrinsics and radar waveform parameters
├── dataset_summary.json         scenario (wind, turbulence, rain, visibility), target list, per-frame summary
├── camera/frame_NNNN.png        1920×1080 RGB
├── lidar/lidar_NNNN.mat         points [N×4] = X Y Z intensity (sensor frame), ring, time_offset, label
├── radar_near/radar_near_NNNN.mat   detections [N×7], range_doppler_map [64×128] + axes
├── radar_far/radar_far_NNNN.mat     detections [N×7]
├── radar_near_rd/radar_near_rd_NNNN.mat   (made by MATLAB, experiments/pulsed_radar_rd) signal-level range-Doppler map (max over 121 receive beams, with ground clutter) + CFAR detections (range, range rate, azimuth, truth_id: object id / -1 ground clutter / 0 false alarm) + labels
├── radar_far_rd/radar_far_rd_NNNN.mat     the same for the Far radar (9 beams, 20,693 range cells x 160 Doppler, range rate aliased to +/-33 m/s)
└── ground_truth/gt_NNNN.mat     aircraft_pos/vel/rpy, target_ids/pos, boxes_2d, boxes_3d, radar_*_assoc, radar_*_scatterers, phase
```

Frames are numbered from 0001.

**Radar detection row:** `[det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db]`, sorted by range. The range rate is negative when the target is closing.

**Radar association** (`radar_near_assoc` and `radar_far_assoc` in the ground-truth file, one value per detection row): 0 is a false alarm, 1–99 is a target ID, and 100 or more is airport scenery. Scenery IDs are listed in `dataset_summary.json` under `radar_scenery_ids`.

**Radar scatterers** (`radar_near_scatterers` and `radar_far_scatterers` in the ground-truth file): one row for every scatterer inside the radar's range window and field of view, whether it was detected or not. The columns are listed in `calibration_metadata.mat → RadarScattererColumns`. They include the world position and velocity, the RCS drawn for this frame, the ground reflection coefficient, each SNR term, and whether the scatterer crossed the threshold. A signal-level simulation uses them to rebuild exactly the same echoes.

**Radar timestamp:** the detections describe the frame timestamp, which is the centre of the CPI.

**LiDAR label** (one per point): 0 is ground, pavement or paint, 1–99 is a target ID, and 100 or more is airport scenery.

**Boxes:**
- `boxes_2d` rows are `[id, u1, v1, u2, v2, visible_fraction]` in pixels.
- `boxes_3d` rows are `[id, x, y, z, length, width, height]` in world coordinates.

**Frames** follow REP-103: X forward, Y left, Z up. Rotation is R = Rz(yaw)·Ry(pitch)·Rx(roll), and **positive pitch is nose down**. The sensors are mounted pitched 3° down.

To read a frame in Python:
```python
import scipy.io as sio
r = sio.loadmat("dataset/radar_near/radar_near_0650.mat")["detections"]
g = sio.loadmat("dataset/ground_truth/gt_0650.mat")
```

---

## 3. How the sensors are modelled

The full set of equations, one slide per model, is in **[`docs/radar.pdf`](docs/radar.pdf) (LaTeX source: `docs/sensor_model_equations.tex`)**. In summary:

**Radar.** The radar is a **pulse-Doppler** radar: pulsed LFM, with the receiver switched off while each pulse is transmitted. The dataset generator works at the **detection level**: it produces the detection list and a statistical range-Doppler map, not raw IQ samples. Signal-level range-Doppler maps come from MATLAB (`pulsed_radar_rd`, Section 4). For each scatterer the generator computes the following:
- SINR from the radar equation (energy form), using P_avg, the CPI, Gt/Gr, λ, the noise figure and losses.
- A Gaussian TX beam, RX scan loss and straddle loss.
- Clear-air and rain attenuation.
- Two-ray ground multipath.
- Motion loss from range and Doppler migration during the CPI.
- Aspect-dependent Swerling 1/3 RCS.
- Constant-γ ground clutter.
- Eclipsing: an echo that returns while the radar is still transmitting is only partly received. The SNR is multiplied by f², where f is the received fraction of the pulse. Inside the blind zone c·τ/2 this means a large loss.

A detection is then declared on a CFAR-normalized envelope at Pfa = 1e−8 per cell, with Poisson false alarms added. Measurement noise scales as 1/√(2·SINR). The Far-mode range rate is aliased to ±v_u.

| | Near | Far |
|---|---|---|
| Bandwidth → range resolution | 50 MHz → 3.0 m | 83.7 MHz → 1.79 m |
| PRF → unambiguous velocity / range | 20 kHz → ±167 m/s / 7.5 km | 4 kHz → ±33 m/s / 37.5 km |
| CPI → velocity resolution, pulses | 80 ms → 0.21 m/s, 1600 | 40 ms → 0.42 m/s, 160 |
| Average power | 0.03 W | 20 W |
| Pulse width → duty cycle, peak power | 0.2 µs → 0.4 %, 7.5 W | 2.5 µs → 1 %, 2 kW |
| Blind zone c·τ/2 | 30 m | 375 m |
| TX / RX beam | 120°×30° / 2°×8° | 8°×14° / 2°×3.5° |

The Far-mode values follow the specification ("Table 3: RTX Radar Sensor Configuration Parameters"). In Near mode, the PRF and CPI were chosen so that the 72 m/s approach speed is unambiguous and one CPI fits in the 100 ms frame. All values are defined in `NEAR_MODE()` and `FAR_MODE()` in `scripts/landing_sim/sensors/radar.py`.

**LiDAR.** Each frame is a rolling scan over 0.1 s, so the firing origin moves with the aircraft. Each ray is intersected exactly with the airport geometry, which is parsed from `worlds/runway_world.sdf`. Returns are kept with a probability that depends on range, reflectivity and incidence angle. Range noise is σ = 2 cm + 1e−4·R. Intensity is reflectivity × cos(incidence), plus noise.

**Camera.** The images come from a procedural OpenCV rasteriser. They are **not** photorealistic and are not a Gazebo/GPU render.

---

## 4. Validation

`scripts/validate_sensor_models.py` checks the following against closed-form theory:
- the trajectory
- the radar equation
- Pd versus SNR, by Monte Carlo
- the false-alarm rate
- range resolution and aliasing
- measurement noise

Results go to `validation/`, as `validation_report.json` plus plots. The committed results show 14 of 14 checks passing.

There are also independent cross-checks in MATLAB, using the Phased Array System Toolbox (R2020a). No Radar Toolbox is needed. Run them from `matlab/`:

| Command | What it does |
|---|---|
| `crosscheck_radar_equation` | Compares the Python link budget with `radareqsnr`. Run `validate_sensor_models.py` first. |
| `crosscheck_radar_nonideal` | Non-ideal terms against MATLAB: rain (`radareqsnr`, ITU-R P.838-3), beam pattern (`phased.ULA`), multipath (`phased.TwoRayChannel`), clutter (`surfclutterrcs`), and SNR/CNR/SINR of every object in real dataset frames. Run `python3 scripts/export_radar_cases.py` first. |
| `pulsed_radar_rd` | **Pulse-Doppler signal-level simulation** (Near and Far): range-Doppler maps with clutter, receive beams and CFAR for every frame. It lives in [`experiments/pulsed_radar_rd/`](experiments/pulsed_radar_rd/README.md) (run it from `experiments/pulsed_radar_rd/matlab/`); its validation results are in `experiments/pulsed_radar_rd/results/`. |
| `signal_level_radar_check` | Earlier IQ-level FMCW simulation of the Near radar for selected frames (waveform → channel → target → receiver → range-Doppler FFT → 2D CA-CFAR), compared with the Python detections. |
| `signal_level_radar_check([], [100 300], 'SaveIQ', true)` | Also saves the complex IQ cube (5000 × 1600, about 61 MB per frame) to `dataset/radar_near_iq/`. |
| `view_collected_dataset` | Interactive dashboard showing the camera, LiDAR, both radars and ground truth. |

The logs and plots from these checks are committed in `validation/`.

---

## 5. Gazebo and ROS 2 (optional)

The Gazebo Classic world and the aircraft plugin fly the same scripted trajectory as the Python generator. `--nominal-flight` replays it exactly.

```bash
# Build the trajectory plugin (needs Gazebo Classic 11 dev packages)
cd plugins && mkdir -p build && cd build && cmake .. && make && cd ../..

# Launch the GUI. This sets GAZEBO_MODEL_PATH and GAZEBO_PLUGIN_PATH, and uses port 11351.
./run_gazebo.sh
```

`launch/runway_sim.launch.py` and `launch/ros_gz_bridge.yaml` target the newer Gazebo (`gz sim`) with `ros_gz_bridge`. The MATLAB `radar_lidar_subscriber` displays the bridged ROS 2 topics, and falls back to synthetic data if ROS 2 is not available.

---

## 6. Repository layout

```
scripts/   generate_sensor_dataset.py (command-line entry point of the generator),
           validate_sensor_models.py, export_dashboard_video.py, export_lidar_waveforms.py
scripts/landing_sim/   the simulation package used by those scripts:
           flight.py     landing trajectory, scenario (wind, weather), flight disturbances
           scene.py      runway, targets, airport scenery (world.py parses the SDF)
           sensors/      Sensor base class + camera.py, lidar.py, radar.py
           dataset.py    on-disk dataset layout;  generator.py  the frame loop
matlab/    dataset viewer, radar cross-checks, ROS 2 subscriber, radar_config_params.m
worlds/    runway_world.sdf: the airport scene used by Gazebo AND by the Python generator
models/    aircraft model (SDF)
plugins/   Gazebo Classic plugin that flies the landing trajectory
launch/    ROS 2 launch and bridge config
docs/      sensor model equations (PDF and LaTeX), RADAR_PARAMETERS.md (every radar parameter vs Table 3)
experiments/pulsed_radar_rd/   signal-level pulse-Doppler radar: MATLAB code, run scripts, results,
           docs and 4 sample frames of the full dataset (README tells the whole story)
validation/  validation and MATLAB cross-check results
```

Note: the trajectory constants appear in two places, `plugins/aircraft_landing_plugin.cc` and `LandingProfile` in `scripts/landing_sim/flight.py`. If you change one, change the other.

To add a sensor, subclass `Sensor` (`scripts/landing_sim/sensors/base.py`): implement `capture()` (one frame → data, ground-truth fields, summary fields), `save()` and `calibration()`, then add an instance to the sensor list in `DatasetGenerator.build()`.
