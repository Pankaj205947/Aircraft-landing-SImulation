# Code walkthrough

This guide is a reading order for the dataset generator. Start with how one frame is produced, then read each model in the order it runs. For how to install and run the code, see the [README](../README.md). The equations behind each sensor model are in [radar.pdf](radar.pdf).

## The big picture

```
generate_sensor_dataset.py  →  DatasetGenerator  →  every 0.1 s:
                                  move aircraft → each of the 4 sensors captures → write files
```

```
scripts/
├── generate_sensor_dataset.py   1. entry point (command line only)
└── landing_sim/
    ├── generator.py             2. frame loop: wires everything together
    ├── flight.py                3. where the aircraft is
    ├── geometry.py                 frames, rotations, sensor mounting
    ├── world.py, scene.py       4. what is around it (SDF world, targets)
    ├── sensors/base.py          5. the common Sensor interface
    ├── sensors/radar.py         6. radar model (largest file)
    ├── sensors/lidar.py         7. LiDAR model
    ├── sensors/camera.py        8. camera rasteriser
    └── dataset.py               9. file layout on disk
```

**Conventions** (REP-103, same as Gazebo):
- X points forward, Y left and Z up.
- R = Rz(yaw)·Ry(pitch)·Rx(roll), and **positive pitch is nose down**.
- The sensors are mounted 3° nose-down.
- The radar range rate is negative when a target is closing.

## Reading order

### 1. [`generate_sensor_dataset.py`](../scripts/generate_sensor_dataset.py)
This file parses the command-line options, calls `DatasetGenerator.build(...)` and then `.run()`. It contains no physics.

### 2. [`landing_sim/generator.py`](../scripts/landing_sim/generator.py): read this first
It is about 100 lines and shows the whole structure.

`DatasetGenerator.build()` creates the scenario, the scene, the trajectory, the flight disturbance, and the four sensors: `Camera`, `Lidar`, `Radar.near` and `Radar.far`.

`frames()` is the main loop. On each step it:
1. advances the trajectory and applies wind and turbulence
2. computes the target positions at the current time
3. calls `capture()` on every sensor

**Random streams.** The scenario, the targets, the flight disturbance and the sensor noise each have their own seed. That is why the same `--seed` always gives the same dataset. The sensor-noise stream is shared by the sensors in list order, so reordering the sensors changes the data.

### 3. [`landing_sim/flight.py`](../scripts/landing_sim/flight.py): the aircraft
- `LandingTrajectory.step()` moves the aircraft through four phases: glideslope approach, flare, rollout and stop.
  - It mirrors `plugins/aircraft_landing_plugin.cc` step for step, so the Python data matches the Gazebo simulation.
  - If you change a trajectory constant here, change the C++ plugin to match.
- `Scenario.random()` draws the wind, ground speed, glide angle, turbulence level, rain and visibility.
- `FlightDisturbance.apply()` adds turbulence and localizer and glideslope tracking errors on top of the nominal path.
- With `--nominal-flight`, none of these random parts are applied, so the run is an exact Gazebo replay.

### 4. [`landing_sim/world.py`](../scripts/landing_sim/world.py) and [`scene.py`](../scripts/landing_sim/scene.py): the environment
- `world.load_world()` parses `worlds/runway_world.sdf`. Every box, cylinder and sphere becomes a convex `Part`.
  - The Gazebo world is the single source of geometry: the camera, the LiDAR and the radar all see the same buildings.
  - `TARGET_MODELS` maps SDF model names to target IDs, and `SKIP_MODELS` lists the models that are left out.
- `scene.Scene` holds the targets and the scenery:
  - The targets are the ground vehicle, the runway debris, the PAPI lights and others. Each has a class, a mean RCS and a Swerling case.
  - `Scene.randomize()` moves the targets for non-nominal runs.
  - Painted markings are flagged as `painted`. They are visible to the camera and LiDAR, but not to the radar.

### 5. [`landing_sim/sensors/base.py`](../scripts/landing_sim/sensors/base.py): the interface
Every sensor implements two methods:
- `capture(ctx)` returns a `Measurement` containing the data to save, the ground-truth entries and the summary entries.
- `save()` writes the measurement to disk.

**To add a sensor**, subclass `Sensor` and append an instance to the list in `DatasetGenerator.build()`.

### 6. [`landing_sim/sensors/radar.py`](../scripts/landing_sim/sensors/radar.py): the core of the project

| Where | What it does |
|---|---|
| `RadarConfig`, `NEAR_MODE()`, `FAR_MODE()` | Waveform parameters (f_c, B, PRF, CPI, power, beams, NF, losses). `__post_init__` derives ΔR, Δv, v_u, R_u, the gains, the CFAR threshold and the false-alarm rate. |
| `Atmosphere` | Clear-air and rain attenuation |
| `ConstantGammaClutter` | Ground clutter (constant-γ: asphalt −32 dB, grass −20 dB) |
| `TwoRayMultipath` | Ground-bounce interference |
| `RcsFluctuation` | Aspect-dependent mean RCS and Swerling 1/3 fluctuation |
| `Radar.beam_gain` | Gaussian TX beam, RX scan loss and straddle loss |
| `Radar.motion_loss` | Range and Doppler migration loss during the CPI |
| **`Radar.scan()`** | Produces the detection list (steps below) |
| `RangeDopplerMap` | A statistical 64×128 range-Doppler map built from the detections (Near mode only) |

`Radar.scan()` works in eight steps:
1. For each scatterer of each target, it checks the range and FOV limits.
2. It computes the SNR: radar equation × beam × atmosphere × multipath × RCS × motion loss.
3. It adds clutter to the noise: (N + C)/N.
4. It draws a complex sample and compares the CFAR-normalized power with the threshold. This is where the probability of detection comes from.
5. Scatterers in the same range, angle and Doppler cell are merged, keeping the strongest.
6. `measure()` adds measurement noise that scales with 1/√(2·SINR), aliases the range rate to ±v_u and estimates the RCS.
7. It adds Poisson false alarms, spread uniformly over the search volume.
8. It sorts the rows by range, giving `[det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db]`.

The true identity of each row (0 is a false alarm) goes only to the ground truth, as `radar_near_assoc` and `radar_far_assoc`.

Each physics term is its own class. To change one, for example to remove multipath, pass a different object, such as `NoMultipath` or `NoClutter`, when the `Radar` is built.

### 7. [`landing_sim/sensors/lidar.py`](../scripts/landing_sim/sensors/lidar.py)
`Lidar.scan()` works as follows:
1. **Rolling scan.** Each azimuth column fires at a different time within the 0.1 s frame, so the ray origin moves with the aircraft.
2. **Intersection.** Each ray is intersected with the ground, the targets and the scenery boxes using the slab method.
3. **Return probability.** It depends on range, reflectivity and incidence angle.
4. **Noise.** Range noise is σ = 2 cm + 1e−4·R. Intensity is reflectivity × cos(incidence), plus noise.
5. **Labels.** Each point gets a label: 0 is ground, 1–99 is a target and 100 or more is scenery.

### 8. [`landing_sim/sensors/camera.py`](../scripts/landing_sim/sensors/camera.py)
`Camera.capture()` builds each image in this order:
1. sky gradient and textured ground
2. scene polygons projected through the intrinsic matrix K
3. clipping at the near plane
4. Lambertian shading
5. haze, vignetting, blur and noise (`_apply_effects`)
6. 2D boxes with the visible fraction of each target

It is a procedural rasteriser, not a photorealistic render.

### 9. [`landing_sim/dataset.py`](../scripts/landing_sim/dataset.py)
`DatasetWriter` writes:
- each sensor's per-frame files
- `ground_truth/gt_NNNN.mat`, which merges every sensor's ground-truth entries
- `calibration_metadata.mat`
- `dataset_summary.json`

## After the generator

| File | Purpose |
|---|---|
| [`scripts/validate_sensor_models.py`](../scripts/validate_sensor_models.py) | Checks the trajectory, radar equation, Pd vs SNR, false-alarm rate, resolution, aliasing and noise against closed-form theory. Exits with code 1 if any check fails. |
| [`matlab/view_collected_dataset.m`](../matlab/view_collected_dataset.m) | Interactive dashboard for the generated dataset |
| [`matlab/signal_level_radar_check.m`](../matlab/signal_level_radar_check.m) | Independent IQ-level FMCW simulation of the Near radar (Phased Array System Toolbox), compared with the Python detections |
| [`matlab/crosscheck_radar_equation.m`](../matlab/crosscheck_radar_equation.m) | Compares the Python link budget with MATLAB `radareqsnr` |
| [`scripts/export_lidar_waveforms.py`](../scripts/export_lidar_waveforms.py) | Raw LiDAR receiver waveforms (APD/ADC) for selected frames |
| [`scripts/export_dashboard_video.py`](../scripts/export_dashboard_video.py) | 5-panel dashboard video of a dataset |
| [`plugins/aircraft_landing_plugin.cc`](../plugins/aircraft_landing_plugin.cc) | Gazebo Classic plugin flying the same trajectory (only needed for Gazebo) |

## Other folders

| Folder | Contents |
|---|---|
| [`worlds/`](../worlds) | `runway_world.sdf`, the airport scene. Both Gazebo and the Python generator read it, so editing it changes every sensor's output. |
| [`models/`](../models) | The aircraft model used by Gazebo |
| [`plugins/`](../plugins) | The Gazebo Classic trajectory plugin and its `CMakeLists.txt` |
| [`launch/`](../launch), `run_gazebo.sh` | Gazebo / ROS 2 launch files (optional) |
| [`matlab/`](../matlab) | The viewer, the radar cross-checks, and the ROS 2 subscriber `radar_lidar_subscriber.m`, which uses `radar_config_params.m` |
| [`docs/`](.) | This walkthrough, the sensor-model equations (`radar.pdf`, LaTeX source `sensor_model_equations.tex`), and an example IQ / LiDAR waveform figure |
| [`validation/`](../validation) | Committed results of the validation and the MATLAB cross-checks |

## Suggested first session (about 15 minutes)

1. Generate a short run and read the start-up printout. It shows the radar link budget, the motion loss and the scenario.
   ```bash
   python3 scripts/generate_sensor_dataset.py --out /tmp/demo --max-frames 20
   ```
2. Open `landing_sim/generator.py` and follow one frame through `frames()`.
3. Open `Radar.scan()` and follow one target from SNR to detection row.
4. Load `radar_near/radar_near_0010.mat` and `ground_truth/gt_0010.mat` side by side. Use `radar_near_assoc` to see which detections are real targets and which are false alarms.
5. Run `python3 scripts/validate_sensor_models.py`. It should report that 14 of 14 checks passed.
