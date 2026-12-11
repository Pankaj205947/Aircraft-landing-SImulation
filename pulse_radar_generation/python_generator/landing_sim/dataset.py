"""
On-disk dataset layout:
  <out>/<sensor.name>/...            one sub-directory per sensor (written by the sensor)
  <out>/ground_truth/gt_NNNN.mat     aircraft + target state, merged with each sensor's GT fields
  <out>/calibration_metadata.mat     conventions + each sensor's calibration + scenario
  <out>/dataset_summary.json
"""

import json
import os

import numpy as np
import scipy.io as sio

from .scene import Runway

CONVENTIONS = {"Frame": "X forward, Y left, Z up", "Pitch": "+pitch = nose down (Gazebo)",
               "SensorTilt_deg": 3.0, "T_body": "sensor-to-body 4x4", "RangeRate": "negative = closing",
               "RadarTime": "radar detections describe the frame timestamp = centre of the CPI",
               "GroundZ_m": Runway().z,
               "RunwayAsphalt_m": np.array([Runway().x0, Runway().x1, Runway().half_width])}  # x0, x1, half width


class DatasetWriter:
    def __init__(self, out_dir, sensors):
        self.out = out_dir
        self.sensors = sensors
        self.gt_dir = os.path.join(out_dir, "ground_truth")
        for d in [s.output_dir(out_dir) for s in sensors] + [self.gt_dir]:
            os.makedirs(d, exist_ok=True)

    def write_calibration(self, scenario):
        meta = {"Conventions": CONVENTIONS}
        for s in self.sensors:
            meta.update(s.calibration())
        meta["Scenario"] = {k: (np.array(v) if isinstance(v, list) else v) for k, v in scenario.to_dict().items()}
        sio.savemat(os.path.join(self.out, "calibration_metadata.mat"), meta)

    def write_frame(self, frame_idx, state, scene, target_pos, measurements):
        for s, m in zip(self.sensors, measurements):
            s.save(m, self.out, frame_idx)
        gt = {"frame_idx": frame_idx, "timestamp": state.t, "phase": state.phase_str,
              "aircraft_pos": state.pos, "aircraft_vel": state.vel, "aircraft_rpy": state.rpy,
              "target_ids": np.array([tg.id for tg in scene.targets]), "target_pos": np.array(target_pos)}
        for m in measurements:
            gt.update(m.ground_truth)
        sio.savemat(os.path.join(self.gt_dir, f"gt_{frame_idx:04d}.mat"), gt)

    def write_summary(self, n_frames, dt, scenario, scene, frame_summaries):
        info = {"dataset_name": "Autonomous Aircraft Landing Multi-Modal Benchmark",
                "total_frames": n_frames, "frequency_hz": 1.0 / dt, "duration_s": round(n_frames * dt, 2),
                "sensors": [s.label for s in self.sensors]}
        for s in self.sensors:
            info.update(s.dataset_info())
        info.update({"scenario": scenario.to_dict(),
                     "radar_scenery_ids": {int(sc.id): sc.name for sc in scene.scenery},
                     "targets": [tg.to_dict() for tg in scene.targets],
                     "sample_frames": frame_summaries[::50]})
        with open(os.path.join(self.out, "dataset_summary.json"), "w") as f:
            json.dump(info, f, indent=2)
