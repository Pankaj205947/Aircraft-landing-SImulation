"""
DatasetGenerator: scenario + trajectory + scene + a list of sensors -> synchronised frames.

Random streams (kept separate so a change in one does not reshuffle the others):
  [seed, 1] scenario   [seed, 2] target randomisation   [seed, 3] flight disturbance
  seed      sensor noise, shared by the sensors IN LIST ORDER (reordering sensors changes the data)
"""

import numpy as np

from .dataset import DatasetWriter
from .flight import DT, FlightDisturbance, LandingTrajectory, make_scenario
from .scene import Scene
from .sensors import Camera, FrameContext, Lidar, LidarConfig, Radar, RcsFluctuation
from .sensors.radar import Atmosphere


class DatasetGenerator:
    def __init__(self, scene, scenario, sensors, trajectory, disturbance, rng,
                 max_frames=0, hold_frames=20, dt=DT):
        self.scene, self.scenario, self.sensors = scene, scenario, sensors
        self.trajectory, self.disturbance, self.rng = trajectory, disturbance, rng
        self.max_frames, self.hold_frames, self.dt = max_frames, hold_frames, dt

    @classmethod
    def build(cls, seed=42, nominal=False, max_frames=0, hold_frames=20, lidar_az=1024,
              overlay=False, camera_effects=True, motion_loss=True, rain_rate=None, visibility_km=None):
        """The standard four-sensor setup (camera, LiDAR, Near and Far radar)."""
        scenario = make_scenario(np.random.default_rng([seed, 1]), nominal)
        scene = Scene()
        if not nominal:
            scene.randomize(np.random.default_rng([seed, 2]))
        if rain_rate is not None:
            scenario.rain_rate_mmh = rain_rate
        if visibility_km is not None:
            scenario.visibility_km = visibility_km
        disturbance = FlightDisturbance(np.random.default_rng([seed, 3]), scenario)
        rng = np.random.default_rng(seed)
        fluct = RcsFluctuation(rng)                   # shared by both radar modes
        atmosphere = Atmosphere(scenario.rain_rate_mmh)
        trajectory = LandingTrajectory(scenario.ground_speed_mps, scenario.glide_deg)
        sensors = [
            Camera(effects=camera_effects, overlay=overlay, visibility_km=scenario.visibility_km,
                   wheel_z=trajectory.profile.wheel_z),
            Lidar(config=LidarConfig(az_samples=lidar_az)),
            Radar.near(fluct, atmosphere=atmosphere, motion_loss=motion_loss),
            Radar.far(fluct, atmosphere=atmosphere, motion_loss=motion_loss),
        ]
        return cls(scene, scenario, sensors, trajectory, disturbance, rng, max_frames, hold_frames)

    def frames(self):
        """Yields (frame_idx, state, target positions, [measurement per sensor]) until the
        frame limit, or until hold_frames frames after the aircraft has stopped."""
        frame_idx, hold = 0, 0
        while True:
            if self.max_frames and frame_idx >= self.max_frames:
                return
            st = self.disturbance.apply(self.trajectory.step(self.dt))
            frame_idx += 1
            tpos = self.scene.positions_at(st.t)
            ctx = FrameContext(frame_idx, st, self.scene, tpos, self.rng)
            yield frame_idx, st, tpos, [s.capture(ctx) for s in self.sensors]
            if self.trajectory.phase == 4:
                hold += 1
                if hold >= self.hold_frames:
                    return

    def run(self, out_dir, log=print):
        sc = self.scenario
        log("=" * 66)
        log("  AUTONOMOUS AIRCRAFT MULTI-MODAL DATASET GENERATION")
        log(f"  Target Frames: {self.max_frames if self.max_frames > 0 else 'Full Landing & Stop'}")
        log(f"  Output Directory: {out_dir}")
        log(f"  Scenario: {'NOMINAL (Gazebo replay)' if sc.nominal else 'randomised'} | "
            f"wind {sc.wind_speed_mps:.1f} m/s from {sc.wind_from_deg:.0f} deg, "
            f"GS {sc.ground_speed_mps:.1f} m/s, glide {sc.glide_deg:.2f} deg, "
            f"turb {sc.turbulence}, rain {sc.rain_rate_mmh:.1f} mm/h, vis {sc.visibility_km:.0f} km")
        log(f"  Sensors: {', '.join(s.label for s in self.sensors)}")
        log("=" * 66)

        writer = DatasetWriter(out_dir, self.sensors)
        writer.write_calibration(sc)
        log("[SUCCESS] Exported calibration_metadata.mat")
        for s in self.sensors:
            line = s.describe(sc)
            if line:
                log(line)

        log("[INFO] Generating synchronized multi-modal sensor frames...")
        summaries, n = [], 0
        for n, st, tpos, ms in self.frames():
            writer.write_frame(n, st, self.scene, tpos, ms)
            row = {"frame": n, "time_s": round(st.t, 2), "phase": st.phase_str,
                   "x_m": round(float(st.pos[0]), 1), "z_m": round(float(st.pos[2]), 2),
                   "vx_mps": round(float(st.vel[0]), 2), "vz_mps": round(float(st.vel[2]), 2)}
            for m in ms:
                row.update(m.summary)
            summaries.append(row)
            if n % 50 == 0 or n == self.max_frames:
                counts = ", ".join(f"{k}={v}" for k, v in row.items() if k.endswith(("_points", "_dets")))
                log(f"  -> Frame {n:04d}: X={st.pos[0]:7.1f} m, Z={st.pos[2]:6.2f} m, "
                    f"Vx={st.vel[0]:5.1f} m/s, {counts} [{st.phase_str}]")

        writer.write_summary(n, self.dt, sc, self.scene, summaries)
        log(f"\n[DONE] {n} synchronized multi-modal frames saved to {out_dir}")
        return n
