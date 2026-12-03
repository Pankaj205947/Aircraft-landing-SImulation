"""
32-channel scanning LiDAR: ray-cast with reflectivity, incidence, dropouts and scan motion.
"""

import os
from dataclasses import dataclass, field

import numpy as np
import scipy.io as sio

from ..flight import DT
from ..geometry import Mount
from .base import Measurement, Sensor


def _default_reflectivity():
    return {"grass": 0.25, "asphalt": 0.10, "paint": 0.75,                    # 905 nm, diffuse
            "GroundVehicle": 0.50, "FOD": 0.30, "NAVAID": 0.60, "Infrastructure": 0.35,
            "CommercialAircraft": 0.70, "Aircraft": 0.70}


@dataclass(frozen=True)
class LidarConfig:
    channels: int = 32
    el_deg: tuple = (-25.0, 10.0)
    az_deg: tuple = (-60.0, 60.0)
    az_samples: int = 1024                       # samples per channel
    max_range: float = 250.0                     # rated range at max_range_reflectivity
    max_range_reflectivity: float = 0.8
    min_range: float = 1.0
    range_sigma: float = 0.02                    # m, plus range_sigma_per_m * range
    range_sigma_per_m: float = 1e-4
    dropout: float = 0.005                       # random missing returns
    scan_duration_s: float = DT
    reflectivity: dict = field(default_factory=_default_reflectivity)

    def ray_angles(self):
        """(azimuth, elevation) of the scan grid in radians."""
        return (np.deg2rad(np.linspace(*self.az_deg, self.az_samples)),
                np.deg2rad(np.linspace(*self.el_deg, self.channels)))

    def firing_offsets(self, az_samples=None):
        """Firing time of each azimuth column relative to the frame timestamp (negative)."""
        n = self.az_samples if az_samples is None else az_samples
        return -self.scan_duration_s + (np.arange(n) + 0.5) / n * self.scan_duration_s


class Lidar(Sensor):
    name = "lidar"
    label = "LiDAR_32Layer"

    def __init__(self, mount=None, config=LidarConfig()):
        super().__init__(mount or Mount((12.2, 0.0, 0.0)))
        self.config = config

    def ground_reflectivity(self, scene, hx, hy):
        """Diffuse reflectivity at 905 nm of the ground at world (x, y): grass, unless covered by a
        pavement / paint part of the airport (later = higher parts win)."""
        refl = np.full(hx.shape, self.config.reflectivity["grass"])
        for p in scene.flat_parts:
            near = (np.abs(hx - p.c[0]) <= p.radius) & (np.abs(hy - p.c[1]) <= p.radius)
            if not near.any():
                continue
            idx = np.flatnonzero(near)
            dx, dy = hx[idx] - p.c[0], hy[idx] - p.c[1]
            lx = dx * p.R[0, 0] + dy * p.R[1, 0]
            ly = dx * p.R[0, 1] + dy * p.R[1, 1]
            inside = (np.abs(lx) <= p.half[0]) & (np.abs(ly) <= p.half[1])
            refl[idx[inside]] = p.reflectivity
        return refl

    def scan(self, scene, o, R_ws, tpos, rng, ac_vel):
        """
        Each azimuth column fires at its own time inside the frame (scan from -DT to 0, left to
        right), from where the aircraft actually is at that time, against targets where they are at
        that time. Points are NOT de-skewed: they are expressed in the sensor frame at the frame
        timestamp, like raw sensor output.
        Detection probability falls off with reflectivity * cos(incidence) / R^2 (rated range is
        max_range at 80 % reflectivity). Intensity is calibrated reflectivity (0..1) + noise.
        Returns:
          pts:  (N, 4) float32 [X, Y, Z, Intensity] in sensor frame
          ring: (N,) int16 beam ring index (0 to 31)
          toff: (N,) float32 firing time relative to the frame timestamp [s] (negative)
          label:(N,) int16 what the ray hit: 0 = ground / pavement / paint, 1..99 = target id,
                >= 100 = airport scenery model (same ids as the radar association)
        Every point comes from a real ray / surface intersection: there is no artificial fill.
        """
        c = self.config
        az_samples = c.az_samples
        az, el = c.ray_angles()
        AZ, EL = np.meshgrid(az, el)                                   # (channels, az)
        d_s = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1).reshape(-1, 3)
        d_w = d_s @ R_ws.T
        d_safe = np.where(np.abs(d_w) < 1e-12, 1e-12, d_w)
        ring_rays = np.repeat(np.arange(c.channels, dtype=np.int16), az_samples)
        toff = np.tile(c.firing_offsets(), c.channels)
        O = o + toff[:, None] * ac_vel                                  # per-ray origin (motion)

        n = len(d_w)
        t_best = np.full(n, np.inf)
        refl = np.zeros(n)
        cos_inc = np.zeros(n)
        label = np.zeros(n, dtype=np.int16)

        dz = d_w[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_g = (scene.runway.z - O[:, 2]) / dz
        ok = (dz < -1e-9) & (t_g > 0)
        t_best[ok] = t_g[ok]
        cos_inc[ok] = -dz[ok]
        hit_g = O[ok] + d_w[ok] * t_g[ok, None]
        refl[ok] = self.ground_reflectivity(scene, hit_g[:, 0], hit_g[:, 1])

        for tg, pos in zip(scene.targets, tpos):
            if tg.painted:
                continue
            p = pos + toff[:, None] * tg.vel                            # target moves during the scan
            t1, t2 = (p - tg.size / 2 - O) / d_safe, (p + tg.size / 2 - O) / d_safe
            tmin = np.minimum(t1, t2)
            tn = tmin.max(axis=1)
            tf = np.maximum(t1, t2).min(axis=1)
            hit = (tn <= tf) & (tn > 0) & (tn < t_best)
            if not hit.any():
                continue
            t_best[hit] = tn[hit]
            face_axis = tmin[hit].argmax(axis=1)                        # slab entered last = hit face
            cos_inc[hit] = np.abs(d_w[hit, face_axis])
            refl[hit] = c.reflectivity.get(tg.cls, 0.3)
            label[hit] = tg.id

        for p in scene.solid_parts:                                     # airport buildings / aircraft / lights
            if np.linalg.norm(p.c - o) - p.radius > c.max_range:
                continue
            Ol = (O - p.c) @ p.R                                        # rays in the part's own frame
            dl = d_w @ p.R
            dl = np.where(np.abs(dl) < 1e-12, 1e-12, dl)
            t1, t2 = (-p.half - Ol) / dl, (p.half - Ol) / dl
            tmin = np.minimum(t1, t2)
            tn = tmin.max(axis=1)
            tf = np.maximum(t1, t2).min(axis=1)
            hit = (tn <= tf) & (tn > 0) & (tn < t_best)
            if not hit.any():
                continue
            t_best[hit] = tn[hit]
            cos_inc[hit] = np.abs(dl[hit, tmin[hit].argmax(axis=1)])
            refl[hit] = p.reflectivity
            label[hit] = scene.scenery_id_by_model.get(p.model, 0)

        valid = np.isfinite(t_best) & (t_best >= c.min_range) & (t_best <= c.max_range)
        # probability of a return: link budget ~ refl * cos / R^2 -> range limit for this surface
        r_lim = c.max_range * np.sqrt(np.clip(refl * cos_inc, 1e-6, None) / c.max_range_reflectivity)
        with np.errstate(over="ignore"):
            p_det = (1.0 - c.dropout) / (1.0 + np.exp((t_best - r_lim) / (0.05 * r_lim + 1.0)))
        valid &= rng.random(n) < np.where(valid, p_det, 0.0)

        if not valid.any():
            return (np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int16),
                    np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int16))
        t = t_best[valid]
        t = t + rng.normal(0.0, c.range_sigma + c.range_sigma_per_m * t)
        hit_w = O[valid] + d_w[valid] * t[:, None]
        pts_s = (hit_w - o) @ R_ws                                      # frame-time sensor pose
        inten = refl[valid] * cos_inc[valid] * (1.0 + rng.normal(0.0, 0.05, len(t)))
        inten = np.clip(inten + rng.normal(0.0, 0.01 + 0.03 * t / c.max_range), 0.0, 1.0)
        return (np.column_stack([pts_s, inten]).astype(np.float32), ring_rays[valid],
                toff[valid].astype(np.float32), label[valid])

    # ------------------------------------------------------------------ Sensor interface
    def capture(self, ctx):
        o, R = self.pose(ctx.state)
        pts, ring, toff, lab = self.scan(ctx.scene, o, R, ctx.target_pos, ctx.rng, ctx.state.vel)
        return Measurement(data={"points": pts, "ring": ring, "time_offset": toff, "label": lab},
                           summary={"lidar_points": int(len(pts))})

    def save(self, m, out_dir, frame_idx):
        sio.savemat(os.path.join(self.output_dir(out_dir), f"lidar_{frame_idx:04d}.mat"), m.data,
                    do_compression=True)

    def calibration(self):
        c = self.config
        return {"LiDAR": {"Channels": c.channels, "SamplesPerChannel": c.az_samples,
                          "MaxRange_m": c.max_range, "AzimuthFOV_deg": np.array(c.az_deg),
                          "ElevationFOV_deg": np.array(c.el_deg), "RangeSigma_m": c.range_sigma,
                          "RangeSigmaPerMetre": c.range_sigma_per_m, "DropoutProb": c.dropout,
                          "MaxRangeReflectivity": c.max_range_reflectivity, "ScanDuration_s": c.scan_duration_s,
                          "Intensity": "calibrated reflectivity x cos(incidence), 0..1",
                          "MotionCompensated": "no (time_offset per point is relative to the frame timestamp)",
                          "PointSource": "ray-cast only (ground plane, target boxes, SDF scenery); no artificial fill points",
                          "Label": "0 = ground/pavement/paint, 1-99 = target id, >=100 = scenery (see dataset_summary radar_scenery_ids)",
                          "T_body": self.mount.T_body}}

    def dataset_info(self):
        return {"lidar_point_source": "ray-cast only, no artificial fill points; per-point 'label' in each lidar_*.mat"}
