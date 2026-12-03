"""
Forward HD RGB camera: procedural OpenCV polygon rasteriser of the Gazebo world geometry with an
analytic camera model (haze, vignetting, blur, noise). NOT photorealistic, NOT a Gazebo render.
Also produces amodal 2D boxes with a visible fraction, and 3D boxes, as ground truth.
"""

import functools
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .. import world
from ..flight import DEFAULT_VISIBILITY_KM
from ..geometry import Mount, to_sensor
from .base import Measurement, Sensor

IMAGE_SOURCE = ("procedural: OpenCV polygon rasteriser of the Gazebo world geometry with an analytic "
                "camera model (haze, vignetting, blur, noise). NOT photorealistic, NOT a Gazebo/GPU render.")
SCENERY_ID = 255                                   # occluder id in the label mask

TARGET_COLORS = {"GroundVehicle": (40, 190, 235), "FOD": (95, 105, 115), "NAVAID": (70, 70, 200),
                 "Infrastructure": (165, 165, 160), "CommercialAircraft": (232, 232, 228),
                 "Aircraft": (225, 225, 225)}   # BGR
SUN_DIR = np.array([-0.4, 0.3, 0.85]) / np.linalg.norm([-0.4, 0.3, 0.85])
PAPI_SETTINGS_DEG = {"b1": 2.5, "b2": 2.83, "b3": 3.17, "b4": 3.5}   # b4 = unit nearest the runway
GRASS_BGR = (np.array([62.0, 112.0, 92.0]), np.array([78.0, 118.0, 128.0]))   # green / dry patches
SKY_HORIZON_BGR = np.array([228.0, 212.0, 196.0])
SKY_ZENITH_BGR = np.array([196.0, 140.0, 84.0])
HAZE_BGR = np.array([205.0, 195.0, 185.0], dtype=np.float32)

# Box corner index = 4*(x>0) + 2*(y>0) + (z>0); faces listed as cyclic corner indices + outward normal
_BOX_SIGNS = world._BOX_SIGNS
_BOX_FACES = world._BOX_FACES
_TOP_FACE = _BOX_FACES[4]


def _tileable_noise(size, cells, seed):
    g = np.random.default_rng(seed).random((cells, cells)).astype(np.float32)
    big = cv2.resize(np.tile(g, (3, 3)), (3 * size, 3 * size), interpolation=cv2.INTER_CUBIC)
    n = big[size:2 * size, size:2 * size]
    return (n - n.min()) / (n.max() - n.min())


@functools.lru_cache(maxsize=None)
def _textures():
    """Fine: 512 px over 64 m (12.5 cm/px), coarse: 512 px over 2048 m (4 m/px)."""
    fine = 0.6 * _tileable_noise(512, 32, 11) + 0.4 * _tileable_noise(512, 128, 12)
    coarse = 0.7 * _tileable_noise(512, 16, 13) + 0.3 * _tileable_noise(512, 64, 14)
    return fine, coarse, 64.0 / 512, 2048.0 / 512


@dataclass(frozen=True)
class CameraConfig:
    width: int = 1920
    height: int = 1080
    hfov_deg: float = 70.0
    near_plane: float = 1.0


class Camera(Sensor):
    name = "camera"
    label = "Camera_1080p"

    def __init__(self, mount=None, config=CameraConfig(), effects=True, overlay=False,
                 visibility_km=DEFAULT_VISIBILITY_KM, wheel_z=3.03):
        super().__init__(mount or Mount((12.4, 0.0, 0.4)))
        c = self.config = config
        self.effects, self.overlay = effects, overlay
        self.visibility_km = visibility_km           # meteorological visibility for the haze
        self.wheel_z = wheel_z                       # for the HUD height above the runway
        self.W, self.H = c.width, c.height
        self.hfov_rad = math.radians(c.hfov_deg)
        self.fx = (self.W / 2.0) / math.tan(self.hfov_rad / 2.0)
        self.fy = self.fx
        self.cx, self.cy = self.W / 2.0, self.H / 2.0
        uu, vv = np.meshgrid(np.arange(self.W, dtype=np.float32), np.arange(self.H, dtype=np.float32))
        ray = np.stack([np.ones_like(uu), (self.cx - uu) / self.fx, (self.cy - vv) / self.fy])
        ray /= np.linalg.norm(ray, axis=0)                       # per-pixel unit rays, camera frame
        self._ray_c = ray
        self._vignette = (0.75 + 0.25 * ray[0] ** 4)[..., None]  # cos^4 falloff, softened

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    # ------------------------------------------------------------------ projection
    def _project(self, pc):
        u = self.cx - pc[:, 1] / pc[:, 0] * self.fx
        v = self.cy - pc[:, 2] / pc[:, 0] * self.fy
        return np.clip(np.stack([u, v], axis=1), -30000, 30000).round().astype(np.int32)

    def _clip_poly_near(self, pc):
        near = self.config.near_plane
        out = []
        n = len(pc)
        for i in range(n):
            a, b = pc[i], pc[(i + 1) % n]
            a_in, b_in = a[0] > near, b[0] > near
            if a_in:
                out.append(a)
            if a_in != b_in:
                k = (near - a[0]) / (b[0] - a[0])
                out.append(a + k * (b - a))
        return np.array(out)

    def _draw_polygon(self, img, world_pts, o, R, color):
        pc = self._clip_poly_near(to_sensor(np.array(world_pts), o, R))
        if len(pc) >= 3:
            cv2.fillPoly(img, [self._project(pc)], color)

    def _draw_polygon_aa(self, img, world_pts, o, R, color):
        pc = self._clip_poly_near(to_sensor(np.array(world_pts), o, R))
        if len(pc) >= 3:
            # 4-bit sub-pixel precision keeps thin far-away markings from flickering
            uv = np.clip(np.stack([self.cx - pc[:, 1] / pc[:, 0] * self.fx,
                                   self.cy - pc[:, 2] / pc[:, 0] * self.fy], 1), -30000, 30000)
            cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], tuple(float(c) for c in color),
                         lineType=cv2.LINE_AA, shift=4)

    # ------------------------------------------------------------------ scene appearance
    @staticmethod
    def target_parts(scene, tg, pos):
        """Parts that draw a target: its detailed Gazebo model if it has one (moved to the target's
        current position / heading / scale), otherwise a shaded box in the class colour."""
        if tg.id in scene.target_models:
            Tm, parts = scene.target_models[tg.id]
            yaw = math.radians(tg.heading_deg if tg.heading_deg is not None else 0.0)
            s = float(tg.size[2] / tg.size0[2])
            Rz = world.rpy_matrix(0.0, 0.0, yaw)
            out = []
            for p in parts:
                T = np.eye(4)
                T[:3, :3] = Rz @ p.R
                T[:3, 3] = pos + Rz @ (s * (p.c - Tm[:3, 3]))
                out.append(world.Part(p.model, p.name, p.lv * s, p.lf, p.half * s, T, p.color, p.emissive))
            return out
        half = tg.size / 2.0
        T = np.eye(4)
        T[:3, 3] = pos
        color = np.array(TARGET_COLORS.get(tg.cls, (150, 150, 150)), dtype=float)
        return [world.Part(tg.name, "box", _BOX_SIGNS * half, _BOX_FACES, half, T, color, False)]

    @staticmethod
    def _part_color(p, o):
        if p.model == "papi_lights_09r" and p.name in PAPI_SETTINGS_DEG:      # PAPI: red / white by angle
            d = p.c - o
            ang = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
            return np.array([250.0, 250.0, 255.0]) if ang > PAPI_SETTINGS_DEG[p.name] else np.array([40.0, 40.0, 245.0])
        return p.color

    @staticmethod
    def _visible_faces(p, o):
        if p.flat:
            return [(p.top, np.array([0.0, 0.0, 1.0]))] if o[2] > p.c[2] else []
        return [(p.verts[idx], n) for idx, n in p.faces if np.dot(p.verts[idx].mean(axis=0) - o, n) < 0]

    def _shade(self, p, n, o):
        base = self._part_color(p, o)
        if p.emissive or p.flat:
            return base
        return base * (0.45 + 0.55 * max(0.0, float(np.dot(n, SUN_DIR))))

    @staticmethod
    def _box_faces_all(tg, pos):
        corners = pos + _BOX_SIGNS * tg.size / 2.0
        if tg.painted:
            return [corners[_TOP_FACE[0]]]
        return [corners[idx] for idx, _ in _BOX_FACES]

    def _ground_and_sky(self, o, R, ground_z):
        """Per-pixel sky gradient and textured grass; returns image, ground depth (inf = sky) and the
        ground (x, y) of every pixel (for the texture pass after the paint is drawn)."""
        _, tex_coarse, _, coarse_m = _textures()
        rc = self._ray_c
        rw = [R[i, 0] * rc[0] + R[i, 1] * rc[1] + R[i, 2] * rc[2] for i in range(3)]
        ground = rw[2] < -1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(ground, (o[2] - ground_z) / -rw[2], np.inf).astype(np.float32)
            tg = np.where(ground, t, 0.0)
        gx = np.where(ground, o[0] + rw[0] * tg, 0.0).astype(np.float32)
        gy = np.where(ground, o[1] + rw[1] * tg, 0.0).astype(np.float32)
        el = np.clip(rw[2], 0.0, 1.0)[..., None]
        sky = SKY_HORIZON_BGR + (SKY_ZENITH_BGR - SKY_HORIZON_BGR) * np.clip(el / 0.5, 0, 1) ** 0.6
        coarse = cv2.remap(tex_coarse, np.mod(gx / coarse_m, 512), np.mod(gy / coarse_m, 512),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
        grass = GRASS_BGR[0] + (GRASS_BGR[1] - GRASS_BGR[0]) * np.clip(coarse * 1.6 - 0.5, 0, 1)
        img = np.where(ground[..., None], grass, sky).astype(np.float32)
        return img, t, gx, gy, ground

    @staticmethod
    def _texture_ground(img, t, gx, gy, ground):
        """Luminance texture on all ground pixels (grass, asphalt, paint), fading with distance so
        sub-pixel detail does not alias."""
        tex_fine, tex_coarse, fine_m, coarse_m = _textures()
        fine = cv2.remap(tex_fine, np.mod(gx / fine_m, 512), np.mod(gy / fine_m, 512),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        coarse = cv2.remap(tex_coarse, np.mod(gx / coarse_m, 512), np.mod(gy / coarse_m, 512),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        mod = 1.0 + 0.35 * (fine - 0.5) * np.exp(-t / 150.0) + 0.25 * (coarse - 0.5) * np.exp(-t / 3000.0)
        return np.clip(img * np.where(ground, mod, 1.0)[..., None], 0, 255).astype(np.uint8)

    def _apply_effects(self, img, depth, rng):
        """Koschmieder haze by distance, vignetting, optics blur, exposure jitter, shot + read noise."""
        beta = 3.912 / (self.visibility_km * 1000.0)
        trans = np.where(np.isfinite(depth), np.exp(-beta * depth), 1.0)[..., None]   # sky left as is
        out = img.astype(np.float32) * trans + HAZE_BGR * (1.0 - trans)
        out = cv2.GaussianBlur(out * self._vignette, (0, 0), 0.7)
        out *= rng.normal(1.0, 0.03)
        out += rng.standard_normal(out.shape, dtype=np.float32) * np.sqrt(0.5 * np.clip(out, 0, None) + 4.0)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------ Sensor interface
    def capture(self, ctx):
        st, scene, tpos = ctx.state, ctx.scene, ctx.target_pos
        targets = scene.targets
        o, R = self.pose(st)
        img, depth, gx, gy, ground = self._ground_and_sky(o, R, scene.runway.z)
        img = np.clip(img, 0, 255).astype(np.uint8)            # anti-aliased drawing needs 8-bit
        mask = np.zeros((self.H, self.W), dtype=np.uint8)
        solo = np.zeros_like(mask)

        # 1. ground layer: pavement and paint from the Gazebo world (+ ICAO centreline dashes)
        for p in scene.flat_parts:
            if o[2] > p.c[2]:
                self._draw_polygon_aa(img, p.top, o, R, p.color)
        tparts = {i: self.target_parts(scene, tg, tpos[i]) for i, tg in enumerate(targets)}
        for i, tg in enumerate(targets):                   # painted / flat targets (threshold, aiming point)
            if tg.painted:
                flat = [p for p in tparts[i] if p.flat] if tg.id in scene.target_models else []
                for p in flat:
                    self._draw_polygon_aa(img, p.top, o, R, self._part_color(p, o))
                self._draw_polygon(mask, self._box_faces_all(tg, tpos[i])[0], o, R, int(tg.id))
        img = self._texture_ground(img, depth, gx, gy, ground)

        # 2. solids (scenery + targets), painter's algorithm far -> near
        items = [(p, SCENERY_ID) for p in scene.solid_parts]
        for i, tg in enumerate(targets):
            if not tg.painted:
                items += [(p, int(tg.id)) for p in tparts[i]]
        items.sort(key=lambda it: -float(np.linalg.norm(it[0].c - o)))
        faces_of = {}
        for p, mid in items:
            d = float(np.linalg.norm(p.c - o))
            if d - p.radius > 40000.0:
                continue
            for fc, n in self._visible_faces(p, o):
                self._draw_polygon_aa(img, fc, o, R, self._shade(p, n, o))
                self._draw_polygon(mask, fc, o, R, mid)
                self._draw_polygon(depth, fc, o, R, d)
                if mid != SCENERY_ID:
                    faces_of.setdefault(mid, []).append(fc)
        visible_px = np.bincount(mask.ravel(), minlength=256)
        if self.effects:
            img = self._apply_effects(img, depth, ctx.rng)

        boxes_2d, boxes_3d = [], []
        for tg, pos in zip(targets, tpos):
            vis = int(visible_px[tg.id])
            if vis == 0:
                continue
            # amodal 2D box = projection of all (near-clipped) box faces, clipped to the image
            pcs = [self._clip_poly_near(to_sensor(fc, o, R)) for fc in self._box_faces_all(tg, pos)]
            pcs = [p for p in pcs if len(p)]
            if not pcs:
                continue
            pc = np.vstack(pcs)
            uu = self.cx - pc[:, 1] / pc[:, 0] * self.fx
            vv = self.cy - pc[:, 2] / pc[:, 0] * self.fy
            u1, u2 = max(0.0, uu.min()), min(self.W - 1.0, uu.max())
            v1, v2 = max(0.0, vv.min()), min(self.H - 1.0, vv.max())
            solo[:] = 0
            fl = faces_of.get(tg.id, []) or self._box_faces_all(tg, pos)[:1]
            for fc in fl:
                self._draw_polygon(solo, fc, o, R, 1)
            full = max(int(cv2.countNonZero(solo)), vis)
            vis_frac = vis / full
            dist = float(np.linalg.norm(pos - o))
            if self.overlay:
                col = (0, 140, 255) if tg.id == 1 else (0, 0, 255)
                cv2.rectangle(img, (int(u1), int(v1)), (int(u2), int(v2)), col, 2)
                cv2.putText(img, f"{tg.name} ({dist:.0f}m)", (int(u1), max(20, int(v1) - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            boxes_2d.append([tg.id, round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1), round(vis_frac, 3)])
            boxes_3d.append([tg.id, *pos, *tg.size])

        if self.overlay:
            self._draw_hud(img, st, ctx.index)
        return Measurement(
            data={"image": img},
            ground_truth={
                "boxes_3d": np.array(boxes_3d, dtype=np.float64) if boxes_3d else np.empty((0, 7)),
                # [id, u1, v1, u2, v2, visible_fraction] -- amodal box, visible_fraction = 1 - occlusion
                "boxes_2d": np.array(boxes_2d, dtype=np.float64) if boxes_2d else np.empty((0, 6)),
            })

    def _draw_hud(self, img, st, frame_idx):
        agl = st.pos[2] - self.wheel_z
        cv2.putText(img, f"HIL FLIGHT SIMULATOR - FRAME {frame_idx:04d}", (40, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(img, f"PHASE: {st.phase_str}", (40, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, f"AGL: {agl:.1f} m ({agl * 3.28084:.0f} ft) | X: {st.pos[0]:.1f} m", (40, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
        cv2.putText(img, f"GS: {st.vel[0]:.1f} m/s ({st.vel[0] * 1.94384:.0f} kts) | "
                         f"SINK: {st.vel[2]:.2f} m/s", (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)

    def save(self, m, out_dir, frame_idx):
        cv2.imwrite(os.path.join(self.output_dir(out_dir), f"frame_{frame_idx:04d}.png"), m.data["image"])

    def calibration(self):
        return {"Camera": {"K": self.K, "Resolution": np.array([self.H, self.W]),
                           "HFOV_deg": self.config.hfov_deg, "T_body": self.mount.T_body},
                "CameraEffects": {"Enabled": int(self.effects), "Visibility_km": self.visibility_km},
                "CameraImageSource": IMAGE_SOURCE}

    def dataset_info(self):
        return {"camera_image_source": IMAGE_SOURCE}
