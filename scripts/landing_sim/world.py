#!/usr/bin/env python3
"""
Static airport scene loaded from worlds/runway_world.sdf, so the dataset camera / LiDAR / radar
see the same airport as Gazebo.

Every <visual> of type box, cylinder or sphere becomes a convex Part (cylinders and spheres as
prisms). Thin horizontal boxes (< FLAT_H tall) are ground paint / pavement ("flat" parts); the
rest are solids. Models that correspond to dataset targets are kept separately in model-local
coordinates so a target can be drawn with its detailed Gazebo appearance at its (possibly
randomised) position.
"""

import math
import os
import xml.etree.ElementTree as ET

import numpy as np

WORLD_SDF = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "..", "..", "worlds", "runway_world.sdf"))
# terrain = ground plane (drawn procedurally), sensor_aircraft = ourselves,
# runway_centerline_09r is a solid strip in Gazebo; the dataset draws ICAO dashes instead.
SKIP_MODELS = {"terrain", "sensor_aircraft", "runway_centerline_09r"}
# SDF model -> dataset target id (drawn as that target, not as scenery)
TARGET_MODELS = {"cooperative_ground_vehicle": 1, "runway_debris": 2, "papi_lights_09r": 5,
                 "atc_control_tower": 6, "departing_airliner_09l": 7, "highway_overpass_bridge": 8,
                 "threshold_green_lights": 3}
FLAT_H = 0.1
N_SIDES = 12

_BOX_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
_BOX_FACES = [([4, 5, 7, 6], (1, 0, 0)), ([0, 2, 3, 1], (-1, 0, 0)),
              ([2, 6, 7, 3], (0, 1, 0)), ([0, 1, 5, 4], (0, -1, 0)),
              ([1, 3, 7, 5], (0, 0, 1)), ([0, 4, 6, 2], (0, 0, -1))]


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @
            np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @
            np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _pose(el):
    T = np.eye(4)
    if el is not None and el.text and el.text.strip():
        v = [float(s) for s in el.text.split()]
        T[:3, :3] = rpy_matrix(*v[3:6])
        T[:3, 3] = v[:3]
    return T


def _color(mat):
    """BGR 0..255 and emissive flag from an SDF <material>."""
    rgb, emissive = np.array([0.6, 0.6, 0.6]), False
    if mat is not None:
        for tag in ("diffuse", "ambient"):
            e = mat.find(tag)
            if e is not None:
                rgb = np.array([float(s) for s in e.text.split()[:3]])
                break
        e = mat.find("emissive")
        if e is not None and sum(float(s) for s in e.text.split()[:3]) > 0.5:
            emissive = True
    return np.clip(rgb[::-1] * 255.0, 0, 255), emissive


def _prism(r, h):
    a = np.linspace(0.0, 2 * math.pi, N_SIDES, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    verts = np.vstack([np.column_stack([ring, np.full(N_SIDES, -h)]),
                       np.column_stack([ring, np.full(N_SIDES, h)])])
    faces = []
    for i in range(N_SIDES):
        j = (i + 1) % N_SIDES
        m = (a[i] + math.pi / N_SIDES)
        faces.append(([i, j, N_SIDES + j, N_SIDES + i], (math.cos(m), math.sin(m), 0.0)))
    faces.append((list(range(N_SIDES, 2 * N_SIDES)), (0.0, 0.0, 1.0)))
    faces.append((list(range(N_SIDES - 1, -1, -1)), (0.0, 0.0, -1.0)))
    return verts, faces


class Part:
    """Convex primitive with geometry in its own frame and a 4x4 pose."""

    def __init__(self, model, name, local_verts, local_faces, half, T, color, emissive):
        self.model, self.name = model, name
        self.lv, self.lf = local_verts, local_faces
        self.half = np.asarray(half, dtype=float)          # OBB half extents (for ray casting)
        self.color, self.emissive = color, emissive
        self.set_pose(T)

    def set_pose(self, T):
        self.T = T
        R, t = T[:3, :3], T[:3, 3]
        self.R, self.c = R, t
        self.verts = self.lv @ R.T + t
        self.faces = [(idx, R @ np.array(n, dtype=float)) for idx, n in self.lf]
        self.radius = float(np.linalg.norm(self.half))
        self.flat = (2 * self.half[2] < FLAT_H) and abs(R[2, 2]) > 0.99
        self.top = self.verts[[1, 3, 7, 5]] if len(self.lv) == 8 else None

    def moved(self, T_extra, scale=1.0):
        p = Part(self.model, self.name, self.lv * scale, self.lf, self.half * scale,
                 T_extra @ self.T, self.color, self.emissive)
        return p

    @property
    def reflectivity(self):
        """Rough 905 nm diffuse reflectivity from the visual brightness."""
        return float(0.05 + 0.7 * self.color.mean() / 255.0)


def _make_part(model, name, geom, T, color, emissive):
    box, cyl, sph = geom.find("box"), geom.find("cylinder"), geom.find("sphere")
    if box is not None:
        half = np.array([float(s) for s in box.find("size").text.split()]) / 2.0
        return Part(model, name, _BOX_SIGNS * half, _BOX_FACES, half, T, color, emissive)
    if cyl is not None:
        r, h = float(cyl.find("radius").text), float(cyl.find("length").text) / 2.0
        v, f = _prism(r, h)
        return Part(model, name, v, f, [r, r, h], T, color, emissive)
    if sph is not None:
        r = float(sph.find("radius").text)
        v, f = _prism(r, 0.8 * r)
        return Part(model, name, v, f, [r, r, 0.8 * r], T, color, emissive)
    return None


def load_world(path=WORLD_SDF):
    """Returns (scenery parts, {target_id: (model pose 4x4, [parts])})."""
    scenery, target_parts = [], {}
    world = ET.parse(path).getroot().find("world")
    for m in world.findall("model"):
        mname = m.get("name")
        if mname in SKIP_MODELS:
            continue
        Tm = _pose(m.find("pose"))
        parts = []
        for link in m.findall("link"):
            Tl = Tm @ _pose(link.find("pose"))
            for v in link.findall("visual"):
                g = v.find("geometry")
                if g is None:
                    continue
                color, emissive = _color(v.find("material"))
                p = _make_part(mname, v.get("name"), g, Tl @ _pose(v.find("pose")), color, emissive)
                if p is not None:
                    parts.append(p)
        if mname in TARGET_MODELS:
            target_parts[TARGET_MODELS[mname]] = (Tm, parts)
        else:
            scenery.extend(parts)
    return scenery, target_parts


def centerline_dashes(x0=100.0, x1=3100.0, dash=30.0, gap=20.0, width=0.9, z=0.045):
    """ICAO runway centreline: 30 m stripes, 20 m gaps."""
    out, x = [], x0
    white = np.array([250.0, 250.0, 250.0])
    half = np.array([dash / 2.0, width / 2.0, 0.004])
    while x + dash <= x1:
        T = np.eye(4)
        T[:3, 3] = [x + dash / 2.0, 0.0, z]
        out.append(Part("centerline_dashes", f"cl_{int(x)}", _BOX_SIGNS * half, _BOX_FACES, half, T, white, False))
        x += dash + gap
    return out
