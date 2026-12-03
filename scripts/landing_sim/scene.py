"""
What the sensors look at: the runway, the dataset targets and the static airport scenery parsed
from worlds/runway_world.sdf. A Scene is one sequence's world; randomize() changes it in place,
so two Scenes never share state.
"""

import functools
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import world

PAINTED_CLASSES = ("RunwayFeature", "TouchdownZone")   # paint only: no LiDAR box, no radar return
SWERLING_CASE = {"GroundVehicle": 3, "NAVAID": 3}      # dominant scatterer + small ones; others Swerling 1
SCATTERER_SPACING_M = 6.0                              # large targets get ~1 scatterer per 6 m (max 12)


@dataclass(frozen=True)
class Runway:
    """Runway 09R: asphalt from the threshold (X = 0) to the far end, surface height z."""
    x0: float = 0.0
    x1: float = 3200.0
    half_width: float = 30.0
    z: float = 0.03

    def is_asphalt(self, x, y):
        """Works on scalars and numpy arrays."""
        return (x >= self.x0) & (x <= self.x1) & (np.abs(y) <= self.half_width)

    def surface_at(self, x, y):
        return "asphalt" if (self.x0 <= x <= self.x1 and abs(y) <= self.half_width) else "grass"


RUNWAY = Runway()


@dataclass
class SceneObject:
    """A dataset target (id 1..99) or a radar-visible scenery model (id >= 100).
    size = [length X, width Y, height Z]; rcs_dbsm is the aspect-averaged mean RCS. Objects with
    rcs_front_dbsm / rcs_side_dbsm use an aspect-dependent mean instead (heading_deg = direction of
    the object's +X body axis)."""
    id: int
    name: str
    pos: np.ndarray
    size: np.ndarray
    vel: np.ndarray
    rcs_dbsm: float
    cls: str
    heading_deg: Optional[float] = None
    rcs_front_dbsm: Optional[float] = None
    rcs_side_dbsm: Optional[float] = None
    size0: np.ndarray = field(init=False, repr=False)            # size before any randomisation
    _scatterers: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        for k in ("pos", "size", "vel"):
            setattr(self, k, np.array(getattr(self, k), dtype=np.float64))
        self.size0 = self.size.copy()

    @property
    def painted(self):
        return self.cls in PAINTED_CLASSES

    @property
    def swerling_case(self):
        return SWERLING_CASE.get(self.cls, 1)

    @property
    def aspect_dependent(self):
        return self.rcs_side_dbsm is not None

    def position_at(self, t):
        return self.pos + self.vel * t

    def scatterer_offsets(self):
        """Fixed body-frame scatterer offsets: large objects get several independent scatterers."""
        if self._scatterers is None:
            k = int(np.clip(round(float(np.max(self.size)) / SCATTERER_SPACING_M), 1, 12))
            srng = np.random.default_rng(1000 + self.id)
            self._scatterers = (np.zeros((1, 3)) if k == 1
                                else srng.uniform(-0.5, 0.5, (k, 3)) * self.size)
        return self._scatterers

    def reset_scatterers(self):
        self._scatterers = None

    def to_dict(self):
        d = dict(id=self.id, name=self.name, pos=self.pos.tolist(), size=self.size.tolist(),
                 vel=self.vel.tolist(), rcs_dbsm=self.rcs_dbsm, cls=self.cls)
        for k in ("heading_deg", "rcs_front_dbsm", "rcs_side_dbsm"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        return d


def default_targets():
    """A fresh copy of the dataset target list (ids 1..11)."""
    return [
        SceneObject(id=1, name="Cooperative Vehicle", pos=[600.0, 16.0, 1.05], size=[4.8, 2.1, 1.8],
                    vel=[12.0, 0.0, 0.0], rcs_dbsm=15.0, cls="GroundVehicle",
                    heading_deg=0.0, rcs_front_dbsm=10.0, rcs_side_dbsm=20.0),
        SceneObject(id=2, name="Runway FOD Debris", pos=[1100.0, 12.0, 0.35], size=[0.8, 0.8, 0.5],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=-5.0, cls="FOD"),
        SceneObject(id=3, name="Threshold 09R", pos=[0.0, 0.0, 0.05], size=[2.0, 60.0, 0.1],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=25.0, cls="RunwayFeature"),
        # Aiming-point blocks span X 400..445 and |Y| 8..16 -> centre X = 422.5, width 32 m
        SceneObject(id=4, name="Aiming Point 09R", pos=[422.5, 0.0, 0.05], size=[45.0, 32.0, 0.1],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=22.0, cls="TouchdownZone"),
        SceneObject(id=5, name="PAPI Lights", pos=[380.0, -42.0, 0.8], size=[2.0, 12.0, 0.8],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=10.0, cls="NAVAID"),
        SceneObject(id=6, name="ATC Control Tower", pos=[1850.0, 440.0, 32.0], size=[16.0, 16.0, 65.0],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=45.0, cls="Infrastructure"),
        SceneObject(id=7, name="Departing Airliner 09L", pos=[350.0, -380.0, 3.0], size=[24.0, 26.0, 6.0],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=38.0, cls="CommercialAircraft",
                    heading_deg=0.0, rcs_front_dbsm=15.0, rcs_side_dbsm=38.0),
        SceneObject(id=8, name="Highway Overpass Bridge", pos=[-1600.0, -120.0, 4.5], size=[18.0, 220.0, 6.0],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=35.0, cls="Infrastructure"),
        # Far field (beyond the runway end, near the extended centreline) so the 20 Nm far mode
        # is exercised. These exist only in this generator, not in the Gazebo world.
        SceneObject(id=9, name="Radio Mast", pos=[9000.0, 250.0, 60.0], size=[3.0, 3.0, 120.0],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=28.0, cls="Infrastructure"),
        SceneObject(id=10, name="Water Tower", pos=[17000.0, -700.0, 25.0], size=[12.0, 12.0, 50.0],
                    vel=[0.0, 0.0, 0.0], rcs_dbsm=33.0, cls="Infrastructure"),
        SceneObject(id=11, name="Crossing Traffic", pos=[31000.0, 1600.0, 350.0], size=[38.0, 36.0, 12.0],
                    vel=[0.0, -60.0, 0.0], rcs_dbsm=30.0, cls="Aircraft",
                    heading_deg=-90.0, rcs_front_dbsm=12.0, rcs_side_dbsm=30.0),
    ]


@functools.lru_cache(maxsize=None)
def _load_airport(path):
    """Parsed once per process: (flat parts, solid parts, {target id: (pose, parts)})."""
    scenery, target_models = world.load_world(path)
    flat = sorted([p for p in scenery if p.flat] + world.centerline_dashes(),
                  key=lambda p: p.c[2])                          # pavement first, paint on top
    solid = [p for p in scenery if not p.flat]
    return flat, solid, target_models


def _scenery_objects(solid_parts):
    """One radar object per solid scenery model: bounding box + size-based mean RCS."""
    objs = {}
    for p in solid_parts:
        objs.setdefault(p.model, []).append(p.verts)
    out = []
    for k, (name, vs) in enumerate(sorted(objs.items())):
        v = np.vstack(vs)
        lo, hi = v.min(axis=0), v.max(axis=0)
        size = np.maximum(hi - lo, 0.2)
        face = max(size[0] * size[2], size[1] * size[2], size[0] * size[1] * 0.1)
        out.append(SceneObject(id=100 + k, name=name, pos=(lo + hi) / 2.0, size=size, vel=np.zeros(3),
                               rcs_dbsm=float(np.clip(10.0 * math.log10(face) + 5.0, 0.0, 45.0)),
                               cls="Scenery"))
    return out


class Scene:
    """Targets + airport. world_sdf=None gives an empty airport (free space; used by the validator)."""

    def __init__(self, targets=None, world_sdf=world.WORLD_SDF, runway=RUNWAY):
        self.targets = default_targets() if targets is None else list(targets)
        self.runway = runway
        if world_sdf is None:
            self.flat_parts, self.solid_parts, self.target_models = [], [], {}
        else:
            self.flat_parts, self.solid_parts, self.target_models = _load_airport(world_sdf)
        self.scenery = _scenery_objects(self.solid_parts)
        self.scenery_id_by_model = {sc.name: sc.id for sc in self.scenery}   # shared by LiDAR labels

    def target(self, tid):
        return next(tg for tg in self.targets if tg.id == tid)

    def positions_at(self, t):
        """Target centre positions at time t (moving targets advance with their velocity)."""
        return [tg.position_at(t) for tg in self.targets]

    def radar_objects(self, tpos):
        """(object, position) for everything a radar can see: targets first, then scenery."""
        return list(zip(self.targets, tpos)) + [(sc, sc.pos) for sc in self.scenery]

    def randomize(self, rng):
        """Move / resize the targets that would differ between real landings."""
        v = self.target(1)                                         # airport vehicle on a service road
        side = rng.choice([-1.0, 1.0])
        v.pos[:2] = [rng.uniform(400.0, 1500.0), side * rng.uniform(14.0, 25.0)]
        v.vel[:] = [rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 15.0), 0.0, 0.0]
        v.heading_deg = 0.0 if v.vel[0] > 0 else 180.0
        f = self.target(2)                                         # FOD anywhere on the runway
        s = rng.uniform(0.25, 1.0)
        f.size[:] = np.array([0.8, 0.8, 0.5]) * s
        f.pos[:] = [rng.uniform(500.0, 2500.0), rng.uniform(-25.0, 25.0), self.runway.z + f.size[2] / 2]
        f.rcs_dbsm = float(-5.0 + 20.0 * math.log10(s) + rng.normal(0.0, 2.0))
        t = self.target(11)                                        # crossing traffic
        side = rng.choice([-1.0, 1.0])
        t.pos[:] = [rng.uniform(26000.0, 33000.0), side * rng.uniform(800.0, 2200.0), rng.uniform(250.0, 450.0)]
        t.vel[:] = [0.0, -side * rng.uniform(50.0, 80.0), 0.0]
        t.heading_deg = -90.0 * side
        for tg in self.targets:                                    # sizes may have changed
            tg.reset_scatterers()
