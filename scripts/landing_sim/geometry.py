"""
Frames and rotations shared by every module.

Conventions (identical to AircraftLandingPlugin.cc / Gazebo, REP-103):
  World / body / sensor frames: X forward, Y left, Z up.
  Rotation = Rz(yaw) * Ry(pitch) * Rx(roll). +pitch = NOSE DOWN.
"""

import math
from dataclasses import dataclass, field

import numpy as np


def rot_rpy(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy_, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy_, -sy, 0], [sy, cy_, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sensor_pose(aircraft_pos, rpy, T_body):
    """World position and sensor->world rotation of a body-mounted sensor."""
    R_wb = rot_rpy(*rpy)
    origin = aircraft_pos + R_wb @ T_body[:3, 3]
    R_ws = R_wb @ T_body[:3, :3]
    return origin, R_ws


def to_sensor(pts_w, origin, R_ws):
    """World points (N,3) -> sensor frame (X fwd, Y left, Z up)."""
    return (np.atleast_2d(pts_w) - origin) @ R_ws


def pitched_down(pitch_rad):
    """Rotation of a sensor pitched down by pitch_rad about the body Y axis (+ = down)."""
    c, s = math.cos(pitch_rad), math.sin(pitch_rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


SENSOR_TILT_RAD = math.radians(3.0)          # all sensors are mounted 3 deg DOWN (+ = down)


@dataclass
class Mount:
    """Where a sensor sits on the airframe: body-frame position and a pitch-down tilt."""
    translation: tuple
    tilt_rad: float = SENSOR_TILT_RAD
    T_body: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.T_body = np.eye(4)
        self.T_body[:3, :3] = pitched_down(self.tilt_rad)
        self.T_body[:3, 3] = self.translation

    def pose(self, state):
        """(world origin, sensor->world rotation) for an AircraftState."""
        return sensor_pose(state.pos, state.rpy, self.T_body)
