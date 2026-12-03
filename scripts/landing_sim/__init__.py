"""
landing_sim -- multi-modal sensor simulation of an aircraft runway landing.

  flight.py     LandingProfile, LandingTrajectory (mirror of AircraftLandingPlugin.cc),
                Scenario, FlightDisturbance
  geometry.py   frames, rotations, sensor Mount
  world.py      worlds/runway_world.sdf -> convex Parts
  scene.py      Runway, SceneObject (targets + scenery), Scene
  sensors/      Sensor interface + Camera, Lidar, Radar (+ swappable radar physics models)
  dataset.py    DatasetWriter (on-disk layout)
  generator.py  DatasetGenerator (frame loop)

Adding a sensor: subclass sensors.base.Sensor (capture / save / calibration), then append an
instance to DatasetGenerator.sensors.
"""

from .flight import (DT, AircraftState, FlightDisturbance, LandingProfile,  # noqa: F401
                     LandingTrajectory, Scenario, make_scenario)
from .generator import DatasetGenerator  # noqa: F401
from .scene import Runway, Scene, SceneObject  # noqa: F401
