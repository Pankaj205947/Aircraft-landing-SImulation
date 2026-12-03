#!/usr/bin/env python3
"""
Multi-Modal Sensor Dataset Generator for Autonomous Aircraft Landing (command-line entry point).

Modalities:
  1. Forward Far-Mode Radar   (9 GHz, 20 Nm / 37.04 km, +/-4 deg azimuth)
  2. Forward Near-Mode Radar  (9 GHz, 1 Nm / 1852 m, +/-60 deg azimuth, 0.4 m accuracy)
  3. Forward 3D LiDAR         (32 channels, 250 m range, +/-60 deg azimuth, 1024 samples/channel, ray-cast)
  4. Forward HD RGB camera    (1920x1080, 70 deg HFOV)
  5. Ground truth             (aircraft state, target states, 2D/3D boxes, radar association)

The models live in the landing_sim package (see landing_sim/__init__.py for the layout).
Conventions (identical to AircraftLandingPlugin.cc / Gazebo, REP-103): X forward, Y left, Z up;
R = Rz(yaw) Ry(pitch) Rx(roll); +pitch = NOSE DOWN; sensors mounted 3 deg nose-down;
radar range-rate negative when closing.

Usage:
  python3 generate_sensor_dataset.py [--out DIR] [--seed N] [--max-frames N]
                                     [--hold-frames N] [--lidar-az N] [--overlay] [--rain-rate MM_H]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from landing_sim import DatasetGenerator  # noqa: E402


def parse_args(argv=None):
    default_dataset_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "dataset"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=default_dataset_dir)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="0 (default) = full approach, flare, rollout and stop; N = stop after N frames")
    ap.add_argument("--hold-frames", type=int, default=20, help="extra frames recorded after the stop when max-frames=0")
    ap.add_argument("--lidar-az", type=int, default=1024, help="LiDAR azimuth samples per channel")
    ap.add_argument("--overlay", action="store_true",
                    help="burn boxes/HUD into camera images (visualisation only; off for training data)")
    ap.add_argument("--no-overlay", action="store_true", help=argparse.SUPPRESS)   # old flag, now default
    ap.add_argument("--no-motion-loss", action="store_true",
                    help="disable the radar range/Doppler-migration loss (reproduces earlier datasets)")
    ap.add_argument("--rain-rate", type=float, default=None,
                    help="rain rate in mm/h for radar attenuation (default: from the scenario)")
    ap.add_argument("--visibility-km", type=float, default=None,
                    help="camera haze visibility (default: from the scenario)")
    ap.add_argument("--nominal-flight", action="store_true",
                    help="exact Gazebo replay: no wind, turbulence, tracking errors or randomised targets")
    ap.add_argument("--no-camera-effects", action="store_true",
                    help="clean synthetic images (no haze, vignetting, blur, exposure jitter or noise)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gen = DatasetGenerator.build(
        seed=args.seed, nominal=args.nominal_flight, max_frames=args.max_frames,
        hold_frames=args.hold_frames, lidar_az=args.lidar_az, overlay=args.overlay,
        camera_effects=not args.no_camera_effects, motion_loss=not args.no_motion_loss,
        rain_rate=args.rain_rate, visibility_km=args.visibility_km)
    gen.run(args.out)


if __name__ == "__main__":
    main()
