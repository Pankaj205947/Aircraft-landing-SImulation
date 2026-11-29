#!/usr/bin/env python3
"""
Multi-Modal Sensor Dataset Generator for Autonomous Aircraft Landing

Modalities:
  1. Forward Far-Mode Radar   (9 GHz, 20 Nm / 37.04 km, +/-4 deg azimuth)
  2. Forward Near-Mode Radar  (9 GHz, 1 Nm / 1852 m, +/-60 deg azimuth, 0.4 m accuracy)
  3. Forward 3D LiDAR         (32 channels, 250 m range, +/-60 deg azimuth, 1024 samples/channel, ray-cast)
  4. Forward HD RGB camera    (1920x1080, 70 deg HFOV)
  5. Ground truth             (aircraft state, target states, 2D/3D boxes, radar association)

Conventions (identical to AircraftLandingPlugin.cc / Gazebo, REP-103):
  World / body / sensor frames: X forward, Y left, Z up.
  Rotation = Rz(yaw) * Ry(pitch) * Rx(roll). +pitch = NOSE DOWN.
  Sensors are mounted pitched 3 deg DOWN (+0.05236 rad) relative to the body.
  Radar range-rate is negative when the target is closing.

Radar model (both modes, X-band defaults -- see RADAR_NEAR / RADAR_FAR):
  * Wide transmit beam + digital beam-forming receive array: the whole frame is one CPI.
  * SNR from the radar equation (P_avg, CPI, Gt, Gr, lambda, NF, losses), not a calibrated K.
  * Gaussian TX illumination, RX element scan loss and beam straddle loss.
  * Clear-air + rain attenuation (ITU-R P.838 coefficients near 9 GHz).
  * Swerling 1 / 3 RCS fluctuation, decorrelating with aspect change; aspect-dependent mean RCS
    for the vehicle and the airliner.
  * Ground clutter (constant-gamma) in the target's range/angle/Doppler cell, limiting detection.
  * Probabilistic detection on a CFAR-normalised envelope (Pfa per cell) + Poisson false alarms.
  * Measurement noise scales with 1/sqrt(SINR). Far-mode range-rate is aliased to +/- v_unamb.
  * Painted runway markings are invisible to radar.
  Detection rows: [det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db]
  (sorted by range). The true ID of each row is only in ground_truth (radar_*_assoc: 0 = false alarm,
  1..99 = target, >= 100 = airport scenery from the Gazebo world, see dataset_summary radar_scenery_ids).

Usage:
  python3 generate_sensor_dataset.py [--out DIR] [--seed N] [--max-frames N]
                                     [--hold-frames N] [--lidar-az N] [--overlay] [--rain-rate MM_H]
"""

import os
import json
import math
import argparse
import numpy as np
import scipy.io as sio
import cv2

import airport_scene

# ======================================================================
# Trajectory constants -- nominal values MUST match AircraftLandingPlugin.cc
# ======================================================================
DT                = 0.1          # 10 Hz recording
APPROACH_SPEED    = 72.0         # horizontal speed, m/s (~140 kts)
GLIDE_DEG         = 3.0
GLIDE_INTERCEPT_X = 300.0        # X where the glideslope meets the runway
START_X           = -3000.0
FLARE_START_X     = 100.0
TOUCHDOWN_X       = 400.0
TOUCHDOWN_SINK    = 0.6          # m/s at wheel contact
ROLLOUT_LENGTH    = 1500.0
NOSE_SETTLE_DIST  = 150.0
WHEEL_Z           = 3.03         # model origin height when on the wheels
RUNWAY_Z          = 0.03
# Body attitude (negative = NOSE UP in the Gazebo convention). On a -3 deg flight path an airliner
# flies ~2.5 deg nose up (angle of attack ~5.5 deg) and rotates to ~5 deg nose up for touchdown.
PITCH_APPROACH    = math.radians(-2.5)
PITCH_FLARE       = math.radians(-5.0)

PHASE_NAMES = {1: "Approach_3km", 2: "Flare", 3: "Rollout", 4: "Stopped"}


class LandingTrajectory:
    """State machine that mirrors AircraftLandingPlugin::OnUpdate step for step
    (with speed = APPROACH_SPEED and glide_deg = GLIDE_DEG it is the Gazebo replay exactly).
    speed is the GROUND speed on the approach; a scenario with wind passes a different value."""

    def __init__(self, speed=APPROACH_SPEED, glide_deg=GLIDE_DEG):
        self.V = speed
        self.gamma = math.radians(glide_deg)
        self.tan_g = math.tan(self.gamma)
        self.x = START_X
        self.y = 0.0
        self.z = self.glide_z(self.x)
        self.pitch = PITCH_APPROACH
        self.vx = self.V
        self.vz = -self.V * self.tan_g
        self.phase = 1
        self.u = 0.0                                 # flare progress 0..1
        self.roll_time = 0.0
        self.roll_start_x = 0.0
        self.t = 0.0

    def glide_z(self, x):
        return (GLIDE_INTERCEPT_X - x) * self.tan_g + WHEEL_Z

    def flare_profile(self, x):
        D = TOUCHDOWN_X - FLARE_START_X
        u = min(1.0, max(0.0, (x - FLARE_START_X) / D))
        z0 = self.glide_z(FLARE_START_X)
        z1 = WHEEL_Z
        zp0 = -self.tan_g * D
        zp1 = -(TOUCHDOWN_SINK / self.V) * D
        u2, u3 = u * u, u ** 3
        h0 = 2 * u3 - 3 * u2 + 1
        h1 = -2 * u3 + 3 * u2
        h2 = u3 - 2 * u2 + u
        h3 = u3 - u2
        z = max(z0 * h0 + z1 * h1 + zp0 * h2 + zp1 * h3, WHEEL_Z)
        d0 = 6 * u2 - 6 * u
        d1 = -6 * u2 + 6 * u
        d2 = 3 * u2 - 4 * u + 1
        d3 = 3 * u2 - 2 * u
        dzdx = (z0 * d0 + z1 * d1 + zp0 * d2 + zp1 * d3) / D
        return z, dzdx * self.V, u                   # z, vz [m/s], progress

    def step(self, dt=DT):
        self.t += dt
        if self.phase == 4:
            return self.state()

        if self.phase < 3:
            if self.x < FLARE_START_X:
                self.phase = 1
            elif self.x < TOUCHDOWN_X:
                self.phase = 2
            else:
                self.phase = 3
                self.roll_time = 0.0
                self.roll_start_x = self.x

        if self.phase == 1:
            self.x += self.V * dt
            self.z = self.glide_z(self.x)            # z from the UPDATED x
            self.vx = self.V
            self.vz = -self.V * self.tan_g
            self.pitch = PITCH_APPROACH
        elif self.phase == 2:
            self.x += self.V * dt
            self.vx = self.V
            self.z, self.vz, self.u = self.flare_profile(self.x)
            self.pitch = PITCH_APPROACH * (1.0 - self.u) + PITCH_FLARE * self.u
            if self.x >= TOUCHDOWN_X:
                # wheel contact happened inside this step at exactly TOUCHDOWN_X: the frame ends
                # on the ground, so it is already a rollout frame (no residual sink rate)
                self.phase = 3
                self.roll_start_x = TOUCHDOWN_X
                self.roll_time = (self.x - TOUCHDOWN_X) / self.V - dt     # rollout below adds dt
        if self.phase >= 3:
            self.u = 1.0
            T = 2.0 * ROLLOUT_LENGTH / self.V
            self.roll_time += dt
            tau = min(1.0, self.roll_time / T)
            self.vx = 0.5 * self.V * (1.0 + math.cos(math.pi * tau))
            self.x = self.roll_start_x + ROLLOUT_LENGTH * (tau + math.sin(math.pi * tau) / math.pi)
            self.z = WHEEL_Z
            self.vz = 0.0
            drop = min(1.0, max(0.0, (self.x - self.roll_start_x) / NOSE_SETTLE_DIST))
            self.pitch = PITCH_FLARE * (1.0 - drop)
            if tau >= 1.0:
                self.phase = 4
                self.vx = 0.0
                self.pitch = 0.0
        return self.state()

    def state(self):
        return dict(
            t=self.t, phase=self.phase, phase_str=PHASE_NAMES[self.phase], flare_u=self.u,
            pos=np.array([self.x, self.y, self.z]),
            vel=np.array([self.vx, 0.0, self.vz]),
            rpy=np.array([0.0, self.pitch, 0.0]),
        )


# ======================================================================
# Scenario randomisation and flight disturbances (Python only -- not in the Gazebo replay)
# ======================================================================
def make_scenario(rng, nominal):
    """Per-sequence conditions. nominal=True reproduces the Gazebo replay (no wind, no errors)."""
    if nominal:
        return dict(nominal=True, wind_speed_mps=0.0, wind_from_deg=0.0, wind_vec=[0.0, 0.0],
                    airspeed_mps=APPROACH_SPEED, ground_speed_mps=APPROACH_SPEED, glide_deg=GLIDE_DEG,
                    turbulence="none", turb_scale=0.0, loc_sigma_m=0.0, gs_sigma_m=0.0,
                    rain_rate_mmh=0.0, visibility_km=CAMERA_VISIBILITY_KM)
    wind_speed = float(rng.uniform(0.0, 12.0))
    wind_from = float(rng.uniform(0.0, 360.0))      # direction the wind comes FROM, 0 = from +X (headwind)
    w = -wind_speed * np.array([math.cos(math.radians(wind_from)), math.sin(math.radians(wind_from))])
    airspeed = float(rng.uniform(66.0, 76.0))       # Vapp, ~128-148 kt
    ground_speed = math.sqrt(airspeed ** 2 - w[1] ** 2) + w[0]
    turb = str(rng.choice(["light", "light", "moderate"])) if wind_speed > 4.0 else "light"
    rain = float(rng.uniform(1.0, 20.0)) if rng.random() < 0.25 else 0.0
    vis = float(rng.uniform(3.0, 10.0)) if rain > 0 else float(rng.uniform(8.0, 40.0))
    return dict(nominal=False, wind_speed_mps=wind_speed, wind_from_deg=wind_from, wind_vec=w.tolist(),
                airspeed_mps=airspeed, ground_speed_mps=ground_speed,
                glide_deg=float(rng.uniform(2.8, 3.2)),
                turbulence=turb, turb_scale={"light": 1.0, "moderate": 2.0}[turb],
                loc_sigma_m=float(rng.uniform(1.0, 5.0)), gs_sigma_m=float(rng.uniform(0.5, 2.5)),
                rain_rate_mmh=rain, visibility_km=vis)


def randomize_targets(rng):
    """Move / resize the targets that would differ between real landings."""
    by_id = {tg["id"]: tg for tg in TARGETS}
    v = by_id[1]                                               # airport vehicle on a service road
    side = rng.choice([-1.0, 1.0])
    v["pos"][:2] = [rng.uniform(400.0, 1500.0), side * rng.uniform(14.0, 25.0)]
    v["vel"][:] = [rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 15.0), 0.0, 0.0]
    v["heading_deg"] = 0.0 if v["vel"][0] > 0 else 180.0
    f = by_id[2]                                               # FOD anywhere on the runway
    s = rng.uniform(0.25, 1.0)
    f["size"][:] = np.array([0.8, 0.8, 0.5]) * s
    f["pos"][:] = [rng.uniform(500.0, 2500.0), rng.uniform(-25.0, 25.0), RUNWAY_Z + f["size"][2] / 2]
    f["rcs_dbsm"] = float(-5.0 + 20.0 * math.log10(s) + rng.normal(0.0, 2.0))
    t = by_id[11]                                              # crossing traffic
    side = rng.choice([-1.0, 1.0])
    t["pos"][:] = [rng.uniform(26000.0, 33000.0), side * rng.uniform(800.0, 2200.0), rng.uniform(250.0, 450.0)]
    t["vel"][:] = [0.0, -side * rng.uniform(50.0, 80.0), 0.0]
    t["heading_deg"] = -90.0 * side
    _SCATTERERS.clear()                                        # sizes may have changed


class _SmoothNoise:
    """Second-order Gauss-Markov process x'' + 2 zeta w x' + w^2 x = q n(t): smooth position AND
    velocity (inertia), stationary std = sigma, dominant period = period. Unlike a first-order
    process its rate is bounded, so the aircraft does not jump from frame to frame.
    tau_c (s, optional) low-pass filters the driving noise, so the ACCELERATION is smooth too
    (same low-frequency spectrum; used for the flight-path errors, where pilot / autopilot
    corrections are gentle)."""

    def __init__(self, rng, sigma, period, zeta=0.7, tau_c=None):
        self.rng, self.w, self.zeta, self.tau_c = rng, 2 * math.pi / period, zeta, tau_c
        self.x = rng.normal(0.0, sigma)
        self.v = rng.normal(0.0, sigma * self.w)
        self.f = 0.0                                              # filtered forcing

    def step(self, sigma, dt):
        n = max(1, int(math.ceil(self.w * dt / 0.1)))             # sub-steps keep Euler stable
        h = dt / n
        q = sigma * math.sqrt(4.0 * self.zeta * self.w ** 3)
        if self.tau_c:
            n = max(n, int(math.ceil(dt / (0.2 * self.tau_c))))
            h = dt / n
        for _ in range(n):
            white = q * self.rng.normal() / math.sqrt(h)
            if self.tau_c:
                self.f += h * (white - self.f) / self.tau_c
                white = self.f
            a = -2 * self.zeta * self.w * self.v - self.w ** 2 * self.x + white
            self.v += a * h
            self.x += self.v * h
        return self.x


class FlightDisturbance:
    """What the scripted replay leaves out, as smooth second-order random processes:
    localizer / glideslope tracking error (shrinking towards the threshold, zero at touchdown),
    turbulence in roll / pitch / yaw, crab angle into the crosswind (removed in the flare, i.e.
    de-crab), and runway-roughness vibration on the ground. Velocities are the exact rates of the
    perturbations, so radar Doppler and LiDAR motion stay consistent with the path.
    Amplitudes (1 sigma, light turbulence; moderate = x2): roll 0.7 deg, pitch 0.3 deg, yaw 0.25 deg
    with 4-8 s periods; localizer 1-5 m and glideslope 0.5-2.5 m with 25-40 s periods."""

    ATT_SIGMA_DEG = np.array([0.7, 0.3, 0.25])
    ATT_PERIOD_S = np.array([5.0, 6.0, 8.0])
    GROUND_SIGMA_DEG = np.array([0.06, 0.05, 0.02])                 # runway roughness

    def __init__(self, rng, scen):
        self.rng, self.s = rng, scen
        self.lat = _SmoothNoise(rng, scen["loc_sigma_m"], 40.0, tau_c=2.0)
        self.vert = _SmoothNoise(rng, scen["gs_sigma_m"], 25.0, tau_c=2.0)
        ts = scen["turb_scale"]
        self.att = [_SmoothNoise(rng, math.radians(sd) * ts, per, 0.5)
                    for sd, per in zip(self.ATT_SIGMA_DEG, self.ATT_PERIOD_S)]
        self.gnd = [_SmoothNoise(rng, math.radians(sd), 0.6, 0.3) for sd in self.GROUND_SIGMA_DEG]
        self.dz_flare = self.sz_flare = None
        self.y_roll = None
        self.t_roll = 0.0

    def apply(self, st, dt=DT):
        s = self.s
        if s["nominal"]:
            return st
        x, phase = st["pos"][0], st["phase"]
        vel = st["vel"].copy()
        if phase == 1:
            k = min(1.0, max(0.2, (FLARE_START_X - x) / 2000.0))    # ILS beams narrow near the runway
            y = self.lat.step(s["loc_sigma_m"] * k, dt)
            dz = self.vert.step(s["gs_sigma_m"] * k, dt)
            vy, vdz = self.lat.v, self.vert.v
        elif phase == 2:
            D = TOUCHDOWN_X - FLARE_START_X
            if self.dz_flare is None:                               # glideslope error at flare entry
                self.dz_flare = self.vert.x
                self.sz_flare = self.vert.v * D / max(vel[0], 1.0)  # its rate, per unit flare progress
            u = st["flare_u"]
            # cubic Hermite: keeps the error AND its rate continuous at flare entry, both zero at touchdown
            dz = (1.0 - u) ** 2 * (self.dz_flare * (1.0 + 2.0 * u) + self.sz_flare * u)
            vdz = (self.dz_flare * (6 * u * u - 6 * u) + self.sz_flare * (3 * u * u - 4 * u + 1)) * vel[0] / D
            y = self.lat.step(0.3 * s["loc_sigma_m"], dt)
            vy = self.lat.v
        else:                                                       # steer back to the centreline
            if self.y_roll is None:
                self.y_roll, self.vy_roll = self.lat.x, self.lat.v
            self.t_roll += dt
            tau = 8.0
            e = math.exp(-self.t_roll / tau)
            y = (self.y_roll + (self.vy_roll + self.y_roll / tau) * self.t_roll) * e   # critically damped
            vy = (self.vy_roll - (self.vy_roll + self.y_roll / tau) * self.t_roll / tau) * e
            dz, vdz = 0.0, 0.0

        if phase < 3:
            sig = np.radians(self.ATT_SIGMA_DEG) * s["turb_scale"]
            att = np.array([self.att[i].step(sig[i], dt) for i in range(3)])
        else:
            sig = np.radians(self.GROUND_SIGMA_DEG) * (phase == 3)
            fade = np.array([a.step(0.0, dt) for a in self.att]) # airborne turbulence dies out
            att = fade + np.array([self.gnd[i].step(sig[i], dt) for i in range(3)])

        pos = st["pos"] + np.array([0.0, y, dz])
        pos[2] = max(pos[2], WHEEL_Z)
        vel[1] = vy
        vel[2] += vdz
        # heading = crab into the crosswind (air-relative velocity direction), de-crabbed in the flare
        w = np.array(s["wind_vec"])
        crab = math.atan2(vel[1] - w[1], max(vel[0] - w[0], 1.0)) if phase < 3 else 0.0
        if phase == 2:
            crab *= (1.0 - st["flare_u"])
        rpy = st["rpy"] + att + np.array([0.0, 0.0, crab])
        return {**st, "pos": pos, "vel": vel, "rpy": rpy}


# ======================================================================
# Geometry helpers
# ======================================================================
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


# ======================================================================
# Sensor configuration
# ======================================================================
CAM_W, CAM_H = 1920, 1080
HFOV_RAD = math.radians(70.0)
FX = (CAM_W / 2.0) / math.tan(HFOV_RAD / 2.0)
FY = FX
CX, CY = CAM_W / 2.0, CAM_H / 2.0
NEAR_PLANE = 1.0

PITCH_SENSOR = math.radians(3.0)          # sensors tilted 3 deg DOWN (+ = down)
_c, _s = math.cos(PITCH_SENSOR), math.sin(PITCH_SENSOR)
R_SENSOR_BODY = np.array([[_c, 0.0, _s], [0.0, 1.0, 0.0], [-_s, 0.0, _c]])


def make_tf(trans):
    T = np.eye(4)
    T[:3, :3] = R_SENSOR_BODY
    T[:3, 3] = trans
    return T


T_CAM = make_tf([12.4, 0.0, 0.4])
T_LIDAR = make_tf([12.2, 0.0, 0.0])
T_RADAR_NEAR = make_tf([12.5, 0.0, 0.1])
T_RADAR_FAR = make_tf([12.5, 0.0, 0.2])

# ----------------------------------------------------------------------
# Radar: X-band default parameters (documented assumptions, not a datasheet)
# ----------------------------------------------------------------------
C_LIGHT = 299792458.0
KT0 = 1.380649e-23 * 290.0                 # noise power spectral density at T0 = 290 K [W/Hz]
RADAR_FREQ_HZ = 9.0e9
LAMBDA = C_LIGHT / RADAR_FREQ_HZ           # 3.33 cm
ATM_LOSS_DB_PER_KM = 0.012                 # one-way clear-air (O2 + H2O) at 9 GHz, sea level
RAIN_K, RAIN_ALPHA = 0.0094, 1.27          # ITU-R P.838 near 9 GHz: gamma = k * R^alpha [dB/km, one-way]
GAUSS_BEAM_DB = 12.04                      # Gaussian beam: loss(dB) = 12.04 * (offset / 3dB-beamwidth)^2

# Ground clutter: constant-gamma model sigma0 = gamma * sin(grazing).
CLUTTER_GAMMA_DB = {"asphalt": -32.0, "grass": -20.0}
CLUTTER_SPREAD_MPS = {"asphalt": 0.05, "grass": 0.25}   # intrinsic Doppler spread (wind-blown grass)
DOPPLER_SIDELOBE = 1e-4                    # -40 dB Doppler window sidelobes (clutter leakage floor)

# Near mode: short range, +/-60 deg. Wide TX beam + DBF RX array (all beams formed at once).
#   PRF 20 kHz -> v_unamb +/-167 m/s, R_unamb 7.5 km (both unambiguous for this mode).
#   CPI 80 ms  -> velocity resolution 0.21 m/s. The 0.147 m/s spec needs a 113 ms CPI,
#   which does not fit in the 100 ms frame, so it is relaxed here.
#   B 50 MHz   -> range resolution 3.0 m; sigma_r ~0.4 m near the detection threshold.
RADAR_NEAR = dict(name="near", max_range=1852.0, min_range=5.0, az_fov=60.0, el_fov=15.0,
                  p_avg_w=0.03, cpi_s=0.080, prf_hz=20.0e3, bandwidth_hz=50.0e6,
                  tx_az_bw=120.0, tx_el_bw=30.0, rx_az_bw=2.0, rx_el_bw=8.0, scan_exp=1.5,
                  nf_db=5.0, loss_db=6.0, pfa=1e-8,
                  floor_r=0.05, floor_v=0.02, floor_ang=0.05)
# Far mode: 20 Nm, +/-4 deg. Low PRF so 37 km is range-unambiguous:
#   PRF 4 kHz  -> R_unamb 37.5 km, v_unamb only +/-33 m/s -> 72 m/s closing speed is ALIASED.
#   CPI 40 ms  -> velocity resolution 0.42 m/s (spec 0.40).
#   B 83.7 MHz -> range resolution 1.79 m (spec).
RADAR_FAR = dict(name="far", max_range=37040.0, min_range=100.0, az_fov=4.0, el_fov=7.0,
                 p_avg_w=20.0, cpi_s=0.040, prf_hz=4.0e3, bandwidth_hz=C_LIGHT / (2 * 1.79),
                 tx_az_bw=8.0, tx_el_bw=14.0, rx_az_bw=2.0, rx_el_bw=3.5, scan_exp=1.5,
                 nf_db=4.0, loss_db=8.0, pfa=1e-8,
                 floor_r=0.2, floor_v=0.05, floor_ang=0.05)


def _derive_radar(cfg):
    cfg["range_res"] = C_LIGHT / (2.0 * cfg["bandwidth_hz"])
    cfg["vel_res"] = LAMBDA / (2.0 * cfg["cpi_s"])
    cfg["v_unamb"] = LAMBDA * cfg["prf_hz"] / 4.0
    cfg["r_unamb"] = C_LIGHT / (2.0 * cfg["prf_hz"])
    cfg["gt"] = 26000.0 / (cfg["tx_az_bw"] * cfg["tx_el_bw"])     # directivity rule of thumb
    cfg["gr"] = 26000.0 / (cfg["rx_az_bw"] * cfg["rx_el_bw"])
    # SNR of a 1 m^2 target at 1 m on boresight, before beam and propagation losses
    # (energy form of the radar equation: P_avg * T_cpi replaces P_t * tau * N_pulses).
    cfg["snr_unit"] = (cfg["p_avg_w"] * cfg["cpi_s"] * cfg["gt"] * cfg["gr"] * LAMBDA ** 2 /
                       ((4 * math.pi) ** 3 * KT0 * 10 ** ((cfg["nf_db"] + cfg["loss_db"]) / 10)))
    cfg["threshold"] = -math.log(cfg["pfa"])                      # on |z|^2 / (N + C)
    cfg["n_cells"] = ((cfg["max_range"] - cfg["min_range"]) / cfg["range_res"]
                      * (2 * cfg["v_unamb"] / cfg["vel_res"])
                      * (2 * cfg["az_fov"] / cfg["rx_az_bw"]) * (2 * cfg["el_fov"] / cfg["rx_el_bw"]))
    cfg["fa_per_frame"] = cfg["pfa"] * cfg["n_cells"]


for _cfg in (RADAR_NEAR, RADAR_FAR):
    _derive_radar(_cfg)

RD_VEL_MAX = 100.0                         # Doppler axis +/-100 m/s (closing speed is ~72 m/s)
RD_DOPPLER_BINS, RD_RANGE_BINS = 64, 128

LIDAR_CHANNELS = 32
LIDAR_EL_DEG = (-25.0, 10.0)
LIDAR_AZ_DEG = (-60.0, 60.0)
LIDAR_MAX_RANGE = 250.0
LIDAR_RANGE_SIGMA = 0.02                   # m, plus LIDAR_RANGE_SIGMA_PER_M * range
LIDAR_RANGE_SIGMA_PER_M = 1e-4
LIDAR_DROPOUT = 0.005                      # random missing returns
LIDAR_REFLECTIVITY = {"grass": 0.25, "asphalt": 0.10, "paint": 0.75,          # 905 nm, diffuse
                      "GroundVehicle": 0.50, "FOD": 0.30, "NAVAID": 0.60, "Infrastructure": 0.35,
                      "CommercialAircraft": 0.70, "Aircraft": 0.70}

# Multipath (two-ray over flat ground): reflection magnitude and rms surface roughness
MULTIPATH_GAMMA = {"asphalt": 0.9, "grass": 0.6}
SURFACE_RMS_HEIGHT_M = {"asphalt": 0.003, "grass": 0.03}
SCATTERER_SPACING_M = 6.0                  # large targets get ~1 scatterer per 6 m (max 12)

CAMERA_VISIBILITY_KM = 20.0                # meteorological visibility for camera haze

# ======================================================================
# World targets (centre position, size = [length X, width Y, height Z])
# ======================================================================
# rcs_dbsm is the aspect-averaged mean RCS. Targets with rcs_front_dbsm / rcs_side_dbsm use an
# aspect-dependent mean instead (heading_deg = direction of the target's +X body axis).
TARGETS = [
    dict(id=1, name="Cooperative Vehicle", pos=[600.0, 16.0, 1.05], size=[4.8, 2.1, 1.8],
         vel=[12.0, 0.0, 0.0], rcs_dbsm=15.0, cls="GroundVehicle",
         heading_deg=0.0, rcs_front_dbsm=10.0, rcs_side_dbsm=20.0),
    dict(id=2, name="Runway FOD Debris", pos=[1100.0, 12.0, 0.35], size=[0.8, 0.8, 0.5],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=-5.0, cls="FOD"),
    dict(id=3, name="Threshold 09R", pos=[0.0, 0.0, 0.05], size=[2.0, 60.0, 0.1],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=25.0, cls="RunwayFeature"),
    # Aiming-point blocks span X 400..445 and |Y| 8..16 -> centre X = 422.5, width 32 m
    dict(id=4, name="Aiming Point 09R", pos=[422.5, 0.0, 0.05], size=[45.0, 32.0, 0.1],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=22.0, cls="TouchdownZone"),
    dict(id=5, name="PAPI Lights", pos=[380.0, -42.0, 0.8], size=[2.0, 12.0, 0.8],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=10.0, cls="NAVAID"),
    dict(id=6, name="ATC Control Tower", pos=[1850.0, 440.0, 32.0], size=[16.0, 16.0, 65.0],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=45.0, cls="Infrastructure"),
    dict(id=7, name="Departing Airliner 09L", pos=[350.0, -380.0, 3.0], size=[24.0, 26.0, 6.0],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=38.0, cls="CommercialAircraft",
         heading_deg=0.0, rcs_front_dbsm=15.0, rcs_side_dbsm=38.0),
    dict(id=8, name="Highway Overpass Bridge", pos=[-1600.0, -120.0, 4.5], size=[18.0, 220.0, 6.0],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=35.0, cls="Infrastructure"),
    # Far field (beyond the runway end, near the extended centreline) so the 20 Nm far mode
    # is exercised. These exist only in this generator, not in the Gazebo world.
    dict(id=9, name="Radio Mast", pos=[9000.0, 250.0, 60.0], size=[3.0, 3.0, 120.0],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=28.0, cls="Infrastructure"),
    dict(id=10, name="Water Tower", pos=[17000.0, -700.0, 25.0], size=[12.0, 12.0, 50.0],
         vel=[0.0, 0.0, 0.0], rcs_dbsm=33.0, cls="Infrastructure"),
    dict(id=11, name="Crossing Traffic", pos=[31000.0, 1600.0, 350.0], size=[38.0, 36.0, 12.0],
         vel=[0.0, -60.0, 0.0], rcs_dbsm=30.0, cls="Aircraft",
         heading_deg=-90.0, rcs_front_dbsm=12.0, rcs_side_dbsm=30.0),
]
for _t in TARGETS:
    for _k in ("pos", "size", "vel"):
        _t[_k] = np.array(_t[_k], dtype=np.float64)

PAINTED_CLASSES = ("RunwayFeature", "TouchdownZone")   # paint only: no LiDAR box, no radar return
TARGET_SIZE0 = {tg["id"]: tg["size"].copy() for tg in TARGETS}   # sizes before randomisation
SWERLING_CASE = {"GroundVehicle": 3, "NAVAID": 3}      # dominant scatterer + small ones; others Swerling 1


def targets_at(t):
    """Target centre positions at time t (moving targets advance with their velocity)."""
    return [tg["pos"] + tg["vel"] * t for tg in TARGETS]


# ======================================================================
# Camera rendering
# ======================================================================
def _project(pc):
    u = CX - pc[:, 1] / pc[:, 0] * FX
    v = CY - pc[:, 2] / pc[:, 0] * FY
    return np.clip(np.stack([u, v], axis=1), -30000, 30000).round().astype(np.int32)


def _clip_poly_near(pc):
    out = []
    n = len(pc)
    for i in range(n):
        a, b = pc[i], pc[(i + 1) % n]
        a_in, b_in = a[0] > NEAR_PLANE, b[0] > NEAR_PLANE
        if a_in:
            out.append(a)
        if a_in != b_in:
            k = (NEAR_PLANE - a[0]) / (b[0] - a[0])
            out.append(a + k * (b - a))
    return np.array(out)


def _clip_seg_near(a, b):
    a_in, b_in = a[0] > NEAR_PLANE, b[0] > NEAR_PLANE
    if not a_in and not b_in:
        return None
    if a_in and b_in:
        return a, b
    k = (NEAR_PLANE - a[0]) / (b[0] - a[0])
    c = a + k * (b - a)
    return (a, c) if a_in else (c, b)


def draw_polygon(img, world_pts, o, R, color):
    pc = _clip_poly_near(to_sensor(np.array(world_pts), o, R))
    if len(pc) >= 3:
        cv2.fillPoly(img, [_project(pc)], color)


def draw_segment(img, p0, p1, o, R, color, thick):
    pc = to_sensor(np.array([p0, p1]), o, R)
    seg = _clip_seg_near(pc[0], pc[1])
    if seg is not None:
        uv = _project(np.array(seg))
        cv2.line(img, tuple(int(c) for c in uv[0]), tuple(int(c) for c in uv[1]), color, thick)


TARGET_COLORS = {"GroundVehicle": (40, 190, 235), "FOD": (95, 105, 115), "NAVAID": (70, 70, 200),
                 "Infrastructure": (165, 165, 160), "CommercialAircraft": (232, 232, 228),
                 "Aircraft": (225, 225, 225)}   # BGR
SUN_DIR = np.array([-0.4, 0.3, 0.85]) / np.linalg.norm([-0.4, 0.3, 0.85])

# Box corner index = 4*(x>0) + 2*(y>0) + (z>0); faces listed as cyclic corner indices + outward normal
_BOX_SIGNS = airport_scene._BOX_SIGNS
_BOX_FACES = airport_scene._BOX_FACES
_TOP_FACE = _BOX_FACES[4]

# ----------------------------------------------------------------------
# Static airport from the Gazebo world (see airport_scene.py)
# ----------------------------------------------------------------------
_SCENERY, _TARGET_SDF = airport_scene.load_world()
FLAT_PARTS = sorted([p for p in _SCENERY if p.flat] + airport_scene.centerline_dashes(),
                    key=lambda p: p.c[2])                       # pavement first, paint on top
SOLID_PARTS = [p for p in _SCENERY if not p.flat]
PAPI_SETTINGS_DEG = {"b1": 2.5, "b2": 2.83, "b3": 3.17, "b4": 3.5}   # b4 = unit nearest the runway
GRASS_BGR = (np.array([62.0, 112.0, 92.0]), np.array([78.0, 118.0, 128.0]))   # green / dry patches
SKY_HORIZON_BGR = np.array([228.0, 212.0, 196.0])
SKY_ZENITH_BGR = np.array([196.0, 140.0, 84.0])


def _scenery_radar_objects():
    """One radar object per solid scenery model: bounding box + size-based mean RCS."""
    objs = {}
    for p in SOLID_PARTS:
        objs.setdefault(p.model, []).append(p.verts)
    out = []
    for k, (name, vs) in enumerate(sorted(objs.items())):
        v = np.vstack(vs)
        lo, hi = v.min(axis=0), v.max(axis=0)
        size = np.maximum(hi - lo, 0.2)
        face = max(size[0] * size[2], size[1] * size[2], size[0] * size[1] * 0.1)
        out.append(dict(id=100 + k, name=name, pos=(lo + hi) / 2.0, size=size, vel=np.zeros(3),
                        rcs_dbsm=float(np.clip(10.0 * math.log10(face) + 5.0, 0.0, 45.0)), cls="Scenery"))
    return out


SCENERY_RADAR = _scenery_radar_objects()
SCENERY_ID_BY_MODEL = {sc["name"]: sc["id"] for sc in SCENERY_RADAR}   # shared by LiDAR labels


def _tileable_noise(size, cells, seed):
    g = np.random.default_rng(seed).random((cells, cells)).astype(np.float32)
    big = cv2.resize(np.tile(g, (3, 3)), (3 * size, 3 * size), interpolation=cv2.INTER_CUBIC)
    n = big[size:2 * size, size:2 * size]
    return (n - n.min()) / (n.max() - n.min())


# fine: 512 px over 64 m (12.5 cm/px), coarse: 512 px over 2048 m (4 m/px)
_TEX_FINE = 0.6 * _tileable_noise(512, 32, 11) + 0.4 * _tileable_noise(512, 128, 12)
_TEX_COARSE = 0.7 * _tileable_noise(512, 16, 13) + 0.3 * _tileable_noise(512, 64, 14)
_TEX_FINE_M, _TEX_COARSE_M = 64.0 / 512, 2048.0 / 512


def target_parts(tg, pos):
    """Parts that draw a target: its detailed Gazebo model if it has one (moved to the target's
    current position / heading / scale), otherwise a shaded box in the class colour."""
    if tg["id"] in _TARGET_SDF:
        Tm, parts = _TARGET_SDF[tg["id"]]
        yaw = math.radians(tg.get("heading_deg", 0.0))
        s = float(tg["size"][2] / TARGET_SIZE0[tg["id"]][2])
        Rz = airport_scene.rpy_matrix(0.0, 0.0, yaw)
        out = []
        for p in parts:
            T = np.eye(4)
            T[:3, :3] = Rz @ p.R
            T[:3, 3] = pos + Rz @ (s * (p.c - Tm[:3, 3]))
            out.append(airport_scene.Part(p.model, p.name, p.lv * s, p.lf, p.half * s, T, p.color, p.emissive))
        return out
    half = tg["size"] / 2.0
    T = np.eye(4)
    T[:3, 3] = pos
    color = np.array(TARGET_COLORS.get(tg["cls"], (150, 150, 150)), dtype=float)
    return [airport_scene.Part(tg["name"], "box", _BOX_SIGNS * half, _BOX_FACES, half, T, color, False)]


def _part_color(p, o):
    if p.model == "papi_lights_09r" and p.name in PAPI_SETTINGS_DEG:      # PAPI: red / white by angle
        d = p.c - o
        ang = math.degrees(math.atan2(-d[2], math.hypot(d[0], d[1])))
        return np.array([250.0, 250.0, 255.0]) if ang > PAPI_SETTINGS_DEG[p.name] else np.array([40.0, 40.0, 245.0])
    return p.color


def _visible_faces(p, o):
    if p.flat:
        return [(p.top, np.array([0.0, 0.0, 1.0]))] if o[2] > p.c[2] else []
    return [(p.verts[idx], n) for idx, n in p.faces if np.dot(p.verts[idx].mean(axis=0) - o, n) < 0]


def _shade(p, n, o):
    base = _part_color(p, o)
    if p.emissive or p.flat:
        return base
    return base * (0.45 + 0.55 * max(0.0, float(np.dot(n, SUN_DIR))))


def _box_faces_all(tg, pos):
    corners = pos + _BOX_SIGNS * tg["size"] / 2.0
    if tg["cls"] in PAINTED_CLASSES:
        return [corners[_TOP_FACE[0]]]
    return [corners[idx] for idx, _ in _BOX_FACES]


def draw_polygon_aa(img, world_pts, o, R, color):
    pc = _clip_poly_near(to_sensor(np.array(world_pts), o, R))
    if len(pc) >= 3:
        # 4-bit sub-pixel precision keeps thin far-away markings from flickering
        uv = np.clip(np.stack([CX - pc[:, 1] / pc[:, 0] * FX, CY - pc[:, 2] / pc[:, 0] * FY], 1), -30000, 30000)
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], tuple(float(c) for c in color),
                     lineType=cv2.LINE_AA, shift=4)


_uu, _vv = np.meshgrid(np.arange(CAM_W, dtype=np.float32), np.arange(CAM_H, dtype=np.float32))
_RAY_C = np.stack([np.ones_like(_uu), (CX - _uu) / FX, (CY - _vv) / FY])
_RAY_C /= np.linalg.norm(_RAY_C, axis=0)                     # per-pixel unit rays, camera frame
_VIGNETTE = (0.75 + 0.25 * _RAY_C[0] ** 4)[..., None]         # cos^4 falloff, softened
HAZE_BGR = np.array([205.0, 195.0, 185.0], dtype=np.float32)


def _ground_and_sky(o, R):
    """Per-pixel sky gradient and textured grass; returns image, ground depth (inf = sky) and the
    ground (x, y) of every pixel (for the texture pass after the paint is drawn)."""
    rw = [R[i, 0] * _RAY_C[0] + R[i, 1] * _RAY_C[1] + R[i, 2] * _RAY_C[2] for i in range(3)]
    ground = rw[2] < -1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ground, (o[2] - RUNWAY_Z) / -rw[2], np.inf).astype(np.float32)
        tg = np.where(ground, t, 0.0)
    gx = np.where(ground, o[0] + rw[0] * tg, 0.0).astype(np.float32)
    gy = np.where(ground, o[1] + rw[1] * tg, 0.0).astype(np.float32)
    el = np.clip(rw[2], 0.0, 1.0)[..., None]
    sky = SKY_HORIZON_BGR + (SKY_ZENITH_BGR - SKY_HORIZON_BGR) * np.clip(el / 0.5, 0, 1) ** 0.6
    coarse = cv2.remap(_TEX_COARSE, np.mod(gx / _TEX_COARSE_M, 512), np.mod(gy / _TEX_COARSE_M, 512),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[..., None]
    grass = GRASS_BGR[0] + (GRASS_BGR[1] - GRASS_BGR[0]) * np.clip(coarse * 1.6 - 0.5, 0, 1)
    img = np.where(ground[..., None], grass, sky).astype(np.float32)
    return img, t, gx, gy, ground


def _texture_ground(img, t, gx, gy, ground):
    """Luminance texture on all ground pixels (grass, asphalt, paint), fading with distance so
    sub-pixel detail does not alias."""
    fine = cv2.remap(_TEX_FINE, np.mod(gx / _TEX_FINE_M, 512), np.mod(gy / _TEX_FINE_M, 512),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    coarse = cv2.remap(_TEX_COARSE, np.mod(gx / _TEX_COARSE_M, 512), np.mod(gy / _TEX_COARSE_M, 512),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mod = 1.0 + 0.35 * (fine - 0.5) * np.exp(-t / 150.0) + 0.25 * (coarse - 0.5) * np.exp(-t / 3000.0)
    return np.clip(img * np.where(ground, mod, 1.0)[..., None], 0, 255).astype(np.uint8)


def camera_effects(img, depth, rng):
    """Koschmieder haze by distance, vignetting, optics blur, exposure jitter, shot + read noise."""
    beta = 3.912 / (CAMERA_VISIBILITY_KM * 1000.0)
    trans = np.where(np.isfinite(depth), np.exp(-beta * depth), 1.0)[..., None]   # sky left as is
    out = img.astype(np.float32) * trans + HAZE_BGR * (1.0 - trans)
    out = cv2.GaussianBlur(out * _VIGNETTE, (0, 0), 0.7)
    out *= rng.normal(1.0, 0.03)
    out += rng.standard_normal(out.shape, dtype=np.float32) * np.sqrt(0.5 * np.clip(out, 0, None) + 4.0)
    return np.clip(out, 0, 255).astype(np.uint8)


IMAGE_SOURCE = ("procedural: OpenCV polygon rasteriser of the Gazebo world geometry with an analytic "
                "camera model (haze, vignetting, blur, noise). NOT photorealistic, NOT a Gazebo/GPU render.")
SCENERY_ID = 255                                   # occluder id in the label mask


def render_camera(st, tpos, overlay, frame_idx, rng=None, effects=False):
    o, R = sensor_pose(st["pos"], st["rpy"], T_CAM)
    img, depth, gx, gy, ground = _ground_and_sky(o, R)
    img = np.clip(img, 0, 255).astype(np.uint8)            # anti-aliased drawing needs 8-bit
    mask = np.zeros((CAM_H, CAM_W), dtype=np.uint8)
    solo = np.zeros_like(mask)

    # 1. ground layer: pavement and paint from the Gazebo world (+ ICAO centreline dashes)
    for p in FLAT_PARTS:
        if o[2] > p.c[2]:
            draw_polygon_aa(img, p.top, o, R, p.color)
    tparts = {i: target_parts(tg, tpos[i]) for i, tg in enumerate(TARGETS)}
    for i, tg in enumerate(TARGETS):                      # painted / flat targets (threshold, aiming point)
        if tg["cls"] in PAINTED_CLASSES:
            flat = [p for p in tparts[i] if p.flat] if tg["id"] in _TARGET_SDF else []
            for p in flat:
                draw_polygon_aa(img, p.top, o, R, _part_color(p, o))
            draw_polygon(mask, _box_faces_all(tg, tpos[i])[0], o, R, int(tg["id"]))
    img = _texture_ground(img, depth, gx, gy, ground)

    # 2. solids (scenery + targets), painter's algorithm far -> near
    items = [(p, SCENERY_ID) for p in SOLID_PARTS]
    for i, tg in enumerate(TARGETS):
        if tg["cls"] not in PAINTED_CLASSES:
            items += [(p, int(tg["id"])) for p in tparts[i]]
    items.sort(key=lambda it: -float(np.linalg.norm(it[0].c - o)))
    faces_of = {}
    for p, mid in items:
        d = float(np.linalg.norm(p.c - o))
        if d - p.radius > 40000.0:
            continue
        for fc, n in _visible_faces(p, o):
            draw_polygon_aa(img, fc, o, R, _shade(p, n, o))
            draw_polygon(mask, fc, o, R, mid)
            draw_polygon(depth, fc, o, R, d)
            if mid != SCENERY_ID:
                faces_of.setdefault(mid, []).append(fc)
    visible_px = np.bincount(mask.ravel(), minlength=256)
    if effects:
        img = camera_effects(img, depth, rng)

    boxes_2d, boxes_3d = [], []
    for i, (tg, pos) in enumerate(zip(TARGETS, tpos)):
        vis = int(visible_px[tg["id"]])
        if vis == 0:
            continue
        # amodal 2D box = projection of all (near-clipped) box faces, clipped to the image
        pcs = [_clip_poly_near(to_sensor(fc, o, R)) for fc in _box_faces_all(tg, pos)]
        pcs = [p for p in pcs if len(p)]
        if not pcs:
            continue
        pc = np.vstack(pcs)
        uu = CX - pc[:, 1] / pc[:, 0] * FX
        vv = CY - pc[:, 2] / pc[:, 0] * FY
        u1, u2 = max(0.0, uu.min()), min(CAM_W - 1.0, uu.max())
        v1, v2 = max(0.0, vv.min()), min(CAM_H - 1.0, vv.max())
        solo[:] = 0
        fl = faces_of.get(tg["id"], []) or _box_faces_all(tg, pos)[:1]
        for fc in fl:
            draw_polygon(solo, fc, o, R, 1)
        full = max(int(cv2.countNonZero(solo)), vis)
        vis_frac = vis / full
        dist = float(np.linalg.norm(pos - o))
        if overlay:
            col = (0, 140, 255) if tg["id"] == 1 else (0, 0, 255)
            cv2.rectangle(img, (int(u1), int(v1)), (int(u2), int(v2)), col, 2)
            cv2.putText(img, f"{tg['name']} ({dist:.0f}m)", (int(u1), max(20, int(v1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        boxes_2d.append([tg["id"], round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1), round(vis_frac, 3)])
        boxes_3d.append([tg["id"], *pos, *tg["size"]])

    if overlay:
        agl = st["pos"][2] - WHEEL_Z
        cv2.putText(img, f"HIL FLIGHT SIMULATOR - FRAME {frame_idx:04d}", (40, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(img, f"PHASE: {st['phase_str']}", (40, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(img, f"AGL: {agl:.1f} m ({agl * 3.28084:.0f} ft) | X: {st['pos'][0]:.1f} m", (40, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
        cv2.putText(img, f"GS: {st['vel'][0]:.1f} m/s ({st['vel'][0] * 1.94384:.0f} kts) | "
                         f"SINK: {st['vel'][2]:.2f} m/s", (40, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
    return img, boxes_2d, boxes_3d


# ======================================================================
# LiDAR (ray-cast with reflectivity, incidence, dropouts and scan motion)
# ======================================================================
def ground_reflectivity(hx, hy):
    """Diffuse reflectivity at 905 nm of the ground at world (x, y): grass, unless covered by a
    pavement / paint part of the airport (later = higher parts win)."""
    refl = np.full(hx.shape, LIDAR_REFLECTIVITY["grass"])
    for p in FLAT_PARTS:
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


def lidar_scan(o, R_ws, tpos, rng, az_samples, ac_vel):
    """
    32-channel scanning LiDAR. Each azimuth column fires at its own time inside the frame
    (scan from -DT to 0, left to right), from where the aircraft actually is at that time,
    against targets where they are at that time. Points are NOT de-skewed: they are expressed
    in the sensor frame at the frame timestamp, like raw sensor output.
    Detection probability falls off with reflectivity * cos(incidence) / R^2 (rated range is
    LIDAR_MAX_RANGE at 80 % reflectivity). Intensity is calibrated reflectivity (0..1) + noise.
    Returns:
      pts:  (N, 4) float32 [X, Y, Z, Intensity] in sensor frame
      ring: (N,) int16 beam ring index (0 to 31)
      toff: (N,) float32 firing time relative to the frame timestamp [s] (negative)
      label:(N,) int16 what the ray hit: 0 = ground / pavement / paint, 1..99 = target id,
            >= 100 = airport scenery model (same ids as the radar association)
    Every point comes from a real ray / surface intersection: there is no artificial fill.
    """
    az = np.deg2rad(np.linspace(*LIDAR_AZ_DEG, az_samples))
    el = np.deg2rad(np.linspace(*LIDAR_EL_DEG, LIDAR_CHANNELS))
    AZ, EL = np.meshgrid(az, el)                                   # (channels, az)
    d_s = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1).reshape(-1, 3)
    d_w = d_s @ R_ws.T
    d_safe = np.where(np.abs(d_w) < 1e-12, 1e-12, d_w)
    ring_rays = np.repeat(np.arange(LIDAR_CHANNELS, dtype=np.int16), az_samples)
    toff = np.tile(-DT + (np.arange(az_samples) + 0.5) / az_samples * DT, LIDAR_CHANNELS)
    O = o + toff[:, None] * ac_vel                                  # per-ray origin (motion)

    n = len(d_w)
    t_best = np.full(n, np.inf)
    refl = np.zeros(n)
    cos_inc = np.zeros(n)
    label = np.zeros(n, dtype=np.int16)

    dz = d_w[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_g = (RUNWAY_Z - O[:, 2]) / dz
    ok = (dz < -1e-9) & (t_g > 0)
    t_best[ok] = t_g[ok]
    cos_inc[ok] = -dz[ok]
    hit_g = O[ok] + d_w[ok] * t_g[ok, None]
    refl[ok] = ground_reflectivity(hit_g[:, 0], hit_g[:, 1])

    for tg, pos in zip(TARGETS, tpos):
        if tg["cls"] in PAINTED_CLASSES:
            continue
        p = pos + toff[:, None] * tg["vel"]                         # target moves during the scan
        t1, t2 = (p - tg["size"] / 2 - O) / d_safe, (p + tg["size"] / 2 - O) / d_safe
        tmin = np.minimum(t1, t2)
        tn = tmin.max(axis=1)
        tf = np.maximum(t1, t2).min(axis=1)
        hit = (tn <= tf) & (tn > 0) & (tn < t_best)
        if not hit.any():
            continue
        t_best[hit] = tn[hit]
        face_axis = tmin[hit].argmax(axis=1)                        # slab entered last = hit face
        cos_inc[hit] = np.abs(d_w[hit, face_axis])
        refl[hit] = LIDAR_REFLECTIVITY.get(tg["cls"], 0.3)
        label[hit] = tg["id"]

    for p in SOLID_PARTS:                                           # airport buildings / aircraft / lights
        if np.linalg.norm(p.c - o) - p.radius > LIDAR_MAX_RANGE:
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
        label[hit] = SCENERY_ID_BY_MODEL.get(p.model, 0)

    valid = np.isfinite(t_best) & (t_best >= 1.0) & (t_best <= LIDAR_MAX_RANGE)
    # probability of a return: link budget ~ refl * cos / R^2 -> range limit for this surface
    r_lim = LIDAR_MAX_RANGE * np.sqrt(np.clip(refl * cos_inc, 1e-6, None) / 0.8)
    with np.errstate(over="ignore"):
        p_det = (1.0 - LIDAR_DROPOUT) / (1.0 + np.exp((t_best - r_lim) / (0.05 * r_lim + 1.0)))
    valid &= rng.random(n) < np.where(valid, p_det, 0.0)

    if not valid.any():
        return (np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int16),
                np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int16))
    t = t_best[valid]
    t = t + rng.normal(0.0, LIDAR_RANGE_SIGMA + LIDAR_RANGE_SIGMA_PER_M * t)
    hit_w = O[valid] + d_w[valid] * t[:, None]
    pts_s = (hit_w - o) @ R_ws                                      # frame-time sensor pose
    inten = refl[valid] * cos_inc[valid] * (1.0 + rng.normal(0.0, 0.05, len(t)))
    inten = np.clip(inten + rng.normal(0.0, 0.01 + 0.03 * t / LIDAR_MAX_RANGE), 0.0, 1.0)
    return (np.column_stack([pts_s, inten]).astype(np.float32), ring_rays[valid],
            toff[valid].astype(np.float32), label[valid])


# ======================================================================
# Radar
# ======================================================================
def _wrap(v, half):
    """Wrap a velocity into [-half, half) (Doppler aliasing)."""
    return (v + half) % (2.0 * half) - half


def _sensor_az_el(p_w, o, R_ws):
    s = to_sensor(p_w, o, R_ws)[0]
    r = float(np.linalg.norm(s))
    return (math.degrees(math.atan2(s[1], s[0])),
            math.degrees(math.asin(max(-1.0, min(1.0, s[2] / r)))))


def beam_gain(cfg, az, el, straddle=True):
    """Two-way pattern factor (linear): Gaussian TX illumination x RX element scan loss
    x RX straddle between digitally formed beams (spaced at half a beamwidth)."""
    db = -GAUSS_BEAM_DB * ((az / cfg["tx_az_bw"]) ** 2 + (el / cfg["tx_el_bw"]) ** 2)
    c = max(math.cos(math.radians(az)) * math.cos(math.radians(el)), 1e-3)
    db += 10.0 * cfg["scan_exp"] * math.log10(c)
    if straddle:
        d_az = math.remainder(az, cfg["rx_az_bw"] / 2.0)
        d_el = math.remainder(el, cfg["rx_el_bw"] / 2.0)
        db -= GAUSS_BEAM_DB * ((d_az / cfg["rx_az_bw"]) ** 2 + (d_el / cfg["rx_el_bw"]) ** 2)
    return 10.0 ** (db / 10.0)


def propagation_factor(r, rain_rate):
    """Two-way atmospheric + rain attenuation (linear, <= 1)."""
    gamma = ATM_LOSS_DB_PER_KM + (RAIN_K * rain_rate ** RAIN_ALPHA if rain_rate > 0 else 0.0)
    return 10.0 ** (-2.0 * gamma * r / 1000.0 / 10.0)


MOTION_LOSS = True          # --no-motion-loss turns it off (reproduces the earlier datasets)


def motion_loss(cfg, r, vr, v_rel):
    """Coherent-integration loss from target motion during the CPI (linear, <= 1).
    Range migration: the target moves |vr| * T_cpi, i.e. D_r = |vr| T / dR range cells, so its
    energy spreads over ~sqrt(1 + D_r^2) cells. Doppler migration: the range rate itself changes by
    a_r = (|v_rel|^2 - vr^2) / r (geometry, constant velocities), i.e. D_v = |a_r| T / dv Doppler
    cells. The target traces one line across the range-Doppler map, so its energy spreads over
    ~sqrt(1 + D_r^2 + D_v^2) cells: Loss = 1 / sqrt(1 + D_r^2 + D_v^2). Fitted to and checked against the MATLAB
    sample-level FMCW simulation (matlab/signal_level_radar_check.m): ~3 dB at 70 m/s closing."""
    if not MOTION_LOSS:
        return 1.0
    d_r = abs(vr) * cfg["cpi_s"] / cfg["range_res"]
    a_r = max(float(np.dot(v_rel, v_rel)) - vr * vr, 0.0) / max(r, 1.0)
    d_v = a_r * cfg["cpi_s"] / cfg["vel_res"]
    return 1.0 / math.sqrt(1.0 + d_r * d_r + d_v * d_v)


def surface_at(x, y):
    return "asphalt" if (0.0 <= x <= 3200.0 and abs(y) <= 30.0) else "grass"


def _clutter_grid(cfg, o, R_ws, ac_vel, r, bearing, rain_rate):
    """Vectorised constant-gamma ground-clutter model for one resolution cell per element.
    r: slant range [m], bearing: world azimuth [rad] (arrays of equal shape).
    Returns cnr (clutter-to-noise ratio per cell, before RX-elevation and Doppler selection),
    el_g (sensor elevation of the ground patch, deg), v_c (clutter radial velocity) and sig_c
    (clutter Doppler spread). cnr = 0 where the ground is not reached at that range."""
    r = np.asarray(r, dtype=float)
    bearing = np.asarray(bearing, dtype=float)
    h = o[2] - RUNWAY_Z
    ok = r > h
    rr = np.where(ok, r, h + 1.0)
    psi = np.arcsin(h / rr)                                        # grazing angle (flat earth)
    d = np.sqrt(rr ** 2 - h ** 2)
    gp = np.stack([o[0] + d * np.cos(bearing), o[1] + d * np.sin(bearing),
                   np.full_like(d, RUNWAY_Z)], axis=-1)            # ground patch
    asphalt = (gp[..., 0] >= 0.0) & (gp[..., 0] <= 3200.0) & (np.abs(gp[..., 1]) <= 30.0)
    gamma = np.where(asphalt, 10 ** (CLUTTER_GAMMA_DB["asphalt"] / 10), 10 ** (CLUTTER_GAMMA_DB["grass"] / 10))
    spread = np.where(asphalt, CLUTTER_SPREAD_MPS["asphalt"], CLUTTER_SPREAD_MPS["grass"])
    th_az, th_el = math.radians(cfg["rx_az_bw"]), math.radians(cfg["rx_el_bw"])
    area = np.minimum(rr * th_az * cfg["range_res"] / np.cos(psi),          # pulse-limited
                      rr * rr * th_az * th_el / np.maximum(np.sin(psi), 1e-6))  # beam-limited
    s = (gp - o) @ R_ws
    az_g = np.degrees(np.arctan2(s[..., 1], s[..., 0]))
    el_g = np.degrees(np.arcsin(np.clip(s[..., 2] / rr, -1.0, 1.0)))
    gain_db = -GAUSS_BEAM_DB * ((az_g / cfg["tx_az_bw"]) ** 2 + (el_g / cfg["tx_el_bw"]) ** 2)
    gain_db += 10.0 * cfg["scan_exp"] * np.log10(
        np.maximum(np.cos(np.radians(az_g)) * np.cos(np.radians(el_g)), 1e-3))
    cnr = (cfg["snr_unit"] / rr ** 4 * 10 ** (gain_db / 10) * propagation_factor(rr, rain_rate)
           * gamma * np.sin(psi) * area)
    los = (gp - o) / rr[..., None]
    v_c = -(los @ ac_vel)                                          # stationary ground
    speed = float(np.linalg.norm(ac_vel))
    sin_a = np.sqrt(np.clip(1.0 - (v_c / speed) ** 2, 0.0, None)) if speed > 0 else np.zeros_like(rr)
    sig_c = np.hypot(spread, speed * sin_a * th_az / 2.355)        # intrinsic + beam-width spread
    return np.where(ok, cnr, 0.0), el_g, v_c, sig_c


def clutter_cnr(cfg, o, R_ws, ac_vel, rel_w, r, el, vr, rain_rate):
    """Clutter-to-noise ratio in the target's range / angle / Doppler resolution cell."""
    bearing = math.atan2(rel_w[1], rel_w[0])
    cnr, el_g, v_c, sig_c = (float(x) for x in _clutter_grid(cfg, o, R_ws, ac_vel, r, bearing, rain_rate))
    if cnr <= 0.0:
        return 0.0
    cnr *= 10.0 ** (-GAUSS_BEAM_DB * ((el_g - el) / cfg["rx_el_bw"]) ** 2 / 10.0)  # RX elevation beam
    dv = _wrap(vr - v_c, cfg["v_unamb"])
    frac = cfg["vel_res"] * math.exp(-0.5 * (dv / sig_c) ** 2) / (math.sqrt(2 * math.pi) * sig_c)
    return cnr * min(1.0, frac + DOPPLER_SIDELOBE)


def multipath_factor(cfg, o, R_ws, p, el):
    """Two-way two-ray propagation factor |F_tx|^2 |F_rx|^2 over flat ground.
    Reflection coefficient -|Gamma| * roughness loss; the image ray is weighted by the TX
    illumination and the RX elevation beam (pointed at the target)."""
    h_r, h_t = o[2] - RUNWAY_Z, p[2] - RUNWAY_Z
    if h_t <= 0.0 or h_r <= 0.0:
        return 1.0
    dh = math.hypot(p[0] - o[0], p[1] - o[1])
    r_dir, r_ref = math.hypot(dh, h_r - h_t), math.hypot(dh, h_r + h_t)
    psi = math.atan2(h_r + h_t, dh)
    k = h_r / (h_r + h_t)                                          # specular point
    surf = surface_at(o[0] + k * (p[0] - o[0]), o[1] + k * (p[1] - o[1]))
    rough = math.exp(-2.0 * (2 * math.pi * SURFACE_RMS_HEIGHT_M[surf] * math.sin(psi) / LAMBDA) ** 2)
    gamma = -MULTIPATH_GAMMA[surf] * rough
    _, el_i = _sensor_az_el(np.array([p[0], p[1], 2 * RUNWAY_Z - p[2]]), o, R_ws)
    g_tx = 10.0 ** (-GAUSS_BEAM_DB * (el_i ** 2 - el ** 2) / cfg["tx_el_bw"] ** 2 / 20.0)
    g_rx = 10.0 ** (-GAUSS_BEAM_DB * ((el_i - el) / cfg["rx_el_bw"]) ** 2 / 20.0)
    ph = complex(math.cos(2 * math.pi * (r_ref - r_dir) / LAMBDA), -math.sin(2 * math.pi * (r_ref - r_dir) / LAMBDA))
    return abs(1 + gamma * g_tx * ph) ** 2 * abs(1 + gamma * g_rx * ph) ** 2


_SCATTERERS = {}


def scatterer_offsets(tg):
    """Fixed body-frame scatterer offsets: large targets get several independent scatterers."""
    if tg["id"] not in _SCATTERERS:
        k = int(np.clip(round(float(np.max(tg["size"])) / SCATTERER_SPACING_M), 1, 12))
        srng = np.random.default_rng(1000 + tg["id"])
        _SCATTERERS[tg["id"]] = (np.zeros((1, 3)) if k == 1
                                 else srng.uniform(-0.5, 0.5, (k, 3)) * tg["size"])
    return _SCATTERERS[tg["id"]]


class RcsFluctuation:
    """Swerling 1 / 3 RCS with frame-to-frame correlation set by aspect change.
    Complex scatterer amplitudes follow an AR(1) process with rho = exp(-d_aspect / theta_dec),
    theta_dec = lambda / (2 L) (L = largest target dimension)."""

    def __init__(self, rng):
        self.rng = rng
        self.state = {}

    def _cn(self, n):
        return (self.rng.normal(size=n) + 1j * self.rng.normal(size=n)) / math.sqrt(2.0)

    @staticmethod
    def mean_rcs(tg, los):
        if "rcs_side_dbsm" not in tg:
            return 10.0 ** (tg["rcs_dbsm"] / 10.0)
        hd = math.radians(tg["heading_deg"])
        phi = math.atan2(-los[0] * math.sin(hd) + los[1] * math.cos(hd),
                         los[0] * math.cos(hd) + los[1] * math.sin(hd))
        front, side = 10.0 ** (tg["rcs_front_dbsm"] / 10.0), 10.0 ** (tg["rcs_side_dbsm"] / 10.0)
        return front * math.cos(phi) ** 2 + side * math.sin(phi) ** 2

    def sample(self, key, tg, pos, radar_pos, n_scat=1):
        """Instantaneous RCS [m^2] of one of n_scat scatterers sharing the target's mean RCS."""
        los = (radar_pos - pos) / np.linalg.norm(radar_pos - pos)      # target -> radar
        n = 2 if (n_scat == 1 and SWERLING_CASE.get(tg["cls"], 1) == 3) else 1
        prev = self.state.get(key)
        if prev is None:
            amps = self._cn(n)
        else:
            d_aspect = math.acos(max(-1.0, min(1.0, float(np.dot(los, prev[1])))))
            rho = math.exp(-d_aspect / (LAMBDA / (2.0 * float(np.max(tg["size"])))))
            amps = rho * prev[0] + math.sqrt(1.0 - rho * rho) * self._cn(n)
        self.state[key] = (amps, los)
        return self.mean_rcs(tg, los) / n_scat * float(np.mean(np.abs(amps) ** 2))


def radar_scan(cfg, o, R_ws, ac_vel, tpos, rng, fluct, rain_rate=0.0):
    """Returns (detections [N x 7], association [N] true target id, 0 = false alarm)."""
    cand = []

    def measure(c):
        sinr = max(c["sinr"], 1.0)
        s2 = math.sqrt(2.0 * sinr)
        r_m = c["r"] + rng.normal(0, math.hypot(cfg["range_res"] / s2, cfg["floor_r"]))
        az_m = c["az"] + rng.normal(0, math.hypot(cfg["rx_az_bw"] / (1.6 * s2), cfg["floor_ang"]))
        el_m = c["el"] + rng.normal(0, math.hypot(cfg["rx_el_bw"] / (1.6 * s2), cfg["floor_ang"]))
        v_m = _wrap(c["vr"] + rng.normal(0, math.hypot(cfg["vel_res"] / s2, cfg["floor_v"])), cfg["v_unamb"])
        # RCS estimate: the radar knows its own beam and a standard atmosphere, not the multipath
        sig_est = max(c["z"] - 1.0, 1e-3) * c["noise_pow"]
        return [r_m, az_m, el_m, v_m, 10.0 * math.log10(sig_est / c["k_est"]), 10.0 * math.log10(c["z"])]

    objects = list(zip(TARGETS, tpos)) + [(sc, sc["pos"]) for sc in SCENERY_RADAR]
    for tg, pos in objects:
        if tg["cls"] in PAINTED_CLASSES:
            continue                                   # flat paint has no meaningful RCS
        offs = scatterer_offsets(tg)
        for j, off in enumerate(offs):
            p = pos + off
            rel_w = p - o
            r = float(np.linalg.norm(rel_w))
            if not cfg["min_range"] <= r <= cfg["max_range"]:
                continue
            az, el = _sensor_az_el(p, o, R_ws)
            if abs(az) > cfg["az_fov"] or abs(el) > cfg["el_fov"]:
                continue
            rcs = fluct.sample((cfg["name"], tg["id"], j), tg, p, o, len(offs))
            k_est = cfg["snr_unit"] / r ** 4 * beam_gain(cfg, az, el) * propagation_factor(r, rain_rate)
            v_rel = tg["vel"] - ac_vel
            vr = float(np.dot(rel_w, v_rel) / r)                      # negative = closing
            # motion loss is a processing loss: it lowers the SNR (and therefore Pd and the
            # reported RCS, as in a real radar without motion compensation); k_est stays the
            # radar-equation calibration the radar would use.
            snr = k_est * multipath_factor(cfg, o, R_ws, p, el) * rcs * motion_loss(cfg, r, vr, v_rel)
            noise_pow = 1.0 + clutter_cnr(cfg, o, R_ws, ac_vel, rel_w, r, el, vr, rain_rate)  # (N+C)/N
            a = math.sqrt(snr) * np.exp(1j * rng.uniform(0, 2 * math.pi)) + math.sqrt(noise_pow) * \
                (rng.normal() + 1j * rng.normal()) / math.sqrt(2.0)
            z = abs(a) ** 2 / noise_pow                               # CFAR-normalised power
            if z < cfg["threshold"]:
                continue                                              # missed detection
            cand.append(dict(r=r, az=az, el=el, vr=vr, z=z, noise_pow=noise_pow, k_est=k_est,
                             sinr=snr / noise_pow, tid=tg["id"]))

    # Scatterers in the same range / angle / Doppler resolution cell cannot be separated:
    # keep the strongest one per cell.
    kept = []
    for c in sorted(cand, key=lambda c: -c["z"]):
        if not any(abs(c["r"] - k["r"]) < cfg["range_res"] and abs(c["az"] - k["az"]) < cfg["rx_az_bw"] / 2
                   and abs(c["el"] - k["el"]) < cfg["rx_el_bw"] / 2
                   and abs(_wrap(c["vr"] - k["vr"], cfg["v_unamb"])) < cfg["vel_res"] for k in kept):
            kept.append(c)
    rows = [measure(c) for c in kept]
    assoc = [c["tid"] for c in kept]

    # Thermal false alarms: Poisson count, uniform over the search volume
    for _ in range(rng.poisson(cfg["fa_per_frame"])):
        r = rng.uniform(cfg["min_range"], cfg["max_range"])
        az = rng.uniform(-cfg["az_fov"], cfg["az_fov"])
        el = rng.uniform(-cfg["el_fov"], cfg["el_fov"])
        z = cfg["threshold"] + rng.exponential(1.0)                   # exceedance above threshold
        k_r = cfg["snr_unit"] / r ** 4 * beam_gain(cfg, az, el) * propagation_factor(r, rain_rate)
        rows.append([r, az, el, rng.uniform(-cfg["v_unamb"], cfg["v_unamb"]),
                     10.0 * math.log10((z - 1.0) / k_r), 10.0 * math.log10(z)])
        assoc.append(0)

    if not rows:
        return np.empty((0, 7)), np.empty((0,), dtype=np.int32)
    order = np.argsort([row[0] for row in rows])                      # radar reports by range
    dets = np.array([[k + 1, *rows[i]] for k, i in enumerate(order)], dtype=np.float64)
    return dets, np.array([assoc[i] for i in order], dtype=np.int32)


RD_BEAMS_AZ_DEG = np.arange(-59.0, 60.0, 2.0)                         # RX beams across +/-60 deg
RD_RANGE_AXIS = (np.arange(RD_RANGE_BINS) + 0.5) * RADAR_NEAR["max_range"] / RD_RANGE_BINS
RD_VEL_AXIS = (np.arange(RD_DOPPLER_BINS) + 0.5) / RD_DOPPLER_BINS * 2 * RD_VEL_MAX - RD_VEL_MAX


def range_doppler_map(cfg, dets, o, R_ws, ac_vel, rng, rain_rate=0.0):
    """Near-mode range-Doppler map [Doppler x range], linear power relative to thermal noise,
    maximum over the receive beams. Contains the ground-clutter ridge (Doppler = -V cos(angle)
    of each beam), Doppler-sidelobe leakage, exponential speckle and the detections."""
    az = np.radians(RD_BEAMS_AZ_DEG)
    d_w = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=-1) @ R_ws.T
    B, Rr = np.meshgrid(np.arctan2(d_w[:, 1], d_w[:, 0]), RD_RANGE_AXIS, indexing="ij")
    cnr, _, v_c, sig_c = _clutter_grid(cfg, o, R_ws, ac_vel, Rr, B, rain_rate)   # (beams, ranges)
    bin_w = 2 * RD_VEL_MAX / RD_DOPPLER_BINS
    dv = np.maximum(np.abs(RD_VEL_AXIS[None, None, :] - v_c[..., None]) - bin_w / 2, 0.0)
    peak = np.minimum(1.0, cfg["vel_res"] / (math.sqrt(2 * math.pi) * sig_c))[..., None]
    clut = cnr[..., None] * (peak * np.exp(-0.5 * (dv / sig_c[..., None]) ** 2) + DOPPLER_SIDELOBE)
    floor = 1.0 + clut.max(axis=0).T                                   # (Doppler, range)
    rd = floor * rng.exponential(1.0, size=floor.shape)
    for d in dets:
        r_bin = int(np.clip(d[1] / cfg["max_range"] * RD_RANGE_BINS, 0, RD_RANGE_BINS - 1))
        v_bin = int(np.clip((d[4] + RD_VEL_MAX) / (2 * RD_VEL_MAX) * RD_DOPPLER_BINS, 0, RD_DOPPLER_BINS - 1))
        rd[v_bin, r_bin] += 10.0 ** (min(d[6], 70.0) / 10.0) * floor[v_bin, r_bin]
    return rd.astype(np.float32)


# ======================================================================
# Main
# ======================================================================
def radar_metadata(cfg, rain_rate):
    return {"CarrierFreq_Hz": RADAR_FREQ_HZ, "Wavelength_m": LAMBDA,
            "MinRange_m": cfg["min_range"], "MaxRange_m": cfg["max_range"],
            "AzimuthFOV_deg": np.array([-cfg["az_fov"], cfg["az_fov"]]),
            "ElevationFOV_deg": np.array([-cfg["el_fov"], cfg["el_fov"]]),
            "AvgPower_W": cfg["p_avg_w"], "CPI_s": cfg["cpi_s"], "PRF_Hz": cfg["prf_hz"],
            "Bandwidth_Hz": cfg["bandwidth_hz"], "TxBeamwidth_deg": np.array([cfg["tx_az_bw"], cfg["tx_el_bw"]]),
            "RxBeamwidth_deg": np.array([cfg["rx_az_bw"], cfg["rx_el_bw"]]),
            "TxGain_dB": 10 * math.log10(cfg["gt"]), "RxGain_dB": 10 * math.log10(cfg["gr"]),
            "NoiseFigure_dB": cfg["nf_db"], "SystemLoss_dB": cfg["loss_db"], "Pfa": cfg["pfa"],
            "Threshold_dB": 10 * math.log10(cfg["threshold"]),
            "RangeResolution_m": cfg["range_res"], "VelocityRes_mps": cfg["vel_res"],
            "UnambiguousVelocity_mps": cfg["v_unamb"], "UnambiguousRange_m": cfg["r_unamb"],
            "ExpectedFalseAlarmsPerFrame": cfg["fa_per_frame"], "RainRate_mmh": rain_rate,
            "MotionLoss": int(MOTION_LOSS),
            "ClutterGamma_dB": np.array([CLUTTER_GAMMA_DB["asphalt"], CLUTTER_GAMMA_DB["grass"]])}


def main():
    default_dataset_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset"))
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
    args = ap.parse_args()
    global MOTION_LOSS
    MOTION_LOSS = not args.no_motion_loss

    # Scenario: own RNG streams so sensor noise and scenario draws stay independent
    scen = make_scenario(np.random.default_rng([args.seed, 1]), args.nominal_flight)
    if not args.nominal_flight:
        randomize_targets(np.random.default_rng([args.seed, 2]))
    if args.rain_rate is not None:
        scen["rain_rate_mmh"] = args.rain_rate
    if args.visibility_km is not None:
        scen["visibility_km"] = args.visibility_km
    args.rain_rate, args.visibility_km = scen["rain_rate_mmh"], scen["visibility_km"]
    globals()["CAMERA_VISIBILITY_KM"] = args.visibility_km
    disturbance = FlightDisturbance(np.random.default_rng([args.seed, 3]), scen)

    rng = np.random.default_rng(args.seed)
    fluct = RcsFluctuation(rng)
    out = args.out
    dirs = {k: os.path.join(out, k) for k in ("camera", "lidar", "radar_near", "radar_far", "ground_truth")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    print("=" * 66)
    print("  AUTONOMOUS AIRCRAFT MULTI-MODAL DATASET GENERATION")
    print(f"  Target Frames: {args.max_frames if args.max_frames > 0 else 'Full Landing & Stop'}")
    print(f"  Output Directory: {out}")
    print(f"  Scenario: {'NOMINAL (Gazebo replay)' if scen['nominal'] else 'randomised'} | "
          f"wind {scen['wind_speed_mps']:.1f} m/s from {scen['wind_from_deg']:.0f} deg, "
          f"GS {scen['ground_speed_mps']:.1f} m/s, glide {scen['glide_deg']:.2f} deg, "
          f"turb {scen['turbulence']}, rain {scen['rain_rate_mmh']:.1f} mm/h, vis {scen['visibility_km']:.0f} km")
    print("=" * 66)

    K_matrix = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
    sio.savemat(os.path.join(out, "calibration_metadata.mat"), {
        "Conventions": {"Frame": "X forward, Y left, Z up", "Pitch": "+pitch = nose down (Gazebo)",
                        "SensorTilt_deg": 3.0, "T_body": "sensor-to-body 4x4",
                        "RangeRate": "negative = closing"},
        "Camera": {"K": K_matrix, "Resolution": np.array([CAM_H, CAM_W]), "HFOV_deg": 70.0, "T_body": T_CAM},
        "LiDAR": {"Channels": LIDAR_CHANNELS, "SamplesPerChannel": args.lidar_az,
                  "MaxRange_m": LIDAR_MAX_RANGE, "AzimuthFOV_deg": np.array(LIDAR_AZ_DEG),
                  "ElevationFOV_deg": np.array(LIDAR_EL_DEG), "RangeSigma_m": LIDAR_RANGE_SIGMA,
                  "RangeSigmaPerMetre": LIDAR_RANGE_SIGMA_PER_M, "DropoutProb": LIDAR_DROPOUT,
                  "MaxRangeReflectivity": 0.8, "ScanDuration_s": DT,
                  "Intensity": "calibrated reflectivity x cos(incidence), 0..1",
                  "MotionCompensated": "no (time_offset per point is relative to the frame timestamp)",
                  "PointSource": "ray-cast only (ground plane, target boxes, SDF scenery); no artificial fill points",
                  "Label": "0 = ground/pavement/paint, 1-99 = target id, >=100 = scenery (see dataset_summary radar_scenery_ids)",
                  "T_body": T_LIDAR},
        "CameraEffects": {"Enabled": int(not args.no_camera_effects), "Visibility_km": args.visibility_km},
        "CameraImageSource": IMAGE_SOURCE,
        "RadarNear": {**radar_metadata(RADAR_NEAR, args.rain_rate),
                      "DopplerAxis_mps": np.array([-RD_VEL_MAX, RD_VEL_MAX]), "T_body": T_RADAR_NEAR},
        "RadarFar": {**radar_metadata(RADAR_FAR, args.rain_rate), "T_body": T_RADAR_FAR},
        "Scenario": {k: (np.array(v) if isinstance(v, list) else v) for k, v in scen.items()},
        "RadarDetectionColumns": "det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db",
    })
    print("[SUCCESS] Exported calibration_metadata.mat")
    for cfg, ref_rcs in ((RADAR_NEAR, 0.0), (RADAR_FAR, 10.0)):
        snr = (cfg["snr_unit"] / cfg["max_range"] ** 4 * 10 ** (ref_rcs / 10)
               * propagation_factor(cfg["max_range"], args.rain_rate))
        pd = cfg["pfa"] ** (1.0 / (1.0 + snr))                        # Swerling 1, noise-limited
        print(f"[RADAR {cfg['name']:>4}] {ref_rcs:+.0f} dBsm at {cfg['max_range']:.0f} m: SNR {10*math.log10(snr):5.1f} dB, "
              f"Pd {pd:.2f} | dR {cfg['range_res']:.2f} m, dv {cfg['vel_res']:.3f} m/s, "
              f"v_unamb +/-{cfg['v_unamb']:.1f} m/s, FA/frame {cfg['fa_per_frame']:.2f}")
    v_ref = scen["ground_speed_mps"]
    print(f"[RADAR] motion loss {'ON' if MOTION_LOSS else 'OFF'}: a target closing at {v_ref:.0f} m/s loses "
          f"{-10*math.log10(motion_loss(RADAR_NEAR, 1000.0, -v_ref, np.array([-v_ref, 0, 0]))):.1f} dB (near) / "
          f"{-10*math.log10(motion_loss(RADAR_FAR, 1000.0, -v_ref, np.array([-v_ref, 0, 0]))):.1f} dB (far) "
          f"on top of the link budget above")

    traj = LandingTrajectory(scen["ground_speed_mps"], scen["glide_deg"])
    summary, frame_idx, hold = [], 0, 0
    print("[INFO] Generating synchronized multi-modal sensor frames...")

    while True:
        if args.max_frames and frame_idx >= args.max_frames:
            break
        st = disturbance.apply(traj.step(DT))
        frame_idx += 1
        tpos = targets_at(st["t"])

        # --- Camera ---
        cam_o, cam_R = sensor_pose(st["pos"], st["rpy"], T_CAM)
        img, boxes_2d, boxes_3d = render_camera(st, tpos, args.overlay, frame_idx, rng,
                                                effects=not args.no_camera_effects)
        cv2.imwrite(os.path.join(dirs["camera"], f"frame_{frame_idx:04d}.png"), img)

        # --- LiDAR (saves points [N x 4] and ring [1 x N]) ---
        l_o, l_R = sensor_pose(st["pos"], st["rpy"], T_LIDAR)
        pts, ring, toff, lab = lidar_scan(l_o, l_R, tpos, rng, args.lidar_az, st["vel"])
        sio.savemat(os.path.join(dirs["lidar"], f"lidar_{frame_idx:04d}.mat"),
                    {"points": pts, "ring": ring, "time_offset": toff, "label": lab}, do_compression=True)

        # --- Radars (Near saves detections [N x 7] and range_doppler_map [64 x 128]) ---
        n_o, n_R = sensor_pose(st["pos"], st["rpy"], T_RADAR_NEAR)
        near, near_assoc = radar_scan(RADAR_NEAR, n_o, n_R, st["vel"], tpos, rng, fluct, args.rain_rate)
        sio.savemat(os.path.join(dirs["radar_near"], f"radar_near_{frame_idx:04d}.mat"),
                    {"detections": near,
                     "range_doppler_map": range_doppler_map(RADAR_NEAR, near, n_o, n_R, st["vel"], rng,
                                                            args.rain_rate),
                     "rd_range_axis_m": RD_RANGE_AXIS, "rd_velocity_axis_mps": RD_VEL_AXIS})
        f_o, f_R = sensor_pose(st["pos"], st["rpy"], T_RADAR_FAR)
        far, far_assoc = radar_scan(RADAR_FAR, f_o, f_R, st["vel"], tpos, rng, fluct, args.rain_rate)
        sio.savemat(os.path.join(dirs["radar_far"], f"radar_far_{frame_idx:04d}.mat"), {"detections": far})

        # --- Ground truth ---
        sio.savemat(os.path.join(dirs["ground_truth"], f"gt_{frame_idx:04d}.mat"), {
            "frame_idx": frame_idx, "timestamp": st["t"], "phase": st["phase_str"],
            "aircraft_pos": st["pos"], "aircraft_vel": st["vel"], "aircraft_rpy": st["rpy"],
            "target_ids": np.array([tg["id"] for tg in TARGETS]), "target_pos": np.array(tpos),
            "boxes_3d": np.array(boxes_3d, dtype=np.float64) if boxes_3d else np.empty((0, 7)),
            # [id, u1, v1, u2, v2, visible_fraction] -- amodal box, visible_fraction = 1 - occlusion
            "boxes_2d": np.array(boxes_2d, dtype=np.float64) if boxes_2d else np.empty((0, 6)),
            # true id of each radar detection row (0 = false alarm, >= 100 = airport scenery)
            "radar_near_assoc": near_assoc.astype(np.float64),
            "radar_far_assoc": far_assoc.astype(np.float64),
        })

        summary.append({"frame": frame_idx, "time_s": round(st["t"], 2), "phase": st["phase_str"],
                        "x_m": round(float(st["pos"][0]), 1), "z_m": round(float(st["pos"][2]), 2),
                        "vx_mps": round(float(st["vel"][0]), 2), "vz_mps": round(float(st["vel"][2]), 2),
                        "near_radar_dets": len(near), "near_radar_false_alarms": int((near_assoc == 0).sum()),
                        "far_radar_dets": len(far), "far_radar_false_alarms": int((far_assoc == 0).sum()),
                        "near_radar_target_ids": sorted(int(i) for i in near_assoc if i > 0),
                        "far_radar_target_ids": sorted(int(i) for i in far_assoc if i > 0),
                        "lidar_points": int(len(pts))})

        if frame_idx % 50 == 0 or frame_idx == args.max_frames:
            print(f"  -> Frame {frame_idx:04d}: X={st['pos'][0]:7.1f} m, Z={st['pos'][2]:6.2f} m, "
                  f"Vx={st['vel'][0]:5.1f} m/s, LiDAR={len(pts):5d} pts, RadarNear={len(near)} [{st['phase_str']}]")

        if traj.phase == 4:
            hold += 1
            if hold >= args.hold_frames:
                break

    with open(os.path.join(out, "dataset_summary.json"), "w") as f:
        json.dump({
            "dataset_name": "Autonomous Aircraft Landing Multi-Modal Benchmark",
            "total_frames": frame_idx, "frequency_hz": 1.0 / DT, "duration_s": round(frame_idx * DT, 2),
            "sensors": ["Camera_1080p", "LiDAR_32Layer", "RadarNear_1Nm", "RadarFar_20Nm"],
            "camera_image_source": IMAGE_SOURCE,
            "lidar_point_source": "ray-cast only, no artificial fill points; per-point 'label' in each lidar_*.mat",
            "scenario": scen,
            "radar_scenery_ids": {int(sc["id"]): sc["name"] for sc in SCENERY_RADAR},
            "targets": [{**tg, "pos": tg["pos"].tolist(), "size": tg["size"].tolist(),
                         "vel": tg["vel"].tolist()} for tg in TARGETS],
            "sample_frames": summary[::50],
        }, f, indent=2)

    print(f"\n[DONE] {frame_idx} synchronized multi-modal frames saved to {out}")


if __name__ == "__main__":
    main()
