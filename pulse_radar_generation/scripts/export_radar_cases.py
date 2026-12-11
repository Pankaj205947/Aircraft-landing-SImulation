#!/usr/bin/env python3
"""
Export the radar SNR / SINR terms, exactly as the generator computes them, for an independent
recomputation in MATLAB (matlab/crosscheck_radar_nonideal.m).

Ideal-case SNR (boresight, clear air) is already checked by crosscheck_radar_equation.m. This
script covers the NON-IDEAL terms:
  F  atmosphere: clear air + rain inside the full SNR
  G  antenna: Gaussian TX/RX beam, RX straddle, element scan loss
  H  multipath: two-ray propagation factor over asphalt / grass (+ two range sweeps for a plot)
  I  clutter: grazing angle, cell area, sigma_c, CNR, Doppler selection
  J  end to end: every term for every target in real dataset frames (Near and Far), plus SINR
  K  motion loss for the same frames (compared with the MATLAB IQ simulation)

Output: pulse_radar_generation/results/crosschecks/radar_nonideal_cases.json. Nothing in the generator is changed.

Usage: python3 scripts/export_radar_cases.py [--dataset DIR] [--out FILE] [--seed 42]
"""
import argparse
import copy
import json
import math
import os
import sys

import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")          # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts"))   # landing_sim package (apply python_generator/ first)
from landing_sim.flight import AircraftState                                   # noqa: E402
from landing_sim.scene import Scene                                            # noqa: E402
from landing_sim.sensors.radar import (GAUSS_BEAM_DB, Atmosphere, ConstantGammaClutter,  # noqa: E402
                                       NoClutter, NoMultipath, Radar, RcsFluctuation,
                                       TwoRayMultipath, sensor_az_el, wrap)

DB = lambda x: 10.0 * math.log10(max(float(x), 1e-30))                         # noqa: E731
FRAMES_NEAR = [337, 398, 450, 459, 480, 520, 650, 700]
FRAMES_FAR = [1, 100, 200, 300, 400, 450]


def radar(mode, rain=0.0, clutter=None, multipath=None, motion=True):
    f = Radar.near if mode == "near" else Radar.far
    return f(RcsFluctuation(np.random.default_rng(0)), atmosphere=Atmosphere(rain),
             clutter=clutter or ConstantGammaClutter(), multipath=multipath or TwoRayMultipath(),
             motion_loss=motion)


def cfg_dict(rad):
    c = rad.config
    d = c.to_dict()
    d.update(wavelength=c.wavelength, mount=list(rad.mount.translation), tilt_rad=rad.mount.tilt_rad)
    return d


# ------------------------------------------------------------------------------------------ F
def atmosphere_cases():
    out = []
    for mode, ranges in (("near", [500.0, 1000.0, 1852.0]), ("far", [5000.0, 10000.0, 20000.0, 37040.0])):
        for rain in (0.0, 5.0, 20.0, 50.0):
            rad = radar(mode, rain)
            for r in ranges:
                out.append(dict(mode=mode, rain_mmh=rain, range_m=r, rcs_dbsm=0.0,
                                atm_db=DB(rad.atmosphere.factor(r)),
                                snr_db=DB(rad.mean_snr(r, 0.0, atmosphere=True))))
    return out


# ------------------------------------------------------------------------------------------ G
def beam_cases():
    out = []
    for mode in ("near", "far"):
        rad = radar(mode)
        c = rad.config
        offs_az = sorted(set([0.0] + list(np.linspace(-c.az_fov, c.az_fov, 9)) + [c.rx_az_bw / 4, c.rx_az_bw / 2]))
        offs_el = sorted(set([0.0] + list(np.linspace(-c.el_fov, c.el_fov, 7)) + [c.rx_el_bw / 4, c.rx_el_bw / 2]))
        for az in offs_az:
            for el in offs_el:
                tx = -GAUSS_BEAM_DB * ((az / c.tx_az_bw) ** 2 + (el / c.tx_el_bw) ** 2)
                scan = 10.0 * c.scan_exp * math.log10(max(math.cos(math.radians(az)) * math.cos(math.radians(el)), 1e-3))
                out.append(dict(mode=mode, az_deg=float(az), el_deg=float(el), tx_db=tx, scan_db=scan,
                                straddle_db=DB(rad.beam_gain(az, el, True)) - DB(rad.beam_gain(az, el, False)),
                                total_db=DB(rad.beam_gain(az, el, True))))
    return out


# ------------------------------------------------------------------------------------------ H
def mp_factor(rad, scene, o, p, beams=True):
    r = rad
    if not beams:                                    # same physics, beam weighting switched off
        r = copy.copy(rad)
        r.config = copy.copy(rad.config)
        r.config.tx_el_bw = r.config.rx_el_bw = 1e9
    _, el = sensor_az_el(p, o, np.eye(3))
    return TwoRayMultipath().factor(r, scene, o, np.eye(3), p, el)


def multipath_case(rad, scene, mode, o, p):
    rw = scene.runway
    h_r, h_t = o[2] - rw.z, p[2] - rw.z
    dh = math.hypot(p[0] - o[0], p[1] - o[1])
    k = h_r / (h_r + h_t)
    surf = rw.surface_at(o[0] + k * (p[0] - o[0]), o[1] + k * (p[1] - o[1]))
    psi = math.atan2(h_r + h_t, dh)
    rough = math.exp(-2.0 * (2 * math.pi * TwoRayMultipath.RMS_HEIGHT_M[surf] * math.sin(psi) / rad.config.wavelength) ** 2)
    _, el = sensor_az_el(p, o, np.eye(3))
    _, el_i = sensor_az_el(np.array([p[0], p[1], 2 * rw.z - p[2]]), o, np.eye(3))
    return dict(mode=mode, radar_pos=list(map(float, o)), target_pos=list(map(float, p)), surface=surf,
                gamma=-TwoRayMultipath.GAMMA[surf] * rough, el_deg=el, el_image_deg=el_i, runway_z=rw.z,
                factor_db=DB(mp_factor(rad, scene, o, p, True)),
                factor_nobeam_db=DB(mp_factor(rad, scene, o, p, False)))


def multipath_cases(scene):
    near, far = radar("near"), radar("far")
    cases = []
    geoms = [  # (mode, radar x, y, z), (target x, y, z)
        ("near", (-669.6, 0.0, 54.7), (600.0, 16.0, 1.05)),     # approach, vehicle
        ("near", (-247.7, 0.0, 33.2), (380.0, -42.0, 0.8)),     # approach, PAPI (grass)
        ("near", (111.9, -2.5, 13.8), (984.0, 16.0, 1.05)),     # flare, vehicle
        ("near", (111.9, -2.5, 13.8), (380.0, -42.0, 0.8)),
        ("near", (319.3, 0.0, 4.6), (1100.0, 12.0, 0.35)),      # flare, FOD over asphalt
        ("near", (595.3, 0.0, 3.0), (1100.0, 12.0, 0.35)),      # rollout, FOD
        ("near", (595.3, 0.0, 3.0), (1850.0, 440.0, 32.0)),     # rollout, tower
        ("near", (1382.6, 0.0, 3.0), (1850.0, 440.0, 32.0)),
        ("far", (-2930.0, 0.0, 176.0), (9000.0, 250.0, 60.0)),  # far: radio mast
        ("far", (-2930.0, 0.0, 176.0), (17000.0, -700.0, 25.0)),
        ("far", (-1500.0, 0.0, 100.0), (600.0, 16.0, 1.05)),
        ("far", (-500.0, 0.0, 45.0), (1100.0, 12.0, 0.35)),
    ]
    for mode, o, p in geoms:
        cases.append(multipath_case(near if mode == "near" else far, scene, mode, np.array(o), np.array(p)))
    sweeps = []
    for name, mode, o, tgt_y, tgt_z in (("flare: radar 13.8 m, vehicle 1.05 m", "near", (111.9, -2.5, 13.8), 16.0, 1.05),
                                        ("rollout: radar 3.0 m, FOD 0.35 m", "near", (595.3, 0.0, 3.0), 12.0, 0.35)):
        rad = near if mode == "near" else far
        xs = np.linspace(o[0] + 60.0, o[0] + 1850.0, 400)
        pts = [multipath_case(rad, scene, mode, np.array(o), np.array([x, tgt_y, tgt_z])) for x in xs]
        sweeps.append(dict(name=name, mode=mode, radar_pos=list(o), target_y=tgt_y, target_z=tgt_z,
                           x=xs.tolist(), cases=pts))
    return cases, sweeps


# ------------------------------------------------------------------------------------------ I
def clutter_cases(scene):
    out = []
    for mode, h_list, r_list in (("near", [54.7, 13.8, 3.0], [100.0, 300.0, 700.0, 1500.0]),
                                 ("far", [176.0, 54.7], [2000.0, 5000.0, 15000.0, 30000.0])):
        rad = radar(mode)
        c = rad.config
        for h in h_list:
            o = np.array([100.0, 0.0, h + scene.runway.z])
            for r in r_list:
                for bearing_deg in (0.0, 3.0 if mode == "far" else 30.0):
                    b = math.radians(bearing_deg)
                    cnr, el_g, v_c, sig_c = (float(x) for x in rad.clutter.grid(
                        rad, scene, o, np.eye(3), np.array([60.0, 0.0, -2.0]), r, b))
                    psi = math.asin(min(h / r, 1.0))
                    d = math.sqrt(max(r * r - h * h, 0.0))
                    gp = (o[0] + d * math.cos(b), o[1] + d * math.sin(b))
                    asphalt = bool(scene.runway.is_asphalt(gp[0], gp[1]))
                    gamma_db = ConstantGammaClutter.GAMMA_DB["asphalt" if asphalt else "grass"]
                    th_az, th_el = math.radians(c.rx_az_bw), math.radians(c.rx_el_bw)
                    a_pulse = r * th_az * c.range_res / math.cos(psi)
                    a_beam = r * r * th_az * th_el / max(math.sin(psi), 1e-6)
                    area = min(a_pulse, a_beam)
                    out.append(dict(mode=mode, height_m=h, range_m=r, bearing_deg=bearing_deg,
                                    surface="asphalt" if asphalt else "grass", gamma_db=gamma_db,
                                    grazing_deg=math.degrees(psi), area_pulse_m2=a_pulse, area_beam_m2=a_beam,
                                    area_m2=area, sigma0_db=gamma_db + DB(math.sin(psi)),
                                    sigma_c_dbsm=gamma_db + DB(math.sin(psi)) + DB(area),
                                    el_patch_deg=el_g, cnr_db=DB(cnr) if cnr > 0 else None))
    dop = []
    for mode in ("near", "far"):
        c = radar(mode).config
        for dv in (0.0, 0.1, 0.3, 1.0, 3.0):
            for sig in (0.05, 0.25, 1.0, 3.0):
                frac = c.vel_res * math.exp(-0.5 * (dv / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)
                dop.append(dict(mode=mode, dv=dv, sigma=sig, vel_res=c.vel_res,
                                frac_py=min(1.0, frac + ConstantGammaClutter.DOPPLER_SIDELOBE)))
    return out, dop


# ------------------------------------------------------------------------------------------ J, K
def frame_cases(ds, scene, mode, frames):
    out = []
    rad = radar(mode)
    for fr in frames:
        f = os.path.join(ds, "ground_truth", f"gt_{fr:04d}.mat")
        if not os.path.exists(f):
            continue
        g = sio.loadmat(f, squeeze_me=True)
        st = AircraftState(t=float(g["timestamp"]), phase=0, phase_str=str(g["phase"]), flare_u=0.0,
                           pos=np.asarray(g["aircraft_pos"], float), vel=np.asarray(g["aircraft_vel"], float),
                           rpy=np.asarray(g["aircraft_rpy"], float))
        o, R = rad.pose(st)
        tpos = {int(i): np.asarray(p, float) for i, p in zip(np.atleast_1d(g["target_ids"]), np.atleast_2d(g["target_pos"]))}
        objs = [(tg, tpos[tg.id]) for tg in scene.targets if tg.id in tpos] + [(sc, sc.pos) for sc in scene.scenery]
        for tg, p in objs:
            if tg.painted:
                continue
            rel = p - o
            r = float(np.linalg.norm(rel))
            if not rad.config.min_range <= r <= rad.config.max_range:
                continue
            az, el = sensor_az_el(p, o, R)
            if abs(az) > rad.config.az_fov or abs(el) > rad.config.el_fov:
                continue
            v_rel = tg.vel - st.vel
            vr = float(np.dot(rel, v_rel) / r)
            rcs = RcsFluctuation.mean_rcs(tg, (o - p) / r)
            beam = rad.beam_gain(az, el)
            atm = rad.atmosphere.factor(r)
            mp = rad.multipath.factor(rad, scene, o, R, p, el)
            ml = rad.motion_loss(r, vr, v_rel)
            ecl = rad.config.eclipsing(r)                                  # pulse eclipsing (blind zone)
            snr = rad.config.snr_unit / r ** 4 * beam * atm * rcs
            cnr = rad.clutter.cnr(rad, scene, o, R, st.vel, rel, r, el, vr)
            cnr_grid, el_g, v_c, sig_c = (float(x) for x in rad.clutter.grid(
                rad, scene, o, R, st.vel, r, math.atan2(rel[1], rel[0])))
            out.append(dict(mode=mode, frame=fr, target_id=tg.id, target=tg.name, cls=tg.cls,
                            radar_pos=o.tolist(), R_ws=R.tolist(), aircraft_vel=st.vel.tolist(),
                            target_pos=p.tolist(), target_vel=tg.vel.tolist(),
                            range_m=r, az_deg=az, el_deg=el, vr_mps=vr, rcs_dbsm=DB(rcs),
                            beam_db=DB(beam), tx_db=-GAUSS_BEAM_DB * ((az / rad.config.tx_az_bw) ** 2 + (el / rad.config.tx_el_bw) ** 2),
                            atm_db=DB(atm), mp_db=DB(mp), ml_db=DB(ml), ecl_db=DB(ecl),
                            snr_free_db=DB(snr), snr_db=DB(snr * mp * ml * ecl),
                            cnr_db=DB(cnr) if cnr > 0 else None,
                            cnr_cell_db=DB(cnr_grid) if cnr_grid > 0 else None, el_patch_deg=el_g,
                            v_clutter_mps=v_c, sigma_clutter_mps=sig_c,
                            sinr_db=DB(snr * mp * ml * ecl / (1.0 + cnr))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "crosschecks", "radar_nonideal_cases.json"))
    ap.add_argument("--seed", type=int, default=42, help="seed the dataset was generated with")
    a = ap.parse_args()
    scene = Scene()
    scene.randomize(np.random.default_rng([a.seed, 2]))          # same target layout as the dataset
    mp, sweeps = multipath_cases(Scene())
    cl, dop = clutter_cases(Scene())
    res = dict(
        description="Radar SNR/SINR terms as computed by landing_sim (see scripts/export_radar_cases.py)",
        radar_parameters={m: cfg_dict(radar(m)) for m in ("near", "far")},
        constants=dict(gauss_beam_db=GAUSS_BEAM_DB, clear_air_db_per_km=Atmosphere.CLEAR_AIR_DB_PER_KM,
                       rain_k=Atmosphere.RAIN_K, rain_alpha=Atmosphere.RAIN_ALPHA,
                       gamma_db=ConstantGammaClutter.GAMMA_DB, doppler_sidelobe=ConstantGammaClutter.DOPPLER_SIDELOBE,
                       reflection=TwoRayMultipath.GAMMA, rms_height_m=TwoRayMultipath.RMS_HEIGHT_M,
                       runway=dict(x0=scene.runway.x0, x1=scene.runway.x1, half_width=scene.runway.half_width,
                                   z=scene.runway.z)),
        atmosphere=atmosphere_cases(), beam=beam_cases(), multipath=mp, multipath_sweeps=sweeps,
        clutter=cl, doppler=dop,
        frames=frame_cases(a.dataset, scene, "near", FRAMES_NEAR) + frame_cases(a.dataset, scene, "far", FRAMES_FAR))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"{len(res['atmosphere'])} atmosphere, {len(res['beam'])} beam, {len(mp)} multipath "
          f"(+{sum(len(s['cases']) for s in sweeps)} sweep), {len(cl)} clutter, {len(dop)} Doppler, "
          f"{len(res['frames'])} frame-target cases -> {a.out}")


if __name__ == "__main__":
    main()
