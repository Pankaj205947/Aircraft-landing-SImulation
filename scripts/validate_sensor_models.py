#!/usr/bin/env python3
"""
Validation of the sensor and trajectory models in generate_sensor_dataset.py.

It calls the SAME functions the dataset generator uses (radar_scan, LandingTrajectory,
FlightDisturbance, ...) and compares them with closed-form theory:

  R1  Link budget: mean SNR at 1 / 5 / 10 / 37.04 km for reference RCS values.
  R2  Range law: SNR change between ranges = 40 log10(R2/R1) (+ the atmospheric term).
  R3  Detection boundary: range at Pd = 0.5 / 0.9 per RCS (Swerling 1), with a Monte-Carlo
      check of radar_scan() against Pd = Pfa^(1 / (1 + SNR)).
  R4  Velocity sign: closing < 0, receding > 0, and far-mode Doppler aliasing.
  T1  Trajectory: touchdown point / height / sink rate, position-velocity continuity through
      the flare, rollout to a full stop. Nominal replay + 20 randomised scenarios.

Usage:  python3 validate_sensor_models.py [--out DIR] [--trials N]
Writes validation_report.json and validation_*.png to DIR (default ../validation).
Exit code 1 if any check fails.
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_sensor_dataset as G  # noqa: E402

RANGES_M = [1000.0, 5000.0, 10000.0, 37040.0]
RCS_LIST = [-10.0, -5.0, 0.0, 10.0, 20.0, 30.0]
CHECKS = []


def check(name, ok, detail):
    CHECKS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# ----------------------------------------------------------------------------------------------
# Radar helpers
# ----------------------------------------------------------------------------------------------
def mean_snr(cfg, r, rcs_dbsm, rain=0.0, atmosphere=True):
    """Boresight mean SNR exactly as radar_scan computes it (free space, no clutter / multipath)."""
    prop = G.propagation_factor(r, rain) if atmosphere else 1.0
    return cfg["snr_unit"] / r ** 4 * G.beam_gain(cfg, 0.0, 0.0) * prop * 10 ** (rcs_dbsm / 10)


def pd_swerling1(cfg, snr):
    return cfg["pfa"] ** (1.0 / (1.0 + snr))


def range_for_pd(cfg, rcs_dbsm, pd):
    need = math.log(cfg["pfa"]) / math.log(pd) - 1.0               # SNR needed for this Pd
    lo, hi = 1.0, 2.0e5
    for _ in range(200):                                           # SNR falls monotonically with R
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if mean_snr(cfg, mid, rcs_dbsm) > need else (lo, mid)
    return lo


class FreeSpace:
    """Context manager: one test target, no scenery, no clutter, no multipath."""

    def __init__(self, target):
        self.target = target

    def __enter__(self):
        self.saved = (G.TARGETS, G.SCENERY_RADAR, G.clutter_cnr, G.multipath_factor)
        G.TARGETS, G.SCENERY_RADAR = [self.target], []
        G.clutter_cnr = lambda *a, **k: 0.0
        G.multipath_factor = lambda *a, **k: 1.0
        G._SCATTERERS.clear()

    def __exit__(self, *exc):
        G.TARGETS, G.SCENERY_RADAR, G.clutter_cnr, G.multipath_factor = self.saved
        G._SCATTERERS.clear()


def test_target(r, rcs_dbsm, alt, vel=(0.0, 0.0, 0.0)):
    return dict(id=1, name="test", pos=np.array([r, 0.0, alt]), size=np.array([0.3, 0.3, 0.3]),
                vel=np.array(vel, dtype=float), rcs_dbsm=rcs_dbsm, cls="FOD")   # FOD = Swerling 1


def monte_carlo_pd(cfg, r, rcs_dbsm, trials, rng, alt=1000.0):
    o, R = np.array([0.0, 0.0, alt]), np.eye(3)
    tg = test_target(r, rcs_dbsm, alt)
    hits = 0
    with FreeSpace(tg):
        for _ in range(trials):
            fluct = G.RcsFluctuation(rng)                          # fresh -> independent RCS draw
            _, assoc = G.radar_scan(cfg, o, R, np.zeros(3), [tg["pos"]], rng, fluct, 0.0)
            hits += int((assoc == 1).any())
    return hits / trials


def wilson(p, n, z=2.58):                                          # 99 % interval
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ----------------------------------------------------------------------------------------------
def radar_tests(trials, rng, out):
    rep = {}
    print("\nR1  Link budget (boresight, clear air, free space; Swerling-1 Pd at Pfa 1e-8)")
    table = []
    for cfg in (G.RADAR_NEAR, G.RADAR_FAR):
        for r in RANGES_M:
            in_cov = cfg["min_range"] <= r <= cfg["max_range"]
            for rcs in (0.0, 10.0, 20.0):
                s = mean_snr(cfg, r, rcs)
                row = dict(mode=cfg["name"], range_m=r, rcs_dbsm=rcs, in_coverage=in_cov,
                           snr_db=round(10 * math.log10(s), 2), pd=round(pd_swerling1(cfg, s), 3))
                table.append(row)
                print(f"    {cfg['name']:>4} R={r/1000:6.2f} km  RCS {rcs:+5.0f} dBsm  SNR {row['snr_db']:7.2f} dB"
                      f"  Pd {row['pd']:.3f}{'' if in_cov else '   (outside this mode coverage)'}")
    rep["link_budget"] = table

    print("\nR2  Range law: SNR(R1) - SNR(R2) vs 40 log10(R2/R1)")
    law = []
    for cfg in (G.RADAR_NEAR, G.RADAR_FAR):
        for r1, r2 in zip(RANGES_M[:-1], RANGES_M[1:]):
            d_free = 10 * math.log10(mean_snr(cfg, r1, 0, atmosphere=False) / mean_snr(cfg, r2, 0, atmosphere=False))
            d_full = 10 * math.log10(mean_snr(cfg, r1, 0) / mean_snr(cfg, r2, 0))
            d_rain = 10 * math.log10(mean_snr(cfg, r1, 0, rain=10.0) / mean_snr(cfg, r2, 0, rain=10.0))
            theory = 40 * math.log10(r2 / r1)
            atm = 2 * G.ATM_LOSS_DB_PER_KM * (r2 - r1) / 1000
            law.append(dict(mode=cfg["name"], r1_m=r1, r2_m=r2, theory_40logR_db=round(theory, 4),
                            model_free_space_db=round(d_free, 4), model_clear_air_db=round(d_full, 4),
                            expected_atm_extra_db=round(atm, 4), model_rain10mmh_db=round(d_rain, 4)))
        ok = all(abs(x["model_free_space_db"] - x["theory_40logR_db"]) < 1e-6 and
                 abs(x["model_clear_air_db"] - x["theory_40logR_db"] - x["expected_atm_extra_db"]) < 1e-6
                 for x in law if x["mode"] == cfg["name"])
        check(f"R2 40logR law ({cfg['name']})", ok,
              "free-space drop equals 40log10(R2/R1) to 1e-6 dB; clear-air adds exactly 2 x 0.012 dB/km")
    for x in law:
        if x["mode"] == "far":
            print(f"    {x['r1_m']/1e3:6.2f} -> {x['r2_m']/1e3:6.2f} km: 40logR {x['theory_40logR_db']:6.2f} dB | "
                  f"model {x['model_free_space_db']:6.2f} (free) {x['model_clear_air_db']:6.2f} (clear air) "
                  f"{x['model_rain10mmh_db']:6.2f} (10 mm/h rain)")
    rep["range_law"] = law

    print("\nR3  Detection boundary (boresight, clear air): range where Pd = 0.5 / 0.9")
    bnd = []
    for cfg in (G.RADAR_NEAR, G.RADAR_FAR):
        for rcs in RCS_LIST:
            r50, r90 = range_for_pd(cfg, rcs, 0.5), range_for_pd(cfg, rcs, 0.9)
            bnd.append(dict(mode=cfg["name"], rcs_dbsm=rcs, r_pd50_m=round(r50, 1), r_pd90_m=round(r90, 1),
                            max_range_m=cfg["max_range"]))
            print(f"    {cfg['name']:>4} RCS {rcs:+5.0f} dBsm: Pd50 {r50/1000:8.2f} km, Pd90 {r90/1000:8.2f} km"
                  f"  (instrumented range {cfg['max_range']/1000:.2f} km)")
    rep["detection_boundary"] = bnd

    print(f"\nR3b Monte-Carlo radar_scan() vs theory ({trials} trials per point, 99 % interval)")
    mc = []
    for cfg, rcs in ((G.RADAR_FAR, 0.0), (G.RADAR_FAR, 10.0), (G.RADAR_NEAR, -10.0), (G.RADAR_NEAR, 0.0)):
        r50 = range_for_pd(cfg, rcs, 0.5)
        for r in (0.5 * r50, 0.8 * r50, r50, 1.25 * r50, 1.6 * r50):
            if not cfg["min_range"] <= r <= cfg["max_range"]:
                continue
            p_th = pd_swerling1(cfg, mean_snr(cfg, r, rcs))
            p_mc = monte_carlo_pd(cfg, r, rcs, trials, rng)
            lo, hi = wilson(p_mc, trials)
            mc.append(dict(mode=cfg["name"], rcs_dbsm=rcs, range_m=round(r, 1), pd_theory=round(p_th, 4),
                           pd_sim=round(p_mc, 4), ci99=[round(lo, 4), round(hi, 4)], inside=lo <= p_th <= hi))
            print(f"    {cfg['name']:>4} RCS {rcs:+4.0f} R {r/1000:7.2f} km: theory {p_th:.3f}  sim {p_mc:.3f}"
                  f"  [{lo:.3f}, {hi:.3f}] {'ok' if lo <= p_th <= hi else 'OUTSIDE'}")
    n_in = sum(m["inside"] for m in mc)
    check("R3 simulated Pd matches Swerling-1 theory", n_in >= len(mc) - 1,
          f"{n_in}/{len(mc)} points inside the 99 % interval")
    rep["pd_monte_carlo"] = mc

    print("\nR4  Velocity sign and Doppler aliasing (60 frames each, high SNR)")
    vel_rows = []
    cases = [("closing: stationary target ahead, aircraft 72 m/s", [72.0, 0, 0], [0, 0, 0], -72.0),
             ("receding: target outrunning the aircraft", [72.0, 0, 0], [100.0, 0, 0], 28.0),
             ("head-on: target moving towards the aircraft", [72.0, 0, 0], [-12.0, 0, 0], -84.0),
             ("same speed: zero range rate", [72.0, 0, 0], [72.0, 0, 0], 0.0)]
    for cfg, r in ((G.RADAR_NEAR, 800.0), (G.RADAR_FAR, 8000.0)):
        for label, ac_v, tg_v, truth in cases:
            tg = test_target(r, 30.0, 1000.0, tg_v)
            meas = []
            with FreeSpace(tg):
                for _ in range(60):
                    dets, assoc = G.radar_scan(cfg, np.array([0.0, 0, 1000.0]), np.eye(3), np.array(ac_v),
                                               [tg["pos"]], rng, G.RcsFluctuation(rng), 0.0)
                    meas += list(dets[assoc == 1, 4])
            m = float(np.mean(meas)) if meas else float("nan")
            expect = G._wrap(truth, cfg["v_unamb"])
            ok = abs(m - expect) < 3 * cfg["vel_res"]
            vel_rows.append(dict(mode=cfg["name"], case=label, true_mps=truth, expected_reported_mps=round(expect, 2),
                                 measured_mean_mps=round(m, 2), aliased=abs(truth) > cfg["v_unamb"], ok=ok))
            print(f"    {cfg['name']:>4} {label:<48} true {truth:+7.1f}  reported {m:+7.2f}  "
                  f"(expected {expect:+6.2f}{', ALIASED' if abs(truth) > cfg['v_unamb'] else ''})")
    check("R4 range-rate sign (negative = closing) and aliasing", all(v["ok"] for v in vel_rows),
          f"{sum(v['ok'] for v in vel_rows)}/{len(vel_rows)} cases within 3 velocity bins")
    rep["velocity_sign"] = vel_rows

    plot_pd(rep, out)
    return rep


def plot_pd(rep, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, cfg in zip(axes, (G.RADAR_NEAR, G.RADAR_FAR)):
        r = np.linspace(cfg["min_range"], cfg["max_range"] * 1.3, 600)
        for k, rcs in enumerate(RCS_LIST):
            pd = [pd_swerling1(cfg, mean_snr(cfg, x, rcs)) for x in r]
            ax.plot(r / 1000, pd, color=plt.cm.Blues(0.35 + 0.1 * k), label=f"{rcs:+.0f} dBsm")
        for m in rep["pd_monte_carlo"]:
            if m["mode"] == cfg["name"]:
                ax.errorbar(m["range_m"] / 1000, m["pd_sim"], yerr=[[m["pd_sim"] - m["ci99"][0]],
                            [m["ci99"][1] - m["pd_sim"]]], fmt="o", color="k", ms=4, capsize=3)
        ax.axvline(cfg["max_range"] / 1000, color="grey", ls="--", lw=1)
        ax.set_title(f"{cfg['name']} mode: Pd vs range (lines = theory, dots = radar_scan Monte-Carlo)")
        ax.set_xlabel("range [km]"); ax.set_ylabel("Pd (Pfa 1e-8, Swerling 1)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "validation_radar_pd.png"), dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------
def fly(seed, nominal):
    scen = G.make_scenario(np.random.default_rng([seed, 1]), nominal)
    dist = G.FlightDisturbance(np.random.default_rng([seed, 3]), scen)
    traj = G.LandingTrajectory(scen["ground_speed_mps"], scen["glide_deg"])
    states, hold = [], 0
    while True:
        st = dist.apply(traj.step(G.DT))
        states.append(st)
        if traj.phase == 4:
            hold += 1
            if hold >= 20:
                break
    return scen, states


def trajectory_metrics(states):
    P = np.array([s["pos"] for s in states]); V = np.array([s["vel"] for s in states])
    ph = np.array([s["phase"] for s in states]); rpy = np.array([s["rpy"] for s in states])
    td = int(np.argmax(ph >= 3))                                    # first frame on the wheels
    stop = int(np.argmax(ph == 4))
    # position / velocity consistency: trapezoidal integration of the reported velocity
    resid = np.abs(np.diff(P, axis=0) - 0.5 * (V[1:] + V[:-1]) * G.DT)
    acc = np.abs(np.diff(V, axis=0)) / G.DT
    fl = int(np.argmax(ph >= 2))                                    # first flare frame
    win = slice(max(fl - 5, 0), td - 1)                             # airborne: approach end + flare
    return dict(
        frames_total=len(states), frames_to_stop=stop + 1, frames_to_touchdown=td + 1,
        touchdown_x_m=round(float(P[td, 0]), 1), touchdown_y_m=round(float(P[td, 1]), 2),
        touchdown_height_above_wheels_m=round(float(P[td, 2] - G.WHEEL_Z), 3),
        touchdown_sink_mps=round(float(-V[td - 1, 2]), 2),
        touchdown_pitch_up_deg=round(float(-math.degrees(rpy[td - 1, 1])), 2),
        touchdown_crab_deg=round(float(math.degrees(rpy[td - 1, 2])), 2),
        max_pos_vel_residual_m=round(float(resid.max()), 3),
        max_pos_vel_residual_flare_m=round(float(resid[win].max()), 3),
        max_vert_accel_flare_g=round(float(acc[win, 2].max() / 9.81), 3),
        touchdown_impact_dv_mps=round(float(abs(V[td, 2] - V[td - 1, 2])), 2),
        max_lat_accel_g=round(float(acc[:, 1].max() / 9.81), 3),
        max_decel_rollout_g=round(float(acc[td:, 0].max() / 9.81), 3),
        stop_x_m=round(float(P[stop, 0]), 1), stop_speed_mps=round(float(np.linalg.norm(V[stop])), 3),
        stop_y_m=round(float(P[stop, 1]), 2),
        z_below_wheels=bool((P[:, 2] < G.WHEEL_Z - 1e-9).any()),
        _P=P, _V=V, _ph=ph,
    )


def trajectory_tests(out, n_seeds=20):
    print("\nT1  Trajectory: nominal replay + randomised scenarios (full landing, max-frames 0)")
    runs = []
    for seed, nominal in [(0, True)] + [(s, False) for s in range(1, n_seeds + 1)]:
        scen, states = fly(seed, nominal)
        m = trajectory_metrics(states)
        m.update(seed=seed, nominal=nominal, wind_mps=round(scen["wind_speed_mps"], 1),
                 ground_speed_mps=round(scen["ground_speed_mps"], 1), glide_deg=round(scen["glide_deg"], 2))
        runs.append(m)
    nom = runs[0]
    print(f"    nominal: touchdown x {nom['touchdown_x_m']} m, height {nom['touchdown_height_above_wheels_m']} m, "
          f"sink {nom['touchdown_sink_mps']} m/s, pitch {nom['touchdown_pitch_up_deg']} deg up, "
          f"stop x {nom['stop_x_m']} m, {nom['frames_to_stop']} frames to stop")
    keys = ["touchdown_impact_dv_mps", "touchdown_x_m", "touchdown_y_m", "touchdown_sink_mps", "touchdown_crab_deg",
            "max_pos_vel_residual_m", "max_vert_accel_flare_g", "max_lat_accel_g", "max_decel_rollout_g",
            "stop_x_m", "stop_y_m", "frames_to_stop"]
    rnd = runs[1:]
    for k in keys:
        v = np.array([r[k] for r in rnd], dtype=float)
        print(f"    random x{len(rnd)}  {k:<30} min {v.min():8.3f}  max {v.max():8.3f}")

    check("T1 touchdown on the wheels", all(abs(r["touchdown_height_above_wheels_m"]) < 0.05 for r in runs),
          "height at first rollout frame within 5 cm of wheel height in all runs")
    check("T1 touchdown point", all(400.0 <= r["touchdown_x_m"] <= 400.0 + 0.1 * 80 for r in runs),
          "first on-ground frame 400-408 m past the threshold, i.e. contact at 400 m within one frame "
          "of travel (aiming point 400-445 m)")
    check("T1 touchdown sink rate", all(0.3 <= r["touchdown_sink_mps"] <= 1.0 for r in runs),
          f"{min(r['touchdown_sink_mps'] for r in runs)}-{max(r['touchdown_sink_mps'] for r in runs)} m/s"
          " (target 0.6; airline firm landing < 1.8)")
    check("T1 de-crab before touchdown", all(abs(r["touchdown_crab_deg"]) < 1.0 for r in runs),
          f"max residual crab {max(abs(r['touchdown_crab_deg']) for r in runs):.2f} deg")
    check("T1 position-velocity consistency", all(r["max_pos_vel_residual_m"] < 0.05 for r in runs),
          f"max |dpos - v dt| {max(r['max_pos_vel_residual_m'] for r in runs)} m per frame")
    check("T1 smooth flare (no velocity jumps)", all(r["max_vert_accel_flare_g"] < 0.3 for r in runs),
          f"max vertical acceleration while airborne in the flare {max(r['max_vert_accel_flare_g'] for r in runs)} g;"
          f" touchdown arrests {max(r['touchdown_impact_dv_mps'] for r in runs)} m/s sink in one frame (wheel contact)")
    check("T1 never below the runway", not any(r["z_below_wheels"] for r in runs), "z >= wheel height always")
    check("T1 rollout to a full stop", all(r["stop_speed_mps"] < 0.01 and r["stop_x_m"] < 3200 for r in runs),
          f"stops at x {min(r['stop_x_m'] for r in runs)}-{max(r['stop_x_m'] for r in runs)} m "
          f"(runway end 3200 m), max decel {max(r['max_decel_rollout_g'] for r in runs)} g")
    check("T1 back on the centreline", all(abs(r["stop_y_m"]) < 1.0 for r in runs),
          f"max lateral offset at stop {max(abs(r['stop_y_m']) for r in runs):.2f} m")
    n550 = sum(r["frames_to_stop"] > 550 for r in runs)
    check("T1 550-frame cap would truncate", True,
          f"{n550}/{len(runs)} landings need more than 550 frames to stop "
          f"({min(r['frames_to_stop'] for r in runs)}-{max(r['frames_to_stop'] for r in runs)}); default is now 0 = full landing")

    plot_traj(runs, out)
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]


def plot_traj(runs, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 2, figsize=(13, 7))
    for r in runs:
        P, V = r["_P"], r["_V"]
        t = np.arange(len(P)) * G.DT
        kw = dict(color="tab:blue", lw=2) if r["nominal"] else dict(color="grey", lw=0.6, alpha=0.6)
        ax[0, 0].plot(P[:, 0], P[:, 2] - G.WHEEL_Z, **kw)
        ax[0, 1].plot(t, V[:, 2], **kw)
        ax[1, 0].plot(t, V[:, 0], **kw)
        ax[1, 1].plot(P[:, 0], P[:, 1], **kw)
    ax[0, 0].set_xlim(-300, 600); ax[0, 0].set_ylim(-1, 25)
    ax[0, 0].axvline(400, color="k", ls=":"); ax[0, 0].axvline(100, color="k", ls=":")
    ax[0, 0].set(title="height above wheels (dotted: flare 100 m, touchdown 400 m)",
                 xlabel="x [m]", ylabel="height [m]")
    ax[0, 1].set(title="vertical speed", xlabel="t [s]", ylabel="vz [m/s]")
    ax[1, 0].set(title="ground speed (rollout decelerates to 0)", xlabel="t [s]", ylabel="vx [m/s]")
    ax[1, 1].set(title="lateral path (localizer error -> back to centreline)", xlabel="x [m]", ylabel="y [m]")
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.suptitle("Trajectory validation: blue = nominal Gazebo replay, grey = 20 randomised scenarios")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "validation_trajectory.png"), dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "validation"))
    ap.add_argument("--trials", type=int, default=2000, help="Monte-Carlo trials per Pd point")
    ap.add_argument("--seeds", type=int, default=20, help="randomised trajectory scenarios")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(12345)
    report = {"radar": radar_tests(args.trials, rng, out), "trajectory": trajectory_tests(out, args.seeds)}
    report["checks"] = CHECKS
    report["radar_parameters"] = {c["name"]: {k: v for k, v in c.items() if isinstance(v, (int, float, str))}
                                  for c in (G.RADAR_NEAR, G.RADAR_FAR)}
    with open(os.path.join(out, "validation_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    n_fail = sum(not c["pass"] for c in CHECKS)
    print(f"\n{len(CHECKS) - n_fail}/{len(CHECKS)} checks passed. Report: {out}/validation_report.json")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
