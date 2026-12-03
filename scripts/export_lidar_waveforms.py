#!/usr/bin/env python3
"""
Raw LiDAR receiver waveforms (full-waveform data) for selected dataset frames.

A time-of-flight LiDAR has no IQ samples: it is not coherent, it measures optical power.
Its raw signal is the photodetector (APD) output digitised by an ADC after each laser shot.
The sensor finds the pulse echo in that waveform, and its time of flight gives the range:
    R = c * t / 2.
This script rebuilds that raw signal for every ray of a frame, from the points already in
the dataset. The waveforms and the point cloud are therefore consistent, and the points
can be recovered from the waveforms (the script checks this).

Model (905 nm pulsed LiDAR, APD receiver, 12-bit ADC):
  * Laser pulse: Gaussian, 5 ns FWHM. ADC at 500 MS/s (0.3 m of range per sample), 0-250 m.
  * Echo at t = 2 R / c, where R is the range from the position the LiDAR fired from.
    (Dataset points are in the sensor frame at the frame time, so the aircraft motion
    during the 0.1 s scan is removed first.)
  * Echo peak amplitude in noise units: SNR = SNR_th * (R_lim / R)^2, with
    R_lim = 250 m * sqrt(I / 0.8) and I = intensity (reflectivity * cos(incidence)).
    This is the same link budget the generator uses for the return probability: the
    echo sits at the detection threshold at the range limit and grows as 1/R^2 closer in.
  * ADC: baseline 200 counts, Gaussian noise 8 counts rms, clipped at 4095 (saturation).
  * Rays with no point in the dataset (no surface, out of range, or dropped) hold noise only.

Output: <dataset>/lidar_waveform/lidar_waveform_XXXX.mat with
  waveform       [32 x 1024 x N] uint16  ADC counts (ring x azimuth column x sample)
  range_axis_m   [N] range of each sample (c * t / 2)
  ray_az_deg, ray_el_deg, firing_time_s   ray geometry and firing time (s, rel. to frame time)
  point_index    [32 x 1024] int32  row of lidar_XXXX.mat 'points' behind each ray (-1 = none)
  recovered_points [M x 4] float32 [X Y Z I] re-extracted from the waveforms (check)
  plus the model parameters.

Usage:
  python3 scripts/export_lidar_waveforms.py --frames 100 300 [--dataset DIR]
The dataset generator itself is not changed.
"""
import argparse
import math
import os
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from landing_sim.geometry import sensor_pose                    # noqa: E402
from landing_sim.sensors import LidarConfig                     # noqa: E402

LIDAR = LidarConfig()                                           # ray layout shared with the generator

C = 299792458.0
FS = 500e6                    # ADC sample rate
PULSE_FWHM = 5e-9             # laser pulse width
ADC_BITS = 12
BASELINE = 200.0              # counts
NOISE_RMS = 8.0               # counts
SNR_TH = 6.0                  # echo peak / noise rms at the range limit (= detection threshold)
R_MAX = LIDAR.max_range
REFL_AT_RMAX = LIDAR.max_range_reflectivity


def rays(n_az):
    az = np.linspace(*LIDAR.az_deg, n_az)
    el = np.linspace(*LIDAR.el_deg, LIDAR.channels)
    AZ, EL = np.meshgrid(np.radians(az), np.radians(el))              # (channels, az)
    d = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), np.sin(EL)], axis=-1)
    toff = LIDAR.firing_offsets(n_az)
    return az, el, d, toff


def export_frame(ds, fr, rng):
    cal = sio.loadmat(os.path.join(ds, "calibration_metadata.mat"), squeeze_me=True, struct_as_record=False)
    n_az = int(cal["LiDAR"].SamplesPerChannel)
    T_body = np.asarray(cal["LiDAR"].T_body)
    gt = sio.loadmat(os.path.join(ds, "ground_truth", f"gt_{fr:04d}.mat"), squeeze_me=True)
    li = sio.loadmat(os.path.join(ds, "lidar", f"lidar_{fr:04d}.mat"), squeeze_me=True)
    pts = np.atleast_2d(li["points"]).astype(np.float64)
    if pts.size == 0:
        pts = np.empty((0, 4))
    ring = np.atleast_1d(li["ring"]).astype(int)
    toff_p = np.atleast_1d(li["time_offset"]).astype(np.float64)

    _, R_ws = sensor_pose(np.asarray(gt["aircraft_pos"], float), np.asarray(gt["aircraft_rpy"], float), T_body)
    v_s = R_ws.T @ np.asarray(gt["aircraft_vel"], float)              # aircraft velocity, sensor frame
    az, el, d, toff = rays(n_az)

    # ray behind each point: ring from the file, azimuth column from the firing time
    col = np.clip(np.rint((toff_p + LIDAR.scan_duration_s) / LIDAR.scan_duration_s * n_az - 0.5).astype(int), 0, n_az - 1)
    # range from where the LiDAR fired: point = toff * v_s + R * d  (sensor frame, frame time)
    rel = pts[:, :3] - toff_p[:, None] * v_s
    R = np.linalg.norm(rel, axis=1)
    ang_err = np.degrees(np.arccos(np.clip(np.sum(rel / np.maximum(R, 1e-9)[:, None] * d[ring, col], axis=1), -1, 1)))

    n_s = int(math.ceil(2 * R_MAX / C * FS)) + 8
    t = np.arange(n_s) / FS
    rng_axis = C * t / 2
    sig_t = PULSE_FWHM / 2.3548
    wave = BASELINE + NOISE_RMS * rng.standard_normal((LIDAR.channels, n_az, n_s), dtype=np.float32)
    point_index = -np.ones((LIDAR.channels, n_az), dtype=np.int32)
    inten = np.clip(pts[:, 3], 0.01, 1.0)
    snr = SNR_TH * (R_MAX ** 2 * inten / REFL_AT_RMAX) / np.maximum(R, 1.0) ** 2
    for k in range(len(pts)):
        tau = 2 * R[k] / C
        i0, i1 = max(int((tau - 5 * sig_t) * FS), 0), min(int((tau + 5 * sig_t) * FS) + 2, n_s)
        wave[ring[k], col[k], i0:i1] += NOISE_RMS * snr[k] * np.exp(-0.5 * ((t[i0:i1] - tau) / sig_t) ** 2)
        point_index[ring[k], col[k]] = k
    wave = np.clip(np.rint(wave), 0, 2 ** ADC_BITS - 1).astype(np.uint16)

    # check: re-extract the points the way the sensor would (threshold, peak, parabolic fit)
    w = wave.astype(np.float32) - BASELINE
    pk = np.argmax(w, axis=2)
    amp = np.take_along_axis(w, pk[..., None], axis=2)[..., 0]
    hit = (amp > SNR_TH * NOISE_RMS) & (pk > 0) & (pk < n_s - 1)
    ch, cl = np.nonzero(hit)
    p = pk[ch, cl]
    y0, y1, y2 = w[ch, cl, p - 1], w[ch, cl, p], w[ch, cl, p + 1]
    den = y0 - 2 * y1 + y2
    frac = np.where(np.abs(den) > 1e-6, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0)
    R_rec = C * (p + np.clip(frac, -0.5, 0.5)) / FS / 2
    xyz_rec = toff[cl][:, None] * v_s + R_rec[:, None] * d[ch, cl]
    sat = amp[ch, cl] >= (2 ** ADC_BITS - 1 - BASELINE)
    i_rec = np.where(sat, np.nan, amp[ch, cl] / NOISE_RMS / SNR_TH * REFL_AT_RMAX * R_rec ** 2 / R_MAX ** 2)
    rec = np.column_stack([xyz_rec, i_rec]).astype(np.float32)
    idx = point_index[ch, cl]
    ok = idx >= 0
    r_err = np.abs(R_rec[ok] - R[idx[ok]])

    out_dir = os.path.join(ds, "lidar_waveform")
    os.makedirs(out_dir, exist_ok=True)
    f = os.path.join(out_dir, f"lidar_waveform_{fr:04d}.mat")
    sio.savemat(f, {
        "waveform": wave, "range_axis_m": rng_axis, "time_axis_s": t,
        "ray_az_deg": az, "ray_el_deg": el, "firing_time_s": toff,
        "point_index": point_index, "recovered_points": rec,
        "recovered_ring": ch.astype(np.int16), "recovered_column": cl.astype(np.int16),
        "frame_idx": fr, "timestamp": float(gt["timestamp"]),
        "model": {"wavelength_nm": 905, "pulse_fwhm_s": PULSE_FWHM, "pulse_shape": "Gaussian",
                  "sample_rate_Hz": FS, "adc_bits": ADC_BITS, "baseline_counts": BASELINE,
                  "noise_rms_counts": NOISE_RMS, "detection_threshold_counts": SNR_TH * NOISE_RMS,
                  "echo_snr": "SNR_th * (250 m)^2 * I / (0.8 * R^2), R from the firing position",
                  "dims": "waveform(ring, azimuth column, sample); sample n is at range c*n/(2*fs)",
                  "source": "rebuilt from lidar_XXXX.mat points (one echo per ray, as in the point cloud)"},
    }, do_compression=True)
    n_sat = int(sat.sum())
    print(f"frame {fr}: {len(pts)} points -> waveform {wave.shape} uint16 ({os.path.getsize(f) / 2**20:.0f} MB) {f}")
    print(f"   ray geometry check: max angle between point and its ray {ang_err.max() if len(ang_err) else 0:.3f} deg")
    print(f"   re-extracted {hit.sum()} echoes ({ok.sum()} match dataset points, {int((~ok).sum())} noise "
          f"crossings, {n_sat} saturated); range error median {np.median(r_err) if len(r_err) else 0:.3f} m, "
          f"max {r_err.max() if len(r_err) else 0:.3f} m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, nargs="+", required=True)
    ap.add_argument("--dataset", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    for fr in a.frames:
        export_frame(os.path.abspath(a.dataset), fr, rng)


if __name__ == "__main__":
    main()
