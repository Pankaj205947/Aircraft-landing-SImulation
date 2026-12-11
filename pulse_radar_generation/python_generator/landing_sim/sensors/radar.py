"""
X-band radar (Near and Far mode share this class; see NEAR_MODE / FAR_MODE).

  * Wide transmit beam + digital beam-forming receive array: the whole frame is one CPI.
  * SNR from the radar equation (P_avg, CPI, Gt, Gr, lambda, NF, losses), not a calibrated K.
  * Gaussian TX illumination, RX element scan loss and beam straddle loss.
  * Clear-air + rain attenuation (ITU-R P.838 coefficients near 9 GHz).                [Atmosphere]
  * Swerling 1 / 3 RCS fluctuation, decorrelating with aspect change; aspect-dependent mean RCS
    for the vehicle and the airliner.                                                  [RcsFluctuation]
  * Ground clutter (constant-gamma) in the target's range/angle/Doppler cell.          [ConstantGammaClutter]
  * Two-ray multipath over asphalt / grass.                                            [TwoRayMultipath]
  * Pulse-Doppler waveform (pulsed LFM, duty cycle tau*PRF): receiver blanked while transmitting,
    so echoes from inside the blind zone c*tau/2 (and echoes overlapping the next pulse) are
    partially eclipsed: SNR x f^2, f = received fraction of the pulse.                    [eclipsing]
  * Probabilistic detection on a CFAR-normalised envelope (Pfa per cell) + Poisson false alarms.
  * Measurement noise scales with 1/sqrt(SINR). Far-mode range-rate is aliased to +/- v_unamb.
  * Painted runway markings are invisible to radar.
Detection rows: [det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db]
(sorted by range). The true ID of each row is only in ground truth (radar_*_assoc: 0 = false alarm,
1..99 = target, >= 100 = airport scenery from the Gazebo world).

The propagation / clutter / multipath / fluctuation models are separate objects, so a test can
swap them (NoClutter, NoMultipath) and a new model is a new class, not an edit of radar code.
"""

import math
import os
from dataclasses import dataclass, field, fields

import numpy as np
import scipy.io as sio

from ..geometry import Mount, to_sensor
from .base import Measurement, Sensor

C_LIGHT = 299792458.0
KT0 = 1.380649e-23 * 290.0                 # noise power spectral density at T0 = 290 K [W/Hz]
GAUSS_BEAM_DB = 12.04                      # Gaussian beam: loss(dB) = 12.04 * (offset / 3dB-beamwidth)^2
DETECTION_COLUMNS = "det_idx, range_m, az_deg, el_deg, range_rate_mps, est_rcs_dbsm, meas_sinr_db"
# Per-scatterer truth written to ground truth as radar_<mode>_scatterers (every scatterer inside the
# range window and field of view, detected or not). Lets a signal-level simulation (MATLAB) rebuild
# the echoes with exactly the same positions, RCS draw and reflection coefficient.
SCATTERER_COLUMNS = ("obj_id, scat_idx, x_m, y_m, z_m, vx_mps, vy_mps, vz_mps, rcs_m2, range_m, az_deg, el_deg, "
                     "range_rate_mps, beam_db, atm_db, mp_db, gamma, ml_db, ecl_db, snr_db, cnr_db, detected")


def _db(x):
    return 10.0 * math.log10(x) if x > 0 else -300.0


def wrap(v, half):
    """Wrap a velocity into [-half, half) (Doppler aliasing)."""
    return (v + half) % (2.0 * half) - half


def sensor_az_el(p_w, o, R_ws):
    s = to_sensor(p_w, o, R_ws)[0]
    r = float(np.linalg.norm(s))
    return (math.degrees(math.atan2(s[1], s[0])),
            math.degrees(math.asin(max(-1.0, min(1.0, s[2] / r)))))


_NOT_REPORTED = {"report": False}          # config fields left out of to_dict()


@dataclass
class RadarConfig:
    """Radar mode parameters (documented X-band assumptions, not a datasheet). Derived values
    (resolutions, ambiguities, gains, SNR of a 1 m^2 target at 1 m, false alarms per frame) are
    computed once at construction."""
    name: str
    max_range: float
    min_range: float
    az_fov: float
    el_fov: float
    p_avg_w: float
    cpi_s: float
    prf_hz: float
    bandwidth_hz: float
    tx_az_bw: float
    tx_el_bw: float
    rx_az_bw: float
    rx_el_bw: float
    scan_exp: float
    nf_db: float
    loss_db: float
    pfa: float
    floor_r: float
    floor_v: float
    floor_ang: float
    label: str = field(default="", metadata=_NOT_REPORTED)
    ref_rcs_dbsm: float = field(default=0.0, metadata=_NOT_REPORTED)    # for the start-up link-budget line
    freq_hz: float = field(default=9.0e9, metadata=_NOT_REPORTED)
    pulse_width_s: float = 0.0                # 0 = ideal (no eclipsing); > 0 = pulsed LFM of this length
    # ---- derived
    range_res: float = field(init=False)
    vel_res: float = field(init=False)
    v_unamb: float = field(init=False)
    r_unamb: float = field(init=False)
    gt: float = field(init=False)
    gr: float = field(init=False)
    snr_unit: float = field(init=False)
    threshold: float = field(init=False)
    n_cells: float = field(init=False)
    fa_per_frame: float = field(init=False)
    wavelength: float = field(init=False, metadata=_NOT_REPORTED)
    duty_cycle: float = field(init=False)
    peak_power_w: float = field(init=False)
    blind_range: float = field(init=False)

    def __post_init__(self):
        lam = self.wavelength = C_LIGHT / self.freq_hz
        self.range_res = C_LIGHT / (2.0 * self.bandwidth_hz)
        self.vel_res = lam / (2.0 * self.cpi_s)
        self.v_unamb = lam * self.prf_hz / 4.0
        self.r_unamb = C_LIGHT / (2.0 * self.prf_hz)
        self.gt = 26000.0 / (self.tx_az_bw * self.tx_el_bw)           # directivity rule of thumb
        self.gr = 26000.0 / (self.rx_az_bw * self.rx_el_bw)
        # SNR of a 1 m^2 target at 1 m on boresight, before beam and propagation losses
        # (energy form of the radar equation: P_avg * T_cpi replaces P_t * tau * N_pulses).
        self.snr_unit = (self.p_avg_w * self.cpi_s * self.gt * self.gr * lam ** 2 /
                         ((4 * math.pi) ** 3 * KT0 * 10 ** ((self.nf_db + self.loss_db) / 10)))
        self.threshold = -math.log(self.pfa)                           # on |z|^2 / (N + C)
        self.n_cells = ((self.max_range - self.min_range) / self.range_res
                        * (2 * self.v_unamb / self.vel_res)
                        * (2 * self.az_fov / self.rx_az_bw) * (2 * self.el_fov / self.rx_el_bw))
        self.fa_per_frame = self.pfa * self.n_cells
        # pulsed waveform: same average power, so the energy (and the radar equation) is unchanged
        self.duty_cycle = self.pulse_width_s * self.prf_hz
        self.peak_power_w = self.p_avg_w / self.duty_cycle if self.duty_cycle > 0 else self.p_avg_w
        self.blind_range = C_LIGHT * self.pulse_width_s / 2.0

    def eclipsing(self, r):
        """Eclipsing factor on SNR (linear, <= 1; r may be an array). The receiver is off while a
        pulse is transmitted ([0, tau] and [PRI, PRI + tau]); an echo arriving at t0 = 2R/c (mod PRI)
        is received only for the fraction f of its length that falls outside those windows. The
        matched-filter peak scales with f and the noise does not, so SNR x f^2."""
        if self.pulse_width_s <= 0.0:
            return np.ones_like(np.asarray(r, dtype=float)) if np.ndim(r) else 1.0
        tau, pri = self.pulse_width_s, 1.0 / self.prf_hz
        t0 = np.mod(2.0 * np.asarray(r, dtype=float) / C_LIGHT, pri)
        f = np.clip((np.minimum(t0 + tau, pri) - np.maximum(t0, tau)) / tau, 0.0, 1.0)
        return f * f if np.ndim(r) else float(f * f)

    def to_dict(self):
        """Parameters as written to validation_report.json (read by crosscheck_radar_equation.m)."""
        return {f.name: getattr(self, f.name) for f in fields(self) if f.metadata.get("report", True)}


# Near mode: short range, +/-60 deg. Wide TX beam + DBF RX array (all beams formed at once).
#   PRF 20 kHz -> v_unamb +/-167 m/s, R_unamb 7.5 km (both unambiguous for this mode).
#   CPI 80 ms  -> velocity resolution 0.21 m/s. The 0.147 m/s spec needs a 113 ms CPI,
#   which does not fit in the 100 ms frame, so it is relaxed here.
#   B 50 MHz   -> range resolution 3.0 m; sigma_r ~0.4 m near the detection threshold.
#   Pulsed LFM, tau 0.2 us (time-bandwidth 10): duty 0.4 %, peak 7.5 W, blind zone 30 m.
def NEAR_MODE():
    return RadarConfig(name="near", max_range=1852.0, min_range=5.0, az_fov=60.0, el_fov=15.0,
                       p_avg_w=0.03, cpi_s=0.080, prf_hz=20.0e3, bandwidth_hz=50.0e6,
                       tx_az_bw=120.0, tx_el_bw=30.0, rx_az_bw=2.0, rx_el_bw=8.0, scan_exp=1.5,
                       nf_db=5.0, loss_db=6.0, pfa=1e-8,
                       floor_r=0.05, floor_v=0.02, floor_ang=0.05,
                       label="RadarNear_1Nm", ref_rcs_dbsm=0.0, pulse_width_s=0.2e-6)


# Far mode: 20 Nm, +/-4 deg. Low PRF so 37 km is range-unambiguous:
#   PRF 4 kHz  -> R_unamb 37.5 km, v_unamb only +/-33 m/s -> 72 m/s closing speed is ALIASED.
#   CPI 40 ms  -> velocity resolution 0.42 m/s (spec 0.40).
#   B 83.7 MHz -> range resolution 1.79 m (spec).
#   Pulsed LFM, tau 2.5 us (time-bandwidth 209): duty 1 %, peak 2 kW, blind zone 375 m.
def FAR_MODE():
    return RadarConfig(name="far", max_range=37040.0, min_range=100.0, az_fov=4.0, el_fov=7.0,
                       p_avg_w=20.0, cpi_s=0.040, prf_hz=4.0e3, bandwidth_hz=C_LIGHT / (2 * 1.79),
                       tx_az_bw=8.0, tx_el_bw=14.0, rx_az_bw=2.0, rx_el_bw=3.5, scan_exp=1.5,
                       nf_db=4.0, loss_db=8.0, pfa=1e-8,
                       floor_r=0.2, floor_v=0.05, floor_ang=0.05,
                       label="RadarFar_20Nm", ref_rcs_dbsm=10.0, pulse_width_s=2.5e-6)


# ======================================================================
# Propagation
# ======================================================================
class Atmosphere:
    """Two-way clear-air + rain attenuation."""
    CLEAR_AIR_DB_PER_KM = 0.012                # one-way (O2 + H2O) at 9 GHz, sea level
    RAIN_K, RAIN_ALPHA = 0.0094, 1.27          # ITU-R P.838 near 9 GHz: gamma = k * R^alpha [dB/km, one-way]

    def __init__(self, rain_rate_mmh=0.0):
        self.rain_rate = rain_rate_mmh

    def factor(self, r):
        """Two-way attenuation (linear, <= 1); r may be an array."""
        rain = self.rain_rate
        gamma = self.CLEAR_AIR_DB_PER_KM + (self.RAIN_K * rain ** self.RAIN_ALPHA if rain > 0 else 0.0)
        return 10.0 ** (-2.0 * gamma * r / 1000.0 / 10.0)


# ======================================================================
# Ground clutter
# ======================================================================
class NoClutter:
    """Thermal noise only."""
    DOPPLER_SIDELOBE = 0.0

    def grid(self, radar, scene, o, R_ws, ac_vel, r, bearing):
        r = np.asarray(r, dtype=float)
        return np.zeros_like(r), np.zeros_like(r), np.zeros_like(r), np.ones_like(r)

    def cnr(self, radar, scene, o, R_ws, ac_vel, rel_w, r, el, vr):
        return 0.0


class ConstantGammaClutter(NoClutter):
    """Constant-gamma ground clutter: sigma0 = gamma * sin(grazing)."""
    GAMMA_DB = {"asphalt": -32.0, "grass": -20.0}
    SPREAD_MPS = {"asphalt": 0.05, "grass": 0.25}       # intrinsic Doppler spread (wind-blown grass)
    DOPPLER_SIDELOBE = 1e-4                            # -40 dB Doppler window sidelobes (clutter leakage floor)

    def grid(self, radar, scene, o, R_ws, ac_vel, r, bearing):
        """Vectorised model for one resolution cell per element.
        r: slant range [m], bearing: world azimuth [rad] (arrays of equal shape).
        Returns cnr (clutter-to-noise ratio per cell, before RX-elevation and Doppler selection),
        el_g (sensor elevation of the ground patch, deg), v_c (clutter radial velocity) and sig_c
        (clutter Doppler spread). cnr = 0 where the ground is not reached at that range."""
        cfg, runway = radar.config, scene.runway
        r = np.asarray(r, dtype=float)
        bearing = np.asarray(bearing, dtype=float)
        h = o[2] - runway.z
        ok = r > h
        rr = np.where(ok, r, h + 1.0)
        psi = np.arcsin(h / rr)                                        # grazing angle (flat earth)
        d = np.sqrt(rr ** 2 - h ** 2)
        gp = np.stack([o[0] + d * np.cos(bearing), o[1] + d * np.sin(bearing),
                       np.full_like(d, runway.z)], axis=-1)            # ground patch
        asphalt = runway.is_asphalt(gp[..., 0], gp[..., 1])
        gamma = np.where(asphalt, 10 ** (self.GAMMA_DB["asphalt"] / 10), 10 ** (self.GAMMA_DB["grass"] / 10))
        spread = np.where(asphalt, self.SPREAD_MPS["asphalt"], self.SPREAD_MPS["grass"])
        th_az, th_el = math.radians(cfg.rx_az_bw), math.radians(cfg.rx_el_bw)
        area = np.minimum(rr * th_az * cfg.range_res / np.cos(psi),             # pulse-limited
                          rr * rr * th_az * th_el / np.maximum(np.sin(psi), 1e-6))  # beam-limited
        s = (gp - o) @ R_ws
        az_g = np.degrees(np.arctan2(s[..., 1], s[..., 0]))
        el_g = np.degrees(np.arcsin(np.clip(s[..., 2] / rr, -1.0, 1.0)))
        gain_db = -GAUSS_BEAM_DB * ((az_g / cfg.tx_az_bw) ** 2 + (el_g / cfg.tx_el_bw) ** 2)
        gain_db += 10.0 * cfg.scan_exp * np.log10(
            np.maximum(np.cos(np.radians(az_g)) * np.cos(np.radians(el_g)), 1e-3))
        cnr = (cfg.snr_unit / rr ** 4 * 10 ** (gain_db / 10) * radar.atmosphere.factor(rr)
               * gamma * np.sin(psi) * area * cfg.eclipsing(rr))
        los = (gp - o) / rr[..., None]
        v_c = -(los @ ac_vel)                                          # stationary ground
        speed = float(np.linalg.norm(ac_vel))
        sin_a = np.sqrt(np.clip(1.0 - (v_c / speed) ** 2, 0.0, None)) if speed > 0 else np.zeros_like(rr)
        sig_c = np.hypot(spread, speed * sin_a * th_az / 2.355)        # intrinsic + beam-width spread
        return np.where(ok, cnr, 0.0), el_g, v_c, sig_c

    def cnr(self, radar, scene, o, R_ws, ac_vel, rel_w, r, el, vr):
        """Clutter-to-noise ratio in the target's range / angle / Doppler resolution cell."""
        cfg = radar.config
        bearing = math.atan2(rel_w[1], rel_w[0])
        cnr, el_g, v_c, sig_c = (float(x) for x in self.grid(radar, scene, o, R_ws, ac_vel, r, bearing))
        if cnr <= 0.0:
            return 0.0
        cnr *= 10.0 ** (-GAUSS_BEAM_DB * ((el_g - el) / cfg.rx_el_bw) ** 2 / 10.0)  # RX elevation beam
        dv = wrap(vr - v_c, cfg.v_unamb)
        frac = cfg.vel_res * math.exp(-0.5 * (dv / sig_c) ** 2) / (math.sqrt(2 * math.pi) * sig_c)
        return cnr * min(1.0, frac + self.DOPPLER_SIDELOBE)


# ======================================================================
# Multipath
# ======================================================================
class NoMultipath:
    def terms(self, radar, scene, o, R_ws, p, el):
        """(two-way propagation factor, reflection coefficient used)."""
        return 1.0, 0.0

    def factor(self, radar, scene, o, R_ws, p, el):
        return self.terms(radar, scene, o, R_ws, p, el)[0]


class TwoRayMultipath(NoMultipath):
    """Two-way two-ray propagation factor |F_tx|^2 |F_rx|^2 over flat ground.
    Reflection coefficient -|Gamma| * roughness loss; the image ray is weighted by the TX
    illumination and the RX elevation beam (pointed at the target)."""
    GAMMA = {"asphalt": 0.9, "grass": 0.6}                 # reflection magnitude
    RMS_HEIGHT_M = {"asphalt": 0.003, "grass": 0.03}       # surface roughness

    def terms(self, radar, scene, o, R_ws, p, el):
        cfg, runway, lam = radar.config, scene.runway, radar.config.wavelength
        h_r, h_t = o[2] - runway.z, p[2] - runway.z
        if h_t <= 0.0 or h_r <= 0.0:
            return 1.0, 0.0
        dh = math.hypot(p[0] - o[0], p[1] - o[1])
        r_dir, r_ref = math.hypot(dh, h_r - h_t), math.hypot(dh, h_r + h_t)
        psi = math.atan2(h_r + h_t, dh)
        k = h_r / (h_r + h_t)                                          # specular point
        surf = runway.surface_at(o[0] + k * (p[0] - o[0]), o[1] + k * (p[1] - o[1]))
        rough = math.exp(-2.0 * (2 * math.pi * self.RMS_HEIGHT_M[surf] * math.sin(psi) / lam) ** 2)
        gamma = -self.GAMMA[surf] * rough
        _, el_i = sensor_az_el(np.array([p[0], p[1], 2 * runway.z - p[2]]), o, R_ws)
        g_tx = 10.0 ** (-GAUSS_BEAM_DB * (el_i ** 2 - el ** 2) / cfg.tx_el_bw ** 2 / 20.0)
        g_rx = 10.0 ** (-GAUSS_BEAM_DB * ((el_i - el) / cfg.rx_el_bw) ** 2 / 20.0)
        ph = complex(math.cos(2 * math.pi * (r_ref - r_dir) / lam), -math.sin(2 * math.pi * (r_ref - r_dir) / lam))
        return abs(1 + gamma * g_tx * ph) ** 2 * abs(1 + gamma * g_rx * ph) ** 2, gamma


# ======================================================================
# RCS fluctuation
# ======================================================================
class RcsFluctuation:
    """Swerling 1 / 3 RCS with frame-to-frame correlation set by aspect change.
    Complex scatterer amplitudes follow an AR(1) process with rho = exp(-d_aspect / theta_dec),
    theta_dec = lambda / (2 L) (L = largest target dimension). One instance may be shared by
    several radars: its state is keyed by (radar name, object id, scatterer)."""

    def __init__(self, rng):
        self.rng = rng
        self.state = {}

    def reset(self):
        """Forget all history: the next sample of every scatterer is an independent draw."""
        self.state = {}

    def _cn(self, n):
        return (self.rng.normal(size=n) + 1j * self.rng.normal(size=n)) / math.sqrt(2.0)

    @staticmethod
    def mean_rcs(tg, los):
        if not tg.aspect_dependent:
            return 10.0 ** (tg.rcs_dbsm / 10.0)
        hd = math.radians(tg.heading_deg)
        phi = math.atan2(-los[0] * math.sin(hd) + los[1] * math.cos(hd),
                         los[0] * math.cos(hd) + los[1] * math.sin(hd))
        front, side = 10.0 ** (tg.rcs_front_dbsm / 10.0), 10.0 ** (tg.rcs_side_dbsm / 10.0)
        return front * math.cos(phi) ** 2 + side * math.sin(phi) ** 2

    def sample(self, key, tg, pos, radar_pos, wavelength, n_scat=1):
        """Instantaneous RCS [m^2] of one of n_scat scatterers sharing the target's mean RCS."""
        los = (radar_pos - pos) / np.linalg.norm(radar_pos - pos)      # target -> radar
        n = 2 if (n_scat == 1 and tg.swerling_case == 3) else 1
        prev = self.state.get(key)
        if prev is None:
            amps = self._cn(n)
        else:
            d_aspect = math.acos(max(-1.0, min(1.0, float(np.dot(los, prev[1])))))
            rho = math.exp(-d_aspect / (wavelength / (2.0 * float(np.max(tg.size)))))
            amps = rho * prev[0] + math.sqrt(1.0 - rho * rho) * self._cn(n)
        self.state[key] = (amps, los)
        return self.mean_rcs(tg, los) / n_scat * float(np.mean(np.abs(amps) ** 2))


# ======================================================================
# Range-Doppler map
# ======================================================================
class RangeDopplerMap:
    """Range-Doppler map [Doppler x range], linear power relative to thermal noise, maximum over
    the receive beams. Contains the ground-clutter ridge (Doppler = -V cos(angle) of each beam),
    Doppler-sidelobe leakage, exponential speckle and the detections."""

    def __init__(self, max_range, vel_max=100.0, doppler_bins=64, range_bins=128,
                 beams_az_deg=np.arange(-59.0, 60.0, 2.0)):          # RX beams across +/-60 deg
        self.max_range, self.vel_max = max_range, vel_max
        self.doppler_bins, self.range_bins = doppler_bins, range_bins
        self.beams_az_deg = beams_az_deg
        self.range_axis = (np.arange(range_bins) + 0.5) * max_range / range_bins
        self.vel_axis = (np.arange(doppler_bins) + 0.5) / doppler_bins * 2 * vel_max - vel_max

    def compute(self, radar, scene, dets, o, R_ws, ac_vel, rng):
        cfg, clutter = radar.config, radar.clutter
        az = np.radians(self.beams_az_deg)
        d_w = np.stack([np.cos(az), np.sin(az), np.zeros_like(az)], axis=-1) @ R_ws.T
        B, Rr = np.meshgrid(np.arctan2(d_w[:, 1], d_w[:, 0]), self.range_axis, indexing="ij")
        cnr, _, v_c, sig_c = clutter.grid(radar, scene, o, R_ws, ac_vel, Rr, B)   # (beams, ranges)
        bin_w = 2 * self.vel_max / self.doppler_bins
        dv = np.maximum(np.abs(self.vel_axis[None, None, :] - v_c[..., None]) - bin_w / 2, 0.0)
        peak = np.minimum(1.0, cfg.vel_res / (math.sqrt(2 * math.pi) * sig_c))[..., None]
        clut = cnr[..., None] * (peak * np.exp(-0.5 * (dv / sig_c[..., None]) ** 2) + clutter.DOPPLER_SIDELOBE)
        floor = 1.0 + clut.max(axis=0).T                                   # (Doppler, range)
        rd = floor * rng.exponential(1.0, size=floor.shape)
        for d in dets:
            r_bin = int(np.clip(d[1] / cfg.max_range * self.range_bins, 0, self.range_bins - 1))
            v_bin = int(np.clip((d[4] + self.vel_max) / (2 * self.vel_max) * self.doppler_bins,
                                0, self.doppler_bins - 1))
            rd[v_bin, r_bin] += 10.0 ** (min(d[6], 70.0) / 10.0) * floor[v_bin, r_bin]
        return rd.astype(np.float32)


# ======================================================================
# The radar sensor
# ======================================================================
class Radar(Sensor):
    label = "Radar"

    def __init__(self, config, mount, fluctuation, atmosphere=None, clutter=None, multipath=None,
                 motion_loss=True, rd_map=None):
        super().__init__(mount)
        self.config = config
        self.name = f"radar_{config.name}"
        self.label = config.label or self.name
        self.fluctuation = fluctuation
        self.atmosphere = atmosphere or Atmosphere()
        self.clutter = clutter if clutter is not None else ConstantGammaClutter()
        self.multipath = multipath if multipath is not None else TwoRayMultipath()
        self.motion_loss_enabled = motion_loss
        self.rd_map = rd_map

    @classmethod
    def near(cls, fluctuation, **kw):
        cfg = NEAR_MODE()
        return cls(cfg, Mount((12.5, 0.0, 0.1)), fluctuation, rd_map=RangeDopplerMap(cfg.max_range), **kw)

    @classmethod
    def far(cls, fluctuation, **kw):
        return cls(FAR_MODE(), Mount((12.5, 0.0, 0.2)), fluctuation, **kw)

    # ------------------------------------------------------------------ physics
    def beam_gain(self, az, el, straddle=True):
        """Two-way pattern factor (linear): Gaussian TX illumination x RX element scan loss
        x RX straddle between digitally formed beams (spaced at half a beamwidth)."""
        cfg = self.config
        db = -GAUSS_BEAM_DB * ((az / cfg.tx_az_bw) ** 2 + (el / cfg.tx_el_bw) ** 2)
        c = max(math.cos(math.radians(az)) * math.cos(math.radians(el)), 1e-3)
        db += 10.0 * cfg.scan_exp * math.log10(c)
        if straddle:
            d_az = math.remainder(az, cfg.rx_az_bw / 2.0)
            d_el = math.remainder(el, cfg.rx_el_bw / 2.0)
            db -= GAUSS_BEAM_DB * ((d_az / cfg.rx_az_bw) ** 2 + (d_el / cfg.rx_el_bw) ** 2)
        return 10.0 ** (db / 10.0)

    def motion_loss(self, r, vr, v_rel):
        """Coherent-integration loss from target motion during the CPI (linear, <= 1).
        Range migration: the target moves |vr| * T_cpi, i.e. D_r = |vr| T / dR range cells, so its
        energy spreads over ~sqrt(1 + D_r^2) cells. Doppler migration: the range rate itself changes by
        a_r = (|v_rel|^2 - vr^2) / r (geometry, constant velocities), i.e. D_v = |a_r| T / dv Doppler
        cells. The target traces one line across the range-Doppler map, so its energy spreads over
        ~sqrt(1 + D_r^2 + D_v^2) cells: Loss = 1 / sqrt(1 + D_r^2 + D_v^2). Fitted to and checked against
        the MATLAB sample-level FMCW simulation (matlab/signal_level_radar_check.m): ~3 dB at 70 m/s closing."""
        if not self.motion_loss_enabled:
            return 1.0
        cfg = self.config
        d_r = abs(vr) * cfg.cpi_s / cfg.range_res
        a_r = max(float(np.dot(v_rel, v_rel)) - vr * vr, 0.0) / max(r, 1.0)
        d_v = a_r * cfg.cpi_s / cfg.vel_res
        return 1.0 / math.sqrt(1.0 + d_r * d_r + d_v * d_v)

    def mean_snr(self, r, rcs_dbsm, atmosphere=True):
        """Boresight mean SNR in free space (no clutter / multipath / fluctuation)."""
        prop = self.atmosphere.factor(r) if atmosphere else 1.0
        return self.config.snr_unit / r ** 4 * self.beam_gain(0.0, 0.0) * prop * 10 ** (rcs_dbsm / 10)

    def scan(self, scene, o, R_ws, ac_vel, tpos, rng):
        """Returns (detections [N x 7], association [N] true object id, 0 = false alarm)."""
        cfg, fluct = self.config, self.fluctuation
        cand, scat = [], []

        def measure(c):
            sinr = max(c["sinr"], 1.0)
            s2 = math.sqrt(2.0 * sinr)
            r_m = c["r"] + rng.normal(0, math.hypot(cfg.range_res / s2, cfg.floor_r))
            az_m = c["az"] + rng.normal(0, math.hypot(cfg.rx_az_bw / (1.6 * s2), cfg.floor_ang))
            el_m = c["el"] + rng.normal(0, math.hypot(cfg.rx_el_bw / (1.6 * s2), cfg.floor_ang))
            v_m = wrap(c["vr"] + rng.normal(0, math.hypot(cfg.vel_res / s2, cfg.floor_v)), cfg.v_unamb)
            # RCS estimate: the radar knows its own beam and a standard atmosphere, not the multipath
            sig_est = max(c["z"] - 1.0, 1e-3) * c["noise_pow"]
            return [r_m, az_m, el_m, v_m, 10.0 * math.log10(sig_est / c["k_est"]), 10.0 * math.log10(c["z"])]

        for tg, pos in scene.radar_objects(tpos):
            if tg.painted:
                continue                                   # flat paint has no meaningful RCS
            offs = tg.scatterer_offsets()
            for j, off in enumerate(offs):
                p = pos + off
                rel_w = p - o
                r = float(np.linalg.norm(rel_w))
                if not cfg.min_range <= r <= cfg.max_range:
                    continue
                az, el = sensor_az_el(p, o, R_ws)
                if abs(az) > cfg.az_fov or abs(el) > cfg.el_fov:
                    continue
                rcs = fluct.sample((cfg.name, tg.id, j), tg, p, o, cfg.wavelength, len(offs))
                k_est = cfg.snr_unit / r ** 4 * self.beam_gain(az, el) * self.atmosphere.factor(r)
                v_rel = tg.vel - ac_vel
                vr = float(np.dot(rel_w, v_rel) / r)                      # negative = closing
                # motion loss is a processing loss: it lowers the SNR (and therefore Pd and the
                # reported RCS, as in a real radar without motion compensation); k_est stays the
                # radar-equation calibration the radar would use.
                mp, gamma = self.multipath.terms(self, scene, o, R_ws, p, el)
                ml, ecl = self.motion_loss(r, vr, v_rel), cfg.eclipsing(r)
                snr = k_est * mp * rcs * ml * ecl
                noise_pow = 1.0 + self.clutter.cnr(self, scene, o, R_ws, ac_vel, rel_w, r, el, vr)  # (N+C)/N
                scat.append([tg.id, j, *p, *tg.vel, rcs, r, az, el, vr, _db(self.beam_gain(az, el)),
                             _db(self.atmosphere.factor(r)), _db(mp), gamma, _db(ml), _db(ecl), _db(snr),
                             _db(noise_pow - 1.0), 0.0])
                a = math.sqrt(snr) * np.exp(1j * rng.uniform(0, 2 * math.pi)) + math.sqrt(noise_pow) * \
                    (rng.normal() + 1j * rng.normal()) / math.sqrt(2.0)
                z = abs(a) ** 2 / noise_pow                               # CFAR-normalised power
                if z < cfg.threshold:
                    continue                                              # missed detection
                scat[-1][-1] = 1.0
                cand.append(dict(r=r, az=az, el=el, vr=vr, z=z, noise_pow=noise_pow, k_est=k_est,
                                 sinr=snr / noise_pow, tid=tg.id))

        # Scatterers in the same range / angle / Doppler resolution cell cannot be separated:
        # keep the strongest one per cell.
        kept = []
        for c in sorted(cand, key=lambda c: -c["z"]):
            if not any(abs(c["r"] - k["r"]) < cfg.range_res and abs(c["az"] - k["az"]) < cfg.rx_az_bw / 2
                       and abs(c["el"] - k["el"]) < cfg.rx_el_bw / 2
                       and abs(wrap(c["vr"] - k["vr"], cfg.v_unamb)) < cfg.vel_res for k in kept):
                kept.append(c)
        self.last_scatterers = np.array(scat, dtype=np.float64).reshape(-1, len(SCATTERER_COLUMNS.split(",")))
        rows = [measure(c) for c in kept]
        assoc = [c["tid"] for c in kept]

        # Thermal false alarms: Poisson count, uniform over the search volume
        for _ in range(rng.poisson(cfg.fa_per_frame)):
            r = rng.uniform(cfg.min_range, cfg.max_range)
            az = rng.uniform(-cfg.az_fov, cfg.az_fov)
            el = rng.uniform(-cfg.el_fov, cfg.el_fov)
            z = cfg.threshold + rng.exponential(1.0)                      # exceedance above threshold
            k_r = cfg.snr_unit / r ** 4 * self.beam_gain(az, el) * self.atmosphere.factor(r)
            rows.append([r, az, el, rng.uniform(-cfg.v_unamb, cfg.v_unamb),
                         10.0 * math.log10((z - 1.0) / k_r), 10.0 * math.log10(z)])
            assoc.append(0)

        if not rows:
            return np.empty((0, 7)), np.empty((0,), dtype=np.int32)
        order = np.argsort([row[0] for row in rows])                      # radar reports by range
        dets = np.array([[k + 1, *rows[i]] for k, i in enumerate(order)], dtype=np.float64)
        return dets, np.array([assoc[i] for i in order], dtype=np.int32)

    # ------------------------------------------------------------------ Sensor interface
    def capture(self, ctx):
        o, R = self.pose(ctx.state)
        vel = ctx.state.vel
        dets, assoc = self.scan(ctx.scene, o, R, vel, ctx.target_pos, ctx.rng)
        data = {"detections": dets}
        if self.rd_map is not None:
            data["range_doppler_map"] = self.rd_map.compute(self, ctx.scene, dets, o, R, vel, ctx.rng)
            data["rd_range_axis_m"] = self.rd_map.range_axis
            data["rd_velocity_axis_mps"] = self.rd_map.vel_axis
        n = self.config.name
        return Measurement(
            data=data,
            ground_truth={f"radar_{n}_assoc": assoc.astype(np.float64),
                          f"radar_{n}_scatterers": self.last_scatterers},
            summary={f"{n}_radar_dets": len(dets), f"{n}_radar_false_alarms": int((assoc == 0).sum()),
                     f"{n}_radar_target_ids": sorted(int(i) for i in assoc if i > 0)})

    def save(self, m, out_dir, frame_idx):
        sio.savemat(os.path.join(self.output_dir(out_dir), f"{self.name}_{frame_idx:04d}.mat"), m.data)

    def calibration(self):
        cfg = self.config
        meta = {"CarrierFreq_Hz": cfg.freq_hz, "Wavelength_m": cfg.wavelength,
                "MinRange_m": cfg.min_range, "MaxRange_m": cfg.max_range,
                "AzimuthFOV_deg": np.array([-cfg.az_fov, cfg.az_fov]),
                "ElevationFOV_deg": np.array([-cfg.el_fov, cfg.el_fov]),
                "AvgPower_W": cfg.p_avg_w, "CPI_s": cfg.cpi_s, "PRF_Hz": cfg.prf_hz,
                "Bandwidth_Hz": cfg.bandwidth_hz, "TxBeamwidth_deg": np.array([cfg.tx_az_bw, cfg.tx_el_bw]),
                "RxBeamwidth_deg": np.array([cfg.rx_az_bw, cfg.rx_el_bw]),
                "TxGain_dB": 10 * math.log10(cfg.gt), "RxGain_dB": 10 * math.log10(cfg.gr),
                "NoiseFigure_dB": cfg.nf_db, "SystemLoss_dB": cfg.loss_db, "Pfa": cfg.pfa,
                "Threshold_dB": 10 * math.log10(cfg.threshold),
                "RangeResolution_m": cfg.range_res, "VelocityRes_mps": cfg.vel_res,
                "UnambiguousVelocity_mps": cfg.v_unamb, "UnambiguousRange_m": cfg.r_unamb,
                "ExpectedFalseAlarmsPerFrame": cfg.fa_per_frame,
                "PulseWidth_s": cfg.pulse_width_s, "PeakPower_W": cfg.peak_power_w,
                "DutyCycle": cfg.duty_cycle, "BlindRange_m": cfg.blind_range, "RainRate_mmh": self.atmosphere.rain_rate,
                "MotionLoss": int(self.motion_loss_enabled),
                "ClutterGamma_dB": np.array([ConstantGammaClutter.GAMMA_DB["asphalt"],
                                             ConstantGammaClutter.GAMMA_DB["grass"]]),
                "ClutterSpread_mps": np.array([ConstantGammaClutter.SPREAD_MPS["asphalt"],
                                               ConstantGammaClutter.SPREAD_MPS["grass"]]),
                "ClutterSurfaces": "asphalt, grass"}
        if self.rd_map is not None:
            meta["DopplerAxis_mps"] = np.array([-self.rd_map.vel_max, self.rd_map.vel_max])
        meta["T_body"] = self.mount.T_body
        key = "Radar" + cfg.name[:1].upper() + cfg.name[1:]
        return {key: meta, "RadarDetectionColumns": DETECTION_COLUMNS, "RadarScattererColumns": SCATTERER_COLUMNS}

    def describe(self, scenario):
        cfg = self.config
        snr = (cfg.snr_unit / cfg.max_range ** 4 * 10 ** (cfg.ref_rcs_dbsm / 10)
               * self.atmosphere.factor(cfg.max_range))
        pd = cfg.pfa ** (1.0 / (1.0 + snr))                               # Swerling 1, noise-limited
        v = scenario.ground_speed_mps
        ml = -10 * math.log10(self.motion_loss(1000.0, -v, np.array([-v, 0, 0])))
        return (f"[RADAR {cfg.name:>4}] {cfg.ref_rcs_dbsm:+.0f} dBsm at {cfg.max_range:.0f} m: "
                f"SNR {10*math.log10(snr):5.1f} dB, Pd {pd:.2f} | dR {cfg.range_res:.2f} m, "
                f"dv {cfg.vel_res:.3f} m/s, v_unamb +/-{cfg.v_unamb:.1f} m/s, FA/frame {cfg.fa_per_frame:.2f} | "
                f"motion loss {'ON' if self.motion_loss_enabled else 'OFF'}: {ml:.1f} dB at {v:.0f} m/s closing")
