"""
Aircraft motion: the scripted landing (mirror of AircraftLandingPlugin.cc), the per-sequence
scenario (wind, turbulence, weather) and the flight disturbances layered on top of it.
"""

import math
from dataclasses import asdict, dataclass, replace

import numpy as np

DT = 0.1                                     # 10 Hz recording (also the LiDAR scan duration)
DEFAULT_VISIBILITY_KM = 20.0                 # meteorological visibility of the nominal scenario
PHASE_NAMES = {1: "Approach_3km", 2: "Flare", 3: "Rollout", 4: "Stopped"}


# ======================================================================
# Landing profile -- nominal values MUST match AircraftLandingPlugin.cc
# ======================================================================
@dataclass(frozen=True)
class LandingProfile:
    approach_speed: float = 72.0             # horizontal speed, m/s (~140 kts)
    glide_deg: float = 3.0
    glide_intercept_x: float = 300.0         # X where the glideslope meets the runway
    start_x: float = -3000.0
    flare_start_x: float = 100.0
    touchdown_x: float = 400.0
    touchdown_sink: float = 0.6              # m/s at wheel contact
    rollout_length: float = 1500.0
    nose_settle_dist: float = 150.0
    wheel_z: float = 3.03                    # model origin height when on the wheels
    # Body attitude (negative = NOSE UP in the Gazebo convention). On a -3 deg flight path an
    # airliner flies ~2.5 deg nose up (angle of attack ~5.5 deg) and rotates to ~5 deg nose up
    # for touchdown.
    pitch_approach: float = math.radians(-2.5)
    pitch_flare: float = math.radians(-5.0)


DEFAULT_PROFILE = LandingProfile()


@dataclass
class AircraftState:
    t: float
    phase: int
    phase_str: str
    flare_u: float
    pos: np.ndarray
    vel: np.ndarray
    rpy: np.ndarray


class LandingTrajectory:
    """State machine that mirrors AircraftLandingPlugin::OnUpdate step for step
    (with the default speed and glide angle it is the Gazebo replay exactly).
    speed is the GROUND speed on the approach; a scenario with wind passes a different value."""

    def __init__(self, speed=None, glide_deg=None, profile=DEFAULT_PROFILE):
        p = self.profile = profile
        self.V = p.approach_speed if speed is None else speed
        self.gamma = math.radians(p.glide_deg if glide_deg is None else glide_deg)
        self.tan_g = math.tan(self.gamma)
        self.x = p.start_x
        self.y = 0.0
        self.z = self.glide_z(self.x)
        self.pitch = p.pitch_approach
        self.vx = self.V
        self.vz = -self.V * self.tan_g
        self.phase = 1
        self.u = 0.0                                 # flare progress 0..1
        self.roll_time = 0.0
        self.roll_start_x = 0.0
        self.t = 0.0

    def glide_z(self, x):
        return (self.profile.glide_intercept_x - x) * self.tan_g + self.profile.wheel_z

    def flare_profile(self, x):
        p = self.profile
        D = p.touchdown_x - p.flare_start_x
        u = min(1.0, max(0.0, (x - p.flare_start_x) / D))
        z0 = self.glide_z(p.flare_start_x)
        z1 = p.wheel_z
        zp0 = -self.tan_g * D
        zp1 = -(p.touchdown_sink / self.V) * D
        u2, u3 = u * u, u ** 3
        h0 = 2 * u3 - 3 * u2 + 1
        h1 = -2 * u3 + 3 * u2
        h2 = u3 - 2 * u2 + u
        h3 = u3 - u2
        z = max(z0 * h0 + z1 * h1 + zp0 * h2 + zp1 * h3, p.wheel_z)
        d0 = 6 * u2 - 6 * u
        d1 = -6 * u2 + 6 * u
        d2 = 3 * u2 - 4 * u + 1
        d3 = 3 * u2 - 2 * u
        dzdx = (z0 * d0 + z1 * d1 + zp0 * d2 + zp1 * d3) / D
        return z, dzdx * self.V, u                   # z, vz [m/s], progress

    def step(self, dt=DT):
        p = self.profile
        self.t += dt
        if self.phase == 4:
            return self.state()

        if self.phase < 3:
            if self.x < p.flare_start_x:
                self.phase = 1
            elif self.x < p.touchdown_x:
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
            self.pitch = p.pitch_approach
        elif self.phase == 2:
            self.x += self.V * dt
            self.vx = self.V
            self.z, self.vz, self.u = self.flare_profile(self.x)
            self.pitch = p.pitch_approach * (1.0 - self.u) + p.pitch_flare * self.u
            if self.x >= p.touchdown_x:
                # wheel contact happened inside this step at exactly touchdown_x: the frame ends
                # on the ground, so it is already a rollout frame (no residual sink rate)
                self.phase = 3
                self.roll_start_x = p.touchdown_x
                self.roll_time = (self.x - p.touchdown_x) / self.V - dt     # rollout below adds dt
        if self.phase >= 3:
            self.u = 1.0
            T = 2.0 * p.rollout_length / self.V
            self.roll_time += dt
            tau = min(1.0, self.roll_time / T)
            self.vx = 0.5 * self.V * (1.0 + math.cos(math.pi * tau))
            self.x = self.roll_start_x + p.rollout_length * (tau + math.sin(math.pi * tau) / math.pi)
            self.z = p.wheel_z
            self.vz = 0.0
            drop = min(1.0, max(0.0, (self.x - self.roll_start_x) / p.nose_settle_dist))
            self.pitch = p.pitch_flare * (1.0 - drop)
            if tau >= 1.0:
                self.phase = 4
                self.vx = 0.0
                self.pitch = 0.0
        return self.state()

    def state(self):
        return AircraftState(
            t=self.t, phase=self.phase, phase_str=PHASE_NAMES[self.phase], flare_u=self.u,
            pos=np.array([self.x, self.y, self.z]),
            vel=np.array([self.vx, 0.0, self.vz]),
            rpy=np.array([0.0, self.pitch, 0.0]),
        )


# ======================================================================
# Scenario (Python only -- not in the Gazebo replay)
# ======================================================================
@dataclass
class Scenario:
    """Per-sequence conditions."""
    nominal: bool
    wind_speed_mps: float
    wind_from_deg: float
    wind_vec: list
    airspeed_mps: float
    ground_speed_mps: float
    glide_deg: float
    turbulence: str
    turb_scale: float
    loc_sigma_m: float
    gs_sigma_m: float
    rain_rate_mmh: float
    visibility_km: float

    @classmethod
    def nominal_replay(cls, profile=DEFAULT_PROFILE):
        """Reproduces the Gazebo replay (no wind, no errors)."""
        return cls(nominal=True, wind_speed_mps=0.0, wind_from_deg=0.0, wind_vec=[0.0, 0.0],
                   airspeed_mps=profile.approach_speed, ground_speed_mps=profile.approach_speed,
                   glide_deg=profile.glide_deg, turbulence="none", turb_scale=0.0, loc_sigma_m=0.0,
                   gs_sigma_m=0.0, rain_rate_mmh=0.0, visibility_km=DEFAULT_VISIBILITY_KM)

    @classmethod
    def random(cls, rng):
        wind_speed = float(rng.uniform(0.0, 12.0))
        wind_from = float(rng.uniform(0.0, 360.0))      # direction the wind comes FROM, 0 = from +X (headwind)
        w = -wind_speed * np.array([math.cos(math.radians(wind_from)), math.sin(math.radians(wind_from))])
        airspeed = float(rng.uniform(66.0, 76.0))       # Vapp, ~128-148 kt
        ground_speed = math.sqrt(airspeed ** 2 - w[1] ** 2) + w[0]
        turb = str(rng.choice(["light", "light", "moderate"])) if wind_speed > 4.0 else "light"
        rain = float(rng.uniform(1.0, 20.0)) if rng.random() < 0.25 else 0.0
        vis = float(rng.uniform(3.0, 10.0)) if rain > 0 else float(rng.uniform(8.0, 40.0))
        # draw order matters for reproducibility: glide, localizer, glideslope come last
        glide = float(rng.uniform(2.8, 3.2))
        loc = float(rng.uniform(1.0, 5.0))
        gs = float(rng.uniform(0.5, 2.5))
        return cls(nominal=False, wind_speed_mps=wind_speed, wind_from_deg=wind_from, wind_vec=w.tolist(),
                   airspeed_mps=airspeed, ground_speed_mps=ground_speed, glide_deg=glide,
                   turbulence=turb, turb_scale={"light": 1.0, "moderate": 2.0}[turb],
                   loc_sigma_m=loc, gs_sigma_m=gs, rain_rate_mmh=rain, visibility_km=vis)

    def to_dict(self):
        return asdict(self)


def make_scenario(rng, nominal):
    """nominal=True reproduces the Gazebo replay (no wind, no errors)."""
    return Scenario.nominal_replay() if nominal else Scenario.random(rng)


# ======================================================================
# Flight disturbances
# ======================================================================
class SmoothNoise:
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

    def __init__(self, rng, scen, profile=DEFAULT_PROFILE):
        self.rng, self.s, self.profile = rng, scen, profile
        self.lat = SmoothNoise(rng, scen.loc_sigma_m, 40.0, tau_c=2.0)
        self.vert = SmoothNoise(rng, scen.gs_sigma_m, 25.0, tau_c=2.0)
        ts = scen.turb_scale
        self.att = [SmoothNoise(rng, math.radians(sd) * ts, per, 0.5)
                    for sd, per in zip(self.ATT_SIGMA_DEG, self.ATT_PERIOD_S)]
        self.gnd = [SmoothNoise(rng, math.radians(sd), 0.6, 0.3) for sd in self.GROUND_SIGMA_DEG]
        self.dz_flare = self.sz_flare = None
        self.y_roll = None
        self.t_roll = 0.0

    def apply(self, st, dt=DT):
        s, p = self.s, self.profile
        if s.nominal:
            return st
        x, phase = st.pos[0], st.phase
        vel = st.vel.copy()
        if phase == 1:
            k = min(1.0, max(0.2, (p.flare_start_x - x) / 2000.0))  # ILS beams narrow near the runway
            y = self.lat.step(s.loc_sigma_m * k, dt)
            dz = self.vert.step(s.gs_sigma_m * k, dt)
            vy, vdz = self.lat.v, self.vert.v
        elif phase == 2:
            D = p.touchdown_x - p.flare_start_x
            if self.dz_flare is None:                               # glideslope error at flare entry
                self.dz_flare = self.vert.x
                self.sz_flare = self.vert.v * D / max(vel[0], 1.0)  # its rate, per unit flare progress
            u = st.flare_u
            # cubic Hermite: keeps the error AND its rate continuous at flare entry, both zero at touchdown
            dz = (1.0 - u) ** 2 * (self.dz_flare * (1.0 + 2.0 * u) + self.sz_flare * u)
            vdz = (self.dz_flare * (6 * u * u - 6 * u) + self.sz_flare * (3 * u * u - 4 * u + 1)) * vel[0] / D
            y = self.lat.step(0.3 * s.loc_sigma_m, dt)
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
            sig = np.radians(self.ATT_SIGMA_DEG) * s.turb_scale
            att = np.array([self.att[i].step(sig[i], dt) for i in range(3)])
        else:
            sig = np.radians(self.GROUND_SIGMA_DEG) * (phase == 3)
            fade = np.array([a.step(0.0, dt) for a in self.att])   # airborne turbulence dies out
            att = fade + np.array([self.gnd[i].step(sig[i], dt) for i in range(3)])

        pos = st.pos + np.array([0.0, y, dz])
        pos[2] = max(pos[2], p.wheel_z)
        vel[1] = vy
        vel[2] += vdz
        # heading = crab into the crosswind (air-relative velocity direction), de-crabbed in the flare
        w = np.array(s.wind_vec)
        crab = math.atan2(vel[1] - w[1], max(vel[0] - w[0], 1.0)) if phase < 3 else 0.0
        if phase == 2:
            crab *= (1.0 - st.flare_u)
        rpy = st.rpy + att + np.array([0.0, 0.0, crab])
        return replace(st, pos=pos, vel=vel, rpy=rpy)
