# Radar parameters used in the dataset

This document lists every radar parameter the dataset uses. For each one it gives the value, the formula behind it, and how it compares with the client specification "Table 3: RTX Radar Sensor Configuration Parameters".

The numbers come from `NEAR_MODE()` / `FAR_MODE()` in `scripts/landing_sim/sensors/radar.py`. The generator writes them to `dataset/calibration_metadata.mat` (`RadarNear`, `RadarFar`), and the MATLAB scripts read them from there, so the two sides always use the same values.

Constants: c = 299 792 458 m/s, k·T0 = 1.380649e-23 × 290 W/Hz.

## 1. Table 3 compared with the dataset

| Table 3 parameter | Table 3 value | Dataset value | Status / reason |
|---|---|---|---|
| Operating frequency | 9 GHz | 9 GHz | as specified |
| Wavelength | 0.033 m | λ = c/f = 0.0333 m | as specified |
| Update / scan rate | 30°/s (if mechanical) | electronic: whole field of view every frame (10 Hz), one CPI per frame | digital receive beams instead of a mechanical scan |
| Trace tree depth | 3 bounces | 1 ground bounce (two-ray: direct + ground-reflected, both ways = 4 paths) | over a flat runway, more bounces need vertical surfaces; not modelled |
| Antenna gain mode | COSINE | Gaussian beams + cos^1.5 element scan loss | Gaussian main beam; cosine roll-off over scan angle |
| **Near mode** | | | |
| Maximum range | 1 Nm | 1852 m | as specified |
| Azimuth FOV | ±60° | ±60° | as specified |
| Elevation FOV | ±15° | ±15° | as specified |
| Range resolution | 5.0 m | c/(2B) = 3.0 m (B = 50 MHz) | better than specified |
| Range accuracy | 0.4 m | σ_r ≈ 0.4 m near the detection threshold (falls as SNR rises) | as specified |
| Velocity resolution | 0.147 m/s | λ/(2·CPI) = 0.208 m/s (CPI 80 ms) | 0.147 m/s needs a 113 ms CPI, which does not fit in the 100 ms frame. Table 3 says "depends on CPI chosen" |
| Max detectable velocity | 50 m/s | unambiguous ±λ·PRF/4 = ±166.6 m/s | wider than specified: the aircraft closes on stationary objects at up to ~72 m/s |
| Range bins | detection distance / range resolution | 1852 / 3.0 = 617 cells. The signal-level map has 1236 rows (sampled every 1.5 m, fs = 2B) | as defined |
| Velocity bins | PRF × CPI | 20 kHz × 80 ms = 1600 | as defined |
| Azimuth bins | (blank) | 121 receive beams, −60°…+60°, 1° apart, 2° wide | dataset choice |
| Elevation bins | (blank) | beams 8° wide, 4° apart (8 across ±15°) | dataset choice |
| Power factor | 0.7 | **not applied** | meaning not defined in Table 3. If it scales transmit power, every SNR and CNR drops by 1.5 dB. **Client to confirm.** |
| **Far mode** | | | |
| Maximum range | 20 Nm | 37 040 m | as specified |
| Azimuth FOV | ±4° | ±4° | as specified |
| Elevation FOV | ±7° | ±7° | as specified |
| Range resolution | 1.79 m | c/(2B) = 1.79 m (B = 83.7 MHz) | as specified |
| Velocity resolution | 0.40 m/s | λ/(2·CPI) = 0.42 m/s (CPI 40 ms) | close to specified |
| **Noise and CFAR** | | | |
| CFAR mode | 2D | detection level: SINR threshold set from Pfa. Signal level: 2-D CFAR (CFARDetector2D) on each range-Doppler map | as specified |
| Range / azimuth / velocity noise mean | 0 | 0 (no bias) | as specified |
| Range / azimuth / velocity noise std | 0 | **not 0**: errors follow the radar physics (σ ∝ 1/√(2·SINR)), plus small floors | an error-free sensor is not realistic. Setting the floors to 0 is a one-line change |

## 2. Waveform: pulse-Doppler (pulsed LFM)

The client ruled out FMCW, which transmits 100 % of the time. Average power, bandwidth, PRF and CPI are unchanged from the FMCW design. Only the pulse length is new, so resolution and SNR stay the same and **every Table 3 value above still holds**.

| Quantity | Formula | Near | Far |
|---|---|---|---|
| Pulse width τ | chosen | 0.2 µs | 2.5 µs |
| PRF | chosen | 20 kHz | 4 kHz |
| PRI | 1/PRF | 50 µs | 250 µs |
| Duty cycle | τ·PRF | 0.4 % | 1 % |
| Average power P_avg | chosen | 0.03 W | 20 W |
| Peak power | P_avg / duty | 7.5 W | 2 kW |
| Bandwidth B | chosen | 50 MHz | 83.7 MHz |
| Time-bandwidth (pulse compression gain) | τ·B | 10 | 209 |
| Pulses per CPI N | PRF·CPI | 1600 | 160 |
| CPI | chosen | 80 ms | 40 ms |
| Blind zone (receiver off while transmitting) | c·τ/2 | 30 m | 375 m |
| Unambiguous range | c/(2·PRF) | 7.5 km | 37.5 km |
| Unambiguous velocity | ±λ·PRF/4 | ±166.6 m/s | ±33.3 m/s (the ~72 m/s closing speed aliases) |

The Far blind zone (375 m) lies well inside the Near mode's coverage (1852 m), so nothing is lost.

## 3. Radar equation (detection level, Python)

Gains use the rule of thumb G = 26 000 / (θ_az·θ_el), with beamwidths in degrees:

| Mode | TX beam | G_t | RX beam | G_r | NF | Losses |
|---|---|---|---|---|---|---|
| Near | 120° × 30° | 8.6 dBi | 2° × 8° | 32.1 dBi | 5 dB | 6 dB |
| Far | 8° × 14° | 23.7 dBi | 2° × 3.5° | 35.7 dBi | 4 dB | 8 dB |

Energy form of the radar equation. With a pulsed waveform, P_peak·τ·N = P_avg·CPI, so the result is the same:

    SNR = P_avg · CPI · G_t · G_r · λ² · σ / ((4π)³ · k T0 · F · L · R⁴)
          × beam pattern × air/rain loss × multipath × motion loss × eclipsing

- **SNR of 1 m² at 1 m:** 144.9 dB (Near), 187.8 dB (Far).
- **Beam pattern:** Gaussian, loss = 12.04·(offset / beamwidth)² dB, so −3 dB at half a beamwidth.
  - Element scan loss: cos^1.5(az)·cos^1.5(el).
  - Straddle loss: beams sit half a beamwidth apart.
- **Air and rain:** clear air 0.012 dB/km one-way. Rain uses ITU-R P.838: γ = 0.0094·R^1.27 dB/km.
- **Multipath (two-ray):**
  - Factor |1 + Γ·g·e^{jΔφ}|², applied on both the out and back legs.
  - Γ = 0.9 on asphalt, 0.6 on grass.
  - Times the roughness factor exp(−2(2π h_rms sinψ/λ)²), with h_rms = 3 mm (asphalt) and 3 cm (grass).
- **Eclipsing:** SNR × f². f is the fraction of the echo received outside the transmit windows [0, τ] and [PRI, PRI+τ]: f = clip((min(t0+τ, PRI) − max(t0, τ))/τ, 0, 1).
- **Motion loss:** 1/√(1 + D_r² + D_v²).
  - D_r = |v_r|·CPI / ΔR: range migration in cells.
  - D_v = a_r·CPI / Δv: Doppler migration in cells.
- **RCS:** Swerling 1, or Swerling 3 for vehicles and NAVAIDs. Frame-to-frame correlation is exp(−Δaspect / (λ/2L)).
- **Detection:** Pfa = 1e-8 per cell, so the threshold is −ln(Pfa) = 12.65 dB on SINR = S/(N + C).
  - Number of cells: Near 2.2e8, Far 5.3e7.
  - Expected thermal false alarms per frame: Near 2.2, Far 0.5.
- **Measurement errors:**
  - σ_r = √((ΔR/√(2·SINR))² + 0.05²)
  - σ_v = √((Δv/√(2·SINR))² + 0.02²)
  - σ_az = √((θ_az/(1.6·√(2·SINR)))² + 0.05²)
  - The floors shown are Near mode; Far mode uses 0.2 m and 0.05 m/s.

## 4. Ground clutter (runway and grass modelled separately)

Constant-gamma model: σ0 = γ·sin(grazing). Which surface applies is decided by where the ground patch lies: inside the runway rectangle (x 0…3200 m, |y| ≤ 30 m) it is asphalt; everywhere else it is grass.

| Surface | γ | Intrinsic Doppler spread | Multipath Γ | Roughness h_rms |
|---|---|---|---|---|
| Runway (asphalt) | −32 dB | 0.05 m/s | 0.9 | 3 mm |
| Grass | −20 dB | 0.25 m/s (wind) | 0.6 | 3 cm |

How each level models clutter:
- **Detection level (Python):**
  - CNR in the object's own range / beam / Doppler cell = radar equation × σ0 × cell area × eclipsing.
  - Doppler spread = beam width (V·sin(angle)·θ_az) plus the intrinsic spread.
  - Doppler window leakage is modelled as a −40 dB floor.
- **Signal level (MATLAB):**
  - The ground is split into patches every 0.05° × 1.5 m.
  - Each patch has RCS = σ0·R·ΔR·Δφ and a random (Rayleigh) amplitude.
  - Its phase history is exact for the moving radar.
  - The clutter ridge, its spread and the speckle all come out of the simulation; none is set by hand.

## 5. Signal-level simulation (MATLAB `experiments/pulsed_radar_rd/matlab/pulsed_radar_rd.m`, Near and Far mode)

| Item | Near | Far |
|---|---|---|
| Sample rate | fs = 2B = 100 MHz: 5000 samples per PRI, 20 per pulse | 167.48 MHz (2B rounded to a whole number of samples per PRI, a Toolbox requirement): 41,870 per PRI, 419 per pulse |
| Pulses per map | 1600 (80 ms) | 160 (40 ms) |
| Echo chain | LinearFMWaveform → Transmitter → TwoRayChannel (out) → RadarTarget → TwoRayChannel (back) → antenna patterns. The RCS values are Python's draws for that frame | same |
| Receiver noise | ReceiverPreamp level, k·T0·F·fs = 1.27e-12 W per sample. Receiver blanked while transmitting | 1.68e-12 W per sample (NF 4 dB, wider band) |
| Ground clutter patches | 0.05° × 1.5 m out to 1942 m (~3 million) | 0.1° × 0.9 m out to 37.1 km (~7 million). Near boresight the ground Doppler hardly changes with azimuth, so 0.1° still puts many patches in each cell |
| Receive beams | 121 digital beams in azimuth (−60…+60°, 1° apart, 2° wide). Elevation beams (8° wide, 4° apart) exist only inside the ±15° field of view, so ground far below the FOV (the "altitude line") arrives through the edge of the lowest beam | 9 beams (−4…+4°, 1° apart, 2° wide); elevation beams 3.5° wide inside ±7° |
| Range-Doppler processing | RangeDopplerResponse: matched filter with a Taylor −30 dB range taper, Doppler FFT with a Taylor −60 dB taper | same; the Doppler axis covers ±33 m/s, so the ~70 m/s approach speed appears aliased (as in Python's Far detections) |
| CFAR | CFARDetector2D, ordered statistic (75th percentile). Guard cells 2 (range) × 1 (Doppler); training cells 12 × 1. Training runs along range in the same Doppler column, because the clutter ridge is only 1–2 Doppler bins wide. Design Pfa = 2e-10: neighbouring map cells are correlated (2 samples per range cell, Doppler taper), and on noise-only maps (`cfar_noise_calibration.m`) this gives the dataset's 1e-8 per cell | same |
| Sidelobe gating | A detection is dropped if one ≥ 40 dB stronger is in the same range cell (its Doppler sidelobe), or one ≥ 25 dB stronger is in the same Doppler column within c·τ/2 (its range sidelobe) | same. Needed mainly in Far mode, where objects reach 80–100 dB SNR and the −60 dB Doppler window still leaves sidelobes 20–40 dB above noise |
| Detection report | Hits in neighbouring beams are merged; azimuth from a parabola through the beam powers. Reported from blind zone + 30 m (60 m) to 1852 m | from blind zone + 30 m (405 m) to 37,040 m |
| Detection labels | `truth_id` per CFAR detection: the object id when it lies within 2 range cells, 3 Doppler cells and 3° of one of the object's scatterers; −1 = ground clutter (on the stationary-ground Doppler of its direction, ±2 cells); 0 = false alarm | same (Doppler compared modulo the aliasing interval) |
| Saved map (one per frame) | `dataset/radar_near_rd/radar_near_rd_NNNN.mat`: 1236 × 1600 map in dB over noise (maximum over the beams), the beam azimuth of each cell, CFAR detections [range, range rate, az, peak, truth_id], and labels for every scatterer | `dataset/radar_far_rd/radar_far_rd_NNNN.mat`: 20,693 × 160, one row per 1.79 m range cell (maximum of the 2 samples in it, so no peak is lost) |
| Reproducibility | Noise and clutter draws are seeded with the frame number | same |

## 6. Effects at detection level and at signal level

| Effect | Detection level (Python, every frame) | Signal level (MATLAB, map per frame) |
|---|---|---|
| Both radar modes | Near and Far | Near and Far (`'Mode', 'far'`), one map per frame for all 945 frames |
| Thermal noise | in the SNR | ReceiverPreamp noise in the IQ |
| RCS fluctuation (Swerling) | drawn per frame | uses the same draw (`MeanRCSSource` = input port) |
| Beam pattern, straddle | formula | per-beam weighting of each echo |
| Air / rain loss | formula | same formula on the echo amplitude |
| Multipath (ground bounce) | two-ray formula | TwoRayChannel, 4 paths per scatterer |
| Eclipsing / blind zone | f² formula | receiver actually blanked |
| Motion (migration) loss | formula | occurs naturally (moving platforms) |
| Ground clutter, asphalt vs grass | CNR formula in the object's cell | ground patches in the IQ, separate γ per surface |
| CFAR | ideal threshold on S/(N+C) | CFARDetector2D on each beam map |
| False alarms | thermal only (Poisson, ~2 per frame Near, ~0.5 Far) | thermal (1.4 per frame Near, 0.6 Far) plus real ground-clutter returns above the CFAR threshold, labelled `truth_id = −1` |
| Angle measurement | formula (σ_az) | beam-power interpolation |

## 7. Open points for the client

1. **Power factor 0.7:** what it means, and whether it should be applied.
2. **Velocity resolution 0.147 m/s:** needs a 113 ms CPI, which is longer than the 100 ms frame. Accept 0.208 m/s, or lower the frame rate.
3. **Max velocity 50 m/s:** the closing speed on approach is ~72 m/s, so we use ±167 m/s. Confirm.
4. **Measurement noise 0 in Table 3:** the dataset uses physical errors. Confirm, or set them to 0.
5. **Trace depth 3:** the dataset has one ground bounce. More bounces would need buildings to be modelled as reflecting walls.
