function results = signal_level_radar_check(datasetDir, frames, varargin)
%SIGNAL_LEVEL_RADAR_CHECK Signal-level (IQ) simulation of the NEAR radar for selected dataset
% frames with Phased Array System Toolbox (R2020a), compared with the Python dataset.
%
%   results = signal_level_radar_check()                  % ../dataset, 3 frames chosen automatically
%   results = signal_level_radar_check(datasetDir, [610 700 760])
%   results = signal_level_radar_check([], [], 'Static', true)   % diagnostic: freeze all motion
%   results = signal_level_radar_check([], [100 300], 'SaveIQ', true)  % also save the IQ cube
%
% 'SaveIQ', true writes <datasetDir>/radar_near_iq/radar_near_iq_XXXX.mat per frame:
%   iq            [Nfast x Nsweeps] complex single: dechirped (beat) receiver samples, i.e. the
%                 FMCW ADC output. Column m = sweep m, row n = fast-time sample n.
%   range_doppler_map_db, rd_range_axis_m, rd_velocity_axis_mps: FFT range-Doppler map of iq
%   cfar_detections [range_m, range_rate_mps, power_db] from a 2-D CA-CFAR on that map
%   waveform / target structs describing what was simulated. (About 25 MB per frame.)
%
% 'Static', true sets every velocity to zero (no Doppler, no range migration during the CPI).
% It isolates the radar-equation energy bookkeeping from the motion effects.
%
% What it does, per frame:
%   1. Reads the aircraft pose and target positions from ground_truth/gt_XXXX.mat and the radar
%      parameters from calibration_metadata.mat (the same values the Python generator used).
%   2. Simulates an FMCW radar sweep by sweep: phased.FMCWWaveform -> phased.Transmitter ->
%      phased.FreeSpace (two-way delay, Doppler, spreading loss) -> phased.RadarTarget ->
%      phased.ReceiverPreamp (thermal noise k*T0*F*fs) -> dechirp. Aircraft and targets move
%      during the 80 ms CPI (phased.Platform), so range migration is included.
%   3. Forms the range-Doppler map (phased.RangeDopplerResponse) and runs a 2-D CA-CFAR
%      (phased.CFARDetector2D) at the dataset's Pfa.
%   4. Compares, per target: the SNR measured in the IQ simulation with the radar-equation SNR
%      (radareqsnr) and the detection range / range rate with the Python detections.
%
% Waveform: FMCW, sweep 1/PRF = 50 us, bandwidth 50 MHz, 1600 sweeps = 80 ms CPI, average
% power = P_avg (FMCW transmits continuously). Range resolution 3 m, velocity resolution
% 0.21 m/s, unambiguous velocity +/-166.6 m/s: identical to the Python near-mode numbers.
%
% Deliberate simplifications (stated in the output):
%   - Each target is one point scatterer with its MEAN (aspect-dependent) RCS, non-fluctuating,
%     so the measured SNR can be compared with the mean radar-equation SNR. (Python adds
%     Swerling fluctuation, multiple scatterers, clutter and multipath on top.)
%   - Antenna: TX/RX gains and the Gaussian TX pattern + scan loss are applied as amplitude
%     factors (beam steered on each target), not via an element-level array.
%   - Ground clutter, multipath and airport scenery are not simulated at signal level.
% Nothing in the Python scripts is changed.

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(datasetDir)
    datasetDir = fullfile(here, '..', 'dataset');
end
gtDir = fullfile(datasetDir, 'ground_truth');
meta = load(fullfile(datasetDir, 'calibration_metadata.mat'));
summ = jsondecode(fileread(fullfile(datasetDir, 'dataset_summary.json')));
P = meta.RadarNear;
targets = summ.targets;                       % jsondecode: cell array when fields differ
if ~iscell(targets), targets = num2cell(targets); end
if nargin < 2 || isempty(frames)
    frames = pick_frames(gtDir);
end
ip = inputParser; ip.addParameter('Static', false); ip.addParameter('SaveIQ', false); ip.parse(varargin{:});
STATIC = ip.Results.Static; SAVE_IQ = ip.Results.SaveIQ;
iqDir = fullfile(datasetDir, 'radar_near_iq');
if SAVE_IQ && ~isfolder(iqDir), mkdir(iqDir); end
tag = ''; if STATIC, tag = '_static'; end
outDir = fullfile(here, '..', 'validation');
if ~isfolder(outDir), mkdir(outDir); end
diary(fullfile(outDir, ['matlab_signal_level_log' tag '.txt'])); diary on; cleanup = onCleanup(@() diary('off'));

% ---------------------------------------------------------------- radar parameters
c = physconst('LightSpeed'); kB = physconst('Boltzmann');
fc = P.CarrierFreq_Hz; lambda = c / fc;
B = P.Bandwidth_Hz; Tsw = 1 / P.PRF_Hz; Nsw = round(P.CPI_s / Tsw);
fs = 2 * B;              % 2x oversampling: keeps the chirp away from Nyquist (fractional-delay filters)
Pavg = P.AvgPower_W; GtDb = P.TxGain_dB; GrDb = P.RxGain_dB; NF = P.NoiseFigure_dB; Lsys = P.SystemLoss_dB;
txBw = P.TxBeamwidth_deg; SCAN_EXP = 1.5; GAUSS_DB = 12.04; ATM_DB_PER_KM = 0.012;
RAIN_K = 0.0094; RAIN_ALPHA = 1.27; rain = P.RainRate_mmh;
rangeRes = c / (2 * B); velRes = lambda / (2 * P.CPI_s);
PAINTED = {'RunwayFeature', 'TouchdownZone'};

fprintf('\n=== Signal-level FMCW simulation of the NEAR radar (Phased Array System Toolbox %s) ===\n', ...
    version('-release'));
fprintf('fc %.1f GHz, B %.0f MHz, sweep %.0f us x %d = CPI %.0f ms, P_avg %.3f W, Gt %.1f dBi, Gr %.1f dBi, NF %.0f dB, L %.0f dB\n', ...
    fc / 1e9, B / 1e6, Tsw * 1e6, Nsw, Nsw * Tsw * 1e3, Pavg, GtDb, GrDb, NF, Lsys);
fprintf('range res %.2f m, velocity res %.3f m/s, Pfa %.0e, frames: %s\n', rangeRes, velRes, P.Pfa, mat2str(frames));
if STATIC, fprintf('*** STATIC diagnostic: all velocities set to zero ***\n'); end

wav = phased.FMCWWaveform('SweepTime', Tsw, 'SweepBandwidth', B, 'SampleRate', fs, 'SweepInterval', 'Symmetric');
Nfast = round(Tsw * fs);
rdr = phased.RangeDopplerResponse('RangeMethod', 'FFT', 'SampleRate', fs, 'SweepSlope', B / Tsw, ...
    'OperatingFrequency', fc, 'DopplerOutput', 'Speed', 'DechirpInput', false);
cfar = phased.CFARDetector2D('GuardBandSize', [2 2], 'TrainingBandSize', [8 4], ...
    'ProbabilityFalseAlarm', P.Pfa, 'Method', 'CA');

rows = {};
results = struct('frame', {}, 'table', {}, 'rd_db', {}, 'range_axis', {}, 'speed_axis', {});
for fr = frames
    gt = load(fullfile(gtDir, sprintf('gt_%04d.mat', fr)));
    pyDet = load(fullfile(datasetDir, 'radar_near', sprintf('radar_near_%04d.mat', fr)));
    pyAssoc = gt.radar_near_assoc(:);
    [o, Rws] = sensor_pose(gt.aircraft_pos(:), gt.aircraft_rpy(:), P.T_body);
    acVel = gt.aircraft_vel(:) * ~STATIC;

    % --------------------------------------------- targets visible to the near radar
    tg = struct('id', {}, 'name', {}, 'pos', {}, 'vel', {}, 'rcs', {}, 'r', {}, 'az', {}, 'el', {}, ...
        'vr', {}, 'beam', {}, 'snr_eq', {});
    for k = 1:numel(targets)
        t = targets{k};
        if any(strcmp(t.cls, PAINTED)), continue; end
        pos = gt.target_pos(gt.target_ids == t.id, :).';
        rel = pos - o; r = norm(rel); s = Rws.' * rel;
        az = atan2d(s(2), s(1)); el = asind(s(3) / r);
        if r < P.MinRange_m || r > P.MaxRange_m || abs(az) > P.AzimuthFOV_deg(2) || abs(el) > P.ElevationFOV_deg(2)
            continue;
        end
        rcs = mean_rcs(t, -rel / r);
        t.vel = t.vel(:) * ~STATIC;
        beamDb = -GAUSS_DB * ((az / txBw(1))^2 + (el / txBw(2))^2) + 10 * SCAN_EXP * log10(max(cosd(az) * cosd(el), 1e-3));
        propDb = 2 * (ATM_DB_PER_KM + (rain > 0) * RAIN_K * rain^RAIN_ALPHA) * r / 1000;
        snrEq = radareqsnr(lambda, r, Pavg, Nsw * Tsw, 'RCS', rcs, 'Gain', (GtDb + GrDb) / 2, ...
            'Ts', 290 * 10^(NF / 10), 'Loss', Lsys + propDb - beamDb);
        tg(end + 1) = struct('id', t.id, 'name', t.name, 'pos', pos, 'vel', t.vel(:), 'rcs', rcs, 'r', r, ...
            'az', az, 'el', el, 'vr', dot(rel, t.vel(:) - acVel) / r, 'beam', beamDb - propDb, 'snr_eq', snrEq); %#ok<AGROW>
    end
    fprintf('\nFrame %d: aircraft x %.1f m, z %.2f m, %.1f m/s, %s, %d targets in the near-radar FOV\n', ...
        fr, gt.aircraft_pos(1), gt.aircraft_pos(3), norm(acVel), strtrim(gt.phase), numel(tg));
    if isempty(tg), continue; end

    % --------------------------------------------- sweep-by-sweep IQ simulation
    tic;
    tx = phased.Transmitter('PeakPower', Pavg, 'Gain', GtDb, 'LossFactor', 0);
    pre = phased.ReceiverPreamp('Gain', 0, 'NoiseFigure', NF, 'SampleRate', fs);
    radarPlat = phased.Platform('InitialPosition', o, 'Velocity', acVel);
    nT = numel(tg); chans = cell(1, nT); tgts = cell(1, nT); plats = cell(1, nT); amp = zeros(1, nT);
    for k = 1:nT
        chans{k} = phased.FreeSpace('PropagationSpeed', c, 'OperatingFrequency', fc, 'SampleRate', fs, ...
            'TwoWayPropagation', true);
        tgts{k} = phased.RadarTarget('MeanRCS', tg(k).rcs, 'OperatingFrequency', fc, 'Model', 'Nonfluctuating');
        plats{k} = phased.Platform('InitialPosition', tg(k).pos, 'Velocity', tg(k).vel);
        amp(k) = sqrt(10^((GrDb - Lsys + tg(k).beam) / 10));   % RX antenna gain, pattern, losses
    end
    X = complex(zeros(Nfast, Nsw));
    for m = 1:Nsw
        sig = tx(wav());
        [rp, rv] = radarPlat(Tsw);
        echo = complex(zeros(Nfast, 1));
        for k = 1:nT
            [tp, tv] = plats{k}(Tsw);
            echo = echo + amp(k) * tgts{k}(chans{k}(sig, rp, tp, rv, tv));
        end
        X(:, m) = dechirp(pre(echo), sig);
    end
    tSim = toc;

    % --------------------------------------------- range-Doppler map and CFAR
    [resp, rgAx, spAx] = rdr(X);
    pw = abs(resp).^2;
    keep = rgAx >= 0 & rgAx <= P.MaxRange_m;
    pw = pw(keep, :); rgAx = rgAx(keep);
    vrAx = -spAx(:).';                          % MATLAB speed > 0 = approaching; dataset: < 0 = closing
    noise = trimmed_noise(pw);
    Praw = abs(fft2(X)).^2;
    noiseRaw = trimmed_noise(Praw);              % same (unnormalised) DFT scale as refined_peak
    [ri, di] = ndgrid(9 + 2:size(pw, 1) - 10, 5 + 2:size(pw, 2) - 6);
    det = cfar(pw, [ri(:) di(:)].');
    detIdx = [ri(det) di(det)];
    detIdx = local_maxima(pw, detIdx);

    if SAVE_IQ
        save_iq(fullfile(iqDir, sprintf('radar_near_iq_%04d.mat', fr)), X, pw, noise, rgAx, vrAx, detIdx, ...
            fr, gt, tg, o, acVel, fc, B, Tsw, Nsw, fs, Pavg, GtDb, GrDb, NF, Lsys, P.Pfa, STATIC);
    end

    % --------------------------------------------- per-target comparison
    for k = 1:nT
        % refined (off-grid) peak around the true range / range rate: removes FFT scalloping
        [snrSig, rPk, vPk] = refined_peak(X, Praw, tg(k), B / Tsw, fs, lambda, Tsw, c, noiseRaw);
        % nearest CFAR detection
        cf = 'no';
        if ~isempty(detIdx)
            dr = rgAx(detIdx(:, 1)) - tg(k).r; dv = vrAx(detIdx(:, 2)).' - tg(k).vr;
            [dmin, j] = min(abs(dr(:)) / rangeRes + abs(dv(:)) / velRes);
            if dmin < 4, cf = sprintf('yes (%+.1f m, %+.2f m/s)', dr(j), dv(j)); end
        end
        % Python detection of the same target
        sel = find(pyAssoc == tg(k).id);
        if isempty(sel)
            py = 'not detected';
        else
            [~, j] = min(abs(pyDet.detections(sel, 2) - tg(k).r));
            d = pyDet.detections(sel(j), :);
            py = sprintf('R %.1f m, vr %+.2f, SINR %.1f dB', d(2), d(5), d(7));
        end
        % FMCW: the first tau = 2R/c of every sweep still holds the previous sweep's echo, so only
        % (1 - tau/T) of the sweep contributes coherently -> SNR loss 20 log10(1 - tau/T)
        ovl = 20 * log10(1 - 2 * tg(k).r / c / Tsw);
        rows(end + 1, :) = {fr, tg(k).id, tg(k).name, tg(k).r, tg(k).vr, 10 * log10(tg(k).rcs), ...
            tg(k).snr_eq, ovl, snrSig, snrSig - tg(k).snr_eq - ovl, rPk - tg(k).r, vPk - tg(k).vr, cf, py}; %#ok<AGROW>
    end
    fprintf('  IQ simulation %.1f s, %d sweeps x %d samples, %d CFAR detections (Pfa %.0e)\n', ...
        tSim, Nsw, Nfast, size(detIdx, 1), P.Pfa);
    results(end + 1) = struct('frame', fr, 'table', {rows(cellfun(@(x) x == fr, rows(:, 1)), :)}, ...
        'rd_db', 10 * log10(pw / noise), 'range_axis', rgAx, 'speed_axis', vrAx); %#ok<AGROW>
end

% ---------------------------------------------------------------- report
T = cell2table(rows, 'VariableNames', {'frame', 'id', 'name', 'range_m', 'vr_mps', 'rcs_dbsm', ...
    'snr_radareq_db', 'fmcw_overlap_db', 'snr_iq_db', 'diff_db', 'range_err_m', 'vr_err_mps', 'cfar_detected', 'python_detection'});
fprintf(['\nPer-target comparison. SNR_eq = radareqsnr (energy form, = Python mean SNR); FMCW = sweep-overlap\n' ...
         'loss 20log10(1-2R/(cT)); diff = SNR_IQ - SNR_eq - FMCW (what is left: range migration, Doppler spread).\n']);
fprintf('%5s %3s %-24s %8s %8s %6s %8s %6s %8s %7s %7s %7s  %-26s %s\n', 'frame', 'id', 'target', 'R_m', 'vr', 'RCS', ...
    'SNR_eq', 'FMCW', 'SNR_IQ', 'diff', 'dR_m', 'dvr', 'CFAR on IQ map', 'Python dataset detection');
for k = 1:height(T)
    fprintf('%5d %3d %-24s %8.1f %+8.2f %6.1f %8.1f %6.2f %8.1f %+7.2f %+7.2f %+7.2f  %-26s %s\n', T.frame(k), T.id(k), ...
        T.name{k}, T.range_m(k), T.vr_mps(k), T.rcs_dbsm(k), T.snr_radareq_db(k), T.fmcw_overlap_db(k), ...
        T.snr_iq_db(k), T.diff_db(k), ...
        T.range_err_m(k), T.vr_err_mps(k), T.cfar_detected{k}, T.python_detection{k});
end
strong = T.snr_radareq_db > 15;
fprintf('\nSummary over %d targets with SNR > 15 dB:\n', sum(strong));
fprintf('  SNR difference IQ - (radar equation + FMCW overlap): mean %+.2f dB, range %+.2f to %+.2f dB\n', ...
    mean(T.diff_db(strong)), min(T.diff_db(strong)), max(T.diff_db(strong)));
fprintf('  peak position error: range max %.2f m (res %.2f m), range rate max %.3f m/s (res %.3f m/s)\n', ...
    max(abs(T.range_err_m(strong))), rangeRes, max(abs(T.vr_err_mps(strong))), velRes);
fprintf('  CFAR detected %d of %d; Python dataset detected %d of %d in these frames\n', ...
    sum(startsWith(T.cfar_detected(strong), 'yes')), sum(strong), ...
    sum(~strcmp(T.python_detection(strong), 'not detected')), sum(strong));
fprintf(['Notes: the IQ peak is evaluated off-grid (no FFT scalloping) and includes range migration of the\n' ...
         'moving aircraft during the CPI and the FMCW beat-overlap loss, which the Python energy form ignores.\n' ...
         'Python SINR includes Swerling fluctuation, clutter and multipath, so it scatters around SNR_eq.\n']);
writetable(T, fullfile(outDir, ['matlab_signal_level_comparison' tag '.csv']));
plot_maps(results, outDir, tag);
end

% ================================================================================================
function frames = pick_frames(gtDir)
% three frames where the near radar detected the most different targets (spread over time)
f = dir(fullfile(gtDir, 'gt_*.mat')); n = numel(f); score = zeros(1, n);
for k = 1:n
    g = load(fullfile(gtDir, f(k).name), 'radar_near_assoc');
    a = g.radar_near_assoc(:); score(k) = numel(unique(a(a > 0 & a < 100)));
end
frames = [];
for pass = 1:3
    [s, i] = max(score);
    if s <= 0, break; end
    frames(end + 1) = i; %#ok<AGROW>
    score(max(1, i - 60):min(n, i + 60)) = -1;        % next pick at least 6 s away
end
frames = sort(frames);
end

function [o, Rws] = sensor_pose(p, rpy, T)
Rx = [1 0 0; 0 cos(rpy(1)) -sin(rpy(1)); 0 sin(rpy(1)) cos(rpy(1))];
Ry = [cos(rpy(2)) 0 sin(rpy(2)); 0 1 0; -sin(rpy(2)) 0 cos(rpy(2))];
Rz = [cos(rpy(3)) -sin(rpy(3)) 0; sin(rpy(3)) cos(rpy(3)) 0; 0 0 1];
Rwb = Rz * Ry * Rx;
o = p + Rwb * T(1:3, 4);
Rws = Rwb * T(1:3, 1:3);
end

function s = mean_rcs(t, los)
% same aspect model as the Python generator: front/side blend by viewing angle
if isfield(t, 'rcs_side_dbsm') && ~isempty(t.rcs_side_dbsm)
    hd = deg2rad(t.heading_deg);
    phi = atan2(-los(1) * sin(hd) + los(2) * cos(hd), los(1) * cos(hd) + los(2) * sin(hd));
    s = 10^(t.rcs_front_dbsm / 10) * cos(phi)^2 + 10^(t.rcs_side_dbsm / 10) * sin(phi)^2;
else
    s = 10^(t.rcs_dbsm / 10);
end
end

function nz = trimmed_noise(pw)
% mean noise power per RD cell, robust to targets: exponential distribution -> mean = median / ln 2
nz = median(pw(:)) / log(2);
end

function idx = local_maxima(pw, idx)
keep = true(size(idx, 1), 1);
for k = 1:size(idx, 1)
    r = idx(k, 1); d = idx(k, 2);
    win = pw(max(1, r - 1):min(end, r + 1), max(1, d - 1):min(end, d + 1));
    keep(k) = pw(r, d) >= max(win(:));
end
idx = idx(keep, :);
end

function [snrDb, rPk, vPk] = refined_peak(X, Praw, t, slope, fs, lambda, Tsw, c, noiseCell)
% Find the target's peak in the raw 2-D DFT near its true range / Doppler, then evaluate the DFT
% on a fine grid around that cell (0.05-bin steps) so FFT scalloping loss does not bias the SNR.
% The dechirp / FFT sign conventions are not assumed: all four sign combinations are tried and
% the strongest response near the expected cell is kept.
[Nf, Ns] = size(X);
dfb = fs / Nf; dfd = 1 / (Ns * Tsw);
fd0 = -2 * t.vr / lambda;                                   % Doppler (closing -> positive)
fb0 = slope * 2 * t.r / c - fd0;                            % up-chirp beat: range term - Doppler
best = -inf;
for sb = [1 -1]
    for sd = [1 -1]
        i0 = round(sb * fb0 / dfb); j0 = round(sd * fd0 / dfd);
        ii = mod(i0 + (-3:3), Nf) + 1; jj = mod(j0 + (-3:3), Ns) + 1;
        [m, k] = max(reshape(Praw(ii, jj), [], 1));
        if m > best
            best = m; [a, b] = ind2sub([7 7], k);
            cfb = (i0 + a - 4) * dfb; cfd = (j0 + b - 4) * dfd; sgn = [sb sd];
        end
    end
end
fbGrid = cfb + (-1:0.05:1) * dfb; fdGrid = cfd + (-1:0.05:1) * dfd;
Ef = exp(-1j * 2 * pi * (0:Nf - 1).' * fbGrid / fs);
Ed = exp(-1j * 2 * pi * (0:Ns - 1).' * fdGrid * Tsw);
A = abs(Ef.' * X * Ed).^2;
[m, k] = max(A(:)); [a, b] = ind2sub(size(A), k);
snrDb = 10 * log10(m / noiseCell);
fd = sgn(2) * fdGrid(b); fb = sgn(1) * fbGrid(a);
vPk = -fd * lambda / 2;                                     % back to dataset convention
rPk = (fb + fd) * c / (2 * slope);
end

function plot_maps(results, outDir, tag)
if isempty(results), return; end
fig = figure('Visible', 'off', 'Position', [0 0 1500 450]);
for k = 1:numel(results)
    ax = subplot(1, numel(results), k);
    imagesc(ax, results(k).speed_axis, results(k).range_axis, results(k).rd_db);
    set(ax, 'YDir', 'normal'); caxis(ax, [0 60]); colorbar(ax);
    hold(ax, 'on');
    tb = results(k).table;
    for j = 1:size(tb, 1)
        plot(ax, tb{j, 5}, tb{j, 4}, 'wo', 'MarkerSize', 10);
        text(ax, tb{j, 5} + 3, tb{j, 4}, sprintf('%d', tb{j, 2}), 'Color', 'w');
    end
    xlim(ax, [-100 100]);
    title(ax, sprintf('Frame %d: IQ-simulated RD map [dB over noise]', results(k).frame));
    xlabel(ax, 'range rate [m/s] (negative = closing)'); ylabel(ax, 'range [m]');
end
saveas(fig, fullfile(outDir, ['matlab_signal_level_rd' tag '.png']));
close(fig);
end

% ------------------------------------------------------------------------------------------------
function save_iq(file, X, pw, noise, rgAx, vrAx, detIdx, fr, gt, tg, o, acVel, fc, B, Tsw, Nsw, fs, ...
    Pavg, GtDb, GrDb, NF, Lsys, pfa, static)
% Saves the simulated IQ cube and what it was made from (MATLAB v7.3 so >2 GB would also work).
waveform = struct('type', 'FMCW, symmetric (triangular) sweep', 'carrier_Hz', fc, 'bandwidth_Hz', B, ...
    'sweep_time_s', Tsw, 'sweep_slope_Hz_per_s', B / Tsw, 'n_sweeps', Nsw, 'cpi_s', Nsw * Tsw, ...
    'sample_rate_Hz', fs, 'n_fast_samples', size(X, 1), 'avg_power_W', Pavg, 'tx_gain_dB', GtDb, ...
    'rx_gain_dB', GrDb, 'noise_figure_dB', NF, 'system_loss_dB', Lsys, ...
    'iq_units', 'volts across 1 ohm after the receiver (noise power = k*T0*F*fs)', ...
    'content', 'targets from dataset_summary.json as point scatterers with mean RCS; no clutter, multipath or airport scenery', ...
    'static_diagnostic', logical(static));
targets = struct('id', {tg.id}, 'name', {tg.name}, 'range_m', {tg.r}, 'range_rate_mps', {tg.vr}, ...
    'az_deg', {tg.az}, 'el_deg', {tg.el}, 'rcs_m2', {tg.rcs}, 'snr_radar_equation_dB', {tg.snr_eq});
if isempty(detIdx)
    cfarDet = zeros(0, 3);
else
    cfarDet = [rgAx(detIdx(:, 1)), vrAx(detIdx(:, 2)).', 10 * log10(pw(sub2ind(size(pw), detIdx(:, 1), detIdx(:, 2))) / noise)];
end
S = struct();
S.iq = single(X);
S.range_doppler_map_db = single(10 * log10(pw / noise));
S.rd_range_axis_m = rgAx(:).';
S.rd_velocity_axis_mps = vrAx(:).';
S.cfar_detections = cfarDet;
S.cfar_columns = 'range_m, range_rate_mps (negative = closing), power_above_noise_dB';
S.waveform = waveform;
S.targets = targets;
S.frame_idx = fr; S.timestamp = gt.timestamp;
S.radar_position = o(:).'; S.radar_velocity = acVel(:).';
save(file, '-struct', 'S', '-v7.3');
fprintf('  saved IQ cube %dx%d (complex single, %.0f MB) -> %s\n', size(X, 1), size(X, 2), ...
    numel(X) * 8 / 2^20, file);
end
