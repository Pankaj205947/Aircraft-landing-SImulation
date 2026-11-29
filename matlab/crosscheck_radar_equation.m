function results = crosscheck_radar_equation(reportFile)
%CROSSCHECK_RADAR_EQUATION Independent check of the Python radar model with
% MathWorks Phased Array System Toolbox functions (R2020a; no Radar Toolbox needed).
%
%   results = crosscheck_radar_equation()
%   results = crosscheck_radar_equation('../validation/validation_report.json')
%
% Reads the radar parameters and the Python results from validation_report.json
% (written by scripts/validate_sensor_models.py) and recomputes them with:
%   radareqsnr  - radar-equation SNR            (vs Python link budget)
%   shnidman    - SNR required for a given Pd    (vs Python Swerling-1 closed form)
%   radareqrng  - detection range                (vs Python detection boundary)
%   gaspl       - ITU-R P.676 gas attenuation    (vs Python 0.012 dB/km constant)
%   rainpl      - ITU-R P.838-3 rain attenuation (vs Python k*R^alpha)
%
% Energy form: the Python model uses P_avg * T_cpi; radareqsnr takes Pt * tau, so
% Pt = P_avg and tau = T_cpi give the same energy on target.
% Noise: Python uses k*T0*F, so Ts = 290 K * F is passed to radareqsnr.
%
% Nothing in the Python scripts is changed by this function.

here = fileparts(mfilename('fullpath'));
if nargin < 1
    reportFile = fullfile(here, '..', 'validation', 'validation_report.json');
end
if ~isfile(reportFile)
    error('Run "python3 scripts/validate_sensor_models.py" first (missing %s)', reportFile);
end
rep = jsondecode(fileread(reportFile));
outDir = fileparts(reportFile);
diary(fullfile(outDir, 'matlab_crosscheck_log.txt')); diary on; cleanup = onCleanup(@() diary('off'));

c = 299792458; fc = 9e9; lambda = c / fc;
ATM_DB_PER_KM = 0.012;                       % Python one-way clear-air value
RAIN_K = 0.0094; RAIN_ALPHA = 1.27;          % Python ITU-R P.838 coefficients
modes = {'near', 'far'};
checks = struct('name', {}, 'pass', {}, 'detail', {});

fprintf('\n=== MATLAB cross-check of the Python X-band radar model (%s) ===\n', version('-release'));
fprintf('Toolbox functions: %s\n', which('radareqsnr'));

% ------------------------------------------------------------------ A. link budget
fprintf('\nA. Radar-equation SNR: radareqsnr vs Python (boresight, clear air)\n');
fprintf('%-5s %9s %8s %12s %12s %9s\n', 'mode', 'range_km', 'RCS_dBsm', 'Python_dB', 'MATLAB_dB', 'diff_dB');
lb = rep.radar.link_budget; dA = zeros(numel(lb), 1);
for k = 1:numel(lb)
    p = rep.radar_parameters.(lb(k).mode);
    R = lb(k).range_m;
    snr = matlab_snr(p, lambda, R, lb(k).rcs_dbsm, 2 * ATM_DB_PER_KM * R / 1000);
    dA(k) = snr - lb(k).snr_db;
    fprintf('%-5s %9.2f %8.0f %12.2f %12.2f %9.4f\n', lb(k).mode, R / 1000, lb(k).rcs_dbsm, ...
        lb(k).snr_db, snr, dA(k));
end
checks(end + 1) = mk('A radareqsnr = Python SNR', max(abs(dA)) < 0.01, ...
    sprintf('max |difference| %.4f dB over %d cases', max(abs(dA)), numel(lb)));

% ------------------------------------------------------------------ B. required SNR
fprintf('\nB. SNR needed for Pd (Swerling 1, 1 look, Pfa 1e-8): shnidman vs Python closed form\n');
fprintf('%6s %14s %14s %9s\n', 'Pd', 'Python_dB', 'shnidman_dB', 'diff_dB');
pfa = rep.radar_parameters.far.pfa; pds = [0.5 0.8 0.9 0.95 0.99]; dB_ = zeros(size(pds));
for k = 1:numel(pds)
    exact = 10 * log10(log(pfa) / log(pds(k)) - 1);       % Pd = Pfa^(1/(1+SNR))
    shn = shnidman(pds(k), pfa, 1, 1);
    dB_(k) = shn - exact;
    fprintf('%6.2f %14.2f %14.2f %9.2f\n', pds(k), exact, shn, dB_(k));
end
checks(end + 1) = mk('B shnidman vs Swerling-1 closed form', max(abs(dB_)) < 1.0, ...
    sprintf('max |difference| %.2f dB (Shnidman is an empirical fit, quoted accuracy ~0.5-1 dB)', max(abs(dB_))));

% ------------------------------------------------------------------ C. detection range
fprintf('\nC. Detection range at Pd 0.9 / 0.5: radareqrng (free space) and radareqsnr+atmosphere vs Python\n');
fprintf('%-5s %8s %4s %12s %16s %14s %9s\n', 'mode', 'RCS', 'Pd', 'Python_km', 'MATLAB_atm_km', 'free_sp_km', 'diff_%');
db = rep.radar.detection_boundary; dC = [];
for k = 1:numel(db)
    p = rep.radar_parameters.(db(k).mode);
    for pd = [0.9 0.5]
        need = 10 * log10(log(pfa) / log(pd) - 1);
        Rfree = radareqrng(lambda, need, p.p_avg_w, p.cpi_s, 'RCS', 10^(db(k).rcs_dbsm / 10), ...
            'Gain', gain_db(p), 'Ts', 290 * 10^(p.nf_db / 10), 'Loss', p.loss_db);
        f = @(R) matlab_snr(p, lambda, R, db(k).rcs_dbsm, 2 * ATM_DB_PER_KM * R / 1000) - need;
        Ratm = fzero(f, [1, Rfree]);
        if pd == 0.9, Rpy = db(k).r_pd90_m; else, Rpy = db(k).r_pd50_m; end
        dC(end + 1) = 100 * (Ratm - Rpy) / Rpy; %#ok<AGROW>
        fprintf('%-5s %8.0f %4.1f %12.2f %16.2f %14.2f %9.3f\n', db(k).mode, db(k).rcs_dbsm, pd, ...
            Rpy / 1000, Ratm / 1000, Rfree / 1000, dC(end));
    end
end
checks(end + 1) = mk('C radareqrng/radareqsnr detection range = Python', max(abs(dC)) < 0.1, ...
    sprintf('max |difference| %.3f %%', max(abs(dC))));

% ------------------------------------------------------------------ D. gas attenuation
fprintf('\nD. Clear-air attenuation at 9 GHz (one-way): ITU-R P.676 gaspl vs Python constant\n');
fprintf('%-30s %12s\n', 'atmosphere', 'dB/km');
atm = {'sea level 15C, 7.5 g/m3', 15, 101325, 7.5; 'dry 15C, 2 g/m3', 15, 101325, 2.0; ...
       'humid 30C, 20 g/m3', 30, 101325, 20.0};
g = zeros(size(atm, 1), 1);
for k = 1:size(atm, 1)
    g(k) = gaspl(1000, fc, atm{k, 2}, atm{k, 3}, atm{k, 4});
    fprintf('%-30s %12.4f\n', atm{k, 1}, g(k));
end
fprintf('%-30s %12.4f\n', 'Python model', ATM_DB_PER_KM);
checks(end + 1) = mk('D gas loss within ITU range', ATM_DB_PER_KM >= 0.5 * min(g) && ATM_DB_PER_KM <= 1.5 * max(g), ...
    sprintf('ITU-R P.676 gives %.4f-%.4f dB/km; Python uses %.3f dB/km', min(g), max(g), ATM_DB_PER_KM));

% ------------------------------------------------------------------ E. rain attenuation
% rainpl() = ITU-R P.838-3 specific attenuation x ITU-R P.530 effective path length. The
% P.530 factor (up to 2.5x on short paths) converts a LONG-TERM 0.01 % rain rate into link
% statistics, so it does not apply to a simulation with an instantaneous rain rate. The
% like-for-like comparison is the P.838-3 specific attenuation that rainpl computes first
% (phased.internal.rainatt, the same routine), for horizontal and vertical polarisation.
fprintf('\nE. Rain specific attenuation at 9 GHz (one-way): ITU-R P.838-3 vs Python k*R^alpha\n');
fprintf('%10s %12s %12s %12s %9s %16s\n', 'rain_mm/h', 'Python', 'P838_horiz', 'P838_vert', 'diff_%', 'rainpl_1km_path');
rr = [1 5 10 20 50]; dE = zeros(size(rr));
for k = 1:numel(rr)
    py = RAIN_K * rr(k)^RAIN_ALPHA;
    gh = phased.internal.rainatt(fc, rr(k), 0, 0);
    gv = phased.internal.rainatt(fc, rr(k), 0, 90);
    dE(k) = 100 * (py - gh) / gh;
    fprintf('%10.0f %12.4f %12.4f %12.4f %9.1f %16.4f\n', rr(k), py, gh, gv, dE(k), rainpl(1000, fc, rr(k)));
end
[~, aH] = phased.internal.rainatt(fc, 1, 0, 0); kH = phased.internal.rainatt(fc, 1, 0, 0);
[~, aV] = phased.internal.rainatt(fc, 1, 0, 90); kV = phased.internal.rainatt(fc, 1, 0, 90);
fprintf('ITU-R P.838-3 at 9 GHz: kH %.5f aH %.4f | kV %.5f aV %.4f | Python k %.4f a %.2f (dB/km, all one-way)\n', ...
    kH, aH, kV, aV, RAIN_K, RAIN_ALPHA);
checks(end + 1) = mk('E rain loss vs ITU-R P.838-3', max(abs(dE)) < 30, ...
    sprintf('Python is %+.0f %% to %+.0f %% vs P.838-3 horizontal (conservative); rainpl() adds a P.530 path factor not used here', ...
    min(dE), max(dE)));

fprintf('\nSummary\n');
for k = 1:numel(checks)
    fprintf('  [%s] %s: %s\n', ternary(checks(k).pass, 'PASS', 'FAIL'), checks(k).name, checks(k).detail);
end
fprintf('%d/%d checks passed\n', sum([checks.pass]), numel(checks));

results = struct('checks', checks, 'snr_diff_db', dA, 'shnidman_diff_db', dB_, ...
    'range_diff_pct', dC, 'gaspl_db_per_km', g, 'rain_diff_pct', dE);
fid = fopen(fullfile(outDir, 'matlab_crosscheck.json'), 'w');
fprintf(fid, '%s', jsonencode(results)); fclose(fid);
end

% ----------------------------------------------------------------------------------------------
function snr = matlab_snr(p, lambda, R, rcs_dbsm, extraLossDb)
snr = radareqsnr(lambda, R, p.p_avg_w, p.cpi_s, 'RCS', 10^(rcs_dbsm / 10), 'Gain', gain_db(p), ...
    'Ts', 290 * 10^(p.nf_db / 10), 'Loss', p.loss_db + extraLossDb);
end

function g = gain_db(p)
% monostatic radareqsnr applies G twice: use the geometric mean of TX and RX gain
g = 10 * log10(sqrt(p.gt * p.gr));
end

function s = mk(name, ok, detail)
s = struct('name', name, 'pass', logical(ok), 'detail', detail);
end

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end
