function results = crosscheck_radar_nonideal(caseFile, iqCsv)
%CROSSCHECK_RADAR_NONIDEAL Independent MATLAB check of the NON-IDEAL radar terms of the Python
% generator: atmosphere/rain, antenna pattern, multipath, clutter, the full SINR of real dataset
% targets, and the motion loss. (The ideal boresight / clear-air link budget is checked by
% crosscheck_radar_equation.m.)
%
%   results = crosscheck_radar_nonideal()
%   results = crosscheck_radar_nonideal('../results/crosschecks/radar_nonideal_cases.json')
%   results = crosscheck_radar_nonideal(caseFile, '../validation/matlab_signal_level_comparison.csv')
%
% Input: ../results/crosschecks/radar_nonideal_cases.json, written by
%   python3 scripts/export_radar_cases.py
% It holds every SNR / SINR term exactly as the Python radar computes it. This function
% recomputes them with Phased Array System Toolbox (R2020a) functions:
%
%   F  radareqsnr + ITU-R P.676 (gaspl) / P.838-3 rain    full SNR with clear-air and rain loss
%   G  phased.ULA / phased.CosineAntennaElement patterns   Gaussian TX/RX beams, straddle, scan loss
%   H  phased.TwoRayChannel                                 two-ray multipath factor
%   I  surfclutterrcs + grazingang + radareqsnr            clutter RCS and clutter-to-noise ratio
%      surfacegamma                                         plausibility of the gamma values
%   J  all of the above, for every target in real dataset frames -> SNR, CNR and SINR
%   K  motion loss vs the IQ simulation (signal_level_radar_check), if its CSV is given/present
%
% Writes ../results/crosschecks/matlab_nonideal_log.txt, matlab_nonideal.json (results + the MATLAB
% multipath sweeps for plotting). Nothing in the Python scripts is changed.

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(caseFile)
    caseFile = fullfile(here, '..', 'results', 'crosschecks', 'radar_nonideal_cases.json');
end
if ~isfile(caseFile)
    error('Run "python3 pulse_radar_generation/scripts/export_radar_cases.py" first (missing %s)', caseFile);
end
outDir = fileparts(caseFile);
if nargin < 2 || isempty(iqCsv)
    iqCsv = fullfile(outDir, 'matlab_signal_level_comparison.csv');   % from signal_level_radar_check (copy in results/crosschecks)
end
D = jsondecode(fileread(caseFile));
logFile = fullfile(outDir, 'matlab_nonideal_log.txt');
if isfile(logFile), delete(logFile); end
diary(logFile); diary on; cleanup = onCleanup(@() diary('off'));

c = 299792458; fc = 9e9; lambda = c / fc;
K = D.constants;
checks = struct('name', {}, 'pass', {}, 'detail', {});
fprintf('\n=== MATLAB cross-check of the NON-IDEAL Python radar terms (%s) ===\n', version('-release'));
fprintf('cases: %s\n', caseFile);

% ================================================================== F. atmosphere inside the SNR
fprintf('\nF. Full SNR with clear-air + rain loss (RCS 0 dBsm, boresight)\n');
fprintf('   MATLAB_model: radareqsnr with Loss = L + 2*(0.012 + k*R^a)*R_km (the Python coefficients)\n');
fprintf('   MATLAB_ITU:   radareqsnr with Loss = L + 2*(gaspl + ITU-R P.838-3 horizontal)*R_km\n');
fprintf('%-5s %6s %9s %11s %12s %9s %11s %12s\n', 'mode', 'rain', 'range_km', 'Python_dB', 'MATLAB_model', 'diff_dB', 'MATLAB_ITU', 'Py-ITU_dB');
A = D.atmosphere; dF = zeros(numel(A), 1); dITU = dF;
gas = gaspl(1000, fc, 15, 101325, 7.5);                     % dB/km, sea level standard
for k = 1:numel(A)
    p = D.radar_parameters.(A(k).mode); R = A(k).range_m; rr = A(k).rain_mmh;
    g_model = K.clear_air_db_per_km + (rr > 0) * K.rain_k * rr^K.rain_alpha;
    g_itu = gas + (rr > 0) * phased.internal.rainatt(fc, max(rr, eps), 0, 0);
    s_model = snr_eq(p, lambda, R, A(k).rcs_dbsm, 2 * g_model * R / 1000);
    s_itu = snr_eq(p, lambda, R, A(k).rcs_dbsm, 2 * g_itu * R / 1000);
    dF(k) = s_model - A(k).snr_db; dITU(k) = A(k).snr_db - s_itu;
    fprintf('%-5s %6.0f %9.2f %11.2f %12.2f %9.4f %11.2f %12.2f\n', A(k).mode, rr, R / 1000, A(k).snr_db, s_model, dF(k), s_itu, dITU(k));
end
checks(end + 1) = mk('F1 SNR with atmosphere = radareqsnr', max(abs(dF)) < 0.01, ...
    sprintf('max |difference| %.4f dB over %d cases (Near + Far, rain 0-50 mm/h)', max(abs(dF)), numel(A)));
rainy = [A.rain_mmh]' > 0; isNear = strcmp({A.mode}', 'near');
checks(end + 1) = mk('F2 model vs ITU-R P.676 + P.838-3 (Python uses its own coefficients)', [], ...
    sprintf(['clear air %+.2f to %+.2f dB; with rain: Near %+.2f to %+.2f dB, Far %+.2f to %+.2f dB ' ...
    '(negative = Python more pessimistic than ITU)'], min(dITU(~rainy)), max(dITU(~rainy)), ...
    min(dITU(rainy & isNear)), max(dITU(rainy & isNear)), min(dITU(rainy & ~isNear)), max(dITU(rainy & ~isNear))));

% ================================================================== G. antenna pattern
fprintf('\nG. Antenna pattern: Python Gaussian beams vs MATLAB array / element patterns\n');
beams = {   % name, mode, field, beamwidth (deg), kind
    'Near RX azimuth', 'near', 'rx_az_bw', 'ula';  'Near RX elevation', 'near', 'rx_el_bw', 'ula';
    'Far RX azimuth', 'far', 'rx_az_bw', 'ula';    'Far RX elevation', 'far', 'rx_el_bw', 'ula';
    'Far TX azimuth', 'far', 'tx_az_bw', 'ula';    'Far TX elevation', 'far', 'tx_el_bw', 'ula';
    'Near TX azimuth', 'near', 'tx_az_bw', 'cos';  'Near TX elevation', 'near', 'tx_el_bw', 'cos'};
fprintf('%-18s %8s %-34s %10s %16s\n', 'beam', 'bw_deg', 'MATLAB model', 'bw_MATLAB', 'max|diff| dB u<=0.5');
gRes = struct('name', {}, 'u', {}, 'py_db', {}, 'ml_db', {});
dG = zeros(size(beams, 1), 1);
for b = 1:size(beams, 1)
    p = D.radar_parameters.(beams{b, 2}); bw = p.(beams{b, 3});
    [patfun, desc, bwM] = beam_model(beams{b, 4}, bw, fc, c);
    u = linspace(0, 0.5, 51);                                % offset / beamwidth (FOV and straddle stay <= 0.5)
    pyDb = -K.gauss_beam_db * u.^2;                          % Python Gaussian, beamwidth = config value
    mlDb = patfun(u * bwM);                                  % MATLAB pattern at the same fraction of ITS beamwidth
    dG(b) = max(abs(pyDb - mlDb));
    gRes(end + 1) = struct('name', beams{b, 1}, 'u', u, 'py_db', pyDb, 'ml_db', mlDb); %#ok<AGROW>
    fprintf('%-18s %8.2f %-34s %10.2f %16.3f\n', beams{b, 1}, bw, desc, bwM, dG(b));
end
checks(end + 1) = mk('G1 Gaussian beam shape vs MATLAB array/element pattern', max(dG) < 0.25, ...
    sprintf('max |difference| %.3f dB within half a beamwidth (all 8 TX/RX beams)', max(dG)));

el = phased.CosineAntennaElement('CosinePower', [0.75 0.75], 'FrequencyRange', [8e9 10e9]);
B = D.beam; dScan = zeros(numel(B), 1); dTot = dScan;
for k = 1:numel(B)
    p = D.radar_parameters.(B(k).mode);
    scanM = 20 * log10(max(abs(el(fc, [B(k).az_deg; B(k).el_deg])), 1e-30));
    dScan(k) = scanM - B(k).scan_db;
    % straddle: RX beams every half beamwidth -> offset from the nearest beam, ULA patterns
    daz = rem_half(B(k).az_deg, p.rx_az_bw / 2); del = rem_half(B(k).el_deg, p.rx_el_bw / 2);
    [fa, ~, bwa] = beam_model('ula', p.rx_az_bw, fc, c); [fe, ~, bwe] = beam_model('ula', p.rx_el_bw, fc, c);
    strM = fa(daz / p.rx_az_bw * bwa) + fe(del / p.rx_el_bw * bwe);
    if strcmp(B(k).mode, 'far')
        [ta, ~, bta] = beam_model('ula', p.tx_az_bw, fc, c); [te, ~, bte] = beam_model('ula', p.tx_el_bw, fc, c);
    else
        [ta, ~, bta] = beam_model('cos', p.tx_az_bw, fc, c); [te, ~, bte] = beam_model('cos', p.tx_el_bw, fc, c);
    end
    txM = ta(B(k).az_deg / p.tx_az_bw * bta) + te(B(k).el_deg / p.tx_el_bw * bte);
    dTot(k) = (txM + scanM + strM) - B(k).total_db;
end
checks(end + 1) = mk('G2 element scan loss = CosineAntennaElement', max(abs(dScan)) < 0.01, ...
    sprintf('max |difference| %.4f dB over %d directions', max(abs(dScan)), numel(B)));
checks(end + 1) = mk('G3 total two-way pattern loss (TX x scan x straddle)', max(abs(dTot)) < 0.5, ...
    sprintf('max |difference| %.3f dB over %d directions across the full FOV, both modes', max(abs(dTot)), numel(B)));

% ================================================================== H. multipath
fprintf('\nH. Two-ray multipath factor: Python vs phased.TwoRayChannel (two-way, dB)\n');
fprintf('%-5s %22s %22s %-8s %8s %8s %9s %9s %8s\n', 'mode', 'radar (x,y,z)', 'target (x,y,z)', 'surface', 'gamma', 'Py_dB', 'MATLAB_dB', 'Py_nb_dB', 'ML_nb_dB');
M = D.multipath; dH = []; dHnb = [];
for k = 1:numel(M)
    [fM, fMnb] = tworay(M(k), D.radar_parameters.(M(k).mode), K, fc, c);
    dH(end + 1) = fM - M(k).factor_db; dHnb(end + 1) = fMnb - M(k).factor_nobeam_db; %#ok<AGROW>
    fprintf('%-5s %22s %22s %-8s %8.3f %8.2f %9.2f %9.2f %8.2f\n', M(k).mode, vec3(M(k).radar_pos), vec3(M(k).target_pos), ...
        M(k).surface, M(k).gamma, M(k).factor_db, fM, M(k).factor_nobeam_db, fMnb);
end
sw = D.multipath_sweeps; swOut = struct('name', {}, 'x', {}, 'range_m', {}, 'py_db', {}, 'ml_db', {});
dSw = [];
for s = 1:numel(sw)
    cs = sw(s).cases; py = [cs.factor_db]'; ml = zeros(size(py)); rng_ = zeros(size(py));
    for k = 1:numel(cs)
        ml(k) = tworay(cs(k), D.radar_parameters.(cs(k).mode), K, fc, c);
        rng_(k) = norm(cs(k).target_pos - cs(k).radar_pos);
    end
    ok = py > -10 & ml > -10;                                % outside deep nulls
    dSw = [dSw; ml(ok) - py(ok)]; %#ok<AGROW>
    swOut(end + 1) = struct('name', sw(s).name, 'x', sw(s).x, 'range_m', rng_, 'py_db', py, 'ml_db', ml); %#ok<AGROW>
    fprintf('  sweep "%s": %d ranges, max |diff| %.3f dB outside nulls, deepest null Py %.1f / MATLAB %.1f dB\n', ...
        sw(s).name, numel(cs), max(abs(ml(ok) - py(ok))), min(py), min(ml));
end
checks(end + 1) = mk('H1 two-ray physics (no beam weighting) = TwoRayChannel', max(abs(dHnb)) < 0.1, ...
    sprintf('max |difference| %.3f dB over %d geometries', max(abs(dHnb)), numel(dHnb)));
checks(end + 1) = mk('H2 multipath factor with beam weighting', max(abs(dH)) < 0.1 && max(abs(dSw)) < 0.1, ...
    sprintf('max |difference| %.3f dB (12 geometries), %.3f dB over 800 sweep ranges outside nulls', max(abs(dH)), max(abs(dSw))));

% ================================================================== I. clutter
fprintf('\nI. Clutter cell: Python vs surfclutterrcs / grazingang / radareqsnr\n');
fprintf('%-5s %6s %8s %5s %-7s %7s %10s %10s %8s %9s %10s %8s\n', 'mode', 'h_m', 'R_m', 'brg', 'surface', 'graz', 'sigc_Py', 'sigc_ML', 'diff', 'CNR_Py', 'CNR_ML', 'diff');
Cl = D.clutter; dSig = []; dCnr = []; dGr = [];
for k = 1:numel(Cl)
    q = Cl(k); p = D.radar_parameters.(q.mode);
    graz = grazingang(q.height_m, q.range_m, 'Flat');
    dGr(end + 1) = graz - q.grazing_deg; %#ok<AGROW>
    nrcs = 10^(q.gamma_db / 10) * sind(graz);                         % constant gamma
    sig = surfclutterrcs(nrcs, q.range_m, p.rx_az_bw, p.rx_el_bw, graz, 1 / p.bandwidth_hz);
    dSig(end + 1) = 10 * log10(sig) - q.sigma_c_dbsm; %#ok<AGROW>
    % CNR: radar equation on sigma_c, TX pattern + scan loss towards the patch, two-way atmosphere
    txDb = -K.gauss_beam_db * ((q.bearing_deg / p.tx_az_bw)^2 + (-graz / p.tx_el_bw)^2) ...
        + 10 * p.scan_exp * log10(cosd(q.bearing_deg) * cosd(graz));
    atmDb = 2 * K.clear_air_db_per_km * q.range_m / 1000;
    cnrM = snr_eq(p, lambda, q.range_m, 10 * log10(sig), atmDb - txDb);
    if isempty(q.cnr_db), cnrPy = NaN; else, cnrPy = q.cnr_db; end
    dCnr(end + 1) = cnrM - cnrPy; %#ok<AGROW>
    fprintf('%-5s %6.1f %8.0f %5.0f %-7s %7.3f %10.2f %10.2f %8.3f %9.2f %10.2f %8.3f\n', q.mode, q.height_m, q.range_m, ...
        q.bearing_deg, q.surface, graz, q.sigma_c_dbsm, 10 * log10(sig), dSig(end), cnrPy, cnrM, dCnr(end));
end
checks(end + 1) = mk('I1 grazing angle = grazingang (flat earth)', max(abs(dGr)) < 1e-6, ...
    sprintf('max |difference| %.2g deg', max(abs(dGr))));
checks(end + 1) = mk('I2 clutter RCS sigma_c = surfclutterrcs', max(abs(dSig)) < 0.05, ...
    sprintf('max |difference| %.3f dB over %d cells (pulse- and beam-limited, asphalt and grass, Near + Far)', max(abs(dSig)), numel(dSig)));
checks(end + 1) = mk('I3 clutter-to-noise ratio = radareqsnr(sigma_c)', max(abs(dCnr), [], 'omitnan') < 0.05, ...
    sprintf('max |difference| %.3f dB', max(abs(dCnr), [], 'omitnan')));
fprintf('\n  Gamma plausibility (surfacegamma at 9 GHz, dB): flatland %.1f, farmland %.1f, woods %.1f, metropolitan %.1f\n', ...
    surfacegamma('flatland', fc), surfacegamma('farmland', fc), surfacegamma('woods', fc), surfacegamma('metropolitan', fc));
fprintf('  Python: grass %.1f dB (= flatland), asphalt %.1f dB (smooth pavement, not in the MATLAB table)\n', K.gamma_db.grass, K.gamma_db.asphalt);
checks(end + 1) = mk('I4 grass gamma vs surfacegamma(''flatland'')', abs(K.gamma_db.grass - surfacegamma('flatland', fc)) < 1, ...
    sprintf('Python %.1f dB, MATLAB flatland %.2f dB', K.gamma_db.grass, surfacegamma('flatland', fc)));
% Doppler selection: Python uses dv * pdf (narrow-bin approximation); exact = Gaussian mass in the bin
Dp = D.doppler; dDop = zeros(numel(Dp), 1);
for k = 1:numel(Dp)
    q = Dp(k);
    exact = 0.5 * (erf((q.dv + q.vel_res / 2) / (sqrt(2) * q.sigma)) - erf((q.dv - q.vel_res / 2) / (sqrt(2) * q.sigma)));
    exact = min(1, exact + K.doppler_sidelobe);
    dDop(k) = 10 * log10(q.frac_py) - 10 * log10(exact);
end
fprintf('  Doppler-bin clutter fraction, Python approximation vs exact Gaussian integral: %.2f to %+.2f dB\n', min(dDop), max(dDop));
checks(end + 1) = mk('I5 Doppler-bin clutter fraction: narrow-bin approximation (synthetic grid)', [], ...
    sprintf(['Python dv*pdf vs exact bin integral: %+.2f to %+.2f dB over %d (dv, spread) pairs; large only when ' ...
    'the clutter spread is narrower than a Doppler bin. Impact on real targets: check J4'], min(dDop), max(dDop), numel(Dp)));

% ================================================================== J. end to end, real frames
fprintf('\nJ. Real dataset frames: every term recomputed in MATLAB, then SNR, CNR and SINR\n');
fprintf('%-4s %5s %4s %-24s %7s %6s %6s %7s %7s %6s %8s %8s %8s %8s %8s %8s\n', 'mode', 'frame', 'id', 'object', 'R_m', 'az', 'el', ...
    'beam', 'mp', 'ml', 'SNR_Py', 'SNR_ML', 'CNR_Py', 'CNR_ML', 'SINR_Py', 'SINR_ML');
F = D.frames; J = zeros(numel(F), 7);
for k = 1:numel(F)
    q = F(k); p = D.radar_parameters.(q.mode);
    o = q.radar_pos(:); Rws = q.R_ws; P = q.target_pos(:);
    s = Rws' * (P - o); R = norm(s);
    az = atan2d(s(2), s(1)); elv = asind(s(3) / R);
    vrel = q.target_vel(:) - q.aircraft_vel(:); vr = dot(P - o, vrel) / R;
    % beam (Gaussian model, validated in G) incl. straddle
    beamDb = -K.gauss_beam_db * ((az / p.tx_az_bw)^2 + (elv / p.tx_el_bw)^2) + 10 * p.scan_exp * log10(max(cosd(az) * cosd(elv), 1e-3)) ...
        - K.gauss_beam_db * ((rem_half(az, p.rx_az_bw / 2) / p.rx_az_bw)^2 + (rem_half(elv, p.rx_el_bw / 2) / p.rx_el_bw)^2);
    atmDb = 2 * K.clear_air_db_per_km * R / 1000;
    % multipath with TwoRayChannel (H)
    mc = struct('radar_pos', o', 'target_pos', P', 'runway_z', K.runway.z, 'gamma', mp_gamma(o, P, K, lambda), ...
        'el_deg', elv, 'el_image_deg', elev_of([P(1); P(2); 2 * K.runway.z - P(3)], o, Rws));
    mpDb = tworay(mc, p, K, fc, c);
    % motion loss (energy spread over range and Doppler cells during the CPI)
    dr = abs(vr) * p.cpi_s / p.range_res; ar = max(dot(vrel, vrel) - vr^2, 0) / max(R, 1);
    mlDb = -5 * log10(1 + dr^2 + (ar * p.cpi_s / p.vel_res)^2);
    eclDb = eclipse_db(p, R, c);                                       % pulsed: receiver off while transmitting
    snrM = snr_eq(p, lambda, R, q.rcs_dbsm, atmDb - beamDb - mpDb - mlDb - eclDb);
    cnrM = cnr_cell(q, o, Rws, P, R, elv, vr, p, K, lambda, false);
    cnrX = cnr_cell(q, o, Rws, P, R, elv, vr, p, K, lambda, true);      % exact Doppler-bin integral
    sinrM = 10 * log10(10^(snrM / 10) / (1 + 10^(cnrM / 10)));
    sinrX = 10 * log10(10^(snrM / 10) / (1 + 10^(cnrX / 10)));
    if isempty(q.cnr_db), cnrPy = -Inf; else, cnrPy = q.cnr_db; end
    J(k, :) = [q.snr_db, snrM, cnrPy, cnrM, q.sinr_db, sinrM, sinrX - sinrM];
    fprintf('%-4s %5d %4d %-24s %7.0f %6.1f %6.1f %7.2f %7.2f %6.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f\n', q.mode, q.frame, q.target_id, ...
        shorten(q.target, 24), R, az, elv, beamDb, mpDb, mlDb, q.snr_db, snrM, cnrPy, cnrM, q.sinr_db, sinrM);
end
valid = J(:, 5) > -10;                                       % skip targets sitting in a deep multipath null
dS = J(valid, 2) - J(valid, 1); dI = J(valid, 6) - J(valid, 5);
cl = isfinite(J(:, 3)) & J(:, 3) > -20 & valid; dC = J(cl, 4) - J(cl, 3);
checks(end + 1) = mk('J1 SNR of real targets (all terms)', max(abs(dS)) < 0.1, ...
    sprintf('max |difference| %.3f dB over %d object-frames (Near %d, Far %d)', max(abs(dS)), sum(valid), ...
    sum(valid & strcmp({F.mode}', 'near')), sum(valid & strcmp({F.mode}', 'far'))));
checks(end + 1) = mk('J2 CNR in the target cell', max(abs(dC)) < 0.1, ...
    sprintf('max |difference| %.3f dB over %d cells with CNR > -20 dB', max(abs(dC)), numel(dC)));
checks(end + 1) = mk('J3 SINR of real targets', max(abs(dI)) < 0.1, ...
    sprintf('max |difference| %.3f dB; %d of them clutter-limited (CNR > 0 dB)', max(abs(dI)), sum(J(valid, 3) > 0)));
checks(end + 1) = mk('J4 SINR change with the exact Doppler-bin integral (I5) on real targets', max(abs(J(:, 7))) < 0.5, ...
    sprintf('max |change| %.3f dB over %d object-frames', max(abs(J(:, 7))), numel(F)));

% ================================================================== K. motion loss vs IQ simulation
kRes = [];
if isfile(iqCsv)
    fprintf('\nK. Motion loss: Python model vs the MATLAB IQ simulation (%s)\n', iqCsv);
    T = readtable(iqCsv, 'TextType', 'string');
    fprintf('%5s %4s %-24s %8s %8s %12s %12s %8s\n', 'frame', 'id', 'target', 'R_m', 'vr', 'IQ_loss_dB', 'Python_dB', 'diff');
    for r = 1:height(T)
        m = find([F.frame]' == T.frame(r) & [F.target_id]' == T.id(r) & strcmp({F.mode}', 'near'), 1);
        if isempty(m) || T.snr_radareq_db(r) < 15, continue; end
        iqLoss = T.diff_db(r);                                  % SNR_IQ - SNR_eq - FMCW overlap
        kRes(end + 1, :) = [iqLoss, F(m).ml_db]; %#ok<AGROW>
        fprintf('%5d %4d %-24s %8.0f %8.2f %12.2f %12.2f %8.2f\n', T.frame(r), T.id(r), shorten(char(T.name(r)), 24), ...
            T.range_m(r), T.vr_mps(r), iqLoss, F(m).ml_db, iqLoss - F(m).ml_db);
    end
    if ~isempty(kRes)
        e = kRes(:, 1) - kRes(:, 2);
        checks(end + 1) = mk('K motion loss vs IQ simulation', sqrt(mean(e.^2)) < 1.0, ...
            sprintf('rms %.2f dB, max |difference| %.2f dB over %d targets (SNR > 15 dB)', sqrt(mean(e.^2)), max(abs(e)), numel(e)));
    end
else
    fprintf('\nK. skipped: no IQ comparison CSV (run signal_level_radar_check first)\n');
end

fprintf('\nSummary\n');
for k = 1:numel(checks)
    if isempty(checks(k).pass), tag = 'INFO'; else, tag = ternary(checks(k).pass, 'PASS', 'FAIL'); end
    fprintf('  [%s] %s: %s\n', tag, checks(k).name, checks(k).detail);
end
graded = ~cellfun(@isempty, {checks.pass});
fprintf('%d/%d checks passed (%d informational)\n', sum([checks(graded).pass]), sum(graded), sum(~graded));

results = struct('checks', checks, 'atm_diff_db', dF, 'atm_vs_itu_db', dITU, 'beams', gRes, ...
    'scan_diff_db', dScan, 'beam_total_diff_db', dTot, 'multipath_diff_db', dH, 'multipath_sweeps', swOut, ...
    'clutter_sigma_diff_db', dSig, 'clutter_cnr_diff_db', dCnr, 'doppler_diff_db', dDop, ...
    'frames', J, 'motion_iq_vs_python_db', kRes);
fid = fopen(fullfile(outDir, 'matlab_nonideal.json'), 'w');
fprintf(fid, '%s', jsonencode(results)); fclose(fid);
end

% ================================================================================== helpers
function s = snr_eq(p, lambda, R, rcs_dbsm, extraLossDb)
% energy form: Pt = P_avg, tau = T_cpi; noise k*T0*F; G = sqrt(Gt*Gr) applied twice
s = radareqsnr(lambda, R, p.p_avg_w, p.cpi_s, 'RCS', 10^(rcs_dbsm / 10), 'Gain', 10 * log10(sqrt(p.gt * p.gr)), ...
    'Ts', 290 * 10^(p.nf_db / 10), 'Loss', p.loss_db + extraLossDb);
end

function [f, desc, bwM] = beam_model(kind, bw, fc, c)
% Physical pattern with the same half-power beamwidth bw: returns f(offset_deg) = two-way? no:
% ONE-WAY power pattern in dB of the MATLAB model, desc, and the model's actual beamwidth.
if strcmp(kind, 'ula')
    lam = c / fc; N = max(2, round(0.886 * 2 / deg2rad(bw)));   % lambda/2 spacing, uniform taper
    d = 0.886 * lam / (N * deg2rad(bw));                         % spacing tuned so the beamwidth matches
    arr = phased.ULA('NumElements', N, 'ElementSpacing', d, 'ArrayAxis', 'y');
    ang = linspace(0, 3 * bw, 3001);
    pat = pattern(arr, fc, ang, 0, 'Type', 'powerdb', 'Normalize', true);
    i3 = find(pat <= -3.0103, 1); bwM = 2 * interp1(pat(i3 - 1:i3), ang(i3 - 1:i3), -3.0103);
    f = @(off) interp1(ang, pat, abs(off));
    desc = sprintf('phased.ULA N=%d, d=%.3f lambda', N, d / lam);
else
    pw = log(0.5) / log(cosd(bw / 2));                           % power pattern cos^pw: -3 dB at bw/2
    e = phased.CosineAntennaElement('CosinePower', [pw / 2 pw / 2], 'FrequencyRange', [8e9 10e9]);
    f = @(off) 20 * log10(max(abs(e(fc, [abs(off(:))'; zeros(1, numel(off))])), 1e-30))';
    f = @(off) reshape(f(off), size(off));
    bwM = bw;
    desc = sprintf('CosineAntennaElement cos^%.2f', pw);
end
end

function d = eclipse_db(p, R, c)
% Pulsed waveform: the receiver is off during [0, tau] and [PRI, PRI + tau]; an echo arriving at
% t0 = 2R/c (mod PRI) keeps the fraction f of its pulse that falls outside, SNR x f^2.
% (Verified at signal level by pulsed_radar_rd's eclipsing self-test.)
if ~isfield(p, 'pulse_width_s') || p.pulse_width_s <= 0, d = 0; return; end
tau = p.pulse_width_s; pri = 1 / p.prf_hz; t0 = mod(2 * R / c, pri);
f = min(max((min(t0 + tau, pri) - max(t0, tau)) / tau, 0), 1);
d = 20 * log10(max(f, 1e-15));
end

function r = rem_half(x, step)
% IEEE remainder (Python math.remainder): offset from the nearest multiple of step
r = x - step * round(x / step);
end

function [fDb, fNbDb] = tworay(m, p, K, fc, c)
% Two-way two-ray factor from phased.TwoRayChannel. Heights are taken above the runway surface
% (TwoRayChannel's ground is z = 0). The channel gives the direct and reflected one-way rays;
% the RX elevation beam and TX illumination weight the reflected ray as in the Python model.
o = m.radar_pos(:); P = m.target_pos(:); z0 = m.runway_z;
ch = phased.TwoRayChannel('SampleRate', 1e6, 'OperatingFrequency', fc, 'PropagationSpeed', c, ...
    'GroundReflectionCoefficient', m.gamma, 'CombinedRaysOutput', false, ...
    'MaximumDistanceSource', 'Property', 'MaximumDistance', 6e4);
y = ch(ones(400, 1), [o(1:2); o(3) - z0], [P(1:2); P(3) - z0], [0; 0; 0], [0; 0; 0]);
rho = y(end, 2) / y(end, 1);                                     % reflected / direct (one way)
gtx = 10^(-K.gauss_beam_db * (m.el_image_deg^2 - m.el_deg^2) / p.tx_el_bw^2 / 20);
grx = 10^(-K.gauss_beam_db * ((m.el_image_deg - m.el_deg) / p.rx_el_bw)^2 / 20);
fDb = 20 * log10(abs(1 + rho * gtx)) + 20 * log10(abs(1 + rho * grx));
fNbDb = 40 * log10(abs(1 + rho));
end

function g = mp_gamma(o, P, K, lambda)
% reflection coefficient at the specular point: -|Gamma(surface)| * roughness loss
hr = o(3) - K.runway.z; ht = P(3) - K.runway.z;
k = hr / (hr + ht); x = o(1) + k * (P(1) - o(1)); y = o(2) + k * (P(2) - o(2));
if x >= K.runway.x0 && x <= K.runway.x1 && abs(y) <= K.runway.half_width, s = 'asphalt'; else, s = 'grass'; end
psi = atan2(hr + ht, hypot(P(1) - o(1), P(2) - o(2)));
g = -K.reflection.(s) * exp(-2 * (2 * pi * K.rms_height_m.(s) * sin(psi) / lambda)^2);
end

function e = elev_of(P, o, Rws)
s = Rws' * (P - o); e = asind(s(3) / norm(s));
end

function cnr = cnr_cell(q, o, Rws, P, R, elv, vr, p, K, lambda, exactDoppler)
% Clutter in the target's range / RX-elevation / Doppler cell: same ground patch as Python
% (flat earth, same bearing), sigma_c from surfclutterrcs, power from radareqsnr.
h = o(3) - K.runway.z;
if R <= h, cnr = -Inf; return; end
graz = grazingang(h, R, 'Flat');
brg = atan2(P(2) - o(2), P(1) - o(1)); d = sqrt(R^2 - h^2);
gp = [o(1) + d * cos(brg); o(2) + d * sin(brg); K.runway.z];
asph = gp(1) >= K.runway.x0 && gp(1) <= K.runway.x1 && abs(gp(2)) <= K.runway.half_width;
if asph, gdb = K.gamma_db.asphalt; spread = 0.05; else, gdb = K.gamma_db.grass; spread = 0.25; end
sig = surfclutterrcs(10^(gdb / 10) * sind(graz), R, p.rx_az_bw, p.rx_el_bw, graz, 1 / p.bandwidth_hz);
s = Rws' * (gp - o); azg = atan2d(s(2), s(1)); elg = asind(max(-1, min(1, s(3) / R)));
txDb = -K.gauss_beam_db * ((azg / p.tx_az_bw)^2 + (elg / p.tx_el_bw)^2) + 10 * p.scan_exp * log10(max(cosd(azg) * cosd(elg), 1e-3));
cnrLin = 10^(snr_eq(p, lambda, R, 10 * log10(sig), 2 * K.clear_air_db_per_km * R / 1000 - txDb) / 10);
cnrLin = cnrLin * 10^(-K.gauss_beam_db * ((elg - elv) / p.rx_el_bw)^2 / 10);     % RX elevation beam
cnrLin = cnrLin * 10^(eclipse_db(p, R, physconst('LightSpeed')) / 10);         % ground echo is eclipsed too
los = (gp - o) / R; v = q.aircraft_vel(:); vc = -dot(los, v); sp = norm(v);
sinA = sqrt(max(1 - (vc / sp)^2, 0));
sigc = hypot(spread, sp * sinA * deg2rad(p.rx_az_bw) / 2.355);
dv = vr - vc; dv = mod(dv + p.v_unamb, 2 * p.v_unamb) - p.v_unamb;
if exactDoppler
    frac = 0.5 * (erf((dv + p.vel_res / 2) / (sqrt(2) * sigc)) - erf((dv - p.vel_res / 2) / (sqrt(2) * sigc)));
else
    frac = p.vel_res * exp(-0.5 * (dv / sigc)^2) / (sqrt(2 * pi) * sigc);     % Python approximation
end
cnr = 10 * log10(max(cnrLin * min(1, frac + K.doppler_sidelobe), 1e-30));
end

function s = vec3(v)
s = sprintf('(%.0f,%.0f,%.1f)', v(1), v(2), v(3));
end

function s = shorten(s, n)
s = char(s); if numel(s) > n, s = s(1:n); end
end

function s = mk(name, ok, detail)
% ok = [] marks an informational result (a documented model difference, not pass/fail)
if ~isempty(ok), ok = logical(ok); end
s = struct('name', name, 'pass', {ok}, 'detail', detail);
end

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end
