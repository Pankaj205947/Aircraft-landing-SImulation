function results = pulsed_radar_rd(datasetDir, frames, varargin)
%PULSED_RADAR_RD Signal-level PULSE-DOPPLER simulation of the NEAR (or FAR) radar for dataset frames:
% echoes -> IQ -> range-Doppler map -> CFAR, with Phased Array System Toolbox (R2020a).
%
%   pulsed_radar_rd()                                   % <repo>/dataset, the 8 comparison frames
%   pulsed_radar_rd('../dataset', 300:5:700)            % any frames
%   pulsed_radar_rd([], [], 'SaveIQ', true)             % also keep the raw IQ cube (~128 MB/frame)
%   pulsed_radar_rd([], [], 'EclipseTest', false)       % skip the blind-zone self-test
%   pulsed_radar_rd([], [], 'Mode', 'far')              % Far mode: radar_far_rd/, matlab_pulsed_far_*
%                                                         (range-rate aliased to +/- lambda PRF / 4 as in Python)
%
% Inputs (written by the Python generator, nothing is re-derived by hand):
%   calibration_metadata.mat  RadarNear: fc, B, PRF, CPI, PulseWidth_s, PeakPower_W, gains, NF, losses,
%                             T_body; Conventions.GroundZ_m; RadarScattererColumns
%   ground_truth/gt_NNNN.mat  aircraft pose/velocity and radar_near_scatterers: every scatterer in the
%                             Near radar's window with its world position, velocity, the RCS value
%                             Python drew for this frame (Swerling) and the ground reflection
%                             coefficient Python used. Python's SNR terms are kept for the comparison.
%
% Echo model, per pulse m = 1..N (positions advance by one PRI per pulse; the CPI is centred on the
% frame timestamp, so MATLAB and Python describe the same instant):
%   Objects: LinearFMWaveform -> Transmitter (peak power)
%     -> TwoRayChannel radar->scatterer (direct + ground-reflected ray, Gamma per scatterer)
%     -> x TX antenna pattern per ray -> RadarTarget (RCS from Python, input port)
%     -> TwoRayChannel scatterer->radar (2 rays again: 4 paths in total)
%     -> x RX element / elevation pattern per ray, air/rain loss, system loss
%   Ground clutter: patches every 0.05 deg x 1.5 m out to the window + 90 m, sigma0 = gamma sin(grazing)
%     with gamma of the surface under the patch (runway asphalt -32 dB, grass -20 dB, from Python),
%     Rayleigh amplitude, exact phase history of the moving radar, intrinsic spread 0.05 / 0.25 m/s
%   Receive beams: 121 digital beams in azimuth (-60..60 deg, 1 deg apart, 2 deg wide). Each beam =
%     receiver noise (ReceiverPreamp level) + clutter + objects, weighted by the beam pattern;
%     receiver OFF while the transmitter is on (= blind zone / eclipsing)
% Processing per frame and beam:
%   IQ [fast time x pulses] -> RangeDopplerResponse('Matched filter', Taylor -60 dB Doppler) -> map
%   -> CFARDetector2D (ordered statistic, dataset Pfa) -> clusters; detections of neighbouring
%   beams are merged, azimuth from the beam powers. Saved map = maximum over the beams.
% Outputs:
%   <dataset>/radar_near_rd/radar_near_rd_NNNN.mat (v7, scipy-readable): rd_map_db [range x Doppler, single, dB
%       over noise, max over beams], rd_beam_az_deg (beam of that maximum), rd_range_axis_m,
%       rd_velocity_axis_mps (negative = closing), cfar_detections [range_m, range_rate_mps, az_deg, peak_db,
%       truth_id: object id (1..99 target, >= 100 scenery), -1 = ground clutter, 0 = false alarm],
%       scatterer_labels (see label_columns), waveform
%   ../results/matlab_pulsed_{log.txt, objects.csv, scatterers.csv, clutter.csv, eclipsing.csv, rd.png}
%
% Not modelled: elevation beams as separate maps (each echo uses its nearest elevation beam),
% multipath of clutter patches, bounces off vertical surfaces (two-ray model only).

here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(datasetDir), datasetDir = fullfile(here, '..', '..', '..', 'dataset'); end
if nargin < 2 || isempty(frames), frames = [337 398 450 459 480 520 650 700]; end
ip = inputParser;
ip.addParameter('SaveMap', true); ip.addParameter('SaveIQ', false);
ip.addParameter('MinSnrDb', -20); ip.addParameter('EclipseTest', true); ip.addParameter('MotionTest', false);
ip.addParameter('Mode', 'near'); ip.addParameter('OutDir', '');   % OutDir: logs / CSVs (default ../validation)                         % 'near' or 'far'
ip.addParameter('Clutter', true); ip.addParameter('ClutterAzStep', []);   % deg; default 0.05 near, 0.1 far
ip.addParameter('CfarPreDb', 10);                        % CFAR tests only cells this far above noise
ip.addParameter('CfarGuard', [2 1]); ip.addParameter('CfarTrain', [12 1]);   % (range, Doppler) cells
ip.addParameter('MinReportRange', []);                   % default: blind zone + min(blind zone, 30 m)
ip.addParameter('SidelobeGateDb', [40 25]);
ip.addParameter('SaveRangeDecim', []);                   % saved map: max over this many range samples (default 1 near, 2 far)              % drop Doppler / range sidelobes of stronger detections
ip.addParameter('CfarPfaScale', 1 / 50);                 % design Pfa / dataset Pfa (see cfar_noise_calibration.m)
ip.addParameter('CnrChecks', 25); ip.addParameter('CnrDraws', 8);   % clutter check: objects per frame, draws
ip.addParameter('CnrPoints', false);                     % only the runway / grass clutter test points
                                                         % (results/clutter_points.csv from scripts/export_clutter_points.py)
ip.parse(varargin{:}); opt = ip.Results;
mode = lower(char(opt.Mode)); assert(any(strcmp(mode, {'near', 'far'})), 'Mode must be near or far');
pref = 'matlab_pulsed'; if strcmp(mode, 'far'), pref = 'matlab_pulsed_far'; end   % validation file prefix
if isempty(opt.SaveRangeDecim), opt.SaveRangeDecim = 1 + strcmp(mode, 'far'); end
if isempty(opt.ClutterAzStep), opt.ClutterAzStep = 0.05 + 0.05 * strcmp(mode, 'far'); end

outDir = fullfile(here, '..', 'results'); if ~isempty(opt.OutDir), outDir = opt.OutDir; end
 if ~isfolder(outDir), mkdir(outDir); end
mapDir = fullfile(datasetDir, ['radar_' mode '_rd']); if opt.SaveMap && ~isfolder(mapDir), mkdir(mapDir); end
logFile = fullfile(outDir, [pref '_log.txt']);
if opt.CnrPoints, logFile = fullfile(outDir, 'matlab_pulsed_clutter_points_log.txt'); end
if isfile(logFile), delete(logFile); end
diary(logFile); diary on; cleanup = onCleanup(@() diary('off'));

meta = load(fullfile(datasetDir, 'calibration_metadata.mat'));
P = meta.(['Radar' upper(mode(1)) mode(2:end)]); zg = meta.Conventions.GroundZ_m;
cols = strtrim(strsplit(meta.RadarScattererColumns, ','));
C = @(name) find(strcmp(cols, name), 1);
names = object_names(jsondecode(fileread(fullfile(datasetDir, 'dataset_summary.json'))));

% ---------------------------------------------------------------- radar and waveform
c = physconst('LightSpeed');
W = waveform_params(P, c);
GAUSS_DB = 12.04; SCAN_EXP = 1.5; ATM_DB_PER_KM = 0.012; RAIN_K = 0.0094; RAIN_ALPHA = 1.27;
txBw = P.TxBeamwidth_deg; rxBw = P.RxBeamwidth_deg; rain = P.RainRate_mmh;
G = struct('gaussDb', GAUSS_DB, 'scanExp', SCAN_EXP, 'txBw', txBw, 'rxBw', rxBw, 'elFov', P.ElevationFOV_deg(2), ...
    'atmDbPerKm', ATM_DB_PER_KM + (rain > 0) * RAIN_K * rain^RAIN_ALPHA);
azB = -P.AzimuthFOV_deg(2):rxBw(1) / 2:P.AzimuthFOV_deg(2);   % receive beams, half a beamwidth apart
% ground clutter: constant gamma per surface (Python ConstantGammaClutter), runway = asphalt rectangle
rw = meta.Conventions.RunwayAsphalt_m;
CLt = struct('gammaDb', P.ClutterGamma_dB(:).', 'spread', P.ClutterSpread_mps(:).', ...
    'x0', rw(1), 'x1', rw(2), 'hw', rw(3), 'dAz', opt.ClutterAzStep, 'azLim', P.AzimuthFOV_deg(2) + 2 * rxBw(1));
fprintf('\n=== Pulse-Doppler signal-level simulation of the %s radar (Phased Array System Toolbox %s) ===\n', upper(mode), version('-release'));
fprintf(['fc %.1f GHz | pulsed LFM: tau %.2f us, B %.0f MHz (TB %.0f), PRF %.0f kHz, duty %.2f %%, %d pulses = CPI %.0f ms\n' ...
         'P_peak %.2f W (P_avg %.3f W) | blind zone c*tau/2 = %.1f m | fs %.0f MHz, %d samples per PRI\n' ...
         'range res %.2f m, velocity res %.3f m/s, unambiguous range %.0f m, velocity +/-%.1f m/s, Pfa %.0e\n'], ...
    W.fc / 1e9, W.tau * 1e6, W.B / 1e6, W.tau * W.B, W.prf / 1e3, 100 * W.tau * W.prf, W.N, W.N / W.prf * 1e3, ...
    W.Ppk, P.AvgPower_W, c * W.tau / 2, W.fs / 1e6, W.Nfast, W.rangeRes, W.velRes, c / (2 * W.prf), ...
    W.lambda * W.prf / 4, P.Pfa);

% Inside about two blind zones the receiver is partly off and the ground echo changes faster with
% range than any CFAR window can follow, so detections there are not reported.
minRep = opt.MinReportRange; if isempty(minRep), minRep = c * W.tau / 2 + min(c * W.tau / 2, 30); end   % Near 60 m, Far 405 m
fprintf('CFAR: ordered statistic, guard %s / training %s cells (range, Doppler), design Pfa %.0e, detections reported from %.0f m\n', ...
    mat2str(opt.CfarGuard), mat2str(opt.CfarTrain), P.Pfa * opt.CfarPfaScale, minRep);
if opt.EclipseTest
    eclipse_test(W, c, outDir, pref);
end

wav = make_waveform(W);
s0 = wav(); s0 = s0(1:W.L); reset(wav);                     % transmitted pulse, unit amplitude
mf = getMatchedFilter(wav);
Nr = round(2 * (P.MaxRange_m + 250) / c * W.fs) + W.L;      % fast-time samples kept (map + noise region)
Nr = min(Nr, W.Nfast);                                       % Far: the window fills the whole PRI
pre = phased.ReceiverPreamp('Gain', 0, 'NoiseFigure', W.NF, 'SampleRate', W.fs, 'EnableInputPort', true);
xn = pre(complex(zeros(4e5, 1)), true(4e5, 1)); sig2n = mean(abs(xn).^2);   % receiver noise per sample
fprintf('receiver noise per sample %.3e W (ReceiverPreamp) vs k T0 F fs %.3e W | %d receive beams %+.0f..%+.0f deg, %.1f deg apart\n', ...
    sig2n, physconst('Boltzmann') * 290 * 10^(W.NF / 10) * W.fs, numel(azB), azB(1), azB(end), azB(2) - azB(1));
fprintf('ground clutter: gamma asphalt %.0f dB / grass %.0f dB, intrinsic spread %.2f / %.2f m/s, patches %.2f deg x %.1f m\n', ...
    CLt.gammaDb, CLt.spread, CLt.dAz, c / (2 * W.fs));
wr = taylorwin(numel(mf), 4, -30); wd = taylorwin(W.N, 5, -60);
mfw = mf .* wr;                                              % weighted matched filter: lower range sidelobes
Lproc = (sum(wr)^2 / (numel(wr) * sum(wr.^2))) * (sum(wd)^2 / (W.N * sum(wd.^2)));   % window SNR loss
Lr = sum(wr)^2 / (numel(wr) * sum(wr.^2));                   % range-weighting part only
rdr = phased.RangeDopplerResponse('RangeMethod', 'Matched filter', 'PropagationSpeed', c, 'SampleRate', W.fs, ...
    'OperatingFrequency', W.fc, 'PRFSource', 'Property', 'PRF', W.prf, 'DopplerOutput', 'Speed', ...
    'DopplerWindow', 'Taylor', 'DopplerSidelobeAttenuation', 60);
GB = opt.CfarGuard; TB = opt.CfarTrain;                     % CFAR guard / training cells (range, Doppler)
% Training cells along range in the same Doppler column: from a moving platform the ground clutter is
% a ridge only 1-2 Doppler bins wide, so training cells beside it in Doppler would see only noise.
% Ordered-statistic CFAR (75th percentile of the training cells): cell averaging under-estimates the
% clutter level on the narrow ground-clutter ridge and at the steep near-range clutter edge.
nTrain = (2 * (GB(1) + TB(1)) + 1) * (2 * (GB(2) + TB(2)) + 1) - (2 * GB(1) + 1) * (2 * GB(2) + 1);
% Design Pfa = dataset Pfa / 50: the map is sampled at 2 samples per range cell and Doppler-tapered,
% so neighbouring training cells are correlated and the textbook OS threshold lets ~17x too many noise
% cells through. Calibrated on noise-only maps (design 1e-8 -> 1.75e-7 measured, 1e-9 -> 3.2e-8),
% so that the thermal false-alarm rate equals the dataset's Pfa.
cfar = phased.CFARDetector2D('GuardBandSize', GB, 'TrainingBandSize', TB, ...
    'ProbabilityFalseAlarm', P.Pfa * opt.CfarPfaScale, 'Method', 'OS', 'Rank', round(0.75 * nTrain));
if opt.MotionTest
    motion_test(W, c, mf, mfw, wd, Lproc, outDir);
end

if opt.CnrPoints && strcmp(mode, 'near')
    results = clutter_points(datasetDir, outDir, meta, W, G, c, zg, CLt, sig2n, s0, mfw, wd, opt.CnrDraws);
    return
end
objRows = {}; scRows = {}; clRows = {}; faRows = zeros(0, 4); results = struct('frame', {}, 'rd_db', {}, 'range_axis', {}, 'vel_axis', {}, ...
    'truth', {}, 'dets', {});
for fr = frames
    gtFile = fullfile(datasetDir, 'ground_truth', sprintf('gt_%04d.mat', fr));
    if ~isfile(gtFile), fprintf('\nFrame %d: no ground truth, skipped\n', fr); continue; end
    gt = load(gtFile);
    sField = ['radar_' mode '_scatterers'];
    if ~isfield(gt, sField)
        error('gt_%04d.mat has no %s: regenerate the dataset with the current generator', fr, sField);
    end
    S = gt.(sField);
    if isempty(S), fprintf('\nFrame %d: no scatterers in the Near window\n', fr); continue; end
    Sk = S(S(:, C('snr_db')) > opt.MinSnrDb, :);             % below that they cannot affect the map
    [o, Rws] = sensor_pose(gt.aircraft_pos(:), gt.aircraft_rpy(:), P.T_body);
    acVel = gt.aircraft_vel(:);
    pos = Sk(:, C('x_m'):C('z_m')).'; vel = Sk(:, C('vx_mps'):C('vz_mps')).';
    rcs = Sk(:, C('rcs_m2')).'; gam = Sk(:, C('gamma')).'; n = size(pos, 2);

    % ---- geometry recomputed in MATLAB (and checked against what Python wrote)
    rel = pos - o; R = sqrt(sum(rel.^2, 1)); s = Rws.' * rel;
    az = atan2d(s(2, :), s(1, :)); el = asind(s(3, :) ./ R);
    img = [pos(1:2, :); 2 * zg - pos(3, :)]; si = Rws.' * (img - o);
    eli = asind(si(3, :) ./ sqrt(sum((img - o).^2, 1)));      % elevation of the ground image
    vr = sum(rel .* (vel - acVel), 1) ./ R;
    vu = W.lambda * W.prf / 4; vrw = mod(vr + vu, 2 * vu) - vu;   % range rate as the map sees it (Far: aliased)
    geo = [max(abs(R - Sk(:, C('range_m')).')), max(abs(az - Sk(:, C('az_deg')).')), ...
           max(abs(el - Sk(:, C('el_deg')).')), max(abs(vr - Sk(:, C('range_rate_mps')).'))];

    % ---- antenna patterns and losses (amplitudes); propagation itself is TwoRayChannel's job.
    % Receive: digital beams in azimuth, one every rxBw/2 = 1 deg (azB), so the worst-case straddle
    % is the Python one. In elevation each echo is taken in its nearest elevation beam (Python straddle).
    txDb = @(a, e) -GAUSS_DB * ((a / txBw(1)).^2 + (e / txBw(2)).^2);
    rxElDb = 10 * SCAN_EXP * log10(max(cosd(az) .* cosd(el), 1e-3)) - GAUSS_DB * (el_beam_off(el, G) / rxBw(2)).^2;
    atmDb = -2 * G.atmDbPerKm * R / 1000;
    aTx = sqrt(W.Gt) * [10.^(txDb(az, el) / 20); 10.^(txDb(az, eli) / 20)];            % direct; reflected
    aRx = sqrt(W.Gr) * 10.^(rxElDb / 20) .* [ones(1, n); 10.^(-GAUSS_DB * ((eli - el) / rxBw(2)).^2 / 20)];
    aRx = aRx .* (10.^(atmDb / 20) / sqrt(W.Lsys));
    wT = beam_weights(az, azB, rxBw(1), GAUSS_DB);           % [beams x scatterers] receive-beam amplitude
    Rimg = sqrt(sum((img - o).^2, 1));                        % one-way length of the ground-bounce ray

    % ---- echo simulation, pulse by pulse (objects), then ground clutter (patches)
    rng(fr, 'twister');                                      % noise, clutter draws: reproducible per frame
    tic;
    [E, e0] = simulate_echoes(W, wav, c, o, acVel, pos, vel, rcs, gam, aTx, aRx, zg, R, Rimg, Nr);
    tSim = toc; tic;
    if opt.Clutter
        Cl = clutter_cube(W, G, c, o, Rws, acVel, zg, CLt, Nr, P.MaxRange_m + 90, azB);
    else
        Cl = [];
    end
    tClut = toc; tic;

    % ---- one range-Doppler map per receive beam: noise + clutter + objects -> blanking -> matched
    % filter + Doppler FFT (Toolbox) -> CA-CFAR. The saved map is the maximum over the beams.
    nB = numel(azB);
    for b = 1:nB
        Xb = form_beam(b, W, Nr, sig2n, Cl, s0, E, e0, wT);
        [resp, rgAx, spAx] = rdr(Xb, mfw);
        if b == 1
            vAx = -spAx(:).';                                 % Toolbox speed > 0 = approaching; dataset < 0 = closing
            [vAx, ord] = sort(vAx);
            ext = rgAx >= 0 & rgAx <= P.MaxRange_m + 60;      % CFAR needs training cells past the window
            % noise reference: rows past the simulated clutter, but not the last pulse length (the
            % matched filter output is zero-padded there)
            noiseRows = rgAx > P.MaxRange_m + 160 & rgAx < rgAx(end) - c * W.tau / 2 - 20;
            if nnz(noiseRows) >= 20
                noise = mean(abs(resp(noiseRows, :)).^2, 'all');
            else                                              % Far: no clutter-free rows left in the PRI
                Xn = sqrt(sig2n / 2) * complex(randn(Nr, W.N), randn(Nr, W.N)); Xn(1:W.L, :) = 0;
                rn = rdr(Xn, mfw); noise = mean(abs(rn(rgAx > c * W.tau & rgAx < rgAx(end) - 20, :)).^2, 'all');
            end
            rAxE = rgAx(ext).';
            PW = zeros(nnz(ext), W.N, nB, 'single');
        end
        PW(:, :, b) = single(abs(resp(ext, ord)).^2 / noise);
    end
    detB = zeros(0, 6);                                       % [range, rr, peak dB, row, col, beam]
    for b = 1:nB
        pwb = double(PW(:, :, b));
        [ri, di] = find(pwb > 10^(opt.CfarPreDb / 10));                % only cells that can pass are tested
        ok = ri > GB(1) + TB(1) & ri <= size(pwb, 1) - GB(1) - TB(1) & di > GB(2) + TB(2) & di <= W.N - GB(2) - TB(2);
        ri = ri(ok); di = di(ok);
        hit = cfar(pwb, [ri di].');
        ri = ri(hit); di = di(hit);
        detB = [detB; cluster_peaks(pwb, ri, di, rAxE, vAx, 1, b)]; %#ok<AGROW>
    end
    dets = merge_beams(detB, PW, azB);                        % [range, rr, az, peak dB]
    dets = dets(dets(:, 1) <= P.MaxRange_m & dets(:, 1) >= minRep, :);
    dets = sidelobe_gate(dets, W, c, opt.SidelobeGateDb);
    win = rAxE <= P.MaxRange_m;
    [pwMax, bMax] = max(PW(win, :, :), [], 3);
    rAx = rAxE(win);
    tMap = toc;

    % ---- SNR of each scatterer, measured without clutter in its own beam: weighted matched filter
    % (range sidelobes down, loss removed), NO Doppler window (a taper hides part of the motion loss
    % that the Python model describes; see 'MotionTest'). Off-grid peak.
    [~, bk] = max(wT, [], 1);
    snrIQ = NaN(1, n);
    iso = isolated(R, vrw, Sk(:, C('snr_db')).', W, c, wT, bk);
    nA = round(2 * (P.MaxRange_m + 160) / c * W.fs) + W.L;
    for b = unique(bk(iso))
        Xt = form_beam(b, W, Nr, sig2n, [], s0, E, e0, wT);
        Y = filter(mfw, 1, Xt);                               % row n <-> R = (n - L) c / 2fs
        if nA < Nr - 500, sig2 = mean(abs(Y(nA:end, :)).^2, 'all'); else, sig2 = sig2n * sum(abs(mfw).^2); end
        for k = find(iso & bk == b)
            snrIQ(k) = measure_snr(Y, sig2, R(k), vr(k), W, c) - 10 * log10(Lr);
        end
    end
    % ---- clutter check: CNR in each object's own cell (beam steered at the object, as Python
    % defines it), averaged over independent clutter draws, against Python's cnr_db
    if opt.Clutter
        cand = find(Sk(:, C('cnr_db')).' > -10);
        cand = cand(round(linspace(1, numel(cand), min(numel(cand), opt.CnrChecks))));
        for k = unique(cand)
            [cnrIQ, asph] = cnr_check(W, G, c, o, Rws, acVel, zg, CLt, R(k), vr(k), az(k), el(k), sig2n, s0, mfw, wd, opt.CnrDraws);
            clRows(end + 1, :) = {fr, Sk(k, C('obj_id')), Sk(k, C('scat_idx')), obj_name(names, Sk(k, C('obj_id'))), ...
                surf_name(asph), R(k), vr(k), norm(vel(:, k)) > 0.1, Sk(k, C('cnr_db')), cnrIQ, cnrIQ - Sk(k, C('cnr_db'))}; %#ok<AGROW>
        end
    end
    if opt.SaveIQ
        X = single(form_beam(ceil(nB / 2), W, Nr, sig2n, Cl, s0, E, e0, wT));
        save(fullfile(mapDir, sprintf('radar_%s_iq_%04d.mat', mode, fr)), 'X', '-v7.3');   % boresight beam
    end
    clear Cl

    % ---- labels and per-object comparison (detection = CFAR hit within 2 range cells, 3 Doppler
    % cells and 3 deg of one of the object's scatterers)
    labels = [Sk(:, C('obj_id')), Sk(:, C('scat_idx')), R.', vr.', az.', el.', ...
        interp1(rAx, 1:numel(rAx), R.', 'nearest', 'extrap'), interp1(vAx, 1:numel(vAx), vrw.', 'nearest', 'extrap'), ...
        Sk(:, C('snr_db')), Sk(:, C('cnr_db'))];
    matched = false(size(dets, 1), 1); detId = zeros(size(dets, 1), 1);
    assoc = gt.(['radar_' mode '_assoc'])(:);
    ids = unique(S(:, C('obj_id'))).';
    for id = ids
        a = S(:, C('obj_id')) == id; k = find(Sk(:, C('obj_id')) == id).';
        pyDet = any(assoc == id);
        iqDet = false; azErr = NaN;
        for j = k
            dv = abs(mod(dets(:, 2) - vrw(j) + vu, 2 * vu) - vu);   % circular in Doppler (Far aliasing)
            m = abs(dets(:, 1) - R(j)) <= 2 * W.rangeRes & dv <= 3 * W.velRes & abs(dets(:, 3) - az(j)) <= 3;
            if any(m) && isnan(azErr), azErr = min(abs(dets(m, 3) - az(j))); end
            iqDet = iqDet | any(m); matched = matched | m; detId(m & detId == 0) = id;
        end
        [~, b] = max(S(a, C('snr_db'))); Sa = S(a, :);
        objRows(end + 1, :) = {fr, id, obj_name(names, id), sum(a), Sa(b, C('range_m')), Sa(b, C('range_rate_mps')), ...
            Sa(b, C('snr_db')), Sa(b, C('cnr_db')), Sa(b, C('mp_db')), Sa(b, C('ecl_db')), ...
            yesno(pyDet), yesno(iqDet), azErr}; %#ok<AGROW>
    end
    for k = find(iso & isfinite(snrIQ))
        scRows(end + 1, :) = {fr, Sk(k, C('obj_id')), Sk(k, C('scat_idx')), obj_name(names, Sk(k, C('obj_id'))), ...
            R(k), vr(k), 10 * log10(rcs(k)), Sk(k, C('mp_db')), Sk(k, C('ml_db')), Sk(k, C('ecl_db')), ...
            Sk(k, C('snr_db')), snrIQ(k), snrIQ(k) - Sk(k, C('snr_db'))}; %#ok<AGROW>
    end
    % unmatched detections on the stationary-ground Doppler of their direction = ground clutter (-1)
    gc = ground_clutter_hits(dets, detId, o, Rws, acVel, zg, W);
    detId(gc) = -1;
    nObj = numel(ids); fo = cell2mat(objRows(:, 1)) == fr;
    fprintf(['\nFrame %d (%s): aircraft x %.0f m, z %.1f m | %d scatterers (%d above %d dB) of %d objects\n' ...
             '  geometry MATLAB vs Python: max |dR| %.1e m, |daz| %.1e deg, |del| %.1e deg, |dvr| %.1e m/s\n' ...
             '  time: objects %.0f s (%d pulses, %d scatterers x 4 paths), clutter %.0f s, %d beam maps + CFAR %.0f s\n' ...
             '  %d CFAR detections, %d not on an object (%d ground clutter) | objects detected: Python %d, IQ %d, same decision %d of %d\n'], ...
        fr, strtrim(gt.phase), gt.aircraft_pos(1), gt.aircraft_pos(3), size(S, 1), n, opt.MinSnrDb, nObj, geo, ...
        tSim, W.N, n, tClut, nB, tMap, size(dets, 1), sum(~matched), sum(gc), ...
        sum(strcmp(objRows(fo, 11), 'yes')), sum(strcmp(objRows(fo, 12), 'yes')), ...
        sum(strcmp(objRows(fo, 11), objRows(fo, 12))), nObj);
    faRows(end + 1, :) = [fr, size(dets, 1), sum(~matched), sum(gc)]; %#ok<AGROW>

    rdDb = 10 * log10(double(pwMax));
    if opt.SaveMap
        % optional range decimation (Far: 2 samples per 1.79 m resolution cell -> 1 row per cell,
        % maximum of the pair, so no peak is lost); range_bin of the labels refers to the saved axis
        q = opt.SaveRangeDecim; nq = floor(numel(rAx) / q);
        [pwS, iq] = max(reshape(pwMax(1:nq * q, :), q, nq, W.N), [], 1);
        pwS = reshape(pwS, nq, W.N); iq = reshape(iq, nq, W.N);
        rowS = (0:nq - 1).' * q + iq; bS = bMax(sub2ind(size(bMax), rowS, repmat(1:W.N, nq, 1)));
        rAxS = mean(reshape(rAx(1:nq * q), q, nq), 1);
        labS = labels; labS(:, 7) = min(ceil(labS(:, 7) / q), nq);
        M = struct('rd_map_db', single(10 * log10(double(pwS))), 'rd_beam_az_deg', int8(azB(bS)), 'rd_range_axis_m', rAxS, ...
            'rd_range_decimation', q, ...
            'rd_velocity_axis_mps', vAx, 'beam_az_deg', azB, ...
            'cfar_detections', [dets, detId], 'cfar_columns', 'range_m, range_rate_mps, az_deg, peak_db, truth_id', ...
            'truth_id_note', 'truth_id: object id (1..99 target, >= 100 scenery), -1 = ground clutter, 0 = false alarm', ...
            'scatterer_labels', labS, ...
            'label_columns', 'obj_id, scat_idx, range_m, range_rate_mps, az_deg, el_deg, range_bin, doppler_bin, python_snr_db, python_cnr_db', ...
            'frame_idx', fr, 'timestamp', gt.timestamp, 'waveform', W, ...
            'radar_mode', mode, 'note', ['Signal-level pulse-Doppler map, ' mode ' radar: maximum over the receive beams (rd_beam_az_deg = beam ' ...
                     'of the maximum), with ground clutter (asphalt / grass), two-ray multipath, eclipsing, thermal noise']);
        save(fullfile(mapDir, sprintf('radar_%s_rd_%04d.mat', mode, fr)), '-struct', 'M', '-v7');   % v7: readable by scipy.io.loadmat
    end
    results(end + 1) = struct('frame', fr, 'rd_db', rdDb, 'range_axis', rAx, 'vel_axis', vAx, ...
        'truth', [R.', vrw.', Sk(:, C('snr_db'))], 'dets', dets); %#ok<AGROW>
    clear PW
end

% ---------------------------------------------------------------- report
To = cell2table(objRows, 'VariableNames', {'frame', 'id', 'object', 'n_scat', 'range_m', 'vr_mps', 'python_snr_db', ...
    'python_cnr_db', 'mp_db', 'ecl_db', 'python_detected', 'iq_detected', 'iq_az_err_deg'});
Ts = cell2table(scRows, 'VariableNames', {'frame', 'id', 'scat', 'object', 'range_m', 'vr_mps', 'rcs_dbsm', 'mp_db', ...
    'ml_db', 'ecl_db', 'python_snr_db', 'iq_snr_db', 'diff_db'});
writetable(To, fullfile(outDir, [pref '_objects.csv']));
writetable(Ts, fullfile(outDir, [pref '_scatterers.csv']));
if ~isempty(clRows)
    Tc = cell2table(clRows, 'VariableNames', {'frame', 'id', 'scat', 'object', 'surface', 'range_m', 'vr_mps', ...
        'moving', 'python_cnr_db', 'iq_cnr_db', 'diff_db'});
    writetable(Tc, fullfile(outDir, [pref '_clutter.csv']));
end

fprintf('\nPer-object detection (both include ground clutter, multipath, eclipsing, noise):\n');
fprintf('%5s %4s %-26s %4s %7s %8s %7s %7s %6s %6s %4s %4s %6s\n', 'frame', 'id', 'object', 'nsc', 'R_m', 'vr', ...
    'SNR_Py', 'CNR_Py', 'mp', 'ecl', 'Py', 'IQ', 'daz');
for k = 1:height(To)
    fprintf('%5d %4d %-26s %4d %7.0f %+8.2f %7.1f %7.1f %6.1f %6.1f %4s %4s %6.2f\n', To.frame(k), To.id(k), ...
        shorten(To.object{k}, 26), To.n_scat(k), To.range_m(k), To.vr_mps(k), To.python_snr_db(k), ...
        To.python_cnr_db(k), To.mp_db(k), To.ecl_db(k), To.python_detected{k}, To.iq_detected{k}, To.iq_az_err_deg(k));
end
same = strcmp(To.python_detected, To.iq_detected);
strong = To.python_snr_db > 20;
clut = To.python_cnr_db > To.python_snr_db - 13;         % Python decision limited by clutter
fprintf(['\nSummary: %d objects in %d frames. Same detect/miss decision: %d of %d (%.0f %%); objects with SNR > 20 dB: %d of %d;\n' ...
         '  mismatches where Python is clutter-limited (CNR within 13 dB of SNR): %d of %d\n'], ...
    height(To), numel(results), sum(same), height(To), 100 * mean(same), sum(same & strong), sum(strong), ...
    sum(~same & clut), sum(~same));
ok = Ts.python_snr_db > 15;
e = Ts.diff_db(ok);
fprintf(['Isolated scatterers with Python SNR > 15 dB: %d. SNR measured in the IQ map - Python SNR:\n' ...
         '  mean %+.2f dB, rms %.2f dB, max |diff| %.2f dB (Python includes Swerling RCS draw, multipath, motion loss, eclipsing)\n'], ...
    numel(e), mean(e), sqrt(mean(e.^2)), max(abs(e)));
ae = To.iq_az_err_deg(isfinite(To.iq_az_err_deg));
fprintf('Azimuth of matched detections (beam interpolation) - truth: median |err| %.2f deg, 95%% %.2f deg (%d objects)\n', ...
    median(ae), prctile(ae, 95), numel(ae));
fprintf(['CFAR detections not on any object: %d in %d frames, of them %d on the ground-clutter Doppler (labelled -1),\n' ...
         '  %d other false alarms (Python expects %.2g per frame from noise)\n'], ...
    sum(faRows(:, 3)), size(faRows, 1), sum(faRows(:, 4)), sum(faRows(:, 3)) - sum(faRows(:, 4)), P.ExpectedFalseAlarmsPerFrame);
if ~isempty(clRows)
    fprintf('\nClutter check: CNR in the object''s own cell (beam on the object, %d clutter draws), IQ - Python:\n', opt.CnrDraws);
    fprintf('%-26s %4s %8s %8s %8s %8s\n', 'group', 'n', 'median', 'mean', 'rms', 'within3');
    grp = {'asphalt, stationary', strcmp(Tc.surface, 'asphalt') & ~Tc.moving; 'grass, stationary', strcmp(Tc.surface, 'grass') & ~Tc.moving; ...
           'moving (off the ridge)', Tc.moving; 'all', true(height(Tc), 1)};
    for g = 1:size(grp, 1)
        d = Tc.diff_db(grp{g, 2} & isfinite(Tc.diff_db));
        if isempty(d), continue; end
        fprintf('%-26s %4d %+8.2f %+8.2f %8.2f %7.0f%%\n', grp{g, 1}, numel(d), median(d), mean(d), sqrt(mean(d.^2)), 100 * mean(abs(d) <= 3));
    end
end
plot_maps(results, outDir, pref, W.lambda * W.prf / 4);
fprintf('\nWrote %s, %s_{objects,scatterers,clutter}.csv, %s_rd.png\n', logFile, pref, pref);
end

% ================================================================================================
function W = waveform_params(P, c)
W.fc = P.CarrierFreq_Hz; W.lambda = c / W.fc; W.B = P.Bandwidth_Hz; W.prf = P.PRF_Hz;
W.N = round(P.CPI_s * W.prf); W.tau = P.PulseWidth_s;
W.fs = round(2 * W.B / W.prf) * W.prf;                       % 2x oversampled, whole samples per PRI (Toolbox)
W.Nfast = round(W.fs / W.prf); W.L = round(W.tau * W.fs);
W.Ppk = P.PeakPower_W; W.Gt = 10^(P.TxGain_dB / 10); W.Gr = 10^(P.RxGain_dB / 10);
W.NF = P.NoiseFigure_dB; W.Lsys = 10^(P.SystemLoss_dB / 10);
W.rangeRes = c / (2 * W.B); W.velRes = W.lambda * W.prf / (2 * W.N);
end

function wav = make_waveform(W)
wav = phased.LinearFMWaveform('SampleRate', W.fs, 'PulseWidth', W.tau, 'PRF', W.prf, ...
    'SweepBandwidth', W.B, 'SweepDirection', 'Up', 'SweepInterval', 'Symmetric', ...
    'NumPulses', 1, 'OutputFormat', 'Pulses');
end

function X = simulate_cpi(W, wav, c, o, acVel, pos, vel, rcs, gam, aTx, aRx, zg)
% Pulse-by-pulse echo simulation; returns the receiver output [Nfast x N].
% TwoRayChannel puts the ground at z = 0, the dataset at z = zg: shift all heights by zg.
n = size(pos, 2); Tc = W.N / W.prf; dz = [0; 0; zg];
tp0 = pos - dz; tp0(3, :) = max(tp0(3, :), 0.01);
radarPlat = phased.Platform('InitialPosition', o - dz - acVel * Tc / 2, 'Velocity', acVel);
tgtPlat = phased.Platform('InitialPosition', tp0 - vel * Tc / 2, 'Velocity', vel);
tx = phased.Transmitter('PeakPower', W.Ppk, 'Gain', 0, 'LossFactor', 0, 'InUseOutputPort', true);
pre = phased.ReceiverPreamp('Gain', 0, 'NoiseFigure', W.NF, 'SampleRate', W.fs, 'EnableInputPort', true);
tgt = phased.RadarTarget('MeanRCSSource', 'Input port', 'Model', 'Nonfluctuating', 'OperatingFrequency', W.fc);
chOut = phased.TwoRayChannel('PropagationSpeed', c, 'OperatingFrequency', W.fc, 'SampleRate', W.fs, ...
    'GroundReflectionCoefficient', gam, 'CombinedRaysOutput', false);
chBack = clone(chOut);
X = complex(zeros(W.Nfast, W.N));
reset(wav);
for m = 1:W.N
    [sig, txOn] = tx(wav());
    [rp, rv] = radarPlat(1 / W.prf);
    [tp, tv] = tgtPlat(1 / W.prf);
    y = chOut(repmat(sig, 1, n), rp, tp, rv, tv);                       % [direct, reflected] per scatterer
    inc = y(:, 1:2:end) .* aTx(1, :) + y(:, 2:2:end) .* aTx(2, :);      % field arriving at each scatterer
    y = chBack(tgt(inc, rcs), tp, rp, tv, rv);
    echo = sum(y(:, 1:2:end) .* aRx(1, :) + y(:, 2:2:end) .* aRx(2, :), 2);
    X(:, m) = pre(echo, ~txOn);                                         % receiver off while transmitting
end
end

function [E, e0] = simulate_echoes(W, wav, c, o, acVel, pos, vel, rcs, gam, aTx, aRx, zg, R, Rimg, Nr)
% As simulate_cpi, but keeps each scatterer's echo separately (rows e0(k) + (0:end-1)), so that the
% receive beams can weight them later. Receive amplitude aRx excludes the azimuth beam weight.
n = size(pos, 2); Tc = W.N / W.prf; dz = [0; 0; zg];
tp0 = pos - dz; tp0(3, :) = max(tp0(3, :), 0.01);
radarPlat = phased.Platform('InitialPosition', o - dz - acVel * Tc / 2, 'Velocity', acVel);
tgtPlat = phased.Platform('InitialPosition', tp0 - vel * Tc / 2, 'Velocity', vel);
tx = phased.Transmitter('PeakPower', W.Ppk, 'Gain', 0, 'LossFactor', 0, 'InUseOutputPort', true);
tgt = phased.RadarTarget('MeanRCSSource', 'Input port', 'Model', 'Nonfluctuating', 'OperatingFrequency', W.fc);
chOut = phased.TwoRayChannel('PropagationSpeed', c, 'OperatingFrequency', W.fc, 'SampleRate', W.fs, ...
    'GroundReflectionCoefficient', gam, 'CombinedRaysOutput', false);
chBack = clone(chOut);
mig = ceil(norm(acVel) * Tc / 2 / (c / (2 * W.fs))) + max(ceil(sqrt(sum(vel.^2, 1)) * Tc / 2 / (c / (2 * W.fs)))) + 3;
e0 = max(1, floor(2 * R / c * W.fs) - mig);
e1 = min(Nr, ceil(2 * Rimg / c * W.fs) + W.L + mig);
E = cell(1, n);
for k = 1:n, E{k} = complex(zeros(e1(k) - e0(k) + 1, W.N)); end
reset(wav);
for m = 1:W.N
    sig = tx(wav());
    [rp, rv] = radarPlat(1 / W.prf);
    [tp, tv] = tgtPlat(1 / W.prf);
    y = chOut(repmat(sig, 1, n), rp, tp, rv, tv);
    inc = y(:, 1:2:end) .* aTx(1, :) + y(:, 2:2:end) .* aTx(2, :);
    y = chBack(tgt(inc, rcs), tp, rp, tv, rv);
    ek = y(:, 1:2:end) .* aRx(1, :) + y(:, 2:2:end) .* aRx(2, :);
    for k = 1:n, E{k}(:, m) = ek(e0(k):e1(k), k); end
end
end

function w = beam_weights(az, azB, bw, gaussDb)
% receive-beam amplitude weights [beams x directions], Gaussian beams of half-power width bw
w = 10.^(-gaussDb * ((az(:).' - azB(:)) / bw).^2 / 20);
end

function X = form_beam(b, W, Nr, sig2n, Cl, s0, E, e0, wT)
% One receive beam: thermal noise + ground clutter (patch impulses convolved with the pulse) +
% objects, then the receiver is blanked while the transmitter is on (first pulse length).
X = sqrt(sig2n / 2) * complex(randn(Nr, W.N), randn(Nr, W.N));
if ~isempty(Cl), X = X + filter(s0, 1, double(Cl(:, :, b))); end
for k = find(wT(b, :) > 1e-3)
    r = e0(k) + (0:size(E{k}, 1) - 1);
    X(r, :) = X(r, :) + wT(b, k) * E{k};
end
X(1:W.L, :) = 0;
end

function Pt = ground_patches(W, G, c, o, Rws, zg, CL, d, azLim, elRef)
% Ground clutter patches on rings of constant delay d (samples; slant range d * c/2fs), every
% CL.dAz deg of bearing (one scatterer per patch, random position inside it). sigma0 = gamma *
% sin(grazing), gamma by surface (runway asphalt rectangle, grass elsewhere); patch RCS = sigma0 *
% area, area = R * dR * dphi. Complex Gaussian amplitude (Rayleigh), intrinsic Doppler spread per
% surface (wind-blown grass). Amplitude includes TX pattern, RX element / elevation pattern,
% air loss and system loss (as for the objects). elRef = [] -> nearest elevation beam (straddle);
% else the elevation beam is steered at elRef (used by the clutter check).
h = o(3) - zg; dr = c / (2 * W.fs);
d = d(:); d = d(d * dr > h + 0.1);
yaw0 = atan2d(Rws(2, 1), Rws(1, 1));
phi = (azLim(1) - 3:CL.dAz:azLim(2) + 3) + yaw0;
[D, PH] = ndgrid(d, phi);
PH = PH + (rand(size(PH)) - 0.5) * CL.dAz;
Rg = D(:).' * dr; gnd = sqrt(Rg.^2 - h^2);
p = [o(1) + gnd .* cosd(PH(:).'); o(2) + gnd .* sind(PH(:).'); zg * ones(1, numel(Rg))];
s = Rws.' * (p - o);
az = atan2d(s(2, :), s(1, :)); el = asind(max(-1, min(1, s(3, :) ./ Rg)));
k = az >= azLim(1) & az <= azLim(2);
p = p(:, k); az = az(k); el = el(k); Rg = Rg(k); D = D(k).';
asph = p(1, :) >= CL.x0 & p(1, :) <= CL.x1 & abs(p(2, :)) <= CL.hw;
gam = 10.^(CL.gammaDb(2 - asph) / 10); spr = CL.spread(2 - asph);
rcsP = gam .* (h ./ Rg) .* Rg * dr * deg2rad(CL.dAz);
gdb = -G.gaussDb * ((az / G.txBw(1)).^2 + (el / G.txBw(2)).^2) ...
    + 10 * G.scanExp * log10(max(cosd(az) .* cosd(el), 1e-3)) - 2 * G.atmDbPerKm * Rg / 1000;
if isempty(elRef)
    gdb = gdb - G.gaussDb * (el_beam_off(el, G) / G.rxBw(2)).^2;
else
    gdb = gdb - G.gaussDb * ((el - elRef) / G.rxBw(2)).^2;
end
amp = sqrt(W.Ppk * W.Gt * W.Gr * W.lambda^2 * rcsP ./ ((4 * pi)^3 * Rg.^4 * W.Lsys)) .* 10.^(gdb / 20);
Pt = struct('d', D, 'pos', p, 'az', az, 'el', el, 'asph', asph, ...
    'a', amp .* complex(randn(size(amp)), randn(size(amp))) / sqrt(2), 'dv', spr .* randn(size(amp)));
end

function Z = patch_slowtime(Pt, idx, o, acVel, W)
% slow-time samples of the patches idx: exact two-way phase for the moving radar (CPI centred on
% the frame time) plus the patch's own small radial motion; delay frozen at the CPI centre.
t = ((0:W.N - 1) - W.N / 2) / W.prf;
q = Pt.pos(:, idx) - o;
R = sqrt(max(sum(q.^2, 1).' - 2 * (q.' * acVel) * t + (acVel.' * acVel) * t.^2, 0));
Z = Pt.a(idx).' .* exp(-1j * 4 * pi / W.lambda * (R + Pt.dv(idx).' * t));
end

function Cl = clutter_cube(W, G, c, o, Rws, acVel, zg, CL, Nr, rMax, azB)
% Ground clutter for all receive beams: Cl(row, pulse, beam) holds the patch echoes as impulses
% at the start row of each delay ring (filtered with the pulse in form_beam).
dMax = min(Nr - 1, ceil(2 * rMax / c * W.fs));
Pt = ground_patches(W, G, c, o, Rws, zg, CL, 1:dMax, [-CL.azLim CL.azLim], []);
Cl = complex(zeros(Nr, W.N, numel(azB), 'single'));
[ud, ~, g] = unique(Pt.d);
ring = accumarray(g(:), (1:numel(g)).', [], @(v) {v});
for j = 1:numel(ud)
    idx = ring{j};
    Wb = beam_weights(Pt.az(idx), azB, G.rxBw(1), G.gaussDb);
    Wb(Wb < 1e-3) = 0;
    Cl(ud(j) + 1, :, :) = reshape(single((Wb * patch_slowtime(Pt, idx, o, acVel, W)).'), 1, W.N, numel(azB));
end
end

function [cnrDb, asph] = cnr_check(W, G, c, o, Rws, acVel, zg, CL, R, vr, az, el, sig2n, s0, mfw, wd, K)
% Mean clutter-to-noise ratio in one object's cell, as Python defines it: receive beam steered at
% the object (azimuth and elevation), matched filter at its range, Doppler-windowed DTFT at its
% range rate. K independent clutter draws; noise reference from the same processing.
L = W.L; dk = round(2 * R / c * W.fs);
d = dk - L - 2:dk + L + 2; d = d(d >= 1);
rows = (d(1) + 1):(d(end) + L);                          % raw rows touched by these rings
n0 = dk + L;                                             % matched-filter output row of the object
f = -2 * vr / W.lambda; ph = exp(-1j * 2 * pi * (0:W.N - 1).' * f / W.prf);
Pc = zeros(K, 1);
for kk = 1:K
    Pt = ground_patches(W, G, c, o, Rws, zg, CL, d, az + [-5 5] * G.rxBw(1) / 2, el);
    wb = beam_weights(Pt.az, az, G.rxBw(1), G.gaussDb);
    D = complex(zeros(numel(rows), W.N));
    [ud, ~, g] = unique(Pt.d);
    for j = 1:numel(ud)
        idx = find(g == j);
        D(ud(j) + 1 - rows(1) + 1, :) = wb(idx) * patch_slowtime(Pt, idx, o, acVel, W);
    end
    X = filter(s0, 1, D);
    X(rows <= L, :) = 0;                                 % blanking (eclipsing)
    y = mfw(:).' * X(n0 - rows(1) + 1 - (0:numel(mfw) - 1), :);   % matched filter output at row n0
    Pc(kk) = abs((y .* wd(:).') * ph)^2;
end
cnrDb = 10 * log10(mean(Pc) / (sig2n * sum(abs(mfw).^2) * sum(wd.^2)));
tg = o + Rws * [cosd(el) * cosd(az); cosd(el) * sind(az); sind(el)] * R;
h = o(3) - zg; gnd = sqrt(max(R^2 - h^2, 0)); b = atan2(tg(2) - o(2), tg(1) - o(1));
gx = o(1) + gnd * cos(b); gy = o(2) + gnd * sin(b);
asph = gx >= CL.x0 && gx <= CL.x1 && abs(gy) <= CL.hw;
end

function D = merge_beams(detB, PW, azB)
% detections from neighbouring beams that sit in the same range-Doppler cell (+/-2 cells) are one
% object; keep the strongest and refine the azimuth with a parabola through the beam powers in
% dB (exact for Gaussian beams)
D = zeros(0, 4);
if isempty(detB), return; end
[~, o] = sort(detB(:, 3), 'descend'); detB = detB(o, :);
used = false(size(detB, 1), 1); nB = numel(azB);
for k = 1:size(detB, 1)
    if used(k), continue; end
    same = ~used & abs(detB(:, 4) - detB(k, 4)) <= 2 & abs(detB(:, 5) - detB(k, 5)) <= 2 & abs(detB(:, 6) - detB(k, 6)) <= 4;
    used(same) = true;
    b = detB(k, 6); a = azB(b);
    if b > 1 && b < nB
        p = 10 * log10(double(squeeze(PW(detB(k, 4), detB(k, 5), b - 1:b + 1))));
        den = p(1) - 2 * p(2) + p(3);
        if den < 0, a = a + 0.5 * (p(1) - p(3)) / den * (azB(2) - azB(1)); end
    end
    D(end + 1, :) = [detB(k, 1:2), a, detB(k, 3)]; %#ok<AGROW>
end
D = sortrows(D, 1);
end

function gc = ground_clutter_hits(dets, detId, o, Rws, acVel, zg, W)
% unmatched detections whose range rate is that of the stationary ground at their range and
% bearing (within 2 Doppler cells, circular for the aliased Far mode)
gc = false(size(dets, 1), 1); if isempty(dets), return; end
h = o(3) - zg; vu = W.lambda * W.prf / 4;
for k = find(detId == 0).'
    R = dets(k, 1); if R <= h, continue; end
    u = Rws * [cosd(dets(k, 3)); sind(dets(k, 3)); 0]; b = atan2(u(2), u(1)); g = sqrt(R^2 - h^2);
    p = [o(1) + g * cos(b); o(2) + g * sin(b); zg];
    vg = (p - o).' * (-acVel) / R; vg = mod(vg + vu, 2 * vu) - vu;
    gc(k) = abs(mod(dets(k, 2) - vg + vu, 2 * vu) - vu) <= 2 * W.velRes;
end
end

function D = sidelobe_gate(D, W, c, gateDb)
% Sidelobe gating (standard after CFAR): the range-only CFAR window cannot see the Doppler
% sidelobes of a very strong echo (Far objects reach 80-100 dB SNR; the -60 dB Taylor window leaves
% sidelobes 20-40 dB above noise across the whole Doppler axis at that range). A detection is
% dropped when a detection at least gateDb(1) stronger sits in the same range cell (+/-2), or one at
% least gateDb(2) stronger sits in the same Doppler column (+/-1) within one compressed-pulse
% sidelobe extent (c tau / 2) in range (range sidelobes, Taylor -30 dB).
if size(D, 1) < 2, return; end
vu = W.lambda * W.prf / 4; drop = false(size(D, 1), 1);
for k = 1:size(D, 1)
    dR = abs(D(:, 1) - D(k, 1)); dv = abs(mod(D(:, 2) - D(k, 2) + vu, 2 * vu) - vu);
    up = D(:, 4) - D(k, 4);
    drop(k) = any(dR <= 2 * W.rangeRes & up >= gateDb(1)) || ...
              any(dv <= 1.01 * W.velRes & dR <= c * W.tau / 2 & up >= gateDb(2));
end
D = D(~drop, :);
end

function T = clutter_points(datasetDir, outDir, meta, W, G, c, zg, CL, sig2n, s0, mfw, wd, K)
% Ground clutter on the runway (asphalt) and on the grass: CNR simulated from patches at the
% points where Python computed it (scripts/export_clutter_points.py), one row per point.
T = readtable(fullfile(outDir, 'clutter_points.csv'), 'TextType', 'char');
fprintf('\nGround-clutter test points: %d (beam steered on each point, %d clutter draws)\n', height(T), K);
T.iq_cnr_db = NaN(height(T), 1); T.geo_err_m = NaN(height(T), 1);
rng(1, 'twister');
for fr = unique(T.frame).'
    gt = load(fullfile(datasetDir, 'ground_truth', sprintf('gt_%04d.mat', fr)));
    [o, Rws] = sensor_pose(gt.aircraft_pos(:), gt.aircraft_rpy(:), meta.RadarNear.T_body);
    v = gt.aircraft_vel(:);
    for k = find(T.frame == fr).'
        p = [T.x_m(k); T.y_m(k); T.z_m(k)]; rel = p - o; R = norm(rel); s = Rws.' * rel;
        az = atan2d(s(2), s(1)); el = asind(s(3) / R); vr = rel.' * (-v) / R;
        T.geo_err_m(k) = abs(R - T.range_m(k));
        T.iq_cnr_db(k) = cnr_check(W, G, c, o, Rws, v, zg, CL, R, vr, az, el, sig2n, s0, mfw, wd, K);
    end
end
T.diff_db = T.iq_cnr_db - T.python_cnr_db;
writetable(T, fullfile(outDir, 'matlab_pulsed_clutter_points.csv'));
fprintf('%-8s %4s %10s %8s %8s %8s %8s\n', 'surface', 'n', 'Py_CNR', 'median', 'mean', 'rms', 'within3');
for sf = {'asphalt', 'grass'}
    d = T.diff_db(strcmp(T.surface, sf{1}));
    fprintf('%-8s %4d %4.0f..%3.0f %+8.2f %+8.2f %8.2f %7.0f%%\n', sf{1}, numel(d), ...
        min(T.python_cnr_db(strcmp(T.surface, sf{1}))), max(T.python_cnr_db(strcmp(T.surface, sf{1}))), ...
        median(d), mean(d), sqrt(mean(d.^2)), 100 * mean(abs(d) <= 3));
end
fprintf('max geometry difference %.1e m. Wrote %s\n', max(T.geo_err_m), fullfile(outDir, 'matlab_pulsed_clutter_points.csv'));
end

function s = surf_name(asph)
if asph, s = 'asphalt'; else, s = 'grass'; end
end

function snrDb = measure_snr(Y, sig2, R, vr, W, c, wd)
% Peak of the slow-time DTFT on the matched-filter output around the expected cell, refined
% off-grid in Doppler (1/16 bin) and in range (parabola over samples); SNR = (P - N) / N.
n0 = round(2 * R / c * W.fs) + W.L;
rows = max(1, n0 - 3):min(size(Y, 1), n0 + 3);                 % +/-4.5 m
f = -2 * vr / W.lambda + (-2:1/16:2) * W.prf / W.N;
if nargin < 7, wd = ones(W.N, 1); end
E = wd .* exp(-1j * 2 * pi * (0:W.N - 1).' * f / W.prf);
Pm = abs(Y(rows, :) * E).^2;
[pk, i] = max(Pm(:)); [ri, col] = ind2sub(size(Pm), i);
if ri > 1 && ri < size(Pm, 1)
    a = 10 * log10(Pm(ri - 1:ri + 1, col));
    d = a(1) - 2 * a(2) + a(3);
    if d < 0, pk = 10^((a(2) - (a(3) - a(1))^2 / (8 * d)) / 10); end
end
nz = sum(wd.^2) * sig2;
snrDb = 10 * log10(max(pk - nz, 1e-12) / nz);
end

function iso = isolated(R, vr, snrDb, W, c, wT, bk)
% A scatterer is measurable when the predicted leakage of every other echo into its cell is at
% least 20 dB below it. Range: 0 dB within 3 cells (wider than the +/-4.5 m peak search), -25 dB (weighted pulse-compression sidelobes)
% out to one pulse length, nothing beyond. Doppler (unweighted): 0 dB within 2 bins, then the
% rectangular-window sidelobe envelope 1/(pi * bins).
n = numel(R); iso = true(1, n);
for k = 1:n
    o = [1:k - 1, k + 1:n];
    dR = abs(R(o) - R(k)); db = abs(vr(o) - vr(k)) / W.velRes;
    slr = -Inf(size(o)); slr(dR < c * W.tau / 2 + 3 * W.rangeRes) = -25; slr(dR < 3 * W.rangeRes) = 0;
    sld = 20 * log10(1 ./ (pi * max(db, 1 / pi))); sld(db < 2) = 0;
    bw = 20 * log10(wT(bk(k), o) ./ wT(sub2ind(size(wT), bk(o), o)));   % other echoes, seen in k's beam
    iso(k) = all(snrDb(o) + slr + sld + bw < snrDb(k) - 20);
end
end

function dets = cluster_peaks(pw, ri, di, rAx, vAx, noise, beam)
% connected CFAR cells -> one detection at the strongest cell of each cluster:
% [range, range rate, peak dB, row, column, beam]
dets = zeros(0, 6);
if isempty(ri), return; end
mask = false(size(pw)); mask(sub2ind(size(pw), ri, di)) = true;
cc = bwconncomp(mask, 8);
for k = 1:cc.NumObjects
    [p, j] = max(pw(cc.PixelIdxList{k}));
    [r, d] = ind2sub(size(pw), cc.PixelIdxList{k}(j));
    dets(end + 1, :) = [rAx(r), vAx(d), 10 * log10(p / noise), r, d, beam]; %#ok<AGROW>
end
dets = sortrows(dets, 1);
end

function eclipse_test(W, c, outDir, pref)
% Blind-zone self-test: one static target at ranges across the blind zone, 32 pulses, receiver
% blanked while transmitting. Measured SNR loss vs the Python model 20 log10(f), f = received
% fraction of the pulse. RCS scaled with R^4 so that only the eclipsing changes the SNR.
fprintf('\nEclipsing (blind zone) self-test: static target, receiver off while transmitting\n');
Rs = (2:2:2 * W.L) * c / (2 * W.fs);                       % 0.1 .. 2 pulse lengths
Rref = 2 * W.L * c / (2 * W.fs) + 30;
Wt = W; Wt.N = 32;
wav = make_waveform(Wt); mf = getMatchedFilter(wav);
meas = zeros(size(Rs)); pyDb = zeros(size(Rs));
for k = 0:numel(Rs)
    if k == 0, R = Rref; else, R = Rs(k); end
    rcs = 1e2 * (R / 30)^4;
    X = simulate_cpi(Wt, wav, c, [0; 0; 500], [0; 0; 0], [R; 0; 500], [0; 0; 0], rcs, 0, ...
        sqrt(Wt.Gt) * [1; 0], sqrt(Wt.Gr) * [1; 0] / sqrt(Wt.Lsys), 0);
    Y = filter(mf, 1, X);
    sig2 = mean(abs(Y(end - 2000:end - Wt.L, :)).^2, 'all');
    s = measure_snr(Y, sig2, R, 0, Wt, c);
    if k == 0, ref = s; continue; end
    meas(k) = s - ref;
    t0 = 2 * R / c; f = min(max((min(t0 + W.tau, 1 / W.prf) - max(t0, W.tau)) / W.tau, 0), 1);
    pyDb(k) = 20 * log10(max(f, 1e-6));
end
fprintf('%8s %10s %12s %12s %8s\n', 'R_m', 'R/blind', 'IQ_loss_dB', 'Python_dB', 'diff');
for k = 1:numel(Rs)
    fprintf('%8.2f %10.2f %12.2f %12.2f %8.2f\n', Rs(k), Rs(k) / (c * W.tau / 2), meas(k), pyDb(k), meas(k) - pyDb(k));
end
v = pyDb > -40;
fprintf('max |IQ - Python| where the loss is < 40 dB: %.2f dB (reference: same target at %.0f m, unblanked)\n', ...
    max(abs(meas(v) - pyDb(v))), Rref);
writetable(table(Rs(:), meas(:), pyDb(:), 'VariableNames', {'range_m', 'iq_loss_db', 'python_loss_db'}), ...
    fullfile(outDir, [pref '_eclipsing.csv']));
end

function motion_test(W, c, mf, mfw, wd, Lproc, outDir)
% One target straight ahead, no ground bounce, closing at 0 / 35 / 70 m/s: SNR measured
% (a) unweighted and (b) with the map's windows (processing loss removed), against the radar
% equation and the Python motion loss 1/sqrt(1 + Dr^2 + Dv^2) (unweighted processing).
fprintf('\nMotion / window self-test: single target at 800 m, free space\n');
fprintf('%8s %10s %12s %14s %12s %12s\n', 'vr_mps', 'eq_dB', 'IQ_unwtd', 'IQ_windowed', 'Py_ml_dB', 'eq+Py_ml');
wav = make_waveform(W); R0 = 800; rcs = 10; rows = zeros(0, 6);
kT0 = physconst('Boltzmann') * 290;
for v = [0 -35 -70]
    X = simulate_cpi(W, wav, c, [0; 0; 500], [0; 0; 0], [R0; 0; 500], [v; 0; 0], rcs, 0, ...
        sqrt(W.Gt) * [1; 0], sqrt(W.Gr) * [1; 0] / sqrt(W.Lsys), 0);
    eq = 10 * log10(W.Ppk * W.tau * W.N * W.Gt * W.Gr * W.lambda^2 * rcs / ((4 * pi)^3 * kT0 * 10^(W.NF / 10) * W.Lsys * R0^4));
    Y = filter(mf, 1, X); s2 = mean(abs(Y(end - 2000:end - W.L, :)).^2, 'all');
    a = measure_snr(Y, s2, R0, v, W, c);
    Y = filter(mfw, 1, X); s2 = mean(abs(Y(end - 2000:end - W.L, :)).^2, 'all');
    b = measure_snr(Y, s2, R0, v, W, c, wd) - 10 * log10(Lproc);
    ml = -5 * log10(1 + (abs(v) * W.N / W.prf / W.rangeRes)^2);
    rows(end + 1, :) = [v, eq, a, b, ml, eq + ml]; %#ok<AGROW>
    fprintf('%8.0f %10.2f %12.2f %14.2f %12.2f %12.2f\n', rows(end, :));
end
writetable(array2table(rows, 'VariableNames', {'vr_mps', 'radar_eq_db', 'iq_unweighted_db', 'iq_windowed_db', ...
    'python_motion_loss_db', 'eq_plus_python_ml_db'}), fullfile(outDir, 'matlab_pulsed_motion_test.csv'));
end

function plot_maps(results, outDir, pref, vu)
if isempty(results), return; end
nf = numel(results); nc = min(4, nf); nr = ceil(nf / nc);
fig = figure('Visible', 'off', 'Position', [0 0 420 * nc 330 * nr], 'Color', 'w');
for k = 1:nf
    r = results(k);
    subplot(nr, nc, k);
    imagesc(r.vel_axis, r.range_axis, max(r.rd_db, 0)); set(gca, 'YDir', 'normal'); caxis([0 60]); hold on;
    plot(r.truth(:, 2), r.truth(:, 1), 'wo', 'MarkerSize', 6, 'LineWidth', 0.8);
    if ~isempty(r.dets), plot(r.dets(:, 2), r.dets(:, 1), 'r+', 'MarkerSize', 7, 'LineWidth', 1.2); end
    xlim([max(-100, -vu) min(20, vu)]); title(sprintf('frame %d', r.frame)); xlabel('range rate [m/s]'); ylabel('range [m]');
end
colormap(parula); cb = colorbar; cb.Label.String = 'dB over noise';
sgtitle('Pulse-Doppler range-Doppler maps (IQ, matched filter + FFT). o = scatterer truth, + = CFAR');
saveas(fig, fullfile(outDir, [pref '_rd.png'])); close(fig);
end

function names = object_names(summ)
names = containers.Map('KeyType', 'double', 'ValueType', 'char');
t = summ.targets; if ~iscell(t), t = num2cell(t); end
for k = 1:numel(t), names(t{k}.id) = t{k}.name; end
if isfield(summ, 'radar_scenery_ids')
    f = fieldnames(summ.radar_scenery_ids);
    for k = 1:numel(f), names(str2double(erase(f{k}, 'x'))) = summ.radar_scenery_ids.(f{k}); end
end
end

function s = obj_name(names, id)
if isKey(names, id), s = names(id); else, s = sprintf('object %d', id); end
end

function s = yesno(b)
if b, s = 'yes'; else, s = 'no'; end
end

function s = shorten(s, n)
if numel(s) > n, s = [s(1:n - 1) '~']; end
end

function d = el_beam_off(el, G)
% offset from the nearest elevation beam. Beams sit every rxBw/2 (as the Python straddle model),
% but only as far as the field of view reaches: ground far below the FOV (the altitude line) is
% received through the edge of the lowest beam, not through a beam that does not exist.
step = G.rxBw(2) / 2; lim = step * ceil(G.elFov / step);
d = el - min(max(step * round(el / step), -lim), lim);
end

function [o, Rws] = sensor_pose(p, rpy, T)
Rx = [1 0 0; 0 cos(rpy(1)) -sin(rpy(1)); 0 sin(rpy(1)) cos(rpy(1))];
Ry = [cos(rpy(2)) 0 sin(rpy(2)); 0 1 0; -sin(rpy(2)) 0 cos(rpy(2))];
Rz = [cos(rpy(3)) -sin(rpy(3)) 0; sin(rpy(3)) cos(rpy(3)) 0; 0 0 1];
Rwb = Rz * Ry * Rx;
o = p + Rwb * T(1:3, 4);
Rws = Rwb * T(1:3, 1:3);
end
