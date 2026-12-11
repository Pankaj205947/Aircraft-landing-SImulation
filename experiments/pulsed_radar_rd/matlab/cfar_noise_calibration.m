% CFAR_NOISE_CALIBRATION  False-alarm rate of the pulsed_radar_rd CFAR on noise-only maps.
% Same waveform, windows and OS-CFAR settings as pulsed_radar_rd (Near mode). Prints the measured
% false alarms per tested cell for several design Pfa values; pulsed_radar_rd uses the design Pfa
% that gives the dataset's Pfa (1e-8): about 1e-8 / 50 ('CfarPfaScale'). Takes a few minutes.
% noise-only maps through the same processing; CFAR false alarms per tested cell vs design Pfa
fs = 100e6; prf = 20e3; N = 1600; Nr = 1402; c = physconst('LightSpeed');
wav = phased.LinearFMWaveform('SampleRate', fs, 'PulseWidth', 0.2e-6, 'PRF', prf, 'SweepBandwidth', 50e6, ...
    'SweepDirection', 'Up', 'SweepInterval', 'Symmetric', 'NumPulses', 1, 'OutputFormat', 'Pulses');
mf = getMatchedFilter(wav); mfw = mf .* taylorwin(numel(mf), 4, -30);
rdr = phased.RangeDopplerResponse('RangeMethod', 'Matched filter', 'PropagationSpeed', c, 'SampleRate', fs, ...
    'OperatingFrequency', 9e9, 'PRFSource', 'Property', 'PRF', prf, 'DopplerOutput', 'Speed', ...
    'DopplerWindow', 'Taylor', 'DopplerSidelobeAttenuation', 60);
GB = [2 1]; TB = [12 1]; nT = (2*(GB(1)+TB(1))+1)*(2*(GB(2)+TB(2))+1) - (2*GB(1)+1)*(2*GB(2)+1);
pf = [1e-8 1e-9 1e-10 1e-11]; hits = zeros(size(pf)); ncell = 0; rng(7);
for it = 1:30
    X = complex(randn(Nr, N), randn(Nr, N)); X(1:20, :) = 0;
    resp = rdr(X, mfw); pw = abs(resp(40:end-20, :)).^2; pw = pw / mean(pw, 'all');
    [ri, di] = find(pw > 10); ok = ri > 14 & ri <= size(pw,1)-14 & di > 2 & di <= N-2; ri = ri(ok); di = di(ok);
    ncell = ncell + (size(pw,1)-28) * (N-4);
    for k = 1:numel(pf)
        cf = phased.CFARDetector2D('GuardBandSize', GB, 'TrainingBandSize', TB, 'ProbabilityFalseAlarm', pf(k), 'Method', 'OS', 'Rank', round(0.75*nT));
        hits(k) = hits(k) + sum(cf(pw, [ri di].'));
    end
end
for k = 1:numel(pf), fprintf('design Pfa %.0e -> measured %.2e (%d hits in %.2e cells)\n', pf(k), hits(k)/ncell, hits(k), ncell); end
