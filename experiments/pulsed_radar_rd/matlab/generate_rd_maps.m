function generate_rd_maps(mode, worker, nWorkers, frames, datasetDir)
%GENERATE_RD_MAPS Signal-level range-Doppler maps (pulsed_radar_rd) for every dataset frame.
%
%   generate_rd_maps('near')            % all frames, one MATLAB session
%   generate_rd_maps('near', 2, 4)      % worker 2 of 4 (run 4 sessions in parallel, see
%                                       % ../scripts/generate_rd_maps.sh)
%
% Frames are processed in chunks of 10 consecutive frames; worker k takes chunks k, k + nWorkers, ...
% Frames whose map already exists are skipped, so an interrupted run can simply be restarted.
% Logs and per-chunk CSVs (object comparison against the Python detections) go to
% <dataset>/radar_<mode>_rd/logs/frames_AAAA_BBBB/; the 8-frame validation in ../results is
% not touched. The clutter-strength check and the blind-zone self-test are off here (they are
% part of the validation run, pulsed_radar_rd() / pulsed_radar_rd([], [], 'Mode', 'far')).
here = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(mode), mode = 'near'; end
if nargin < 2 || isempty(worker), worker = 1; end
if nargin < 3 || isempty(nWorkers), nWorkers = 1; end
if nargin < 5 || isempty(datasetDir), datasetDir = fullfile(here, '..', '..', '..', 'dataset'); end
if nargin < 4 || isempty(frames)
    f = dir(fullfile(datasetDir, 'ground_truth', 'gt_*.mat'));
    frames = sort(cellfun(@(s) sscanf(s, 'gt_%d.mat'), {f.name}));
end
mapDir = fullfile(datasetDir, ['radar_' mode '_rd']);
chunks = {};
for k = 1:10:numel(frames), chunks{end + 1} = frames(k:min(k + 9, numel(frames))); end %#ok<AGROW>
mine = worker:nWorkers:numel(chunks);
fprintf('%s maps: %d frames, %d chunks, worker %d of %d -> %d chunks\n', mode, numel(frames), ...
    numel(chunks), worker, nWorkers, numel(mine));
for j = mine
    fr = chunks{j};
    done = arrayfun(@(x) isfile(fullfile(mapDir, sprintf('radar_%s_rd_%04d.mat', mode, x))), fr);
    todo = fr(~done);
    if isempty(todo), continue; end
    logDir = fullfile(mapDir, 'logs', sprintf('frames_%04d_%04d', fr(1), fr(end)));
    if ~isfolder(logDir), mkdir(logDir); end
    t0 = tic;
    try
        pulsed_radar_rd(datasetDir, todo, 'Mode', mode, 'OutDir', logDir, 'EclipseTest', false, 'CnrChecks', 0);
        fprintf('[%s] worker %d: frames %d-%d done in %.0f s\n', datestr(now, 'HH:MM:SS'), worker, todo(1), todo(end), toc(t0));
    catch err
        fprintf(2, '[%s] worker %d: frames %d-%d FAILED: %s\n', datestr(now, 'HH:MM:SS'), worker, todo(1), todo(end), err.message);
    end
    close all force
end
end
