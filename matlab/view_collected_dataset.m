%% VIEW_COLLECTED_DATASET.M
% Interactive Multi-Modal Dataset Inspection Dashboard (2 Radars: Near & Far)
% Visualizes all synchronized sensors simultaneously:
%   1. Top-Left: Forward HD Camera (1080p Runway Vision + Cockpit HUD + LiDAR Projection)
%   2. Top-Center: 3D Forward GPU LiDAR Point Cloud (32 Channels, 250m, Adaptive Z-Scale)
%   3. Top-Right: Radar 2D Range-Doppler Matrix & CA-CFAR Detections
%   4. Bottom-Left: Near-Mode Radar (1852m / 1 Nm Approach Surveillance, +/-60 deg)
%   5. Bottom-Right: Far-Mode Radar (37.04 km / 20 Nm En-Route Surveillance, +/-4 deg Table 3)
%
% Usage:
%   >> cd <repo>/matlab
%   >> view_collected_dataset                       % reads ../dataset
%   >> view_collected_dataset('../dataset/seq01')   % any generated sequence folder

function view_collected_dataset(datasetDir)
    clc;
    close all force;
    fprintf('========================================================================\n');
    fprintf('  MULTI-MODAL AIRCRAFT SENSOR DATASET DASHBOARD                         \n');
    fprintf('  Camera 1080p | LiDAR 250m | Near Radar 1.8km | Far Radar 37km         \n');
    fprintf('========================================================================\n\n');

    if nargin < 1 || isempty(datasetDir)
        datasetDir = fullfile(fileparts(mfilename('fullpath')), '..', 'dataset');
    end
    if ~exist(datasetDir, 'dir')
        error('[ERROR] Dataset directory not found at: %s', datasetDir);
    end

    % Load Calibration Metadata
    metaPath = fullfile(datasetDir, 'calibration_metadata.mat');
    if exist(metaPath, 'file')
        meta = load(metaPath);
        K = meta.Camera.K;
        T_cam = meta.Camera.T_body;
        T_lidar = meta.LiDAR.T_body;
        fprintf('[INFO] Loaded sensor calibrations successfully.\n');
    else
        K = [1371.0, 0, 960.0; 0, 1371.0, 540.0; 0, 0, 1];
        T_cam = eye(4);   T_cam(1:3,4) = [12.4; 0; 0.4];
        T_lidar = eye(4); T_lidar(1:3,4) = [12.2; 0; 0];
    end

    camDir   = fullfile(datasetDir, 'camera');
    lidarDir = fullfile(datasetDir, 'lidar');
    nearDir  = fullfile(datasetDir, 'radar_near');
    farDir   = fullfile(datasetDir, 'radar_far');
    gtDir    = fullfile(datasetDir, 'ground_truth');

    frameFiles = dir(fullfile(camDir, 'frame_*.png'));
    numFrames  = numel(frameFiles);
    if numFrames == 0
        error('[ERROR] No camera frames found in %s', camDir);
    end
    fprintf('[INFO] Found %d synchronized multi-modal frames.\n', numFrames);

    %% Setup Modern 5-Panel Dark-Mode Dashboard (Top: 3 Panels, Bottom: 2 Radars)
    hFig = figure('Name', 'Multi-Modal Autonomous Aircraft Landing Dataset Dashboard', ...
                  'Color', [0.08, 0.09, 0.11], ...
                  'Position', [50, 40, 1680, 890], ...
                  'NumberTitle', 'off');

    % 1. Top-Left: Camera View
    axCam = subplot('Position', [0.04, 0.54, 0.28, 0.40], 'Parent', hFig);
    set(axCam, 'Color', [0.04, 0.04, 0.05], 'XColor', 'none', 'YColor', 'none');
    title(axCam, 'Airfield HD Camera (1080p Gazebo Chase Simulation)', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 10.5, 'FontWeight', 'bold');

    % 2. Top-Center: 3D LiDAR Point Cloud (Adaptive Z-Scale, 250m Range)
    axLidar = subplot('Position', [0.36, 0.54, 0.28, 0.40], 'Parent', hFig);
    set(axLidar, 'Color', [0.04, 0.04, 0.05], 'XColor', [0.7, 0.7, 0.7], ...
                 'YColor', [0.7, 0.7, 0.7], 'ZColor', [0.7, 0.7, 0.7]);
    grid(axLidar, 'on'); hold(axLidar, 'on');
    view(axLidar, -35, 25);
    xlabel(axLidar, 'X (Forward [m])', 'FontWeight', 'bold', 'FontSize', 8);
    ylabel(axLidar, 'Y (Cross [m])', 'FontWeight', 'bold', 'FontSize', 8);
    zlabel(axLidar, 'Z (Rel [m])', 'FontWeight', 'bold', 'FontSize', 8);
    title(axLidar, '3D Forward GPU LiDAR (32 Layers, 250m Range)', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 10.5, 'FontWeight', 'bold');

    % 3. Top-Right: Radar Range-Doppler Matrix & CA-CFAR Peaks
    axRD = subplot('Position', [0.68, 0.54, 0.28, 0.40], 'Parent', hFig);
    set(axRD, 'Color', [0.04, 0.04, 0.05], 'XColor', [0.7, 0.7, 0.7], ...
              'YColor', [0.7, 0.7, 0.7]);
    grid(axRD, 'on'); hold(axRD, 'on');
    xlabel(axRD, 'Range Bins [0 - 1852m]', 'FontWeight', 'bold', 'FontSize', 8);
    ylabel(axRD, 'Doppler Vr [-50 to +50 m/s]', 'FontWeight', 'bold', 'FontSize', 8);
    title(axRD, 'Radar Range-Doppler Matrix & CA-CFAR Peaks', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 10.5, 'FontWeight', 'bold');

    % 4. Bottom-Left: Near-Mode Radar (1852m / 1 Nm Approach - Table 3)
    axRadarNear = subplot('Position', [0.06, 0.09, 0.42, 0.38], 'Parent', hFig);
    set(axRadarNear, 'Color', [0.04, 0.04, 0.05], 'XColor', [0.7, 0.7, 0.7], ...
                     'YColor', [0.7, 0.7, 0.7]);
    grid(axRadarNear, 'on'); hold(axRadarNear, 'on');
    xlabel(axRadarNear, 'Azimuth Angle [\circ (\pm60\circ Wide Sector)]', 'FontWeight', 'bold', 'FontSize', 8.5);
    ylabel(axRadarNear, 'Slant Range [m (0 - 1852m / 1 Nm)]', 'FontWeight', 'bold', 'FontSize', 8.5);
    title(axRadarNear, 'Near-Mode X-Band Radar (1 Nm / 1852m Approach Surveillance - Table 3)', ...
          'Color', [1.0, 0.85, 0.2], 'FontSize', 11, 'FontWeight', 'bold');
    xlim(axRadarNear, [-60, 60]);
    ylim(axRadarNear, [0, 1852]);

    % 5. Bottom-Right: Far-Mode Radar (37.04 km / 20 Nm Pencil Beam - Table 3)
    axRadarFar = subplot('Position', [0.54, 0.09, 0.42, 0.38], 'Parent', hFig);
    set(axRadarFar, 'Color', [0.04, 0.04, 0.05], 'XColor', [0.7, 0.7, 0.7], ...
                    'YColor', [0.7, 0.7, 0.7]);
    grid(axRadarFar, 'on'); hold(axRadarFar, 'on');
    xlabel(axRadarFar, 'Azimuth Angle [\circ (\pm4\circ Narrow Pencil Beam)]', 'FontWeight', 'bold', 'FontSize', 8.5);
    ylabel(axRadarFar, 'Slant Range [km (0 - 37.04 km / 20 Nm)]', 'FontWeight', 'bold', 'FontSize', 8.5);
    title(axRadarFar, 'Far-Mode X-Band Radar (20 Nm / 37.04 km En-Route Surveillance - Table 3)', ...
          'Color', [0.2, 0.9, 1.0], 'FontSize', 11, 'FontWeight', 'bold');
    xlim(axRadarFar, [-4, 4]);
    ylim(axRadarFar, [0, 37.04]);

    %% Interactive Controls (Bottom Bar)
    uicontrol('Style', 'text', 'String', 'Frame:', ...
              'Position', [30, 12, 50, 20], 'BackgroundColor', [0.08, 0.09, 0.11], ...
              'ForegroundColor', [0.9, 0.9, 0.9], 'FontWeight', 'bold');

    hSlider = uicontrol('Style', 'slider', 'Min', 1, 'Max', numFrames, 'Value', 1, ...
                        'SliderStep', [1/numFrames, 10/numFrames], ...
                        'Position', [85, 12, 550, 20], ...
                        'Callback', @sliderCallback);

    hFrameText = uicontrol('Style', 'text', 'String', sprintf('1 / %d', numFrames), ...
                           'Position', [645, 12, 90, 20], ...
                           'BackgroundColor', [0.08, 0.09, 0.11], ...
                           'ForegroundColor', [1.0, 0.8, 0.2], 'FontWeight', 'bold');

    hPlayBtn = uicontrol('Style', 'pushbutton', 'String', 'Play Animation', ...
                         'Position', [745, 10, 120, 26], ...
                         'BackgroundColor', [0.2, 0.5, 0.3], 'ForegroundColor', [1, 1, 1], ...
                         'FontWeight', 'bold', 'Callback', @playCallback);

    showLidarOnCam = false;
    hToggleLidarCamBtn = uicontrol('Style', 'pushbutton', 'String', 'LiDAR on Camera: OFF', ...
                                   'Position', [880, 10, 180, 26], ...
                                   'BackgroundColor', [0.35, 0.35, 0.35], 'ForegroundColor', [1, 1, 1], ...
                                   'FontWeight', 'bold', 'Callback', @toggleLidarCamCallback);

    isPlaying = false;

    % Initial Render of Frame 1
    renderFrame(1);

    %% Callback: Slider Interaction
    function sliderCallback(src, ~)
        val = round(get(src, 'Value'));
        renderFrame(val);
    end

    %% Callback: Play / Pause Loop
    function playCallback(src, ~)
        isPlaying = ~isPlaying;
        if isPlaying
            set(src, 'String', 'Pause', 'BackgroundColor', [0.7, 0.2, 0.2]);
            curr = round(get(hSlider, 'Value'));
            while isPlaying && isvalid(hFig) && curr <= numFrames
                renderFrame(curr);
                curr = curr + 1;
                if curr > numFrames, curr = 1; end
                set(hSlider, 'Value', curr);
                pause(0.04);
            end
            isPlaying = false;
            if isvalid(hFig)
                set(src, 'String', 'Play Animation', 'BackgroundColor', [0.2, 0.5, 0.3]);
            end
        else
            set(src, 'String', 'Play Animation', 'BackgroundColor', [0.2, 0.5, 0.3]);
        end
    end

    %% Callback: Toggle LiDAR Points on Camera
    function toggleLidarCamCallback(src, ~)
        showLidarOnCam = ~showLidarOnCam;
        if showLidarOnCam
            set(src, 'String', 'LiDAR on Camera: ON', 'BackgroundColor', [0.55, 0.35, 0.15]);
        else
            set(src, 'String', 'LiDAR on Camera: OFF', 'BackgroundColor', [0.35, 0.35, 0.35]);
        end
        curr = round(get(hSlider, 'Value'));
        renderFrame(curr);
    end

    %% Render Single Synchronized Frame
    function renderFrame(idx)
        if ~isvalid(hFig), return; end
        set(hFrameText, 'String', sprintf('%d / %d', idx, numFrames));

        % 1. Load Camera Frame
        camFile = fullfile(camDir, sprintf('frame_%04d.png', idx));
        if exist(camFile, 'file')
            imgRGB = imread(camFile);
        else
            imgRGB = zeros(1080, 1920, 3, 'uint8');
        end

        % 2. Load 3D LiDAR Point Cloud
        pts = [];
        lidarFile = fullfile(lidarDir, sprintf('lidar_%04d.mat', idx));
        if exist(lidarFile, 'file')
            ld = load(lidarFile);
            if isfield(ld, 'points')
                pts = ld.points;
            end
        end

        % 3. Project LiDAR Points onto Camera Image (real extrinsics from calibration_metadata)
        %    Both sensors share the same mounting rotation, so LiDAR -> camera is a pure
        %    translation by (lidar origin - camera origin) expressed in the sensor frame.
        if showLidarOnCam && ~isempty(pts)
            stepPt = max(1, floor(size(pts, 1) / 2000));
            ptsSub = double(pts(1:stepPt:end, :));

            fx = K(1,1); fy = K(2,2); cx = K(1,3); cy = K(2,3);
            dOff = T_cam(1:3,1:3)' * (T_lidar(1:3,4) - T_cam(1:3,4));
            xc = ptsSub(:, 1) + dOff(1);
            yc = ptsSub(:, 2) + dOff(2);
            zc = ptsSub(:, 3) + dOff(3);

            val = xc > 1.0;
            u = round(cx - (yc(val) ./ xc(val)) * fx);
            v = round(cy - (zc(val) ./ xc(val)) * fy);

            inImg = (u >= 1) & (u <= 1920) & (v >= 1) & (v <= 1080);
            u_ok = u(inImg);
            v_ok = v(inImg);

            for p_i = 1:numel(u_ok)
                r_box = max(1, min(1080, v_ok(p_i) + (-1:1)));
                c_box = max(1, min(1920, u_ok(p_i) + (-1:1)));
                imgRGB(r_box, c_box, 1) = 0;
                imgRGB(r_box, c_box, 2) = 255;
                imgRGB(r_box, c_box, 3) = 255;
            end
        end
        imshow(imgRGB, 'Parent', axCam);

        % 4. Render 3D LiDAR Point Cloud in axLidar (Adaptive Z-Scale)
        cla(axLidar);
        if ~isempty(pts)
            scatter3(axLidar, pts(:,1), pts(:,2), pts(:,3), 7, pts(:,4), 'filled');
            colormap(axLidar, 'autumn');
            caxis(axLidar, [0.0, 0.3]);   % calibrated reflectivity x cos(incidence); paint ~0.1-0.75

            % Sensor origin (aircraft nose)
            plot3(axLidar, 0, 0, 0, 'y^', 'MarkerSize', 8, 'LineWidth', 2, 'MarkerFaceColor', 'y');

            % 250m range boundary arc
            arcTheta = linspace(-deg2rad(60), deg2rad(60), 30);
            plot3(axLidar, 250 * cos(arcTheta), 250 * sin(arcTheta), zeros(size(arcTheta)) + min(pts(:,3)), ...
                  'c--', 'LineWidth', 1.2);

            minZ = min(pts(:,3));
            maxZ = max(pts(:,3));
            xlim(axLidar, [-5, 260]);
            ylim(axLidar, [-45, 45]);
            zlim(axLidar, [minZ - 6, max(maxZ + 6, minZ + 15)]);
            title(axLidar, sprintf('LiDAR (%d pts, Max: 250m, Z: [%.0f to %.0fm])', ...
                  size(pts,1), minZ, maxZ), 'Color', [0.95, 0.95, 0.95], 'FontSize', 10, 'FontWeight', 'bold');
        else
            xlim(axLidar, [-5, 260]);
            ylim(axLidar, [-45, 45]);
            zlim(axLidar, [-60, 20]);
            title(axLidar, '3D LiDAR (0 points in view)', 'Color', [0.95, 0.95, 0.95], 'FontSize', 10);
        end

        % 5. Render Range-Doppler Matrix
        cla(axRD);
        nearFile = fullfile(nearDir, sprintf('radar_near_%04d.mat', idx));
        if exist(nearFile, 'file')
            rn = load(nearFile);
            if isfield(rn, 'range_doppler_map')
                % linear power relative to thermal noise -> dB; axes saved with the map
                rd_db = 10 * log10(max(double(rn.range_doppler_map), 1e-3));
                if isfield(rn, 'rd_range_axis_m')
                    rAx = rn.rd_range_axis_m; vAx = rn.rd_velocity_axis_mps;
                else
                    rAx = linspace(0, 1852, size(rd_db,2)); vAx = linspace(-100, 100, size(rd_db,1));
                end
                imagesc(axRD, rAx, vAx, rd_db);
                set(axRD, 'YDir', 'normal');
                colormap(axRD, 'jet');
                caxis(axRD, [0, 60]);
                ylabel(axRD, 'Doppler [m/s]'); xlabel(axRD, 'Range [m]');
                title(axRD, 'Radar Range-Doppler (1852m Approach Scope)', ...
                      'Color', [0.95, 0.95, 0.95], 'FontSize', 10, 'FontWeight', 'bold');
            end
        end

        % 6. Render Bottom-Left: Near-Mode Radar (1852m / 1 Nm Approach - Table 3)
        cla(axRadarNear);
        if exist(nearFile, 'file') && isfield(rn, 'detections') && ~isempty(rn.detections)
            dets = rn.detections;
            scatter(axRadarNear, dets(:,3), dets(:,2), 100, dets(:,5), 'filled', ...
                    'MarkerEdgeColor', [1, 0.8, 0.1], 'LineWidth', 1.6);
            caxis(axRadarNear, [-75, 15]);
            cb1 = colorbar(axRadarNear, 'Color', [0.8, 0.8, 0.8]);
            ylabel(cb1, 'Doppler Vr [m/s]', 'Color', [0.9, 0.9, 0.9]);
            for d = 1:size(dets, 1)
                text(axRadarNear, dets(d,3)+1.8, dets(d,2) + 40, ...
                     sprintf('T%d: %.0fm, Vr=%.1fm/s', dets(d,1), dets(d,2), dets(d,5)), ...
                     'Color', [1, 0.9, 0.2], 'FontSize', 8, 'FontWeight', 'bold');
            end
        end
        for r_val = [463, 926, 1389, 1852]
            arc_th = linspace(-60, 60, 40);
            plot(axRadarNear, arc_th, repmat(r_val, size(arc_th)), ':', 'Color', [0.35, 0.35, 0.35]);
            text(axRadarNear, -58, r_val, sprintf('%dm (%.2fNm)', r_val, r_val/1852), 'Color', [0.5, 0.5, 0.5], 'FontSize', 7);
        end
        xlim(axRadarNear, [-60, 60]);
        ylim(axRadarNear, [0, 1852]);

        % 7. Render Bottom-Right: Far-Mode Radar (37.04 km / 20 Nm Scope - Table 3)
        cla(axRadarFar);
        farFile = fullfile(farDir, sprintf('radar_far_%04d.mat', idx));
        if exist(farFile, 'file')
            rf = load(farFile);
            if isfield(rf, 'detections') && ~isempty(rf.detections)
                detsFar = rf.detections;
                r_km = detsFar(:, 2) / 1000.0;
                scatter(axRadarFar, detsFar(:,3), r_km, 110, detsFar(:,5), 'filled', ...
                        'MarkerEdgeColor', [0.2, 0.9, 1.0], 'LineWidth', 1.8);
                caxis(axRadarFar, [-35, 35]);   % far mode range-rate is aliased to +/-33 m/s
                cb2 = colorbar(axRadarFar, 'Color', [0.8, 0.8, 0.8]);
                ylabel(cb2, 'Doppler Vr [m/s]', 'Color', [0.9, 0.9, 0.9]);
                for d = 1:size(detsFar, 1)
                    text(axRadarFar, detsFar(d,3)+0.15, r_km(d) + 0.9, ...
                         sprintf('T%d: %.1f km (%.1f Nm)', detsFar(d,1), r_km(d), r_km(d)/1.852), ...
                         'Color', [0.3, 0.9, 1.0], 'FontSize', 8, 'FontWeight', 'bold');
                end
            end
        end
        for r_nm = [5, 10, 15, 20]
            r_km_val = r_nm * 1.852;
            arc_th = linspace(-4, 4, 30);
            plot(axRadarFar, arc_th, repmat(r_km_val, size(arc_th)), ':', 'Color', [0.3, 0.5, 0.7]);
            text(axRadarFar, -3.8, r_km_val + 0.3, sprintf('%.1f km (%d Nm)', r_km_val, r_nm), ...
                 'Color', [0.4, 0.7, 0.9], 'FontSize', 7.5);
        end
        xlim(axRadarFar, [-4, 4]);
        ylim(axRadarFar, [0, 37.04]);

        % 8. Ground Truth Telemetry Header
        gtFile = fullfile(gtDir, sprintf('gt_%04d.mat', idx));
        if exist(gtFile, 'file')
            gt = load(gtFile);
            pos = gt.aircraft_pos;
            vel = gt.aircraft_vel;
            title(axCam, sprintf('HD Camera (1080p) | Alt: %.1fm (%.0fft) | Dist: %.1fm | Speed: %.1fm/s [%s]', ...
                  pos(3), pos(3)*3.28084, pos(1), vel(1), gt.phase), ...
                  'Color', [0.95, 0.95, 0.95], 'FontSize', 9.5, 'FontWeight', 'bold');
        end

        drawnow limitrate;
    end
end
