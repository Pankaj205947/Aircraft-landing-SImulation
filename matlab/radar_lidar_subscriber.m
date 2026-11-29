%% RADAR_LIDAR_SUBSCRIBER.M
% Multi-Modal Sensor Fusion Subscriber & Co-Simulation Dashboard
% Modalities:
%   1. Forward 3D GPU LiDAR (/aircraft/lidar/points)
%   2. Forward High-Definition Camera (/aircraft/camera/image_raw)
%   3. RTX X-Band Pulse Radar (/aircraft/radar/points or tracks)
%
% Specs conform to Table 3: RTX Radar Sensor Configuration Parameters:
%   - Center Frequency: 9 GHz (X-Band)
%   - Near Mode: 1 Nm (1852m), +/-60 deg Azimuth, +/-15 deg Elevation
%   - Far Mode:  20 Nm (37.04 km), +/-4 deg Azimuth, +/-7 deg Elevation
%
% Compatible with MATLAB R2020a+ (ROS Toolbox / Automated Driving)

function radar_lidar_subscriber()
    clc;
    fprintf('========================================================\n');
    fprintf('  AIRCRAFT MULTI-MODAL HIL CO-SIMULATION SUBSCRIBER     \n');
    fprintf('  Modalities: 3D LiDAR | RGB Camera | Pulse Radar       \n');
    fprintf('========================================================\n\n');

    % Load Radar Table 3 Configuration Parameters
    radarCfg = radar_config_params();

    %% 1. Initialize ROS 2 Node & Subscribers
    useLiveROS2 = false;
    nodeName = sprintf('matlab_fusion_node_%d', randi(9999));
    
    try
        fprintf('[INFO] Initializing ROS 2 Node: %s ...\n', nodeName);
        fusionNode = ros2node(nodeName);
        
        % Subscribers
        fprintf('[INFO] Subscribing to /aircraft/lidar/points ...\n');
        subLidar  = ros2subscriber(fusionNode, '/aircraft/lidar/points', 'sensor_msgs/PointCloud2');
        
        fprintf('[INFO] Subscribing to /aircraft/camera/image_raw ...\n');
        subCam    = ros2subscriber(fusionNode, '/aircraft/camera/image_raw', 'sensor_msgs/Image');
        
        fprintf('[INFO] Subscribing to /aircraft/radar/points ...\n');
        subRadar  = ros2subscriber(fusionNode, '/aircraft/radar/points', 'sensor_msgs/PointCloud2');
        
        useLiveROS2 = true;
        fprintf('[SUCCESS] Connected to live ROS 2 / Gazebo Bridge!\n\n');
    catch ME
        fprintf('[WARN] Live ROS 2 network not detected: %s\n', ME.message);
        fprintf('[INFO] Falling back to HIL Synthetic Simulation Stream...\n\n');
        useLiveROS2 = false;
    end

    %% 2. Setup Real-time Multi-Modal Visualization Dashboard
    hFig = figure('Name', 'Multi-Modal Aircraft Landing Co-Simulation', ...
                  'Color', [0.08, 0.09, 0.11], ...
                  'Position', [100, 100, 1400, 750], ...
                  'NumberTitle', 'off');

    % Subplot 1: 3D Multi-Modal Point Cloud & Radar Overlays
    ax3D = subplot(2, 2, [1, 3], 'Parent', hFig);
    set(ax3D, 'Color', [0.05, 0.05, 0.07], 'XColor', [0.7, 0.7, 0.7], ...
              'YColor', [0.7, 0.7, 0.7], 'ZColor', [0.7, 0.7, 0.7]);
    grid(ax3D, 'on'); hold(ax3D, 'on'); axis(ax3D, 'equal');
    view(ax3D, -35, 22);
    xlabel(ax3D, 'X (Forward Distance [m])', 'FontWeight', 'bold');
    ylabel(ax3D, 'Y (Cross-track [m])', 'FontWeight', 'bold');
    zlabel(ax3D, 'Z (Altitude [m])', 'FontWeight', 'bold');
    title(ax3D, '3D Multi-Modal Fusion: LiDAR Point Cloud + Radar Overlays', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 12);

    % Subplot 2: Forward Camera View with Radar Target Projections
    axCam = subplot(2, 2, 2, 'Parent', hFig);
    set(axCam, 'Color', [0.05, 0.05, 0.07], 'XColor', 'none', 'YColor', 'none');
    title(axCam, 'Forward Camera View (1080p) + Projected Radar BBoxes', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 11);

    % Subplot 3: Radar Range-Doppler / Target Velocity Profile
    axDoppler = subplot(2, 2, 4, 'Parent', hFig);
    set(axDoppler, 'Color', [0.05, 0.05, 0.07], 'XColor', [0.7, 0.7, 0.7], ...
                  'YColor', [0.7, 0.7, 0.7]);
    grid(axDoppler, 'on'); hold(axDoppler, 'on');
    xlabel(axDoppler, 'Range [m]', 'FontWeight', 'bold');
    ylabel(axDoppler, 'Radial Velocity [m/s]', 'FontWeight', 'bold');
    title(axDoppler, 'X-Band Pulse Radar: Range-Doppler Detections (9 GHz)', ...
          'Color', [0.95, 0.95, 0.95], 'FontSize', 11);
    xlim(axDoppler, [0, radarCfg.NearMode.MaxRange_m]);
    ylim(axDoppler, [-radarCfg.NearMode.MaxVelocity_mps, radarCfg.NearMode.MaxVelocity_mps]);

    %% 3. Main Processing Loop
    runwayLength = 3200; % [m]
    runwayWidth  = 60;   % [m]
    frameIdx     = 0;
    
    % Glide path simulation variables (from trajectory.py specs)
    altitude     = 150.0; % [m]
    groundSpeed  = 70.0;  % [m/s] (~136 kts)
    dt           = 0.1;   % 10 Hz loop rate

    while isvalid(hFig)
        frameIdx = frameIdx + 1;
        
        %% Step A: Acquire or Synthesize Sensor Data
        if useLiveROS2
            % Live ROS 2 receive with non-blocking timeout
            [lidarMsg, hasLidar]   = receive(subLidar, 0.05);
            [camMsg,   hasCam]     = receive(subCam, 0.05);
            [radarMsg, hasRadar]   = receive(subRadar, 0.05);
            
            if hasLidar
                lidarXYZ = unpackPointCloud2(lidarMsg);
            else
                lidarXYZ = generateSyntheticLidar(altitude, runwayLength, runwayWidth);
            end
            
            if hasRadar
                radarDets = unpackRadarPoints(radarMsg, radarCfg);
            else
                radarDets = generateSyntheticRadar(altitude, groundSpeed, radarCfg);
            end
            
            if hasCam
                camImage = unpackImage(camMsg);
            else
                camImage = generateSyntheticCameraImage(altitude, radarDets);
            end
        else
            % Synthetic HIL Telemetry (Aircraft gliding towards runway threshold)
            altitude = max(2.0, altitude - groundSpeed * sind(3.0) * dt);
            lidarXYZ = generateSyntheticLidar(altitude, runwayLength, runwayWidth);
            radarDets = generateSyntheticRadar(altitude, groundSpeed, radarCfg);
            camImage = generateSyntheticCameraImage(altitude, radarDets);
        end

        %% Step B: Render 3D Scene (LiDAR Points + Radar Overlays)
        cla(ax3D);
        
        % Plot Runway Ground Contour Reference
        plot3(ax3D, [0, runwayLength, runwayLength, 0, 0], ...
                    [-runwayWidth/2, -runwayWidth/2, runwayWidth/2, runwayWidth/2, -runwayWidth/2], ...
                    [0, 0, 0, 0, 0], 'Color', [0.3, 0.3, 0.35], 'LineWidth', 1.5);
        plot3(ax3D, [0, runwayLength], [0, 0], [0, 0], '--', 'Color', [0.8, 0.8, 0.8], 'LineWidth', 1.2);

        % 1. Plot LiDAR 3D Point Cloud (Green/Cyan tint)
        if ~isempty(lidarXYZ)
            scatter3(ax3D, lidarXYZ(:,1), lidarXYZ(:,2), lidarXYZ(:,3), ...
                     4, lidarXYZ(:,3), 'filled');
            colormap(ax3D, 'winter');
        end

        % 2. Plot 3D Radar Targets (Red Highlight Spheres + Velocity Vectors)
        if ~isempty(radarDets)
            scatter3(ax3D, radarDets.X, radarDets.Y, radarDets.Z, ...
                     120, 'r', 'filled', 'MarkerEdgeColor', [1, 0.8, 0.2], 'LineWidth', 1.5);
            
            % Draw Radial Velocity Vectors (Quiver)
            quiver3(ax3D, radarDets.X, radarDets.Y, radarDets.Z, ...
                    radarDets.Vx * 0.5, radarDets.Vy * 0.5, radarDets.Vz * 0.5, ...
                    0, 'Color', [1.0, 0.4, 0.0], 'LineWidth', 2.0, 'MaxHeadSize', 0.8);
            
            % Annotate Targets with Range and Doppler
            for k = 1:numel(radarDets.X)
                labelStr = sprintf('Target %d: R=%.1fm, Vr=%.1fm/s', ...
                                   k, radarDets.Range(k), radarDets.Vr(k));
                text(ax3D, radarDets.X(k), radarDets.Y(k), radarDets.Z(k) + 3.0, labelStr, ...
                     'Color', [1, 0.9, 0.2], 'FontSize', 9, 'FontWeight', 'bold');
            end
        end

        % Set dynamic camera bounding box
        xlim(ax3D, [0, 1500]);
        ylim(ax3D, [-150, 150]);
        zlim(ax3D, [-5, 160]);

        %% Step C: Render Camera View + Projected Radar Bounding Boxes
        imshow(camImage, 'Parent', axCam);
        hold(axCam, 'on');
        
        % Project Radar 3D Detections into 2D Image Plane
        if ~isempty(radarDets)
            [u, v, inFrustum] = project3DtoCamera(radarDets.X, radarDets.Y, radarDets.Z, size(camImage));
            for k = 1:numel(u)
                if inFrustum(k)
                    % Draw Projected Radar Bounding Box (Yellow)
                    wBox = max(24, 1800 / max(10, radarDets.Range(k)));
                    hBox = wBox * 1.3;
                    rectangle(axCam, 'Position', [u(k)-wBox/2, v(k)-hBox/2, wBox, hBox], ...
                              'EdgeColor', [1.0, 0.2, 0.2], 'LineWidth', 2.0);
                    text(axCam, u(k)-wBox/2, v(k)-hBox/2 - 8, ...
                         sprintf('RADAR #%d [R:%.0fm | Vr:%.1fm/s]', k, radarDets.Range(k), radarDets.Vr(k)), ...
                         'Color', [1.0, 1.0, 0.0], 'FontSize', 8, 'FontWeight', 'bold');
                end
            end
        end
        hold(axCam, 'off');

        %% Step D: Render Radar Range-Doppler Map
        cla(axDoppler);
        if ~isempty(radarDets)
            scatter(axDoppler, radarDets.Range, radarDets.Vr, ...
                    140, 'r', 'filled', 'MarkerEdgeColor', [1, 1, 0], 'LineWidth', 1.5);
            line(axDoppler, [0, radarCfg.NearMode.MaxRange_m], [0, 0], ...
                 'Color', [0.4, 0.4, 0.4], 'LineStyle', '--');
            
            for k = 1:numel(radarDets.Range)
                text(axDoppler, radarDets.Range(k) + 15, radarDets.Vr(k) + 2.0, ...
                     sprintf('Obj %d (%s)', k, radarDets.Name{k}), ...
                     'Color', [1, 0.9, 0.3], 'FontSize', 8);
            end
        end

        drawnow limitrate;
        pause(dt);
    end
end

%% ====================================================================
%% HELPER FUNCTIONS: MESSAGE UNPACKING & HIL SIMULATION
%% ====================================================================

function xyz = unpackPointCloud2(msg)
    % Unpacks raw uint8 binary payload of sensor_msgs/PointCloud2 into [N x 3] matrix
    xyz = [];
    if isempty(msg) || ~isfield(msg, 'data') || isempty(msg.data)
        return;
    end
    try
        numPoints = double(msg.width) * double(msg.height);
        pointStep = double(msg.point_step);
        rawBytes  = msg.data;
        
        if numel(rawBytes) >= numPoints * pointStep && pointStep >= 12
            % Extract X, Y, Z float32 coordinates
            reshaped = reshape(rawBytes(1:numPoints*pointStep), pointStep, numPoints);
            xBytes = reshaped(1:4, :);
            yBytes = reshaped(5:8, :);
            zBytes = reshaped(9:12, :);
            
            x = typecast(xBytes(:), 'single');
            y = typecast(yBytes(:), 'single');
            z = typecast(zBytes(:), 'single');
            
            valid = isfinite(x) & isfinite(y) & isfinite(z);
            xyz = [x(valid), y(valid), z(valid)];
        end
    catch
        xyz = [];
    end
end

function img = unpackImage(msg)
    % Unpacks sensor_msgs/Image raw uint8 array into [H x W x 3] RGB
    img = [];
    if isempty(msg) || ~isfield(msg, 'data') || isempty(msg.data)
        return;
    end
    try
        h = double(msg.height);
        w = double(msg.width);
        if numel(msg.data) == h * w * 3
            img = permute(reshape(msg.data, [3, w, h]), [3, 2, 1]);
        end
    catch
        img = [];
    end
end

function radarDets = unpackRadarPoints(msg, cfg)
    % Extracts Radar PointCloud detections and converts to Range/Doppler
    xyz = unpackPointCloud2(msg);
    radarDets = [];
    if isempty(xyz)
        return;
    end
    
    ranges = sqrt(sum(xyz.^2, 2));
    azimuths = atan2d(xyz(:,2), xyz(:,1));
    elevations = asind(xyz(:,3) ./ max(ranges, 0.01));
    
    % Filter detections outside Table 3 Near Mode FOV
    valid = (ranges <= cfg.NearMode.MaxRange_m) & ...
            (azimuths >= cfg.NearMode.AzimuthFOV_deg(1)) & (azimuths <= cfg.NearMode.AzimuthFOV_deg(2)) & ...
            (elevations >= cfg.NearMode.ElevationFOV_deg(1)) & (elevations <= cfg.NearMode.ElevationFOV_deg(2));
            
    if ~any(valid)
        return;
    end
    
    radarDets.X = xyz(valid, 1);
    radarDets.Y = xyz(valid, 2);
    radarDets.Z = xyz(valid, 3);
    radarDets.Range = ranges(valid);
    radarDets.Vr = -50.0 * (radarDets.X ./ max(radarDets.Range, 1.0)); % Simulated closing velocity
    radarDets.Vx = -50.0 * ones(size(radarDets.X));
    radarDets.Vy = zeros(size(radarDets.X));
    radarDets.Vz = zeros(size(radarDets.X));
    radarDets.Name = repmat({'Radar Cluster'}, numel(radarDets.X), 1);
end

function lidarXYZ = generateSyntheticLidar(altitude, runwayLength, runwayWidth)
    % Generates 3D Point Cloud for runway asphalt, centerline markings, and ground
    [Xgrid, Ygrid] = meshgrid(linspace(5, min(250, runwayLength), 60), ...
                              linspace(-runwayWidth/2, runwayWidth/2, 25));
    Zgrid = zeros(size(Xgrid)) + randn(size(Xgrid)) * 0.02; % 2cm sensor noise
    
    % Add Ground Vehicle Obstacle cluster at x=600, y=16 (Safely on runway shoulder)
    vehX = 600 + (rand(40, 1) - 0.5) * 4.8;
    vehY = 16.0 + (rand(40, 1) - 0.5) * 2.1;
    vehZ = rand(40, 1) * 1.8;
    
    lidarXYZ = [Xgrid(:), Ygrid(:), Zgrid(:); vehX, vehY, vehZ];
end

function radarDets = generateSyntheticRadar(altitude, groundSpeed, cfg)
    % Generates realistic radar targets matching Table 3 (Ground vehicle, FOD debris, radar tower)
    % 1. Cooperative Ground Vehicle (Runway edge / shoulder at Y = 16.0m)
    % 2. Runway Foreign Object Debris (Runway edge at Y = 12.0m)
    % 3. Airport Radar Tower
    
    targets = [
        struct('name', 'Ground Vehicle', 'x', 600.0,  'y', 16.0,  'z', 1.0,  'vx', 12.0);
        struct('name', 'Runway Debris',  'x', 1100.0, 'y', 12.0,  'z', 0.2,  'vx', 0.0);
        struct('name', 'Airport Tower',  'x', 1750.0, 'y', 80.0,  'z', 20.0, 'vx', 0.0)
    ];

    N = numel(targets);
    radarDets.X = zeros(N, 1);
    radarDets.Y = zeros(N, 1);
    radarDets.Z = zeros(N, 1);
    radarDets.Range = zeros(N, 1);
    radarDets.Vr = zeros(N, 1);
    radarDets.Vx = zeros(N, 1);
    radarDets.Vy = zeros(N, 1);
    radarDets.Vz = zeros(N, 1);
    radarDets.Name = cell(N, 1);

    for k = 1:N
        dx = targets(k).x;
        dy = targets(k).y;
        dz = targets(k).z;
        r  = sqrt(dx^2 + dy^2 + dz^2);
        
        % Add Gaussian measurement noise (0.4m Range Accuracy from Table 3)
        rNoisy = r + randn() * cfg.Noise.RangeNoiseStdDev_m;
        
        % Radial velocity calculation
        relVx = targets(k).vx - groundSpeed;
        vr = (dx * relVx) / max(r, 0.1);
        vrNoisy = vr + randn() * cfg.Noise.VelocityNoiseStdDev_mps;
        
        radarDets.X(k) = dx;
        radarDets.Y(k) = dy;
        radarDets.Z(k) = dz;
        radarDets.Range(k) = rNoisy;
        radarDets.Vr(k) = vrNoisy;
        radarDets.Vx(k) = relVx;
        radarDets.Vy(k) = 0.0;
        radarDets.Vz(k) = 0.0;
        radarDets.Name{k} = targets(k).name;
    end
end

function img = generateSyntheticCameraImage(altitude, radarDets)
    % Generates 1080p camera landing frame with sky, terrain, runway, and runway lights
    h = 540; w = 960; % Scaled 16:9 for fast dashboard rendering
    img = zeros(h, w, 3, 'uint8');
    
    % Sky gradient (light blue to haze)
    skyRows = round(h * 0.45);
    for r = 1:skyRows
        factor = r / skyRows;
        img(r, :, 1) = uint8(130 + factor * 50);
        img(r, :, 2) = uint8(170 + factor * 40);
        img(r, :, 3) = uint8(220 + factor * 20);
    end
    
    % Ground surface (greenish-brown terrain)
    for r = (skyRows+1):h
        img(r, :, 1) = 60;
        img(r, :, 2) = 90;
        img(r, :, 3) = 45;
    end
    
    % Perspective Runway Projection (Vanishing point in center)
    cx = w / 2;
    horizonY = skyRows;
    for r = (horizonY+1):h
        progress = (r - horizonY) / (h - horizonY);
        rw = round(20 + progress^2 * 320);
        xLeft = max(1, cx - rw);
        xRight = min(w, cx + rw);
        
        % Dark asphalt
        img(r, xLeft:xRight, 1) = 45;
        img(r, xLeft:xRight, 2) = 45;
        img(r, xLeft:xRight, 3) = 48;
        
        % Centerline dashed stripe
        if mod(floor(r * 0.2), 2) == 0
            stripeW = max(1, round(progress * 8));
            img(r, (cx-stripeW):(cx+stripeW), :) = 245;
        end
    end
end

function [u, v, inFrustum] = project3DtoCamera(X, Y, Z, imgSize)
    % Pinhole Camera Projection: 3D Body Frame -> 2D Pixel Coordinates
    h = imgSize(1); w = imgSize(2);
    fovH = deg2rad(70);
    fx = (w / 2) / tan(fovH / 2);
    fy = fx;
    cx = w / 2;
    cy = h / 2;
    
    u = zeros(size(X));
    v = zeros(size(X));
    inFrustum = false(size(X));
    
    for k = 1:numel(X)
        if X(k) > 1.0 % Point in front of camera
            u(k) = ((-Y(k) * fx) / X(k)) + cx;
            v(k) = ((-Z(k) * fy) / X(k)) + cy;
            if u(k) >= 1 && u(k) <= w && v(k) >= 1 && v(k) <= h
                inFrustum(k) = true;
            end
        end
    end
end
