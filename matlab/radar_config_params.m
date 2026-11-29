%% RADAR_CONFIG_PARAMS
% Configures X-Band Aircraft Approach Radar conforming to:
% Table 3: RTX Radar Sensor Configuration Parameters
%
% RF & Global Properties:
% Operating Frequency: 9 GHz, Wavelength: 0.033m
% Scan Rate: 30 deg/sec
% Multipath Trace Depth: 3, Antenna Gain: Cosine

function cfg = radar_config_params()
    c = 299792458; % Speed of light [m/s]

    %% RF & Global Properties
    cfg.Global.OperatingFrequency_Hz = 9.0e9;             % 9 GHz (X-Band)
    cfg.Global.Wavelength_m          = c / cfg.Global.OperatingFrequency_Hz; % 0.0333 m
    cfg.Global.ScanRate_deg_per_sec  = 30.0;              % 30 deg/sec
    cfg.Global.TraceTreeDepth        = 3;                 % Multipath bounce depth
    cfg.Global.AntennaGainMode       = 'COSINE';


    %% Scan Mode 2: Near Range / Wide Angle (Approach & Touchdown - Table 3)
    cfg.NearMode.MaxRange_m          = 1852.0;            % 1 Nautical Mile (1 Nm)
    cfg.NearMode.AzimuthFOV_deg      = [-60.0, 60.0];     % +/- 60 deg (120 deg total)
    cfg.NearMode.ElevationFOV_deg    = [-15.0, 15.0];     % +/- 15 deg (30 deg total)
    cfg.NearMode.RangeResolution_m   = 5.0;               % Min separation between targets
    cfg.NearMode.RangeAccuracy_m     = 0.4;               % Absolute range measurement accuracy
    cfg.NearMode.VelocityRes_mps     = 0.147;             % Doppler speed discrimination
    cfg.NearMode.MaxVelocity_mps     = 50.0;              % Closing/opening speed limit
    cfg.NearMode.PowerFactor         = 0.7;

    %% Scan Mode 2: Far Range / Narrow Beam (Glide Path Alignment)
    cfg.FarMode.MaxRange_m           = 37040.0;           % 20 Nautical Miles (20 Nm = 37.04 km)
    cfg.FarMode.AzimuthFOV_deg       = [-4.0, 4.0];       % +/- 4 deg narrow pencil beam
    cfg.FarMode.ElevationFOV_deg     = [-7.0, 7.0];       % +/- 7 deg elevation beam
    cfg.FarMode.RangeResolution_m    = 1.79;              % Far-mode target separation
    cfg.FarMode.VelocityRes_mps      = 0.40;              % Far-mode Doppler resolution

    %% Noise & 2D CFAR Detector Parameters
    cfg.Detector.CFARMode            = '2D-CA-CFAR';      % 2D Cell-Averaging CFAR
    cfg.Noise.RangeNoiseMean_m       = 0.0;
    cfg.Noise.RangeNoiseStdDev_m     = 0.4;               % Jitter matching accuracy (0.4m)
    cfg.Noise.AzimuthNoiseMean_rad   = 0.0;
    cfg.Noise.AzimuthNoiseStdDev_rad = deg2rad(0.2);      % 0.2 deg angular jitter
    cfg.Noise.VelocityNoiseMean_mps  = 0.0;
    cfg.Noise.VelocityNoiseStdDev_mps= 0.147;             % Doppler jitter
end
