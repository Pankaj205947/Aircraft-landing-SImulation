%% RUN_DASHBOARD.M
% Helper launcher script that clears MATLAB memory cache, forces rehash,
% and opens the 6-panel sensor dashboard.
%
% Usage in MATLAB Command Window:
%   >> run_dashboard

clear all;
close all force;
rehash;
view_collected_dataset;
