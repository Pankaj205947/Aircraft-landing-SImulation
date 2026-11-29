#!/usr/bin/env python3
"""
ROS 2 Launch file for Aircraft Runway Landing Simulation.
Spawns Gazebo world, aircraft model, and ros_gz_bridge.
Compatible with ROS 2 Humble / Iron / Jazzy and Gazebo Fortress / Harmonic.
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

def generate_launch_description():
    sim_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    world_path = os.path.join(sim_dir, 'worlds', 'runway_world.sdf')
    bridge_config_path = os.path.join(sim_dir, 'launch', 'ros_gz_bridge.yaml')
    model_sdf_path = os.path.join(sim_dir, 'models', 'aircraft', 'model.sdf')

    # 1. Gazebo Sim Process (Headless or GUI)
    gz_sim = ExecuteProcess(
        cmd=['gz', 'sim', '-r', world_path],
        output='screen'
    )

    # 2. Spawn Aircraft Model into the World
    spawn_aircraft = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-file', model_sdf_path,
            '-name', 'sensor_aircraft',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '150.0',  # Glideslope start altitude (150m)
            '-P', '0.0523'  # 3 deg pitch
        ],
        output='screen'
    )

    # 3. ROS-GZ Bridge Node
    bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{
            'config_file': bridge_config_path
        }],
        output='screen'
    )

    return LaunchDescription([
        gz_sim,
        spawn_aircraft,
        bridge_node
    ])
