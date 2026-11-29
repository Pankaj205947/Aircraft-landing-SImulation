#!/usr/bin/env python3
"""
Automated High-Definition Video Recorder for Gazebo Aircraft Landing Simulation.
Launches Gazebo runway_world.sdf with the 3D chase camera and records the entire
3 km approach, infrastructure (warehouses, expressway, hotel, terminals, tower, hangars),
aerodynamic flare, and runway touchdown into an MP4 video.
"""

import os
import sys
import time
import subprocess
import signal

def main():
    sim_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    world_file = os.path.join(sim_dir, "worlds", "runway_world.sdf")
    output_mp4 = os.path.join(sim_dir, "gazebo_landing_with_infrastructure.mp4")
    temp_mp4 = os.path.join(sim_dir, "temp_gazebo_rec.mp4")

    # Clean up any leftover files
    for f in [temp_mp4]:
        if os.path.exists(f):
            try: os.remove(f)
            except: pass

    # Setup environment
    env = os.environ.copy()
    env["GAZEBO_MASTER_URI"] = "http://localhost:11351"
    env["GAZEBO_MODEL_PATH"] = f"{sim_dir}/models:{env.get('GAZEBO_MODEL_PATH', '')}"
    env["GAZEBO_PLUGIN_PATH"] = f"{sim_dir}/plugins/build:{env.get('GAZEBO_PLUGIN_PATH', '')}"
    env["DISPLAY"] = env.get("DISPLAY", ":1")

    print("==================================================================")
    print("  GAZEBO AIRCRAFT LANDING SIMULATION VIDEO RECORDER               ")
    print(f"  Target Video: {output_mp4}                                     ")
    print("==================================================================")

    # 1. Kill any existing gzserver on port 11351
    subprocess.run("pkill -9 -f '11351' || true", shell=True)
    time.sleep(1)

    # 2. Launch Gazebo
    print("[1/4] Launching Gazebo 11 with 3D runway world & infrastructure...")
    gz_cmd = ["gazebo", "--verbose", world_file]
    gz_proc = subprocess.Popen(gz_cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 3. Wait for Gazebo window & physics to stabilize (approx 6 seconds)
    print("[2/4] Waiting 6 seconds for 3D world models & physics to initialize...")
    time.sleep(6)

    # 4. Start recording with ffmpeg
    recording_duration_sec = 62  # Full 3 km flight at 72 m/s + flare + rollout
    print(f"[3/4] Recording Gazebo simulation for {recording_duration_sec} seconds via X11...")

    # We record display :1 at full 1080p
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "x11grab",
        "-framerate", "25",
        "-video_size", "1920x1080",
        "-i", f"{env['DISPLAY']}.0",
        "-t", str(recording_duration_sec),
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        temp_mp4
    ]

    ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    try:
        # Progress indicator
        for sec in range(1, recording_duration_sec + 1):
            time.sleep(1)
            if sec % 10 == 0 or sec == recording_duration_sec:
                print(f"      Recorded {sec}/{recording_duration_sec} seconds (Aircraft approaching runway)...")
            if ffmpeg_proc.poll() is not None:
                break
    except KeyboardInterrupt:
        print("\nStopping recording early...")

    # Wait for ffmpeg to finalize
    if ffmpeg_proc.poll() is None:
        ffmpeg_proc.send_signal(signal.SIGINT)
        try:
            ffmpeg_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            ffmpeg_proc.kill()

    # Terminate Gazebo
    print("[4/4] Finalizing video and shutting down Gazebo...")
    gz_proc.send_signal(signal.SIGTERM)
    try:
        gz_proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        gz_proc.kill()

    # Re-encode / optimize final MP4 with high profile H.264
    if os.path.exists(temp_mp4) and os.path.getsize(temp_mp4) > 10000:
        opt_cmd = [
            "ffmpeg", "-y",
            "-i", temp_mp4,
            "-c:v", "libx264",
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
            output_mp4
        ]
        subprocess.run(opt_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(temp_mp4):
            os.remove(temp_mp4)
        print(f"\n[SUCCESS] Gazebo simulation with full infrastructure saved to:\n  {output_mp4}")
    else:
        print("[ERROR] Recording failed or temp file empty.")

if __name__ == "__main__":
    main()
