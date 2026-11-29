#!/usr/bin/env python3
"""
Exports the complete 5-panel Multi-Modal Sensor Fusion Dashboard to an MP4 video file.
Sensors recorded:
  1. Forward 1080p Cockpit Camera with Flight HUD & LiDAR Overlay
  2. 3D Forward LiDAR Point Cloud (32 Channels, 250m)
  3. Radar 2D Range-Doppler Matrix & CA-CFAR Peaks
  4. Near-Mode Radar (1852m / 1 Nm Approach, +/-60 deg)
  5. Far-Mode Radar (37.04 km / 20 Nm Scope, +/-4 deg)
"""

import os
import sys
import glob
import math
import cv2
import numpy as np
import scipy.io as sio

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sim_dir = os.path.abspath(os.path.join(base_dir, ".."))
    # Usage: export_dashboard_video.py [DATASET_DIR] [OUTPUT_MP4]
    dataset_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(sim_dir, "dataset")
    output_mp4 = (os.path.abspath(sys.argv[2]) if len(sys.argv) > 2
                  else os.path.join(sim_dir, "multimodal_sensor_dashboard_simulation.mp4"))

    cam_dir   = os.path.join(dataset_dir, "camera")
    lidar_dir = os.path.join(dataset_dir, "lidar")
    near_dir  = os.path.join(dataset_dir, "radar_near")
    far_dir   = os.path.join(dataset_dir, "radar_far")
    gt_dir    = os.path.join(dataset_dir, "ground_truth")

    frame_files = sorted(glob.glob(os.path.join(cam_dir, "frame_*.png")))
    num_frames = len(frame_files)
    if num_frames == 0:
        print(f"[ERROR] No frames found in {cam_dir}")
        return

    print("==========================================================================")
    print("  EXPORTING MULTI-MODAL SENSOR DASHBOARD TO MP4 VIDEO                     ")
    print(f"  Total Frames: {num_frames} | Target: {output_mp4}                      ")
    print("==========================================================================")

    P_TOP_W, P_TOP_H = 580, 420
    P_BOT_W, P_BOT_H = 870, 420
    TOTAL_W = P_BOT_W * 2
    TOTAL_H = P_TOP_H + P_BOT_H + 30

    fps = 20.0
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_mp4, fourcc, fps, (TOTAL_W, TOTAL_H))

    for curr_frame in range(1, num_frames + 1):
        if curr_frame % 50 == 0 or curr_frame == num_frames:
            print(f"  Rendering & encoding frame {curr_frame:04d}/{num_frames:04d} ...")

        # 1. Panel 1: Camera Image (1080p + LiDAR projection)
        cam_path = os.path.join(cam_dir, f"frame_{curr_frame:04d}.png")
        if os.path.exists(cam_path):
            cam_img = cv2.imread(cam_path)
        else:
            cam_img = np.zeros((1080, 1920, 3), dtype=np.uint8)

        # 2. Load LiDAR Points
        pts = np.empty((0, 4))
        lidar_path = os.path.join(lidar_dir, f"lidar_{curr_frame:04d}.mat")
        if os.path.exists(lidar_path):
            ld = sio.loadmat(lidar_path)
            pts = ld.get("points", np.empty((0, 4)))

        # 1. Panel 1: Camera Image (1080p Pristine Airfield View)
        OVERLAY_LIDAR_ON_CAM = False
        if OVERLAY_LIDAR_ON_CAM and pts.shape[0] > 0:
            fx, fy = 1371.0, 1371.0
            cx, cy = 960.0, 540.0
            step_pt = max(1, pts.shape[0] // 300)
            pts_sub = pts[::step_pt]
            x1 = pts_sub[:, 0] + 38.0
            y1 = pts_sub[:, 1]
            z1 = pts_sub[:, 2] - 8.5
            cam_pitch = math.atan2(8.5 - 1.8, 38.0)
            cp, sp = math.cos(cam_pitch), math.sin(cam_pitch)
            xc = cp * x1 - sp * z1
            yc = y1
            zc = sp * x1 + cp * z1
            val = xc > 1.0
            u = np.round(cx - (yc[val] / xc[val]) * fx).astype(int)
            v = np.round(cy - (zc[val] / xc[val]) * fy).astype(int)
            in_view = (u >= 0) & (u < 1920) & (v >= 0) & (v < 1080)
            for u_i, v_i in zip(u[in_view], v[in_view]):
                cv2.circle(cam_img, (u_i, v_i), 3, (0, 255, 255), -1)

        p1 = cv2.resize(cam_img, (P_TOP_W, P_TOP_H))

        # 2. Panel 2: 3D Forward LiDAR Top-Down / Iso View
        p2 = np.full((P_TOP_H, P_TOP_W, 3), 16, dtype=np.uint8)
        if pts.shape[0] > 0:
            step = max(1, pts.shape[0] // 800)
            for pt in pts[::step]:
                px = int(P_TOP_W/2 + (pt[1] / 45.0) * (P_TOP_W/2 - 30))
                py = int(P_TOP_H - 40 - (pt[0] / 250.0) * (P_TOP_H - 80))
                if 0 <= px < P_TOP_W and 0 <= py < P_TOP_H:
                    int_val = int(np.clip(pt[3], 0.1, 1.0) * 255)
                    color = (int(int_val * 0.4), int(int_val * 0.9), 255)
                    cv2.circle(p2, (px, py), 2, color, -1)

        cv2.circle(p2, (P_TOP_W//2, P_TOP_H - 40), 7, (0, 255, 255), -1)
        cv2.putText(p2, f"3D LiDAR POINT CLOUD ({pts.shape[0]} pts, Max: 250m)",
                    (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)
        for r_m in [50, 100, 150, 200, 250]:
            y_ring = int(P_TOP_H - 40 - (r_m / 250.0) * (P_TOP_H - 80))
            cv2.line(p2, (30, y_ring), (P_TOP_W - 30, y_ring), (35, 35, 35), 1)
            cv2.putText(p2, f"{r_m}m", (10, y_ring + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        cv2.rectangle(p2, (0, 0), (P_TOP_W, P_TOP_H), (60, 60, 60), 1)

        # 3. Panel 3: Radar Range-Doppler Matrix
        p3 = np.full((P_TOP_H, P_TOP_W, 3), 15, dtype=np.uint8)
        near_path = os.path.join(near_dir, f"radar_near_{curr_frame:04d}.mat")
        if os.path.exists(near_path):
            rn = sio.loadmat(near_path)
            if "range_doppler_map" in rn:
                rd_map = rn["range_doppler_map"]
                # map is linear power relative to thermal noise -> show 0..60 dB above noise
                rd_db = 10.0 * np.log10(np.maximum(rd_map, 1e-3))
                rd_norm = np.clip(rd_db / 60.0 * 255.0, 0, 255).astype(np.uint8)
                rd_color = cv2.applyColorMap(rd_norm, cv2.COLORMAP_JET)
                p3_sub = cv2.resize(rd_color, (P_TOP_W - 60, P_TOP_H - 90))
                p3[60:P_TOP_H-30, 30:P_TOP_W-30] = p3_sub

        cv2.putText(p3, "RADAR 2D RANGE-DOPPLER MATRIX & CFAR",
                    (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 2)
        cv2.putText(p3, "Range [0-1852m] x Doppler [-100 to +100 m/s], 0-60 dB",
                    (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
        cv2.rectangle(p3, (0, 0), (P_TOP_W, P_TOP_H), (60, 60, 60), 1)

        # 4. Bottom-Left Panel: Near-Mode Radar (1852m / 1 Nm Approach, +/-60 deg)
        p4 = np.full((P_BOT_H, P_BOT_W, 3), 18, dtype=np.uint8)
        num_near_dets = 0
        if os.path.exists(near_path):
            dets = rn.get("detections", np.empty((0, 7)))
            num_near_dets = dets.shape[0]
            if dets.shape[0] > 0:
                for d_row in dets:
                    r_val, az_val, vr_val = d_row[1], d_row[2], d_row[4]
                    screen_x = int(P_BOT_W/2 + (az_val / 60.0) * (P_BOT_W/2 - 60))
                    screen_y = int(P_BOT_H - 45 - (r_val / 1852.0) * (P_BOT_H - 90))
                    if 0 <= screen_x < P_BOT_W and 0 <= screen_y < P_BOT_H:
                        cv2.circle(p4, (screen_x, screen_y), 9, (0, 210, 255), -1)
                        cv2.circle(p4, (screen_x, screen_y), 12, (255, 255, 255), 1)
                        arrow_len = int(vr_val * 0.4)
                        cv2.arrowedLine(p4, (screen_x, screen_y), (screen_x, screen_y - arrow_len),
                                        (0, 120, 255), 2, tipLength=0.3)
                        txt = f"T{int(d_row[0])}: R={r_val:.0f}m, Vr={vr_val:.1f}m/s"
                        cv2.putText(p4, txt, (screen_x + 14, screen_y + 4),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        cv2.putText(p4, "NEAR-MODE RADAR (1 Nm / 1852m Approach - Table 3)",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
        cv2.putText(p4, f"Targets: {num_near_dets} | Wide Sector (+/-60 deg) | Max Range: 1852 m",
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 200, 220), 1)
        for r_val in [463, 926, 1389, 1852]:
            y_arc = int(P_BOT_H - 45 - (r_val / 1852.0) * (P_BOT_H - 90))
            cv2.line(p4, (60, y_arc), (P_BOT_W - 60, y_arc), (35, 35, 35), 1)
            cv2.putText(p4, f"{r_val}m ({r_val/1852:.2f}Nm)", (15, y_arc + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (110, 110, 110), 1)
        cv2.rectangle(p4, (0, 0), (P_BOT_W, P_BOT_H), (60, 60, 60), 1)

        # 5. Bottom-Right Panel: Far-Mode Radar (37.04 km / 20 Nm Scope, +/-4 deg)
        p5 = np.full((P_BOT_H, P_BOT_W, 3), 18, dtype=np.uint8)
        far_path = os.path.join(far_dir, f"radar_far_{curr_frame:04d}.mat")
        num_far_dets = 0
        if os.path.exists(far_path):
            rf_data = sio.loadmat(far_path)
            dets_far = rf_data.get("detections", np.empty((0, 7)))
            num_far_dets = dets_far.shape[0]
            for d_row in dets_far:
                r_val, az_val = d_row[1], d_row[2]
                screen_x = int(P_BOT_W/2 + (az_val / 4.0) * (P_BOT_W/2 - 60))
                screen_y = int(P_BOT_H - 45 - (r_val / 37040.0) * (P_BOT_H - 90))
                if 0 <= screen_x < P_BOT_W and 0 <= screen_y < P_BOT_H:
                    cv2.circle(p5, (screen_x, screen_y), 9, (255, 200, 0), -1)
                    cv2.circle(p5, (screen_x, screen_y), 12, (255, 255, 255), 1)
                    lbl = f"T{int(d_row[0])}: {r_val/1000:.1f}km ({r_val/1852:.1f}Nm)"
                    cv2.putText(p5, lbl, (screen_x + 14, screen_y + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 240, 255), 1)

        cv2.putText(p5, "FAR-MODE RADAR (20 Nm / 37.04 km Scope - Table 3)",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2)
        cv2.putText(p5, f"Targets: {num_far_dets} | Narrow Pencil Beam (+/-4 deg) | Max Range: 37.04 km",
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 240), 1)

        for r_nm in [5, 10, 15, 20]:
            r_val = r_nm * 1852.0
            y_arc = int(P_BOT_H - 45 - (r_val / 37040.0) * (P_BOT_H - 90))
            cv2.line(p5, (60, y_arc), (P_BOT_W - 60, y_arc), (40, 50, 60), 1)
            cv2.putText(p5, f"{r_val/1000:.1f}km ({r_nm}Nm)", (15, y_arc + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 160, 180), 1)
        cv2.rectangle(p5, (0, 0), (P_BOT_W, P_BOT_H), (60, 60, 60), 1)

        # Assemble Top and Bottom
        dashboard = np.zeros((TOTAL_H, TOTAL_W, 3), dtype=np.uint8)
        dashboard[30:30+P_TOP_H, 0:P_TOP_W]             = p1
        dashboard[30:30+P_TOP_H, P_TOP_W:P_TOP_W*2]     = p2
        dashboard[30:30+P_TOP_H, P_TOP_W*2:P_TOP_W*3]   = p3
        dashboard[30+P_TOP_H:30+P_TOP_H+P_BOT_H, 0:P_BOT_W]         = p4
        dashboard[30+P_TOP_H:30+P_TOP_H+P_BOT_H, P_BOT_W:P_BOT_W*2] = p5

        # Header bar
        gt_path = os.path.join(gt_dir, f"gt_{curr_frame:04d}.mat")
        status_txt = f"FRAME {curr_frame:04d}/{num_frames:04d}"
        if os.path.exists(gt_path):
            gt = sio.loadmat(gt_path)
            pos = gt["aircraft_pos"][0]
            vel = gt["aircraft_vel"][0]
            phase_str = str(gt["phase"][0]) if "phase" in gt else "Approach"
            status_txt = f"FRAME {curr_frame:04d}/{num_frames:04d} | {phase_str.upper()} | ALT: {pos[2]:.1f}m ({pos[2]*3.28:.0f}ft) | DIST: {pos[0]:.1f}m | SPEED: {vel[0]:.1f}m/s"

        cv2.rectangle(dashboard, (0, 0), (TOTAL_W, 28), (22, 22, 26), -1)
        cv2.putText(dashboard, status_txt, (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

        writer.write(dashboard)

    writer.release()
    print(f"\n[SUCCESS] Successfully exported multi-modal video: {output_mp4}")

    # Re-encode with ffmpeg H.264 for maximum compatibility with all media players and web browsers
    compat_mp4 = os.path.splitext(output_mp4)[0] + "_h264.mp4"
    cmd = f"ffmpeg -y -i '{output_mp4}' -c:v libx264 -pix_fmt yuv420p '{compat_mp4}'"
    print(f"  Optimizing with H.264 for universal playback: {compat_mp4}")
    os.system(cmd)
    if os.path.exists(compat_mp4):
        os.replace(compat_mp4, output_mp4)
        print(f"[COMPLETE] Final optimized video saved at: {output_mp4}")

if __name__ == "__main__":
    main()
