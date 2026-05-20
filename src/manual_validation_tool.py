import matplotlib

try:
    matplotlib.use('TkAgg')
except:
    matplotlib.use('Qt5Agg')

import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import csv
import open3d as o3d

# --- PATH SETUP ---
current_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.abspath(os.path.join(current_dir, "..", "data"))
output_csv = os.path.join(data_dir, "manual_validation.csv")

# --- REDUCTION PARAMETERS ---
TOP_PERCENT = 0.65  # Upper percentage of the log.
MAX_POINTS = 5000  # Maximum number of points to display.

def downsample_cloud(points, top_percent=TOP_PERCENT, max_points=MAX_POINTS):
    if len(points) == 0:
        return points

    # Z filter.
    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    z_range = z_max - z_min
    soglia_z = z_max - (z_range * top_percent)
    mask_z = points[:, 2] >= soglia_z
    points_filtrati = points[mask_z]

    # Downsample.
    if len(points_filtrati) > max_points:
        idx = np.random.choice(len(points_filtrati), max_points, replace=False)
        points_finali = points_filtrati[idx]
    else:
        points_finali = points_filtrati

    return points_finali

# Read all .ply files.
files = sorted(glob.glob(os.path.join(data_dir, "log_*.ply")))

if len(files) == 0:
    print(f"ERROR: Could not find any 'log_*.ply' files in: {data_dir}")
    exit()

print(f"Found {len(files)} files in {data_dir}.")
print("-" * 30)
print("CLICK ORDER FOR EACH LOG:")
print("1-2: HEAD DIAMETER | 3-4: TAIL DIAMETER | 5-6: LENGTH")
print("-" * 30)

# Create CSV file if it doesn't exist
if not os.path.exists(output_csv):
    with open(output_csv, "w", newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=';')
        writer.writerow(["file", "manual_length_m", "manual_head_diameter_cm", "manual_tail_diameter_cm"])

for f in files:
    try:
        pcd = o3d.io.read_point_cloud(f)
        points = np.asarray(pcd.points)
    except Exception as e:
        print(f"File {f} skipped: {e}")
        continue

    if points.size == 0: continue

    # Reduce the point cloud for visualization.
    points_ridotti = downsample_cloud(points, TOP_PERCENT, MAX_POINTS)
    x, y = points_ridotti[:, 0], points_ridotti[:, 1]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x, y, s=2, c='black', alpha=0.4)
    ax.set_title(f"File: {os.path.basename(f)}\n1-2: Head D | 3-4: Tail D | 5-6: Length")
    ax.set_aspect('equal')
    plt.grid(True, linestyle='--', alpha=0.3)

    try:
        fig.canvas.manager.window.attributes('-topmost', 1)
        fig.canvas.manager.window.attributes('-topmost', 0)
    except:
        pass

    points_clicked = []

    # Loop for the 6 clicks.
    for i in range(6):
        p = plt.ginput(1, timeout=0)
        if p:
            points_clicked.append(p[0])
            ax.plot(p[0][0], p[0][1], 'ro', markersize=6)
            ax.text(p[0][0], p[0][1], f" {i + 1}", color='red', weight='bold')
            plt.draw()

    if len(points_clicked) == 6:
        pts = np.array(points_clicked)
        head_diameter = np.linalg.norm(pts[0] - pts[1])
        tail_diameter = np.linalg.norm(pts[2] - pts[3])
        length = np.linalg.norm(pts[4] - pts[5])

        # Save to CSV.
        with open(output_csv, "a", newline='') as csvfile:
            writer = csv.writer(csvfile, delimiter=';')
            writer.writerow([os.path.basename(f), round(length, 3), round(head_diameter * 100, 2), round(tail_diameter * 100, 2)])

        print(f"Recorded {os.path.basename(f)}: L={length:.2f}m, D1={head_diameter * 100:.1f}cm, D2={tail_diameter * 100:.1f}cm")

    plt.close(fig)

print(f"\nOperation completed. File saved in: {output_csv}")
