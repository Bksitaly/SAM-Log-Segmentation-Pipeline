# (4)
# Applies filters to the masks produced by the model.
# Performs measurements.
#

import numpy as np
import os
import glob
import argparse
import open3d as o3d


# --- ARGUMENT HANDLING ---
parser = argparse.ArgumentParser()
parser.add_argument("las_path", nargs="?", default=None, help="Path to the .las file")
parser.add_argument("--mode", default="SAM_CLASSIC", help="SAM_CLASSIC or LANG_SAM")
args, _ = parser.parse_known_args()

# --- PATH SETUP ---
base_dir = os.path.dirname(os.path.abspath(__file__))
project_data_dir = os.path.join(os.path.dirname(base_dir), "data")
if args.las_path:
    sample_name = os.path.splitext(os.path.basename(args.las_path))[0]
    data_dir = os.path.join(project_data_dir, "output", sample_name)
else:
    data_dir = project_data_dir
files_logs = glob.glob(os.path.join(data_dir, "log_*.ply"))


def d_calc(points, long_axis, num_sections=3, percentile_esc=95):
    # Project points onto the main axis.
    proj_axis = points @ long_axis

    # Split into sections.
    min_proj, max_proj = np.min(proj_axis), np.max(proj_axis)
    section_boundaries = np.linspace(min_proj, max_proj, num_sections + 1)

    section_diameters = []
    for i in range(num_sections):
        mask = (proj_axis >= section_boundaries[i]) & (proj_axis < section_boundaries[i + 1])
        section_points = points[mask]

        if len(section_points) < 10:
            continue

        if abs(long_axis[2]) < 0.9:
            v1 = np.cross(long_axis, [0, 0, 1])
        else:
            v1 = np.cross(long_axis, [1, 0, 0])
        v1 = v1 / np.linalg.norm(v1)
        v2 = np.cross(long_axis, v1)
        v2 = v2 / np.linalg.norm(v2)

        # Coordinates in the plane.
        coord1 = section_points @ v1
        coord2 = section_points @ v2

        # Compute diameter as the maximum of the two cross-section extents.
        if len(coord1) > 0:
            extent1 = np.percentile(coord1, percentile_esc) - np.percentile(coord1, 100 - percentile_esc)
            extent2 = np.percentile(coord2, percentile_esc) - np.percentile(coord2, 100 - percentile_esc)
            section_diameter = max(extent1, extent2)
            section_diameters.append(section_diameter)

    if section_diameters:
        return np.mean(section_diameters), np.std(section_diameters), section_diameters
    else:
        return 0, 0, []

# --- MAIN PROCESSING ---
if not files_logs:
    print("No files found!")
else:
    report_lines = ["Log_ID;Length_m;Mean_Diameter_m;Volume_m3;Num_Points\n"]
    print(f"{'ID':<12} | {'L (m)':<8} | {'Mean D (m)':<10} | {'Vol (m3)':<10} | {'#Points':<8}")
    print("-" * 65)

    for file_path in sorted(files_logs, key=lambda x: int(os.path.basename(x).split('_')[1].split('.')[0])):
        log_id = os.path.basename(file_path).replace(".ply", "")

        try:
            pcd = o3d.io.read_point_cloud(file_path)
            points = np.asarray(pcd.points)
        except:
            continue

        if len(points) < 200:
            continue

        # --- OUTLIER CLEANING ---
        mean_p = np.mean(points, axis=0)
        dist = np.linalg.norm(points - mean_p, axis=1)
        points = points[dist < np.percentile(dist, 98)]

        # --- PCA ---
        points_centered = points - np.mean(points, axis=0)
        cov = np.cov(points_centered, rowvar=False)
        eig_vals, eig_vecs = np.linalg.eigh(cov)
        idx = np.argsort(eig_vals)[::-1]
        eig_vecs = eig_vecs[:, idx]
        long_axis = eig_vecs[:, 0]

        # 1. LENGTH
        projections_long = points @ long_axis
        length = np.max(projections_long) - np.min(projections_long)

        # 2. DIAMETER
        mean_d, d_std, diameters_list = d_calc(points, long_axis, num_sections=15)

        # 3. VOLUME, based on mean diameter.
        volume = np.pi * (mean_d / 2) ** 2 * length if mean_d > 0 else 0

        print(f"{log_id:<12} | {length:<8.2f} | {mean_d:<10.2f} | {volume:<10.4f} | {len(points):<8}")

        report_lines.append(f"{log_id};{length:.3f};{mean_d:.3f};{volume:.5f};{len(points)}\n")

    # Save CSV report.
    report_path = os.path.join(data_dir, "log_measurement_report.csv")
    with open(report_path, "w") as f:
        f.writelines(report_lines)

    print("-" * 55)
    print(f"Completed! Saved in: {report_path}")
