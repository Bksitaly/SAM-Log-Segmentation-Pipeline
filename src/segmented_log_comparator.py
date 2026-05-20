import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import glob
import time
import tkinter as tk
from tkinter import filedialog
from matplotlib.colors import ListedColormap
#from sklearn.neighbors import NearestNeighbors
import argparse
import open3d as o3d

# --- GESTIONE ARGOMENTI ---
parser = argparse.ArgumentParser()
parser.add_argument("automatic_folder", nargs='?', help="Path to folder with automatic files and logs_score.csv")
parser.add_argument("manual_folder", nargs='?', help="Path to folder with manual files (ground truth)")
parser.add_argument("--output_dir", default=None, help="Output folder for plots (default: project data_dir)")
parser.add_argument("--top_percent", type=float, default=0.65, help="Upper percentage used for identification (default: 0.65)")
parser.add_argument("--iou_threshold", type=float, default=0.70, help="Minimum IoU threshold for identification (default: 0.70)")
args = parser.parse_args()

root = tk.Tk()
root.withdraw()

if not args.automatic_folder:
    print("Select the folder with AUTOMATIC files (containing logs_score.csv)...")
    args.automatic_folder = filedialog.askdirectory(title="Select AUTOMATIC folder")
    if not args.automatic_folder:
        print("No folder selected.")
        exit(1)

if not args.manual_folder:
    print("Select the folder with MANUAL files (ground truth)...")
    args.manual_folder = filedialog.askdirectory(title="Select MANUAL folder")
    if not args.manual_folder:
        print("No folder selected.")
        exit(1)

root.destroy()

# --- PATH SETUP ---
base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = args.output_dir if args.output_dir else os.path.join(os.path.dirname(base_dir), "data")

if not os.path.exists(data_dir):
    os.makedirs(data_dir)

print(f"\nAutomatic folder: {args.automatic_folder}")
print(f"Manual folder: {args.manual_folder}")
print(f"Output folder: {data_dir}")
print(f"Mode: upper {args.top_percent * 100:.0f}% for identification")
print(f"Identification IoU threshold: {args.iou_threshold * 100:.0f}%")


# --- UTILITY FUNCTIONS ---
def extract_top_points(points, prc=0.65):
    if len(points) == 0:
        return points

    z_min = np.min(points[:, 2])
    z_max = np.max(points[:, 2])
    z_range = z_max - z_min
    soglia_z = z_max - (z_range * prc)
    mask = points[:, 2] >= soglia_z
    return points[mask]


def calculate_iou_metric(pts_a, pts_m, res=0.01):
    all_p = np.vstack([pts_a, pts_m])
    x_min, y_min = all_p.min(axis=0) - 0.05
    x_max, y_max = all_p.max(axis=0) + 0.05
    w, h = int((x_max - x_min) / res) + 1, int((y_max - y_min) / res) + 1
    m1, m2 = np.zeros((h, w), dtype=bool), np.zeros((h, w), dtype=bool)
    for p, mask in [(pts_a, m1), (pts_m, m2)]:
        c = np.clip(((p[:, 0] - x_min) / res).astype(int), 0, w - 1)
        r = np.clip(((p[:, 1] - y_min) / res).astype(int), 0, h - 1)
        mask[r, c] = True
    union = np.logical_or(m1, m2).sum()
    return (np.logical_and(m1, m2).sum() / union if union > 0 else 0), m1, m2


def find_best_match_direct(automatic, manual_list, top_percent=0.65):
    auto_upper = extract_top_points(automatic, top_percent)
    auto_xy = auto_upper[:, :2]

    if len(auto_upper) < 50:
        return None, -1, None, None

    best_iou = -1
    best_idx = -1
    best_masks = (None, None)

    for idx_man, manual in enumerate(manual_list):
        man_upper = extract_top_points(manual, top_percent)
        man_xy = man_upper[:, :2]

        if len(man_upper) < 50:
            continue

        iou_tmp, m_a, m_m = calculate_iou_metric(auto_xy, man_xy)

        if iou_tmp > best_iou:
            best_iou = iou_tmp
            best_idx = idx_man
            best_masks = (m_a, m_m)

            if best_iou > 0.96:
                return best_idx, best_iou, m_a, m_m

    if best_iou > 0:
        return best_idx, best_iou, best_masks[0], best_masks[1]
    else:
        return None, -1, None, None


def iou_full_calc_direct(automatic, manual):
    auto_xy = automatic[:, :2]
    man_xy = manual[:, :2]

    iou, m_a, m_m = calculate_iou_metric(auto_xy, man_xy)
    return iou, m_a, m_m


def plot_validation(log_id, score, iou, mask_a, mask_m, output_dir, type, top_percent):
    cmap = ListedColormap(['#f0f0f0', '#e74c3c', '#3498db', '#2ecc71'])
    viz = np.zeros(mask_a.shape)
    viz[mask_m] += 1
    viz[mask_a] += 2

    plt.figure(figsize=(10, 8))
    plt.imshow(viz, origin='lower', cmap=cmap)

    if type == 'top':
        titolo = f"LOG VALIDATION {log_id} (TOP {top_percent * 100:.0f}%)\nScore: {score:.4f} | IoU: {iou:.2%}"
        output_path = os.path.join(output_dir, f"log_validation_{log_id}_iou_top_{iou:.3f}.png")
    else:
        titolo = f"LOG VALIDATION {log_id} (FULL)\nScore: {score:.4f} | IoU: {iou:.2%}"
        output_path = os.path.join(output_dir, f"log_validation_{log_id}_iou_full_{iou:.3f}.png")

    plt.title(titolo)
    plt.axis('off')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


# --- DATA LOADING ---
csv_path = os.path.join(args.automatic_folder, "logs_score.csv")
if not os.path.exists(csv_path):
    print(f"ERROR: File {csv_path} not found!")
    exit(1)

automatic_with_score = []
with open(csv_path, 'r') as f:
    reader = csv.DictReader(f, delimiter=';')
    for row in reader:
        id_log = int(row['id'])
        score = float(row['score'])
        file_path = os.path.join(args.automatic_folder, f"log_{id_log}.ply")
        if os.path.exists(file_path):
            automatic_with_score.append({
                'id': id_log,
                'score': score,
                'file': file_path
            })

automatic_with_score.sort(key=lambda x: x['score'], reverse=True)
print(f"Found {len(automatic_with_score)} automatic logs.")

manual_files = glob.glob(os.path.join(args.manual_folder, "*.ply"))
if not manual_files:
    print(f"ERROR: No .ply files found in {args.manual_folder}")
    exit(1)

print("Loading manual files into memory...")
manual_points = []
for file_man in manual_files:
    try:
        pcd_man = o3d.io.read_point_cloud(file_man)
        points = np.asarray(pcd_man.points)
        manual_points.append(points)
    except Exception as e:
        print(f"ERROR loading {file_man}: {e}")
        manual_points.append(None)

print(f"Found {len(manual_files)} manual logs (ground truth).")

# --- MATCHING ---
print("\nStarting automatic-to-manual matching...")
start_time = time.time()

manual_available = list(range(len(manual_files)))
associations = []

for auto in automatic_with_score:
    print(f"\nProcessing automatic log {auto['id']} (score: {auto['score']:.4f})...")

    if len(manual_available) == 0:
        print("  -> No manual logs left available.")
        break

    try:
        pcd_auto = o3d.io.read_point_cloud(auto['file'])
        auto_points_full = np.asarray(pcd_auto.points)
    except Exception as e:
        print(f"  -> ERROR loading automatic file: {e}")
        continue

    manual_to_test = [(idx, manual_points[idx]) for idx in manual_available if manual_points[idx] is not None]

    if not manual_to_test:
        print("  -> No valid manual logs available.")
        continue

    # STEP 1: Identification using the upper part.
    print(f"  Running direct identification on {len(manual_to_test)} manual logs...")

    best_idx_rel, iou_ident, m_a_top, m_m_top = find_best_match_direct(
        auto_points_full,
        [points for _, points in manual_to_test],
        top_percent=args.top_percent
    )

    if best_idx_rel is None:
        print(f"  -> No valid match found.")
        continue

    best_idx_absolute = manual_to_test[best_idx_rel][0]
    manual_name = os.path.basename(manual_files[best_idx_absolute])
    manual_points_full = manual_points[best_idx_absolute]

    # STEP 2: Full IoU calculation.
    iou_full, m_a_full, m_m_full = iou_full_calc_direct(
        auto_points_full,
        manual_points_full
    )

    if iou_ident >= args.iou_threshold:
        manual_available.remove(best_idx_absolute)

        # Save top plot.
        plot_top = plot_validation(
            auto['id'],
            auto['score'],
            iou_ident,
            m_a_top, m_m_top,
            data_dir,
            'top',
            args.top_percent
        )

        # Save full plot.
        plot_full = plot_validation(
            auto['id'],
            auto['score'],
            iou_full,
            m_a_full, m_m_full,
            data_dir,
            'full',
            args.top_percent
        )

        associations.append({
            'id_auto': auto['id'],
            'score_auto': auto['score'],
            'manual_file': manual_name,
            'iou_ident': iou_ident,
            'iou_full': iou_full
        })

        print(f"  >>> MATCHED: Auto {auto['id']} -> {manual_name}")
        print(f"      IoU(identification): {iou_ident:.2%} >= {args.iou_threshold * 100:.0f}%")
        print(f"      IoU(full): {iou_full:.2%}")
    else:
        print(f"  >>> NOT MATCHED: identification IoU {iou_ident:.2%} < {args.iou_threshold * 100:.0f}%")

# --- FINAL REPORT ---
end_time = time.time()
print(f"\n{'=' * 60}")
print(f"MATCHING COMPLETED in {end_time - start_time:.2f} seconds")
print(f"{'=' * 60}")
print(f"Total automatic logs: {len(automatic_with_score)}")
print(f"Matched logs: {len(associations)}")
print(f"Unmatched manual logs: {len(manual_available)}")
print(f"Unmatched automatic logs: {len(automatic_with_score) - len(associations)}")

report_path = os.path.join(data_dir, "log_associations.csv")
with open(report_path, 'w', newline='') as f:
    writer = csv.writer(f, delimiter=';')
    writer.writerow(['id_auto', 'score_auto', 'manual_file', 'iou_ident', 'iou_full'])
    for ass in associations:
        writer.writerow([
            ass['id_auto'],
            f"{ass['score_auto']:.4f}",
            ass['manual_file'],
            f"{ass['iou_ident']:.4f}",
            f"{ass['iou_full']:.4f}"
        ])

print(f"\nReport saved in: {report_path}")

if associations:
    iou_avg_ident = np.mean([a['iou_ident'] for a in associations])
    iou_avg_full = np.mean([a['iou_full'] for a in associations])

    print(f"\nSTATISTICS:")
    print(f"  Mean identification IoU: {iou_avg_ident:.2%}")
    print(f"  Mean FULL IoU: {iou_avg_full:.2%}")
    print(f"  Best FULL IoU: {max([a['iou_full'] for a in associations]):.2%}")
    print(f"  Worst FULL IoU: {min([a['iou_full'] for a in associations]):.2%}")
