# (3)
# Applies the SAM or Lang-SAM model.
#

import numpy as np
import cv2
import torch
import open3d as o3d
import os
import glob
import sys
import argparse
import csv
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# --- ARGUMENT HANDLING ---
parser = argparse.ArgumentParser()
parser.add_argument("las_path", help="Path to the .las file")
parser.add_argument("--mode", default="SAM_CLASSIC", help="SAM_CLASSIC or LANG_SAM")
args = parser.parse_args()

# --- PATH SETUP ---
base_dir = os.path.dirname(os.path.abspath(__file__))
project_data_dir = os.path.abspath(os.path.join(base_dir, "..", "data"))
sample_name = os.path.splitext(os.path.basename(args.las_path))[0]
data_dir = os.path.join(project_data_dir, "output", sample_name)
model_dir = os.path.abspath(os.path.join(base_dir, "..", "model"))
checkpoint_path = os.path.join(model_dir, "sam_vit_h_4b8939.pth")

print(f"Output directory: {data_dir}")

# Clean previous files.
for f in glob.glob(os.path.join(data_dir, "log_*")):
    try:
        os.remove(f)
    except:
        pass

# --- LOAD COMMON DATA ---
print(f"Loading data for mode: {args.mode}...")

# Load the original point cloud.
print("Loading original point cloud...")
try:
    import laspy

    las = laspy.read(args.las_path)
    points_original = np.vstack((las.x, las.y, las.z)).transpose()
    
    # Extract original colors.
    if hasattr(las, 'red'):
        print("Original colors found in the LAS file.")
        r = np.array(las.red) / 65535.0
        g = np.array(las.green) / 65535.0
        b = np.array(las.blue) / 65535.0
        colors_original = np.vstack((r, g, b)).transpose()
    else:
        print("WARNING: RGB colors not found in the LAS file. Using default white.")
        colors_original = np.ones((len(points_original), 3))
except Exception as e:
    print(f"ERROR while reading LAS file: {e}")
    sys.exit(1)

# Load the offset applied while generating the view.
offset = np.load(os.path.join(data_dir, "offset.npy"))
print(f"Loaded offset: {offset}")

# Load camera data.
image_np = np.load(os.path.join(data_dir, "color_data.npy"))
depth_np = np.load(os.path.join(data_dir, "depth_data.npy"))
params = np.load(os.path.join(data_dir, "camera_params.npz"))
projection_type = params.get("projection", "open3d_pinhole")

h, w, _ = image_np.shape
print(f"Loaded image: {w}x{h} ({projection_type})")

# --- PREPARE PIXEL-TO-POINTS MAP ---
pixel_to_points = {}
points_camera = None

if projection_type == "orthographic_topdown":
    print("Building pixel -> 3D points map (orthographic)...")
    map_path = os.path.join(data_dir, "point_pixel_map.npz")
    if os.path.exists(map_path):
        m = np.load(map_path)
        x_pix = m["x_pixels"]
        y_pix = m["y_pixels"]
        indices = m["point_indices"]
        for x, y, idx in zip(x_pix, y_pix, indices):
            key = (x, y)
            if key not in pixel_to_points:
                pixel_to_points[key] = []
            pixel_to_points[key].append(idx)
        
        # In orthographic top-down, Z in camera space is the centered Z.
        points_centered = points_original - offset
        points_camera = points_centered.copy()
    else:
        print("ERROR: point_pixel_map.npz not found for orthographic projection.")
        sys.exit(1)

else: # open3d_pinhole
    print("Building pixel -> 3D points map (pinhole)...")
    intrinsic = params['intrinsic']
    extrinsic = params['extrinsic']
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    points_centered = points_original - offset
    points_homo = np.hstack([points_centered, np.ones((len(points_centered), 1))])
    points_camera = (extrinsic @ points_homo.T).T
    points_camera = points_camera[:, :3]

    valid_camera = points_camera[:, 2] > 0
    points_camera_valid = points_camera[valid_camera]

    x_proj = (points_camera_valid[:, 0] * fx / points_camera_valid[:, 2]) + cx
    y_proj = (points_camera_valid[:, 1] * fy / points_camera_valid[:, 2]) + cy

    x_int = np.round(x_proj).astype(int)
    y_int = np.round(y_proj).astype(int)
    in_image = (x_int >= 0) & (x_int < w) & (y_int >= 0) & (y_int < h)
    x_int = x_int[in_image]
    y_int = y_int[in_image]
    indici_originali = np.where(valid_camera)[0][in_image]
    for x, y, idx_point in zip(x_int, y_int, indici_originali):
        key = (x, y)
        if key not in pixel_to_points:
            pixel_to_points[key] = []
        pixel_to_points[key].append(idx_point)

print(f"Map created: {len(pixel_to_points)} pixels covered.")


# --- MODEL 1: SAM CLASSIC ---
def run_sam_classic(image):
    print("Initializing SAM Classic (Automatic Mask Generator)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
        sam.to(device=device)

        # FIXME: starting values 48, 0.92, 0.92, 1800
        mask_generator = SamAutomaticMaskGenerator(
            model=sam,
            points_per_side=48,
            pred_iou_thresh=0.90,
            stability_score_thresh=0.90,
            min_mask_region_area=1800
        )

        return mask_generator.generate(image)

    except RuntimeError as e:
        if "indices" in str(e) or "CUDA" in str(e):
            print(f"\033[31mWARNING: GPU error on the current file. Switching to CPU...\033[0m")
            sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
            sam.to(device="cpu")
            mask_generator = SamAutomaticMaskGenerator(
                model=sam,
                points_per_side=48,
                pred_iou_thresh=0.90,
                stability_score_thresh=0.90,
                min_mask_region_area=1800
            )
            return mask_generator.generate(image)
        else:
            raise e


# --- MODEL 2: LANG-SAM ---
def run_lang_sam(image):
    print("Initializing Lang-SAM (Text-to-Segmentation)...")
    from lang_sam import LangSAM
    from PIL import Image

    model = LangSAM()
    image_pil = Image.fromarray(image).convert("RGB")

    text_prompt = "single wood log . single wood stick . single stick . single log"
    results = model.predict([image_pil], [text_prompt], box_threshold=0.20, text_threshold=0.20) # FIXME: original values box_threshold=0.25, text_threshold=0.20

    formatted_masks = []
    masks_data = results[0]['masks']
    boxes_data = results[0]['boxes']
    scores_data = results[0]['scores']
    num_masks = masks_data.shape[0] if hasattr(masks_data, 'shape') else len(masks_data)

    for i in range(num_masks):
        m = masks_data[i]
        if hasattr(m, 'cpu'): m = m.cpu().numpy()

        b = boxes_data[i]
        if hasattr(b, 'cpu'): b = b.cpu().numpy()

        s = scores_data[i]
        if hasattr(s, 'item'): s = s.item()

        formatted_masks.append({
            'segmentation': m.astype(bool),
            'area': np.sum(m),
            'bbox': [b[0], b[1], b[2] - b[0], b[3] - b[1]],
            'score': s
        })
    return formatted_masks


# --- SELECTED EXECUTION ---
if args.mode == "SAM_CLASSIC":
    masks = run_sam_classic(image_np)
else:
    masks = run_lang_sam(image_np)

# --- FILTERING, EXTRACTION, AND PROJECTION LOGIC ---
print(f"Processing masks and reprojecting to 3D...")
# FIXME: initial values 0.10 e 0.0010
max_area_consentita = (h * w) * 0.05
min_area_consentita = (h * w) * 0.002

overlay_all = image_np.copy()
count_logs = 0
report_score = []
all_logs_pcd = [] # List for the final combined point cloud.

# Sort masks by confidence.
if args.mode == "SAM_CLASSIC":
    masks = sorted(masks, key=(lambda x: x['predicted_iou']), reverse=True)
else:
    masks = sorted(masks, key=(lambda x: x['score']), reverse=True)

canvas_occupied = np.zeros((h, w), dtype=bool)

for i, mask_data in enumerate(masks):
    mask = mask_data['segmentation']
    
    # NEW: Morphological closing to fill small holes and "clean" the mask
    # Increased kernel to 15x15 to handle larger gaps
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    
    area = np.sum(mask)

    # Area filter.
    if area > max_area_consentita or area < min_area_consentita:
        continue

    # Check mask overlap and keep the one with higher confidence.
    overlap = np.logical_and(canvas_occupied, mask).sum() / area
    if overlap > 0.25:
        continue


    # Retrieve score based on the selected model.
    if args.mode == "SAM_CLASSIC":
        score = mask_data.get('predicted_iou', 0.0)
    else:
        score = mask_data.get('score', 0.0)

    v, u = np.where(mask > 0)

    # Find the indices of 3D points that fall into these pixels.
    point_indices = []
    point_depths = []

    # Get surface depth for the entire mask to handle neighborhood search consistently
    # We use the depth of the specific pixel being processed.

    for u_pix, v_pix in zip(u, v):
        # Search in a 3x3 neighborhood to fill gaps in sparse point clouds
        for du in [-1, 0, 1]:
            for dv in [-1, 0, 1]:
                uu, vv = u_pix + du, v_pix + dv
                if 0 <= uu < w and 0 <= vv < h:
                    key = (uu, vv)
                    if key in pixel_to_points:
                        surface_z = depth_np[v_pix, u_pix]
                        
                        for idx_point in pixel_to_points[key]:
                            point_z = points_camera[idx_point, 2]
                            
                            # DEPTH FILTER: Only take points within 1.0m of the visible surface
                            # This removes extreme vertical noise while keeping the full log.
                            if projection_type == "open3d_pinhole":
                                if abs(point_z - surface_z) < 1.0:
                                    point_indices.append(idx_point)
                                    point_depths.append(point_z)
                            else:
                                if abs(point_z - surface_z) < 1.0:
                                    point_indices.append(idx_point)
                                    point_depths.append(point_z)

    point_indices = np.array(point_indices)
    point_depths = np.array(point_depths)

    # Unique-point filter.
    if len(np.unique(point_indices)) < 10:
        continue

    # Compute depth metrics.
    if len(point_depths) > 0:
        z_range = np.max(point_depths) - np.min(point_depths)
        z_std = np.std(point_depths)
        z_media = np.mean(point_depths)
    else:
        continue

    # Thickness filter, adaptive based on distance.
    soglia_range = max(0.05, z_media * 0.02) # FIXME: original value max(0.05, z_media * 0.02)
    
    # NEW: Reject very flat objects (potential ground patches)
    # A log should have a z_range roughly comparable to its cross-section width.
    # If z_range is very small compared to the lateral extent (estimated from sqrt(area)), it's likely ground.
    lateral_extent = np.sqrt(area)
    # This is a heuristic: adjust 0.05 if too aggressive
    is_flat = z_range < (lateral_extent * 0.0015) 

    if args.mode == "SAM_CLASSIC":
        # Increased z_std threshold from 0.02 to 0.10 to ensure the object has a log-like cylindrical height distribution
        if z_range < soglia_range or z_std < 0.10 or is_flat:
            if is_flat:
                print(f"DEBUG: Rejected flat object (potential ground) | z_range: {z_range:.3f}m | area: {area}")
            elif z_std < 0.10:
                print(f"DEBUG: Rejected low-variance object (potential ground) | z_std: {z_std:.3f}m | area: {area}")
            continue

    # Color filter.
    pixel_values = image_np[mask]
    if np.mean(pixel_values) < 80 and args.mode == "SAM_CLASSIC":
        continue

    # Valid mask.
    unique_points = np.unique(point_indices)
    points_3d_centered = (points_original - offset)[unique_points]
    points_3d_original = points_3d_centered + offset

    count_logs += 1

    canvas_occupied = np.logical_or(canvas_occupied, mask)
    # Add data to the report.
    report_score.append({'id': count_logs, 'score': round(float(score), 4)})

    print(f"DEBUG: log {count_logs} | area: {area} | points: {len(points_3d_original)} | mean_z: {z_media:.2f}m | z_range: {z_range:.3f}m | z_std: {z_std:.3f}m")

    # Save log as .ply with original colors.
    log_pcd = o3d.geometry.PointCloud()
    log_pcd.points = o3d.utility.Vector3dVector(points_3d_original)
    log_pcd.colors = o3d.utility.Vector3dVector(colors_original[unique_points])
    o3d.io.write_point_cloud(os.path.join(data_dir, f"log_{count_logs}.ply"), log_pcd)
    all_logs_pcd.append(log_pcd)


    # Cropped preview.
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) > 0:
        x_b, y_b, w_b, h_b = cv2.boundingRect(contours[0])
        pad = 20
        y1, y2 = max(0, y_b - pad), min(h, y_b + h_b + pad)
        x1, x2 = max(0, x_b - pad), min(w, x_b + w_b + pad)
        img_crop = image_np[y1:y2, x1:x2].copy()
        cv2.imwrite(os.path.join(data_dir, f"log_{count_logs}_view.png"),
                    cv2.cvtColor(img_crop, cv2.COLOR_RGB2BGR))

        color = np.random.randint(0, 255, (3,)).tolist()
        cv2.drawContours(overlay_all, contours, -1, color, 3)
        cv2.putText(overlay_all, f"ID:{count_logs}", (int(u.mean()), int(v.mean())),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

# --- WRITE CSV FILE ---
csv_path = os.path.join(data_dir, "logs_score.csv")
with open(csv_path, mode='w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['id', 'score'], delimiter=';')
    writer.writeheader()
    for item in report_score:
        writer.writerow(item)

cv2.imwrite(os.path.join(data_dir, "mask_check_all.png"), cv2.cvtColor(overlay_all, cv2.COLOR_RGB2BGR))

# Save combined point cloud of all logs.
if all_logs_pcd:
    combined_pcd = o3d.geometry.PointCloud()
    for p in all_logs_pcd:
        combined_pcd += p
    combined_pcd_path = os.path.join(data_dir, "segmented_cloud_all.ply")
    o3d.io.write_point_cloud(combined_pcd_path, combined_pcd)
    print(f"Combined point cloud saved: {combined_pcd_path}")

print(f"Finished. Method: {args.mode}. Extracted {count_logs} logs.")
print(f"Score report saved in: {csv_path}")
