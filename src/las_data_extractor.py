# (2)
#
#

import matplotlib.pyplot as plt
import numpy as np
import laspy
import cv2
import os
import sys
import argparse

# --- ARGUMENT HANDLING ---
parser = argparse.ArgumentParser()
parser.add_argument("las_path", help="Path to the .las file")
parser.add_argument("--mode", default="SAM_CLASSIC", help="Mode: SAM_CLASSIC or LANG_SAM")
parser.add_argument(
    "--renderer",
    choices=["auto", "open3d", "headless"],
    default="auto",
    help="Renderer used to generate the 2D view",
)
args = parser.parse_args()

las_path = args.las_path
mode = args.mode

# --- PATH SETUP ---
base_dir = os.path.dirname(os.path.abspath(__file__))
project_data_dir = os.path.abspath(os.path.join(base_dir, "..", "data"))
sample_name = os.path.splitext(os.path.basename(las_path))[0]
data_dir = os.path.join(project_data_dir, "output", sample_name)
print(f"Output directory: {data_dir}")

print(f"Loading point cloud in mode: {mode}...")

try:
    las = laspy.read(las_path)
    points = np.vstack((las.x, las.y, las.z)).transpose()
except Exception as e:
    print(f"ERROR while reading LAS file: {e}")
    sys.exit(1)

# Compute offset to center the point cloud.
offset = np.mean(points, axis=0)
points -= offset
# --- COLORING LOGIC ---
# Compute ground level for background subtraction
z_values = points[:, 2]

# Try to use LAS classification if available (Ground is typically class 2)
try:
    classification = np.array(las.classification)
    # Class 2 is standard for Ground
    ground_indices = np.where(classification == 2)[0]
    if len(ground_indices) > (len(points) * 0.05): # Only use if significant points are classified as ground
        print(f"Using LAS classification for ground removal ({len(ground_indices)} points)...")
        floor_mask = (classification == 2)
    else:
        raise AttributeError("No significant ground classification found")
except:
    # Fallback to height-based percentile if classification is missing or insufficient
    z_ground = np.percentile(z_values, 5) # Use 5th percentile for a more stable base
    # Threshold to identify ground points (increased to 20cm to handle minor terrain variations)
    floor_mask = z_values < (z_ground + 0.20)
    print(f"Using height-based ground removal (threshold: {z_ground + 0.20:.2f}m)...")

if mode == "SAM_CLASSIC":
    print("Applying MAGMA color map (high contrast)...")
    z_min = np.percentile(z_values, 1)
    z_max = np.percentile(z_values, 99)
    z_norm = np.clip((z_values - z_min) / (z_max - z_min + 1e-7), 0, 1)
    colors = plt.get_cmap('magma')(z_norm)[:, :3]

else:  # LANG_SAM
    try:
        if hasattr(las, 'red'):
            print("Using original RGB colors from the LAS file...")
            r = np.array(las.red) / 65535.0
            g = np.array(las.green) / 65535.0
            b = np.array(las.blue) / 65535.0
            colors = np.vstack((r, g, b)).transpose()
        else:
            raise AttributeError("No RGB data found")
    except:
        print("RGB colors not found. Using height-based grayscale...")
        z_norm = np.clip((z_values - z_ground) / (np.ptp(z_values) + 1e-7), 0, 1)
        colors = np.column_stack((z_norm, z_norm, z_norm))

# Apply background subtraction to both modes.
# Force all points identified as floor to black.
colors[floor_mask] = [0, 0, 0]

# For LANG_SAM, slightly boost the remaining points to improve contrast against black background
if mode == "LANG_SAM":
    colors[~floor_mask] = np.clip(colors[~floor_mask] * 1.2, 0, 1)

def render_with_open3d(points, colors):
    print("Generating Open3D nadir view...")
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ["GLFW_PLATFORM"] = "x11"
    os.environ["XDG_SESSION_TYPE"] = "x11"
    os.environ["GDK_BACKEND"] = "x11"
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
    os.environ["__GLX_VENDOR_LIBRARY_NAME"] = "mesa"

    import open3d as o3d

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    vis = o3d.visualization.Visualizer()
    window_created = vis.create_window(
        window_name=f"Nadir Capture - {mode}",
        width=1920,
        height=1080,
        visible=True,
    )
    if not window_created:
        vis.destroy_window()
        raise RuntimeError("Open3D could not create a visualization window.")

    vis.add_geometry(pcd)
    render_option = vis.get_render_option()
    if render_option is None:
        vis.destroy_window()
        raise RuntimeError("Open3D render options are unavailable.")

    render_option.background_color = np.array([0, 0, 0])

    ctr = vis.get_view_control()
    bbox = pcd.get_axis_aligned_bounding_box()
    center = bbox.get_center()
    render_option.point_size = max(0.5, 20.0 / max(bbox.get_extent()))

    ctr.set_front([0, 0, 1])
    ctr.set_lookat(center)
    ctr.set_up([0, -1, 0])
    ctr.set_zoom(0.7)

    vis.poll_events()
    vis.update_renderer()

    image_float = vis.capture_screen_float_buffer(True)
    depth_float = vis.capture_depth_float_buffer(True)
    params = ctr.convert_to_pinhole_camera_parameters()
    vis.destroy_window()

    image = (np.asarray(image_float) * 255).astype(np.uint8)
    depth = np.asarray(depth_float)
    camera_data = {
        "intrinsic": params.intrinsic.intrinsic_matrix,
        "extrinsic": params.extrinsic,
        "projection": "open3d_pinhole",
    }
    return image, depth, camera_data, None


def render_headless(points, colors):
    print("Generating headless nadir view...")
    height, width = 1080, 1920
    image = np.zeros((height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), np.nan, dtype=np.float32)

    xy_min = points[:, :2].min(axis=0)
    xy_max = points[:, :2].max(axis=0)
    xy_extent = np.maximum(xy_max - xy_min, 1e-6)
    scale = min((width - 1) / xy_extent[0], (height - 1) / xy_extent[1]) * 0.90
    xy_center = (xy_min + xy_max) / 2.0

    x_pixels = np.round((points[:, 0] - xy_center[0]) * scale + (width / 2.0)).astype(np.int32)
    y_pixels = np.round((height / 2.0) - (points[:, 1] - xy_center[1]) * scale).astype(np.int32)

    in_image = (x_pixels >= 0) & (x_pixels < width) & (y_pixels >= 0) & (y_pixels < height)
    valid_indices = np.where(in_image)[0]

    # Draw low points first and high points last so visible upper surfaces dominate each pixel.
    draw_order = valid_indices[np.argsort(points[valid_indices, 2])]
    color_uint8 = np.clip(colors * 255, 0, 255).astype(np.uint8)

    image[y_pixels[draw_order], x_pixels[draw_order]] = color_uint8[draw_order]
    depth[y_pixels[draw_order], x_pixels[draw_order]] = points[draw_order, 2]

    camera_data = {
        "intrinsic": np.eye(3),
        "extrinsic": np.eye(4),
        "projection": "orthographic_topdown",
        "image_width": width,
        "image_height": height,
        "scale": scale,
        "xy_center": xy_center,
    }
    point_pixel_map = {
        "point_indices": valid_indices,
        "x_pixels": x_pixels[valid_indices],
        "y_pixels": y_pixels[valid_indices],
    }
    return image, depth, camera_data, point_pixel_map


if args.renderer in ("auto", "open3d"):
    try:
        image_np, depth_np, camera_data, point_pixel_map = render_with_open3d(points, colors)
    except Exception as e:
        if args.renderer == "open3d":
            print(f"ERROR: Open3D renderer failed: {e}")
            sys.exit(1)
        print(f"WARNING: Open3D renderer failed: {e}")
        image_np, depth_np, camera_data, point_pixel_map = render_headless(points, colors)
else:
    image_np, depth_np, camera_data, point_pixel_map = render_headless(points, colors)

# Save data.
np.save(os.path.join(data_dir, "color_data.npy"), image_np)
np.save(os.path.join(data_dir, "depth_data.npy"), depth_np)
np.savez(os.path.join(data_dir, "camera_params.npz"), **camera_data)
point_pixel_map_path = os.path.join(data_dir, "point_pixel_map.npz")
if point_pixel_map is not None:
    np.savez(point_pixel_map_path, **point_pixel_map)
elif os.path.exists(point_pixel_map_path):
    os.remove(point_pixel_map_path)
np.save(os.path.join(data_dir, "offset.npy"), offset)

# Save PNG preview.
cv2.imwrite(os.path.join(data_dir, "color_preview.png"), cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))

print(f"Success! View saved in {data_dir}.")
