# Log Segmentation and Volume Measurement (CNR Project)

**Developed by: Bijender Kumar**
**Consiglio Nazionale delle Ricerche (CNR), Italy**

This project provides an automated pipeline for the segmentation and measurement of tree logs from LAS point clouds, designed for automatic volume calculation.

---

# SAM & Lang-SAM LAS Segmentation Pipeline

Pipeline for automatic segmentation, visualization, and automatic measurement of tree logs from LAS point clouds using **Segment Anything Model (SAM)** and **Vision-Language (Lang-SAM)** models.

## Software Architecture

The project consists of the following functional modules:

**Main Pipeline Files**
* **`master.py`**: Orchestrator and entry point. Supports both interactive GUI and CLI arguments.
* **`las_data_extractor.py`**: Generates a 2D nadir view from LAS point clouds. Features an automatic headless fallback if Open3D visualization is unavailable.
* **`sam_segmentation.py`**: Performs zero-shot segmentation using SAM/Lang-SAM and reprojects 2D masks into clean 3D log models.
* **`segmented_log_measurement.py`**: Computes length, diameter, and volume for each segmented log.

**Utility & Validation Tools**
* **`manual_validation_tool.py`**: Interactive tool for manual measurements to create ground-truth data.
* **`segmented_log_comparator.py`**: Validates automatic results against manual measurements using IoU metrics.
* **`las_viewer.py`**: Fast 3D visualization for LAS files.

## Key Features & Optimizations

- **Robust Ground Removal**: Combines LAS classification (Class 2) and adaptive height percentiles to eliminate terrain false positives.
- **Enhanced 3D Reconstruction**: 
    - **Surface Depth Filtering**: Isolates the log body from vertical noise.
    - **Neighborhood Search**: Bridges gaps in sparse point clouds for solid surface generation.
    - **Morphological Processing**: Cleans segmentation masks to fix fragmentation.
- **Headless Support**: Fully compatible with WSL2 and remote servers via an automated orthographic rasterizer fallback.
- **Flexible Interface**: Supports interactive Tkinter dialogs or direct CLI batch processing.

## Pretrained Models
**! IMPORTANT !**

The **ViT-H** SAM checkpoint is required:

* **File**: `sam_vit_h_4b8939.pth`
* **Download**: [Official SAM Checkpoint (Meta AI)](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)
* **Location**: Place the file in the `model/` directory.

## Usage

### 1. Interactive Mode
Run the script without arguments to use the interactive menu and file selector:
```bash
python src/master.py
```

### 2. CLI / Headless Mode (Recommended for WSL2)
Process a file directly from the terminal without any GUI interaction:
```bash
python src/master.py path/to/your_file.las --mode SAM_CLASSIC
```

## Requirements

You can set up the environment using either Mamba/Conda or Pip:

**Using Mamba (Recommended for performance):**
```bash
mamba env create -f environment.yaml
mamba activate <env_name>
```

**Using Conda:**
```bash
conda env create -f environment.yaml
conda activate <env_name>
```

**Using Pip:**
```bash
pip install -r requirements.txt
```

**Dependencies:**
* `laspy~=2.6.1`
* `open3d~=0.19.0`
* `numpy~=2.2.6`
* `opencv-python~=4.12.0.88`
* `torch>=2.4.1`
* `torchvision>=0.19.1`
* `segment-anything~=1.0`
* `matplotlib~=3.10.8`
