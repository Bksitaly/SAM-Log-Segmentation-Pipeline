# (1)
# Manages the pipeline.
#

import os
import sys
import subprocess
import argparse
import shutil
from tkinter import filedialog, Tk

def run_pipeline(las_path, mode):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_data_dir = os.path.abspath(os.path.join(current_dir, "..", "data"))
    sample_name = os.path.splitext(os.path.basename(las_path))[0]
    output_dir = os.path.join(project_data_dir, "output", sample_name)

    # Clean previous output directory
    if os.path.exists(output_dir):
        print(f"\nCleaning old output directory: {output_dir}")
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    scripts = [
        "las_data_extractor.py",
        "sam_segmentation.py",
        "segmented_log_measurement.py"
    ]

    print(f"\nStarting pipeline in mode: [{mode}]")
    print(f"File: {os.path.basename(las_path)}")

    for script in scripts:
        script_path = os.path.join(current_dir, script)

        if not os.path.exists(script_path):
            print(f"ERROR: Script not found: {script}")
            return

        print(f"\n--- RUNNING: {script} ---")

        cmd = [sys.executable, script_path, las_path, "--mode", mode]

        result = subprocess.run(cmd, check=False)

        if result.returncode != 0:
            print(f"\nError in {script}. Pipeline stopped.")
            return

    print(f"\nPipeline {mode} completed successfully!")


def get_file_gui():
    try:
        root = Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen_file = filedialog.askopenfilename(title="Select .las file", filetypes=[("LAS file", "*.las")])
        root.destroy()
        return os.path.abspath(chosen_file) if chosen_file else None
    except Exception as e:
        print(f"WARNING: Could not open GUI file dialog: {e}")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Log Segmentation Pipeline")
    parser.add_argument("las_path", nargs="?", help="Path to the .las file (optional, opens GUI if omitted)")
    parser.add_argument("--mode", choices=["SAM_CLASSIC", "LANG_SAM"], default=None, help="Segmentation mode")
    args = parser.parse_args()

    if args.las_path:
        mode = args.mode if args.mode else "SAM_CLASSIC"
        run_pipeline(os.path.abspath(args.las_path), mode)
    else:
        current_mode = args.mode if args.mode else "SAM_CLASSIC"

        while True:
            print("\n" + "=" * 45)
            print(f"LOG SEGMENTATION")
            print(f"ACTIVE MODEL: [{current_mode}]")
            print("=" * 45)
            print("1. Run Pipeline (Extractor + SAM + Measurements)")
            print("2. Change Model (SAM Classic / Lang-SAM)")
            print("3. View 3D Point Cloud (las_viewer)")
            print("0. Exit")
            print("=" * 45)

            choice = input("Select option: ").strip()

            if choice == "1":
                chosen_file = get_file_gui()
                if chosen_file:
                    run_pipeline(chosen_file, current_mode)
                else:
                    print("No file selected or GUI unavailable. Use command line argument: python src/master.py <path_to_las>")

            elif choice == "2":
                current_mode = "LANG_SAM" if current_mode == "SAM_CLASSIC" else "SAM_CLASSIC"
                print(f"\nMode changed to: {current_mode}")

            elif choice == "3":
                chosen_file = get_file_gui()
                if chosen_file:
                    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "las_viewer.py"), chosen_file])
                else:
                    print("No file selected or GUI unavailable. Use command line: python src/las_viewer.py <path_to_las>")

            elif choice == "0":
                break
