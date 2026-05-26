import subprocess
import os

def run_script(script_name):
    print(f"\n=== Running {script_name} ===")
    result = subprocess.run(["python", script_name], capture_output=False)
    if result.returncode != 0:
        print(f"Error running {script_name}")
    else:
        print(f"Finished {script_name}")

if __name__ == "__main__":
    os.makedirs("outputs/detections", exist_ok=True)
    os.makedirs("outputs/sahi_detections", exist_ok=True)

    # Uncomment the next line if you have data.yaml and want evaluation
    # run_script("src/evaluate.py")
    run_script("src/inference.py")
    run_script("src/sahi_inference.py")
    run_script("src/geospatial.py")
    print("\nAll tasks completed. Check the outputs/ folder.")