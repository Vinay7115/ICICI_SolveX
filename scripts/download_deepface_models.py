import os
import sys

# Optional dependencies for DeepFace are kept in requirements-runtime.txt
# This script is executed during `docker build` to download the heavy ML models 
# (VGG-Face and Facenet) into the Docker Image itself, avoiding the 500MB download on cold starts.

try:
    from deepface import DeepFace
except ImportError:
    print("DeepFace not installed. Skipping model download.")
    sys.exit(0)

def main():
    print("Downloading DeepFace weights into Docker Image...")
    try:
        # Building the models triggers the download into ~/.deepface/weights/
        DeepFace.build_model("VGG-Face")
        DeepFace.build_model("Facenet")
        # Initialize detector backends just in case they download weights too
        DeepFace.build_model("retinaface")
        print("Successfully downloaded DeepFace weights.")
    except Exception as e:
        print(f"Error downloading DeepFace weights: {e}")
        # We don't exit with 1 because we don't want to break the docker build if deepface fails

if __name__ == "__main__":
    main()
