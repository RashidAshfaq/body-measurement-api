#!/usr/bin/env bash
# Downloads the MediaPipe Pose Landmarker (lite) model bundle used by
# app/services/pose_estimation.py. Run this once after cloning the repo.
set -e

MODEL_DIR="$(dirname "$0")/../models"
mkdir -p "$MODEL_DIR"

MODEL_URL="https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
MODEL_PATH="$MODEL_DIR/pose_landmarker_lite.task"

echo "Downloading pose landmarker model to $MODEL_PATH ..."
curl -L "$MODEL_URL" -o "$MODEL_PATH"
echo "Done."
