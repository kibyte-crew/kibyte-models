"""Converts the ONNX files in onnx/ into out/yunet.tflite and out/sface.tflite."""
import shutil
import subprocess

JOBS = [
    ("face_detection_yunet_2023mar", "flatbuffer_direct", "float32", "yunet.tflite"),
    # The default backend's 16-bit SFace fails to load in the runtime, this one works.
    ("face_recognition_sface_2021dec", "tf_converter", "float16", "sface.tflite"),
]

for name, backend, precision, target in JOBS:
    work = f"out/work/{name}"
    subprocess.run(["onnx2tf", "-i", f"onnx/{name}.onnx", "-o", work, "-tb", backend], check=True)
    shutil.copy(f"{work}/{name}_{precision}.tflite", f"out/{target}")
