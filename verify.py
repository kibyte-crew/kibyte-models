"""Checks that the TFLite files agree with OpenCV running the original ONNX files. Prints PASS or FAIL."""
import glob
import sys

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

YUNET_ONNX = "onnx/face_detection_yunet_2023mar.onnx"
SFACE_ONNX = "onnx/face_recognition_sface_2021dec.onnx"
SIZE = 640
SCORE = 0.9
NMS = 0.3
TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32
)


class Model:
    def __init__(self, path):
        self.net = Interpreter(model_path=path)
        self.net.allocate_tensors()
        self.input = self.net.get_input_details()[0]["index"]
        self.outputs = {d["name"]: d["index"] for d in self.net.get_output_details()}

    def run(self, image):
        self.net.set_tensor(self.input, image[None].astype(np.float32))
        self.net.invoke()
        return {name: self.net.get_tensor(index)[0] for name, index in self.outputs.items()}


def letterbox(image):
    """Scaled to fit 640x640, placed top left, the rest black."""
    scale = min(SIZE / image.shape[1], SIZE / image.shape[0])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    small = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
    canvas[: small.shape[0], : small.shape[1]] = small
    return canvas, scale


def decode(out):
    """Rows of x, y, w, h, five (x, y) landmarks, score, in input pixels."""
    rows = []
    for stride in (8, 16, 32):
        cells = SIZE // stride
        score = np.sqrt(np.clip(out[f"cls_{stride}"][:, 0], 0, 1) * np.clip(out[f"obj_{stride}"][:, 0], 0, 1))
        for i in np.nonzero(score >= SCORE)[0]:
            row, col = divmod(int(i), cells)
            box = out[f"bbox_{stride}"][i]
            cx, cy = (col + box[0]) * stride, (row + box[1]) * stride
            w, h = np.exp(box[2]) * stride, np.exp(box[3]) * stride
            marks = out[f"kps_{stride}"][i].reshape(5, 2)
            marks = (marks + [col, row]) * stride
            rows.append([cx - w / 2, cy - h / 2, w, h, *marks.ravel(), score[i]])
    if not rows:
        return np.empty((0, 15), np.float32)
    rows = np.array(rows, np.float32)
    keep = cv2.dnn.NMSBoxes(rows[:, :4].tolist(), rows[:, 14].tolist(), SCORE, NMS)
    return rows[np.array(keep).ravel()]


def iou(a, b):
    w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h)


def similarity(source, target):
    """Least-squares rotation, uniform scale and shift taking source points to target points."""
    s, t = source - source.mean(0), target - target.mean(0)
    norm = (s**2).sum()
    a = (s * t).sum() / norm
    b = (s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]).sum() / norm
    linear = np.array([[a, -b], [b, a]])
    shift = target.mean(0) - linear @ source.mean(0)
    return np.hstack([linear, shift[:, None]]).astype(np.float32)


def unit(v):
    return v / np.linalg.norm(v)


def main(yunet_path, sface_path):
    detector = cv2.FaceDetectorYN.create(YUNET_ONNX, "", (SIZE, SIZE), SCORE, NMS)
    recognizer = cv2.FaceRecognizerSF.create(SFACE_ONNX, "")
    yunet, sface = Model(yunet_path), Model(sface_path)
    images = faces = 0
    worst_iou, worst_cos, worst_own = 1.0, 1.0, 1.0
    failures = []
    for path in sorted(glob.glob("samples/*.jpg")):
        image = cv2.imread(path)
        canvas, _ = letterbox(image)
        _, reference = detector.detect(canvas)
        reference = [] if reference is None else reference
        ours = decode(yunet.run(canvas))  # BGR, 0-255, no mean
        images += 1
        if len(ours) != len(reference):
            failures.append(f"{path}: {len(reference)} faces in OpenCV, {len(ours)} in TFLite")
        for face in reference:
            faces += 1
            best = max((iou(face, o) for o in ours), default=0.0)
            worst_iou = min(worst_iou, best)
            aligned = recognizer.alignCrop(canvas, face)
            expected = unit(recognizer.feature(aligned).ravel())
            embed = lambda crop: unit(sface.run(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).popitem()[1])
            worst_cos = min(worst_cos, float(expected @ embed(aligned)))
            # The app aligns with its own code, so check that too.
            matrix = similarity(face[4:14].reshape(5, 2), TEMPLATE)
            own = cv2.warpAffine(canvas, matrix, (112, 112))
            worst_own = min(worst_own, float(expected @ embed(own)))
    print(f"images {images}, faces {faces}")
    print(f"worst box IoU {worst_iou:.4f}, worst embedding cosine {worst_cos:.4f}, with own alignment {worst_own:.4f}")
    for failure in failures:
        print(failure)
    ok = images >= 10 and faces >= 10 and not failures and worst_iou >= 0.95 and worst_cos >= 0.99
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
