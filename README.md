# KiByte models

Model files that KiByte Crew apps download. Each set has its own release.

## Nook face recognition

The face models the [Nook](https://github.com/kibyte-crew/nook) app downloads when face recognition is turned on. Model set `yunet+sface-1`, release `nook-faces-v1`.

| File | Bytes | SHA-256 | Converted from | Licence |
|---|---|---|---|---|
| `yunet.tflite` (32-bit) | 236564 | `43c65782ae622ea5aefc97632f2c69033fb8a314469e4c30703c88f9907cc380` | `face_detection_yunet_2023mar.onnx` | MIT |
| `sface.tflite` (16-bit) | 19312692 | `9393ae534cae74199d37d185436f41c0f32d0183a1e97bb1355b0396865c9d34` | `face_recognition_sface_2021dec.onnx` | Apache 2.0 |

Both originals come from [opencv_zoo](https://github.com/opencv/opencv_zoo). Licence texts are in `LICENSES/`. The files here are converted copies, not the originals; nothing was retrained. The scripts in this repository are MIT licensed (`LICENSE`); the models keep their own licences.

Source checksums:

- YuNet: `80212ef4f184759f9a2b4a404e7e2012fe0d154c09d68576ca5cc864e3f56d3b`
- SFace: `900c6e107f9f43cbfafdcb92b1fb0d1710694a1324e8f327e365ed1e567d1ada`

### Open question: SFace's training data

The published SFace weights do not say which data they were trained on. The datasets named in the SFace paper (CASIA-WebFace, VGGFace2, MS1MV2) are for research only, and MS-Celeb-1M, which MS1MV2 comes from, was withdrawn. See opencv_zoo issues
[313](https://github.com/opencv/opencv_zoo/issues/313), [318](https://github.com/opencv/opencv_zoo/issues/318),
[322](https://github.com/opencv/opencv_zoo/issues/322) and [323](https://github.com/opencv/opencv_zoo/issues/323).

### Using the files

**YuNet.** Input `1x640x640x3` float, **BGR**, values 0 to 255, nothing subtracted. The image is scaled to fit and placed top left on black.
Outputs, for strides 8, 16 and 32: `cls_N`, `obj_N`, `bbox_N` (4 per cell), `kps_N` (10 per cell). Decoding is in `verify.py`.

**SFace.** Input `1x112x112x3` float, **RGB**, values 0 to 255. Faces are aligned with a similarity transform of the five landmarks onto the template in `verify.py`.
Output 128 floats, not normalised.

### Rebuilding

Python 3.12. Put the two ONNX files in `onnx/`, then:

```sh
pip install -r requirements.txt
python convert.py
python fetch_samples.py
python verify.py out/yunet.tflite out/sface.tflite
```

A published release is never changed or deleted: installed apps download from it.
