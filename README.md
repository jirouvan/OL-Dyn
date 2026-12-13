# OL-Dyn

> **Learning to correct local surface normals for markerless UAV landing on moving targets**
>
> Zhongtian Wang and Yiquan Wu

## Abstract

Markerless UAV landing on a moving target requires identifying potential contact surfaces and estimating how tilt varies across them. OpenLanding-Dyn evaluates both tasks using four consecutive frames. Our estimator fits a plane within 5 cm of each query, corrects its normal using image features, then combines aligned normals across visible frames. Success@5° requires the correct surface class and a tilt error of at most 5°. Missed and invalid estimates count as failures.

## Results

Simulated validation split used for checkpoint selection, 64 sequences, seed 17.

| Estimator | Success@5° ↑ | Conditional MAE ↓ |
| --- | ---: | ---: |
| Motion-compensated normal fusion | 44.68% | 7.72° |
| Tangent-plane rotation (20 epochs) | 81.65% | 2.51° |
| Full estimator (epoch 35) | **83.87%** | **2.10°** |

Success averages the eight scene families equally. MAE pools valid, class-correct pixels. Spatial weighting improved mean success but reduced it in both moving-target subsets.

## Quick start

Use Python 3.11 or 3.12. From the repository root, run

```bash
python -m pip install -e ".[test]"
python -m oldyn
python -m pytest -q
```

The CPU example checks all three heads on a synthetic 12° plane at initialization. The first three frames warm up the tracker. The fourth should yield 3,072 valid pixels.

<details>
<summary>Training and inference on your own sequences</summary>

This code release excludes images, labels and model weights. Reproducing the reported scores requires the original validation data and frozen models. The original validation frames are no longer available.
通过网盘分享的文件：OL-Dyn.7z
链接: https://pan.baidu.com/s/1rsi15FQiqrI1aMjUQlnDFA 提取码: 2026 
--来自百度网盘超级会员v8的分享

For RGB input, install `.[rgb]` and [MapAnything](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9). Supply a five-class SegFormer-B2 checkpoint with its image processor and the [MapAnything weights](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a). See [the input format](oldyn/prepare.py) and [supervision fields](oldyn/training.py).

```bash
python -m oldyn.prepare train cache/train --segformer SEG_DIR --mapanything MAP_DIR
python -m oldyn.prepare validation cache/val --segformer SEG_DIR --mapanything MAP_DIR
python -m oldyn.fit train cache/train validation cache/val runs/full
python -m oldyn --inputs cache/val/SEQUENCE_ID --weights runs/full/best.safetensors --output predictions
```

Omit `--weights` for normal fusion. Each input directory holds one sequence of chronologically named NPZ files. [Scoring](oldyn/metrics.py) uses separate reference arrays.

</details>
