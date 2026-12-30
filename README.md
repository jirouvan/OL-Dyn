# OpenLanding-Dyn: A benchmark for local surface tilt estimation during markerless UAV landing on moving targets

Zhongtian Wang and Yiquan Wu

## Abstract

Several views of a moving vehicle can agree on the wrong slope and reverse the apparent ranking of two landing sites. We introduce OpenLanding-Dyn, a benchmark for estimating local surface tilt during markerless unmanned aerial vehicle landing. Its 368 simulated sequences distinguish each candidate surface from the rigid body that carries it. We fit a reference plane within 5 cm of each query on the same surface. We ask whether a network should rotate the fitted normal or predict a new direction from the image and the local fit. Four decoders share the same inputs, training budget and motion compensation over four frames. Success requires the correct surface class and a tilt error of at most 5°. Missing estimates count as failures. Across all eligible pixels in 24 test sequences with a moving primary target, direct normal regression scored 85.07%, compared with 84.56% for an additive residual, 79.55% for tangent-plane rotation and 48.68% for geometric normal fusion. Direct regression led on moving targets, while the additive residual scored higher when the eight test families received equal weight. The largest reversal occurred on building roofs, where direct regression trailed by up to 8.88 percentage points. These results identify the choice of output representation as a source of tilt error even when the reconstruction and motion estimates remain fixed.

## Results

### Four normal decoders on the test set

Table 4 compares four decoders at epoch 20 against geometric normal fusion. All four used the same inputs, training budget, motion compensation and fusion rule. The geometric baseline fuses the fitted normals directly.

| Decoder | Added parameters | Moving targets ↑ | MAE ↓ | Moving bodies ↑ | Stationary targets ↑ | Family mean ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal fusion | 0 | 48.68% | 7.65° | 53.15% | 40.82% | 44.10% |
| Tangent-plane rotation | 170,274 | 79.55% | 3.31° | 83.48% | 60.01% | 69.45% |
| Tangent residual | 170,274 | 79.37% | 3.51° | 83.24% | 60.07% | 69.35% |
| Additive residual | 170,339 | 84.56% | **2.44°** | 87.57% | **60.59%** | **72.77%** |
| Direct regression | 170,339 | **85.07%** | 2.58° | **88.04%** | 57.82% | 71.43% |

**Success@5°** is the percentage of eligible pixel–time pairs with the correct surface class and an absolute tilt error of at most 5°. Missed surfaces, wrong classes and invalid estimates count as failures.

- **Moving targets** pools all eligible pixels across the 24 test sequences with a moving primary target, including any stationary surfaces in view. **Stationary targets** uses sequences with a stationary primary target.
- **Moving bodies** pools only pixels on moving rigid bodies across all 64 test sequences.
- **Family mean** gives each of the eight test scene families equal weight.
- **MAE** averages absolute tilt errors over valid, correctly classified pixels in the 24 moving-target sequences.

Direct regression succeeded on 44,450,897 of 52,249,934 eligible pairs in the moving-target sequences. It led the additive residual by 0.51 percentage points. The paired 95% bootstrap interval was −0.28 to 1.05 percentage points, based on 2,000 resamples of the four source groups. The additive residual had the lowest MAE and the highest family mean.

<details>
<summary>Epoch 35 results on validation and test (Tables 5 and 6)</summary>

The epoch-35 comparison examines point weighting and temporal fusion. TPR denotes tangent-plane rotation and SBA denotes source-balanced normal attention. The three-head model adds learned point weighting to TPR and SBA. The no-divisor variant removes the density divisor from point weighting.

**Validation selection (Table 5)**

We selected TPR + SBA because it had the highest moving-target Success@5° on the validation split. The fixed-camera and moving-camera columns split the moving-target sequences by camera motion. MAE uses valid, correctly classified pixels in those sequences.

| Candidate | Fixed camera | Moving camera | Moving targets ↑ | MAE ↓ | Stationary targets | Family mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TPR + SBA | 80.40% | 83.56% | **81.98%** | 2.32° | 85.87% | 83.42% |
| Three heads | 78.98% | 83.25% | 81.11% | 2.39° | 87.05% | 83.87% |
| No divisor | 78.88% | 83.26% | 81.07% | 2.40° | 87.07% | 83.88% |

**Held-out test results (Table 6)**

| Method | Epoch | Fixed camera | Moving camera | Moving targets ↑ | MAE ↓ | Stationary targets | Family mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal fusion | – | 46.40% | 50.96% | 48.68% | 7.65° | 40.82% | 44.10% |
| TPR | 35 | 80.64% | 79.09% | 79.87% | 3.12° | 60.26% | 69.50% |
| TPR + SBA | 35 | 81.79% | 80.48% | 81.14% | 2.89° | 57.96% | 68.25% |
| Three heads | 35 | 82.12% | 80.50% | 81.31% | 2.73° | 50.74% | 63.90% |

The selected pair scored 81.14% on moving-target test sequences. The three-head model scored 81.31% on the same measure and 63.90% on the eight-family mean. The epoch-20 and epoch-35 experiments differ in training budget and fusion rule.

</details>

## Dataset

[Download OL-Dyn.7z from Baidu Netdisk](https://pan.baidu.com/s/1rsi15FQiqrI1aMjUQlnDFA) (extraction code `2026`).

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

For RGB input, install `.[rgb]` and [MapAnything](https://github.com/facebookresearch/map-anything/tree/3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9). Supply a five-class SegFormer-B2 checkpoint with its image processor and the [MapAnything weights](https://huggingface.co/facebook/map-anything-apache/tree/00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a). See [the input format](oldyn/prepare.py) and [supervision fields](oldyn/training.py).

```bash
python -m oldyn.prepare train cache/train --segformer SEG_DIR --mapanything MAP_DIR
python -m oldyn.prepare validation cache/val --segformer SEG_DIR --mapanything MAP_DIR
python -m oldyn.fit train cache/train validation cache/val runs/full
python -m oldyn --inputs cache/val/SEQUENCE_ID --weights runs/full/best.safetensors --output predictions
```

Omit `--weights` for normal fusion. Each input directory holds one sequence of chronologically named NPZ files. [Scoring](oldyn/metrics.py) uses separate reference arrays.

</details>
