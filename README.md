# CAF-OTSRNet

### Cross-Attention Fusion Optical-Guided Thermal Super-Resolution Network

CAF-OTSRNet is an optical-guided thermal image super-resolution network that combines thermal structure with optical and texture information to reconstruct higher-resolution thermal fields. It uses geometric alignment, cross-attention fusion, texture-conditioned feature gating, and a progressive residual decoder.

The model also supports two downstream environmental analysis applications:

- **CAF-OTSRNet** reconstructs higher-resolution thermal imagery.
- **CWSI** converts thermal maps into crop water-stress indicators.
- **SWTI** analyzes surface-water thermal anomalies and plume patterns.

The design goal is not simply to make thermal images look sharper. It is to use complementary optical information while retaining the thermal signal as the reconstruction anchor and exposing uncertainty-related outputs for downstream analysis.

<p align="center">
  <a href="https://huggingface.co/spaces/biconcavelens/civic-minds-demo">
    <img src="https://img.shields.io/badge/Live%20Demo-Hugging%20Face-yellow?logo=huggingface" alt="Live Demo" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python 3.8+" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c.svg?logo=pytorch" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Task-4×%20Thermal%20SR-2ea44f.svg" alt="4x Thermal Super Resolution" />
</p>

---

## At a glance

| Specification | Details |
|---|---|
| Task | Optical-guided thermal super-resolution |
| Dataset source | ISRO-provided multi-modal satellite patches |
| Dataset size | 27,000 patches |
| Split | 18,000 train / 4,500 validation / 4,500 test |
| Reconstruction scale | 4× overall: 32 × 32 → 128 × 128 |
| Optical input | 9 optical bands + NDVI + NDWI (11 channels) |
| Texture input | Two Sobel maps derived from Red and NIR bands |
| Core framework | PyTorch |
| Model size | 926,613 trainable parameters in the notebook model summary |
| Reported test PSNR | 33.45 dB |
| Reported test SSIM | 0.9608 |
| Reported test RMSE | 1.52 °C |

> **Results status:** The quantitative results below are the reported results for the stated 4,500-patch held-out test protocol. A reproducibility note at the end of the evaluation section documents what is and is not currently exposed by the public notebook and metric helpers.

---

## Live demo

Try CAF-OTSRNet in the hosted Gradio application:

**[Open the CAF-OTSRNet demo](https://huggingface.co/spaces/biconcavelens/civic-minds-demo)**

### Using the demo

1. **Upload:** Select a preprocessed `.npz` patch using the upload control.
2. **Run:** Submit the patch to execute super-resolution inference.
3. **Inspect:** Compare the low-resolution thermal input, reference thermal image, and reconstructed output. The interface also reports per-patch metrics and visual diagnostics where available.

The hosted demo is intended for preprocessed model inputs. It is not a general-purpose reader for arbitrary satellite rasters.

---

## Model architecture

CAF-OTSRNet uses five stages: geometric alignment, modality-specific encoding, cross-attention and texture-guided fusion, progressive reconstruction, and output prediction.

### Architecture image

<!-- Add your exported architecture figure at docs/architecture.png. See the instructions below this README for how to add it. -->

<p align="center">
  <img src="docs/architecture.png" alt="CAF-OTSRNet architecture diagram" width="100%" />
</p>

### 1. Enhanced geometric alignment

Optical and thermal observations can be spatially misregistered. CAF-OTSRNet aligns the 11-channel optical input to the thermal reference using two learned stages:

- **Affine alignment:** estimates a global transformation for coarse translation, rotation, and scale correction.
- **Deformable refinement:** predicts a dense two-channel displacement field to make local spatial adjustments after the affine warp.

The alignment module uses differentiable grid sampling so that the learned transformations remain part of the model's computation graph.

### 2. Three-branch modality-specific encoding

Separate encoders preserve the characteristics of each input modality rather than mixing raw channels immediately.

- **Thermal encoder:** processes the bicubic-upsampled low-resolution thermal field with multi-scale residual blocks. It preserves the thermal structure and supplies skip features to the decoder.
- **Optical encoder:** processes 11 channels: nine optical bands, NDVI, and NDWI. The implementation groups the optical features into visible/NIR, SWIR, and spectral-index branches, then combines them with channel attention and residual feature extraction.
- **Texture encoder:** processes two Sobel-derived maps generated from the Red and NIR bands. Its global-pooled descriptor provides additional texture context to the fusion stage.

### 3. Cross-attention fusion and texture-conditioned feature gating

The deepest thermal and optical feature maps are fused using multi-head cross-attention:

- Thermal features provide the **queries**.
- Aligned optical features provide the **keys and values**.
- The attention output is combined with the thermal representation through a learned gate and residual connection.

The texture descriptor is then injected into the fused representation. A separate `TextureSafetyNet` predicts a spatial sigmoid mask from these texture-guided features. The mask is multiplied element-wise with the fused feature map before decoding.

**Texture-conditioned feature gating** is a soft, learned feature-modulation mechanism. It is intended to reduce the influence of feature activations associated with misleading optical texture transfer. It is **not** a hard physical constraint, a frequency-selective filter, or a per-pixel guarantee that the reconstructed temperature is physically correct.

In the public implementation, the texture encoder produces a global descriptor; the separate safety network produces the spatial gate. The gate is predicted at the fused feature resolution (32 × 32), rather than directly at the final 128 × 128 output resolution.

### 4. Progressive super-resolution decoder

The fused representation is reconstructed through two progressive 2× Laplacian-style upsampling stages:

```text
32 × 32 feature map
       │
       ▼  2× upsampling
64 × 64 feature map
       │
       ▼  2× upsampling
128 × 128 reconstruction features
```

Each stage learns residual refinements while preserving an upsampled residual path. Multi-scale thermal encoder features are injected through skip connections.

The final super-resolution head predicts a residual, which is added to the bicubic-upsampled thermal input. In other words, the network refines an interpolated thermal estimate rather than predicting the entire thermal field from scratch.

**Scale clarification:** the end-to-end task is 4× reconstruction from a 32 × 32 thermal observation to a 128 × 128 output. During preprocessing, the low-resolution thermal observation is bicubic-upsampled to 128 × 128 before it is passed to the network. The encoder's downsampling path produces 32 × 32 fused features, and the decoder upsamples those features back to 128 × 128.

### 5. Output heads

The current public model implementation exposes:

- **Super-resolution head:** predicts the thermal residual used to form the final 128 × 128 thermal estimate.
- **Uncertainty head:** produces a learned uncertainty map at the fused feature resolution (32 × 32). It should not be described as a full-resolution, per-output-pixel confidence guarantee.
- **Diagnostic outputs:** includes the spatial safety scores, attention maps, and learned alignment parameters for analysis.

The current public forward pass does not include a separate emissivity prediction head. Emissivity-based analysis can still be performed in downstream processing, but it should not be presented as an implemented model output unless that head is added to the code.

---

## Architecture workflow

```mermaid
graph TD
    A[32 x 32 LR Thermal] --> P[Bicubic Preprocessing to 128 x 128]
    O[9 Optical Bands + NDVI + NDWI] --> AL[Affine + Deformable Alignment]
    P --> TE[Thermal Encoder]
    AL --> OE[Optical Encoder]
    T[Red/NIR Sobel Texture Maps] --> TX[Texture Encoder]
    TE --> CA[8-Head Cross-Attention]
    OE --> CA
    CA --> TG[Texture Guidance]
    TX --> TG
    TG --> SG[Spatial Safety Gate]
    SG --> D[Progressive 2-Stage Decoder]
    TE -->|Skip Features| D
    D --> SR[Super-Resolution Residual]
    P --> ADD[Residual Addition]
    SR --> ADD
    ADD --> OUT[128 x 128 Thermal Output]
    TG --> U[Uncertainty Head]
    SG --> DIAG[Safety Map]
```

---

## Dataset and test protocol

### Dataset

The model was developed using ISRO-provided multi-modal satellite patches containing thermal and optical information.

| Split | Patches | Share |
|---|---:|---:|
| Training | 18,000 | 66.67% |
| Validation | 4,500 | 16.67% |
| Held-out test | 4,500 | 16.67% |
| **Total** | **27,000** | **100%** |

The stated protocol reserves the 4,500-patch test split for final evaluation; it is not used for training or hyperparameter selection.

### Spatial resolution and modalities

- **Overall scale factor:** 4×.
- **Thermal mapping:** 32 × 32 low-resolution thermal observations to 128 × 128 high-resolution thermal targets.
- **Thermal input to the network:** bicubic-upsampled 128 × 128 thermal field.
- **Optical features:** nine optical bands plus NDVI and NDWI (11 channels total).
- **Texture features:** two Sobel maps derived from the Red and NIR bands.

### Preprocessed `.npz` tensors

The training notebook records 16-channel preprocessed arrays with 128 × 128 spatial dimensions. The current model forward pass consumes the following feature groups:

| Tensor channel(s) | Contents | Model role |
|---|---|---|
| `0` | Bicubic-upsampled low-resolution thermal field | Model input and residual baseline |
| `1` | High-resolution thermal reference | Training/evaluation target; not passed as a model feature |
| `2–12` | Nine optical bands + NDVI + NDWI | Optical encoder input |
| `13–14` | Red/NIR-derived Sobel texture maps | Texture encoder input |
| `15` | Additional stored channel | Not consumed by the current public model forward pass |

The inference application trims a 16-channel patch to the first 15 channels before calling the model. The forward pass then selects channels `0`, `2:13`, and `13:15` as features. Keep the preprocessing channel order consistent with this contract when preparing new inputs.

---

## Quantitative results

### Reported results on the held-out test set

The following table reports the supplied aggregate results over the 4,500-patch held-out test set.

| Model | PSNR (dB) ↑ | SSIM ↑ | RMSE (°C) ↓ |
|---|---:|---:|---:|
| Bicubic | 28.12 | 0.8410 | 2.91 |
| EDSR (thermal-only) | 30.87 | 0.9020 | 2.18 |
| Optical-guided baseline | 31.94 | 0.9280 | 1.89 |
| **CAF-OTSRNet (ours)** | **33.45** | **0.9608** | **1.52** |

CAF-OTSRNet reports the strongest result across all three metrics in this comparison. Relative to bicubic interpolation, the reported result corresponds to a 5.33 dB PSNR increase, a 0.1198 absolute SSIM increase, and approximately 47.8% lower RMSE.

![Aggregate experiment metrics](final_metrics.png)

### Metric definitions and units

- **PSNR (dB):** peak signal-to-noise ratio, calculated from reconstruction error and a specified signal `data_range`. PSNR is measured in decibels, not degrees Celsius. The thermal range used in the PSNR calculation must be fixed and documented across all compared models.
- **SSIM:** structural similarity, calculated on normalized thermal maps in the range `[0, 1]`.
- **RMSE (°C):** root mean squared error between the reconstructed and reference thermal fields after converting both to the physical temperature scale.

### Reproducibility note

The values in the table are the reported results for the 4,500-patch test protocol. The public notebook currently creates train, validation, and test datasets, but the committed `AdvancedThermalSRTrainer` accepts only a training loader and a validation loader; its metric loop evaluates the validation loader. The notebook does not currently show a dedicated pass over the held-out test loader that reproduces the table.

There is also a metric-implementation detail to reconcile before treating the table as independently reproducible from the repository: the public notebook's PSNR helper uses a unit signal range (`20 * log10(1 / RMSE)`), and its RMSE helper directly compares the tensors supplied to it. The public inference app uses the same unit-range PSNR form. Those helpers do not, by themselves, document an inverse-normalization step for reporting RMSE in °C or establish the physical `data_range` used for the reported PSNR.

For a reproducible release, add or publish a standalone test evaluator that:

1. Loads the fixed 4,500-patch test split and the selected checkpoint.
2. Runs inference without using test results for model selection or tuning.
3. Converts predictions and reference targets back to the same physical temperature scale before calculating RMSE in °C.
4. Uses one explicitly documented thermal `data_range` for PSNR across every model.
5. Computes SSIM consistently on normalized `[0, 1]` thermal maps.
6. Saves per-patch predictions/metrics and the final aggregate results so the table can be regenerated.

Until that evaluator and its metric configuration are included, the table should be read as **reported experimental results**, not as a result that can already be reproduced end-to-end from the currently committed notebook alone.

---

## Downstream environmental applications

CAF-OTSRNet is the reconstruction component behind two separate analysis applications. These applications consume thermal products and calculate environmental indicators; their presence does not, by itself, establish that super-resolution improves downstream decision accuracy. A controlled downstream comparison would be needed to make that claim.

### CWSI — Crop Water Stress Intelligence

CWSI transforms thermal imagery into crop water-stress indicators using agro-hydrological analysis.

**Capabilities**

- NDVI-based emissivity estimation.
- Emissivity-corrected land surface temperature (LST).
- Hot and cold envelope modelling.
- Crop Water Stress Index (CWSI) computation.
- Stress classification maps and patch-level spatial statistics.
- Multi-date time-series analysis.
- Hotspot detection and export.
- PNG, CSV, GIF, and MP4 outputs.

**Use cases**

- Precision agriculture.
- Irrigation planning.
- Crop stress monitoring.
- Field-level temporal analysis.

### SWTI — Surface Water Thermal Intelligence

SWTI analyzes thermal anomalies and plume-like patterns in rivers, lakes, and coastal waters.

**Capabilities**

- Water masking using spectral indices.
- Hole filling and optional non-local means denoising.
- Multi-scale thermal-gradient analysis.
- Thermal Anomaly Index (TAI).
- Adaptive plume detection and morphological refinement.
- Plume polygon extraction to GeoJSON.
- Plume centroid tracking.
- Single-date and time-series analysis.

**Use cases**

- Thermal pollution monitoring.
- Power-plant discharge screening.
- Environmental monitoring and compliance workflows.
- Aquatic ecosystem analysis.

---

## Why thermal super-resolution matters

Thermal sensors often provide coarser spatial detail than optical sensors. Optical-guided reconstruction can use the higher-detail optical observations to help localize boundaries and spatial structure in a thermal field.

CAF-OTSRNet is designed to improve:

- **Boundary representation:** sharper spatial transitions in reconstructed thermal maps.
- **Local detail:** finer spatial structure than direct interpolation alone.
- **Thermal reconstruction:** refinement of a bicubic thermal estimate using aligned optical context.
- **Diagnostic visibility:** uncertainty and safety maps that help inspect where the model is less certain or more strongly modulates fused features.

These are reconstruction objectives. They should not be interpreted as proof that every small thermal anomaly is physically real, or that downstream CWSI/SWTI metrics become more accurate without a separate validation study.

---

## Tech stack

| Area | Technologies |
|---|---|
| Deep learning | PyTorch, TorchVision |
| Numerical computing | NumPy, SciPy, Pandas |
| Image processing | OpenCV, scikit-image, Pillow |
| Geospatial processing | Rasterio, GeoPandas, Shapely, Affine |
| Machine learning | scikit-learn, XGBoost |
| Applications | Gradio (super-resolution demo), Streamlit (CWSI/SWTI apps) |
| Visualization | Matplotlib |
| Experiment support | Jupyter, tqdm, einops |

---

## Repository layout

```text
caf-otsr-net/
├── app.py                  # Gradio interface for super-resolution inference
├── caf-otsrnet.ipynb       # Model architecture, training, and experiments
├── cwsi_final/             # Crop Water Stress Intelligence application
├── swti_final/             # Surface Water Thermal Intelligence application
├── test npz files/         # Example preprocessed .npz patches
├── docs/
│   └── architecture.png    # Add your exported architecture diagram here
├── final_metrics.png       # Saved aggregate experiment metrics figure
├── model_weights.pth       # Trained model checkpoint
├── requirements.txt
└── README.md
```

---

## Setup and usage

### Prerequisites

- Python 3.8 or newer.
- Git.
- PyTorch-compatible hardware. CPU inference may work but can be considerably slower than GPU inference.

### Installation

```bash
git clone https://github.com/zibranxo/caf-otsr-net.git
cd caf-otsr-net

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the super-resolution demo

The repository's `app.py` uses Gradio:

```bash
python app.py
```

Open the local URL printed in the terminal, then upload a preprocessed `.npz` patch.

### Run CWSI

```bash
streamlit run cwsi_final/app.py
```

### Run SWTI

```bash
streamlit run swti_final/app.py
```

The CWSI and SWTI applications may require their own input rasters or preprocessed arrays. Follow the input format expected by the relevant application and its utility modules.

---

## Key contributions

- Two-stage affine and deformable optical-to-thermal alignment.
- Three-branch thermal, optical, and texture feature encoding.
- Eight-head thermal-query / optical-key-value cross-attention fusion.
- Texture-conditioned spatial feature gating with an explicit distinction between learned modulation and hard physical constraints.
- Progressive Laplacian-style reconstruction with thermal skip connections and residual learning.
- An uncertainty output and spatial diagnostics for downstream inspection.
- Two environmental analysis applications for crop water stress and surface-water thermal anomalies.

---

## Limitations and responsible interpretation

- Super-resolution estimates spatial detail; it does not create new sensor measurements.
- Optical guidance can introduce misleading detail when optical and thermal observations are misregistered or when their surface conditions differ.
- The learned feature gate is a soft modulation mechanism, not a guarantee of physical correctness.
- The uncertainty output is produced at the fused feature resolution in the current implementation; it should not be interpreted as a calibrated full-resolution confidence interval without additional validation.
- The quantitative table is reported experimental performance. The repository still needs a dedicated held-out test evaluator and explicit metric-scale configuration to make those figures independently reproducible from the public code.
- The CWSI and SWTI applications are downstream analysis tools; their accuracy gains from CAF-OTSRNet require separate application-level evaluation.

---

## License

This project is intended for research and educational use. Please contact the author for commercial or operational deployment.

---

<div align="center">
  <i>CAF-OTSRNet — optical guidance for more detailed thermal reconstruction, with the limits of learned reconstruction made explicit.</i>
</div>
