# CAF-OTSRNet
### Cross-Attention Fusion Optical-Guided Thermal Super-Resolution Network

CAF-OTSRNet performs **optical-guided thermal super-resolution** using a physics-aware, safety-conscious design, and forms the core model behind two downstream environmental intelligence pipelines — **CWSI** and **SWTI**.

- **CAF-OTSRNet** improves spatial fidelity of thermal imagery
- **CWSI** converts improved thermal maps into crop stress metrics
- **SWTI** converts improved thermal maps into thermal pollution intelligence

> The model is designed for **scientific reliability**, not cosmetic super-resolution.

---

## Live Demo

CAF-OTSRNet's live demo can be tested here: https://huggingface.co/spaces/biconcavelens/civic-minds-demo

**How to use the demo:**
1. **Upload** — Click "Upload .npz file" and select a preprocessed data patch.
2. **Submit** — Press the "Submit" button to run the model.
3. **Visualize** — The interface displays the low-resolution input, the ground-truth thermal image, and the model's high-resolution output side by side. Performance metrics like RMSE and PSNR are also calculated.

---

## Model Architecture — Enhanced CAF-OTSRNet v2

CAF-OTSRNet v2 combines low-resolution thermal imagery with optical and texture features to produce a higher-resolution thermal estimate. The architecture is intended to preserve thermal structure; the repository does not establish that outputs are artifact-free or physically accurate for operational use.

The architecture is composed of five main stages:

### 1. Enhanced Geometric Alignment
Corrects misalignment between optical and thermal sensor data (explicit handling of satellite misregistration):
- **Affine Transformation** — a spatial transformer network learns global rotation, translation, and scaling for coarse alignment.
- **Deformable Adjustment** — a dense displacement field is learned to correct local, non-rigid distortions, providing sub-pixel precision.

### 2. Three-Branch Modality-Specific Encoding
Three parallel encoders extract features specific to each modality:
- **Thermal Encoder** — a multi-scale residual encoder for structural preservation, capturing spatial features from the low-resolution thermal input.
- **Optical Encoder** — processes 9 optical bands and 3 spectral indices (NDVI, NDWI, NDBI) using band-grouping and channel attention across VIS, SWIR, and spectral bands to build multi-scale optical features.
- **Texture Encoder** — a lightweight network that processes Sobel texture maps from the Red and NIR bands to generate global texture descriptors.

### 3. Safe Multi-Modal Fusion System
Intelligently combines the features from the three encoders:
- **Cross-Attention Fusion** — the deepest thermal features act as queries attending to optical features, transferring relevant detail while preventing optical dominance and hallucinated detail.
- **Texture Safety Net** — generates per-pixel "safety scores" that suppress unsafe high-frequency hallucinations and optical texture artifacts, enforcing physically plausible reconstruction.

### 4. Progressive Super-Resolution Decoder
Fused features are progressively upscaled using a **Laplacian Pyramid** approach. The decoder predicts residual details at each level (32×32 → 64×64 → 128×128), added to the upsampled feature maps to enhance sharpness and preserve thermal gradients and continuity. Multi-scale features from the thermal encoder are integrated via skip connections.

### 5. Multi-Head Output System
The decoder feeds into multiple output heads for comprehensive analysis:
- **Super-Resolution Head** — generates the final high-resolution thermal image.
- **Uncertainty Head** — produces a per-pixel confidence map, enabling reliability-aware downstream analysis.
- **Emissivity Head (Optional)** — predicts a per-pixel emissivity map, usable to enforce physics-based loss during training.


---

## Results

![Final metrics: RMSE and PSNR across test set](final_metrics.png)

*Aggregate metrics from the saved experiment figure (PSNR, SSIM, and RMSE). The repository does not document the dataset source, split protocol, or a reproducible evaluation command, so these values should be treated as reported results for that run.*

---

## CWSI — Crop Water Stress Intelligence

CWSI transforms super-resolved thermal data into **crop water stress metrics** using established agro-hydrological principles.

### Capabilities
- NDVI-based emissivity estimation
- Emissivity-corrected Land Surface Temperature (LST)
- Hot / cold envelope modeling
- **Crop Water Stress Index (CWSI)** computation
- Stress classification maps
- Patch-level spatial statistics
- Time-series analysis across dates
- Hotspot detection and export
- PNG, CSV, GIF, and MP4 outputs

### Use Cases
- Precision agriculture
- Irrigation planning
- Crop stress monitoring
- Field-level temporal analysis

---

## SWTI — Surface Water Thermal Intelligence

SWTI detects and analyzes **thermal anomalies and plumes** in rivers, lakes, and coastal waters.

### Capabilities
- Water masking using NDVI
- Hole filling and optional NL-means denoising
- Multi-scale thermal gradient analysis
- Thermal Anomaly Index (TAI)
- Adaptive plume detection
- Morphological refinement
- Plume polygon extraction (GeoJSON)
- Plume centroid tracking
- Single-date and time-series analysis modes

### Use Cases
- Thermal pollution monitoring
- Power plant discharge detection
- Environmental compliance
- Aquatic ecosystem analysis

---

## Why Super-Resolution Matters

Thermal sensors are typically **lower resolution** than optical sensors. CAF-OTSRNet improves:
- Boundary sharpness
- Gradient reliability
- Small-scale anomaly detection
- Temporal consistency

The repository includes CWSI and SWTI analysis apps, but it does not provide a comparative evaluation showing that super-resolution improves their accuracy or stability.

---

## Tech Stack

- **Deep Learning:** PyTorch
- **Applications:** Streamlit, Gradio
- **Image Processing:** NumPy, SciPy, scikit-image, OpenCV
- **Geospatial:** Rasterio, GeoPandas, Shapely
- **Machine Learning:** Scikit-learn, XGBoost
- **Visualization:** Matplotlib

---

## Repository Layout

```
├── caf-otsrnet.ipynb        # Model architecture & experiments
├── app.py                   # Gradio/Streamlit demo for SR inference
├── cwsi_final/               # Crop Water Stress app
├── swti_final/               # Surface Water Thermal Intelligence app
├── model_weights.pth        # Trained model weights
├── requirements.txt
└── README.md
```

---

## Setup & Usage

### Prerequisites
- Python 3.8+
- PyTorch
- Git

### Installation

Clone the repository:
```bash
git clone https://github.com/zibranxo/caf-otsr-net.git
cd caf-otsr-net
```

Install the required Python packages:
```bash
pip install -r requirements.txt
```

### Running the Applications

**Super-Resolution demo (Gradio/Streamlit):**
```bash
streamlit run app.py
```

**CWSI (Crop Water Stress):**
```bash
streamlit run cwsi_final/app.py
```

**SWTI (Surface Water Thermal Intelligence):**
```bash
streamlit run swti_final/app.py
```

---

## Key Contributions

- Alignment-aware, optical-guided thermal super-resolution
- Safety-aware texture fusion
- Uncertainty-aware thermal reconstruction
- End-to-end environmental intelligence pipeline
- Real-world applicability to agriculture and water systems

---

## License

This project is intended for **research and educational use**. Please contact the author for commercial or operational deployment.
