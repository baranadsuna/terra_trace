# TerraTrace: AI Satellite Building & Canopy Extractor — Academic Methodology (`EPSG:5253`)

## 1. Overview & Coordinate Reference Governance
**TerraTrace (`v3.0.0`)** extracts individual architectural building footprints and watershed-delineated tree crowns from local multi-band GeoTIFF orthophotos or live XYZ/WMS satellite imagery inside interactive canvas study areas. Every spatial window, neural inference grid, morphological structuring element, and output GeoPackage layer is computed strictly in **EPSG:5253 (TUREF / TM30)**.

## 2. Mathematical Formulations

### 2.1. Deep Learning ONNX Semantic + Boundary Segmentation & Smart Architectural Regularization
TerraTrace's primary building engine runs **HOTOSM fAIr DINOv3-S/16 + UPerNet** (Xiao et al., 2018) via CPU multi-thread `onnxruntime` using cosine-weighted overlapping $256 \times 256$ sliding windows ($s = 192$ px) over ImageNet-normalized reflectance tensors. Each pixel yields a 3-class softmax posterior $(P_{\text{bldg}}, P_{\text{edge}}, P_{\text{bg}})$. Adjacent building instances are separated via a boundary-carved core elevation field:

$$C(\mathbf{x}) = \operatorname{clip}\!\bigl(P_{\text{bldg}}(\mathbf{x}) - \lambda_e\, P_{\text{edge}}(\mathbf{x}),\, 0,\, 1\bigr), \qquad \lambda_e = 3.60$$

High-confidence core seeds ($C \ge \tau_{\text{seed}} \land P_{\text{edge}} < 0.095$) flood the foreground mask $F = \{P_{\text{bldg}} \ge \tau \land V < 0.58\}$ through level-set immersion watershed (Vincent & Soille, 1991). Each isolated building polygon with rectangularity $\mathcal{R} = A / A_{\text{OBB}} \ge 0.72$ snaps to an area-conserving 4-corner oriented rectangle derived directly from the true OBB edge vector, whereas L-shaped, U-shaped, and curved corner blocks ($\mathcal{R} < 0.72$) retain their orthogonalized architectural contours. A lightweight **GeoBase U-Net** (Ronneberger et al., 2015) and an offline **Multiscale Morphological Building Index (MBI)** (Huang & Zhang, 2011) are provided as selectable engines:

$$\text{MBI}(\mathbf{x}) = \frac{1}{|S|} \sum_{s \in S} \bigl(B_{\max}(\mathbf{x}) - \gamma_s(B_{\max})(\mathbf{x})\bigr)$$

On micro-parcels ($\min(W, H) < 90\text{ m}$), TerraTrace symmetrically pads the neural context window to $\ge 90\text{ m} \times 90\text{ m}$ at $0.35\text{ m/px}$ so surrounding streets and courtyards remain visible to the ViT receptive field while strictly clipping output vectors to the user's AOI.

### 2.2. Vegetation Radiometry & Immersion Watershed Crown Delineation
When Near-Infrared Band 4 is available, TerraTrace computes true NDVI (Tucker, 1979):

$$\text{NDVI} = \frac{\text{NIR} - R}{\text{NIR} + R + \varepsilon}$$

On 3-band RGB satellite tiles, TerraTrace fuses Chromatic Excess Green ($\text{ExG} = 2g - r - b$, Woebbecke et al., 1995) and the Visible Atmospherically Resistant Index ($\text{VARI} = \frac{G - R}{G + R - B + \varepsilon}$, Gitelson et al., 2002). Optimal bimodal class separation uses Otsu variance maximization (Otsu, 1979), followed by Euclidean Distance Transform dome construction and level-set immersion watershed segmentation (Vincent & Soille, 1991).

### 2.3. Urban Land-Cover Synthesis Matrix (Academic Rule 3 — No Orphan Analysis)
Every extracted polygon feeds directly into the block-level synthesis indicators:

$$\text{TAKS (BCR)} = \frac{\sum_{i} A_{\text{bldg}, i}}{A_{\text{AOI}}}, \qquad \text{CCR} = \frac{\sum_{j} A_{\text{tree}, j}}{A_{\text{AOI}}}, \qquad \Gamma = \frac{\sum_{j} A_{\text{tree}, j}}{\max\!\left(\sum_{i} A_{\text{bldg}, i},\, 1\right)}$$

## 3. Verified Peer-Reviewed References (Crossref Verified)
1. Xiao, T., Liu, Y., Zhou, B., Jiang, Y., & Sun, J. (2018). *ECCV 2018 (UPerNet)*. [https://doi.org/10.1007/978-3-030-01228-1_26](https://doi.org/10.1007/978-3-030-01228-1_26)
2. Ronneberger, O., Fischer, P., & Brox, T. (2015). *MICCAI 2015 (U-Net)*. [https://doi.org/10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28)
3. Huang, X., & Zhang, L. (2011). *PE&RS*. [https://doi.org/10.14358/PERS.77.7.721](https://doi.org/10.14358/PERS.77.7.721)
4. Blaschke, T. (2010). *ISPRS JPRS*. [https://doi.org/10.1016/j.isprsjprs.2009.06.004](https://doi.org/10.1016/j.isprsjprs.2009.06.004)
5. Vincent, L., & Soille, P. (1991). *IEEE TPAMI*. [https://doi.org/10.1109/34.87344](https://doi.org/10.1109/34.87344)
6. Otsu, N. (1979). *IEEE TSMC*. [https://doi.org/10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
7. Gitelson, A. A., et al. (2002). *Remote Sensing of Environment*. [https://doi.org/10.1016/S0034-4257(01)00289-9](https://doi.org/10.1016/S0034-4257(01)00289-9)
8. Woebbecke, D. M., et al. (1995). *Transactions of the ASAE*. [https://doi.org/10.13031/2013.27838](https://doi.org/10.13031/2013.27838)
9. Tucker, C. J. (1979). *Remote Sensing of Environment*. [https://doi.org/10.1016/0034-4257(79)90013-0](https://doi.org/10.1016/0034-4257(79)90013-0)
10. Douglas, D. H., & Peucker, T. K. (1973). *Cartographica*. [https://doi.org/10.3138/FM57-6770-U75U-7727](https://doi.org/10.3138/FM57-6770-U75U-7727)
