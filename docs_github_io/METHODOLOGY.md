# TerraTrace: Satellite Building & Canopy Extractor — Academic Methodology (`EPSG:5253`)

## 1. Overview & Coordinate Reference Governance
**TerraTrace (`v1.0.0`)** extracts orthogonalized building footprints and individual tree crowns from local multi-band GeoTIFF orthophotos or live XYZ/WMS satellite imagery inside interactive canvas study areas. Every spatial window, morphological structuring element, and output GeoPackage layer is computed in **EPSG:5253 (TUREF / TM30)**.

## 2. Mathematical Formulations

### 2.1. Multiscale Morphological Building Index (MBI) & Roof Chromaticity
Given normalized reflectance channels $(R, G, B)$ and pixel brightness $B_{\max}(\mathbf{x}) = \max(R, G, B)$, multiscale white top-hat profiles across metric structural scales $S = \{5\text{ m}, 12\text{ m}, 24\text{ m}\}$ follow Huang & Zhang (2011):

$$\text{MBI}(\mathbf{x}) = \frac{1}{|S|} \sum_{s \in S} \bigl(B_{\max}(\mathbf{x}) - \gamma_s(B_{\max})(\mathbf{x})\bigr)$$

Anatolian and Mediterranean clay/terracotta roofs combine normalized red-green and red-blue chromatic ratios, while planar concrete roofs evaluate contrast above scene median luminance coupled with local homogeneity and cast-shadow adjacency. Extracted roof polygons with high rectangularity $\mathcal{R} = A / A_{\text{OBB}} \ge 0.72$ regularize to area-conserving oriented minimum bounding boxes; compound L- and U-shaped blocks rotate into their principal orientation $-\theta_{\text{OBB}}$ for right-angle segment snapping.

### 2.2. Vegetation Radiometry & Immersion Watershed Crown Delineation
When Near-Infrared Band 4 is available, TerraTrace computes true NDVI (Tucker, 1979):

$$\text{NDVI} = \frac{\text{NIR} - R}{\text{NIR} + R + \varepsilon}$$

On 3-band RGB satellite tiles, TerraTrace fuses Chromatic Excess Green ($\text{ExG} = 2g - r - b$, Woebbecke et al., 1995) and the Visible Atmospherically Resistant Index ($\text{VARI} = \frac{G - R}{G + R - B + \varepsilon}$, Gitelson et al., 2002). Optimal bimodal class separation uses Otsu variance maximization (Otsu, 1979), followed by Euclidean Distance Transform dome construction and level-set immersion watershed segmentation (Vincent & Soille, 1991) to split contiguous tree canopies into individual tree crown polygons.

### 2.3. Urban Land-Cover Synthesis Matrix (Academic Rule 3 — No Orphan Analysis)
Every extracted polygon feeds directly into the block-level synthesis indicators:

$$\text{TAKS (BCR)} = \frac{\sum_{i} A_{\text{bldg}, i}}{A_{\text{AOI}}}, \qquad \text{CCR} = \frac{\sum_{j} A_{\text{tree}, j}}{A_{\text{AOI}}}, \qquad \Gamma = \frac{\sum_{j} A_{\text{tree}, j}}{\max\!\left(\sum_{i} A_{\text{bldg}, i},\, 1\right)}$$

## 3. Verified Peer-Reviewed References (Crossref Verified)
1. Huang, X., & Zhang, L. (2011). *PE&RS*. [https://doi.org/10.14358/PERS.77.7.721](https://doi.org/10.14358/PERS.77.7.721)
2. Blaschke, T. (2010). *ISPRS JPRS*. [https://doi.org/10.1016/j.isprsjprs.2009.06.004](https://doi.org/10.1016/j.isprsjprs.2009.06.004)
3. Vincent, L., & Soille, P. (1991). *IEEE TPAMI*. [https://doi.org/10.1109/34.87344](https://doi.org/10.1109/34.87344)
4. Otsu, N. (1979). *IEEE TSMC*. [https://doi.org/10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
5. Gitelson, A. A., et al. (2002). *Remote Sensing of Environment*. [https://doi.org/10.1016/S0034-4257(01)00289-9](https://doi.org/10.1016/S0034-4257(01)00289-9)
6. Woebbecke, D. M., et al. (1995). *Transactions of the ASAE*. [https://doi.org/10.13031/2013.27838](https://doi.org/10.13031/2013.27838)
7. Tucker, C. J. (1979). *Remote Sensing of Environment*. [https://doi.org/10.1016/0034-4257(79)90013-0](https://doi.org/10.1016/0034-4257(79)90013-0)
8. Douglas, D. H., & Peucker, T. K. (1973). *Cartographica*. [https://doi.org/10.3138/FM57-6770-U75U-7727](https://doi.org/10.3138/FM57-6770-U75U-7727)
