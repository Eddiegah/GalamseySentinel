"""
change_detection.py — NDVI and NDTI change detection for GalamseySentinel

Computes vegetation loss (NDVI difference) and water turbidity (NDTI) signals
from Sentinel-2 imagery, flags candidate change regions where both signals exceed
configurable thresholds.

Remote-sensing methodology notes:
- NDVI (Normalized Difference Vegetation Index) = (NIR - Red) / (NIR + Red)
  Uses Sentinel-2 bands B8 (NIR) and B4 (Red).
  Values range -1 to +1; healthy vegetation typically >0.4.
  Significant NDVI loss (delta < -0.15) is the primary bare-soil/mining indicator.

- NDTI (Normalized Difference Turbidity Index) = (Red - Green) / (Red + Green)
  Uses Sentinel-2 bands B4 (Red) and B3 (Green).
  A recognized turbidity proxy for surface water (Lacaux et al., 2007;
  Fraser, 1998). Turbid (sediment-laden) water reflects more in Red than Green,
  producing higher NDTI values. Mining runoff is a primary cause of elevated NDTI
  in Ghana's river systems.
"""

import ee
import numpy as np
from typing import Dict, Tuple, List

# Default change detection thresholds — can be tuned via dashboard controls
# These values are calibrated for Ghana's river corridors based on observed
# NDVI baselines (~0.60–0.70 in healthy forest) and typical mining disturbance magnitudes.
DEFAULT_THRESHOLDS = {
    "ndvi_loss_threshold": -0.12,      # NDVI drop larger than this = significant vegetation loss
                                       # Reduced from -0.15 to catch smaller early-stage clearing
    "ndti_increase_threshold": 0.06,   # NDTI increase larger than this = elevated turbidity
                                       # Reduced from 0.08 to improve river-reach sensitivity
    "min_area_hectares": 0.3,          # Minimum candidate area to report (filters out tiny noise patches)
                                       # Reduced from 0.5 ha to catch smaller artisanal operations
}


def compute_ndvi(image: ee.Image) -> ee.Image:
    """
    Compute NDVI from a Sentinel-2 image.
    
    NDVI = (B8 - B4) / (B8 + B4)
    
    Args:
        image: Cloud-masked Sentinel-2 image (bands scaled to [0,1] reflectance)
    
    Returns:
        Single-band image named 'NDVI', values in [-1, 1]
    """
    ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
    return ndvi


def compute_ndti(image: ee.Image) -> ee.Image:
    """
    Compute NDTI (Normalized Difference Turbidity Index) from a Sentinel-2 image.
    
    NDTI = (B4 - B3) / (B4 + B3)
    
    Based on: Lacaux et al. (2007), Classification of ponds from high-spatial resolution
    remote sensing. Remote Sensing of Environment, 106(2), 119–136.
    
    Args:
        image: Cloud-masked Sentinel-2 image (bands scaled to [0,1] reflectance)
    
    Returns:
        Single-band image named 'NDTI', values in [-1, 1]
        Higher values = more turbid water; negative values = clearer/green water
    """
    ndti = image.normalizedDifference(['B4', 'B3']).rename('NDTI')
    return ndti


def compute_ndvi_change(
    baseline_image: ee.Image,
    current_image: ee.Image
) -> ee.Image:
    """
    Compute NDVI difference (current - baseline) to detect vegetation loss.
    
    Args:
        baseline_image: Sentinel-2 composite for the baseline period
        current_image: Sentinel-2 composite for the current period
    
    Returns:
        Single-band image 'NDVI_delta', values in [-2, 2].
        Negative values indicate vegetation loss; significant loss < -0.15 typically.
    """
    baseline_ndvi = compute_ndvi(baseline_image)
    current_ndvi = compute_ndvi(current_image)
    
    # current minus baseline: negative = vegetation has been removed
    ndvi_delta = current_ndvi.subtract(baseline_ndvi).rename('NDVI_delta')
    return ndvi_delta


def compute_ndti_change(
    baseline_image: ee.Image,
    current_image: ee.Image
) -> ee.Image:
    """
    Compute NDTI difference (current - baseline) to detect turbidity increase.
    
    Args:
        baseline_image: Sentinel-2 composite for the baseline period
        current_image: Sentinel-2 composite for the current period
    
    Returns:
        Single-band image 'NDTI_delta', values in [-2, 2].
        Positive values indicate increased turbidity (sediment, mining runoff).
    """
    baseline_ndti = compute_ndti(baseline_image)
    current_ndti = compute_ndti(current_image)
    
    # current minus baseline: positive = increased turbidity
    ndti_delta = current_ndti.subtract(baseline_ndti).rename('NDTI_delta')
    return ndti_delta


def generate_candidate_change_mask(
    ndvi_delta: ee.Image,
    ndti_delta: ee.Image,
    ndvi_threshold: float = DEFAULT_THRESHOLDS["ndvi_loss_threshold"],
    ndti_threshold: float = DEFAULT_THRESHOLDS["ndti_increase_threshold"]
) -> ee.Image:
    """
    Create a binary candidate mask where NDVI loss OR elevated NDTI exceeds thresholds.
    
    Detection logic:
    - Flag pixels with significant vegetation loss (NDVI drop)
    - Additionally flag water pixels with elevated turbidity (NDTI increase)
    - These are "candidate" changes that then go to classification to determine
      if they are likely mining-related vs. agriculture/construction/natural

    Args:
        ndvi_delta: NDVI difference image
        ndti_delta: NDTI difference image
        ndvi_threshold: NDVI loss threshold (negative, e.g. -0.15)
        ndti_threshold: Turbidity increase threshold (positive, e.g. 0.08)
    
    Returns:
        Binary mask image ('candidate_change'), 1 = candidate, 0 = no change
    """
    # Significant vegetation loss
    veg_loss_mask = ndvi_delta.lt(ndvi_threshold)
    
    # Elevated water turbidity
    turbidity_mask = ndti_delta.gt(ndti_threshold)
    
    # Union: flag if either signal is triggered
    candidate_mask = veg_loss_mask.Or(turbidity_mask).rename('candidate_change')
    
    return candidate_mask


def mask_to_vectors(
    candidate_mask: ee.Image,
    geometry: ee.Geometry,
    scale: int = 30,
    min_area_m2: float = 5000  # ~0.5 hectares
) -> ee.FeatureCollection:
    """
    Convert the binary candidate mask to polygon features for further classification.
    
    Args:
        candidate_mask: Binary mask (1 = candidate change pixel)
        geometry: Region of interest to clip the vectorization
        scale: Spatial scale in meters for reduction (30m = Sentinel-2 native)
        min_area_m2: Minimum polygon area in square metres to include
    
    Returns:
        ee.FeatureCollection of candidate change polygons with area attribute
    
    Note:
        This reduction is done server-side on GEE. For large regions, GEE may
        time out — use smaller date ranges or regions if you encounter this.
    """
    # Vectorize: convert binary raster to polygon features
    vectors = candidate_mask.selfMask().reduceToVectors(
        geometry=geometry,
        scale=scale,
        geometryType='polygon',
        eightConnected=True,
        maxPixels=1e9,
        reducer=ee.Reducer.countEvery()
    )
    
    # Add area attribute and filter by minimum size
    # maxError=1 means 1-metre tolerance — required for geodesic geometry operations in GEE
    vectors = vectors.map(lambda f: f.set('area_m2', f.geometry().area(maxError=1)))
    vectors = vectors.filter(ee.Filter.gte('area_m2', min_area_m2))
    
    # Convert area to hectares for readability
    vectors = vectors.map(lambda f: f.set('area_ha', ee.Number(f.get('area_m2')).divide(10000)))
    
    return vectors


def extract_band_stats_for_candidates(
    candidates: ee.FeatureCollection,
    baseline_image: ee.Image,
    current_image: ee.Image,
    ndvi_delta: ee.Image,
    ndti_delta: ee.Image,
    scale: int = 30
) -> ee.FeatureCollection:
    """
    Extract spectral statistics for each candidate polygon — needed for classification.
    
    Computes mean values of:
    - NDVI delta (vegetation loss magnitude)
    - NDTI delta (turbidity increase magnitude)
    - Current-period band values (B3 Green, B4 Red, B8 NIR, B11 SWIR1, B12 SWIR2)
    
    The SWIR bands (B11, B12) are particularly useful for distinguishing bare mining
    soil from agricultural fields — mining tailings show distinct SWIR signatures.
    
    Args:
        candidates: Candidate change polygons
        baseline_image: Baseline Sentinel-2 composite
        current_image: Current Sentinel-2 composite
        ndvi_delta: NDVI difference image
        ndti_delta: NDTI difference image
        scale: Spatial scale for reduction (30m recommended)
    
    Returns:
        FeatureCollection with added spectral properties per candidate polygon
    """
    # Combine all bands we want to sample
    combined = (
        ndvi_delta
        .addBands(ndti_delta)
        .addBands(current_image.select(['B3', 'B4', 'B8', 'B11', 'B12']))
    )
    
    def add_stats(feature):
        """Extract mean spectral values within the candidate polygon"""
        stats = combined.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=feature.geometry(),
            scale=scale,
            maxPixels=1e8
        )
        return feature.set(stats)
    
    candidates_with_stats = candidates.map(add_stats)
    return candidates_with_stats


def run_change_detection(
    baseline_image: ee.Image,
    current_image: ee.Image,
    geometry: ee.Geometry,
    ndvi_threshold: float = DEFAULT_THRESHOLDS["ndvi_loss_threshold"],
    ndti_threshold: float = DEFAULT_THRESHOLDS["ndti_increase_threshold"]
) -> Tuple[ee.FeatureCollection, ee.Image, ee.Image]:
    """
    Run the full change detection pipeline for a region.

    Args:
        baseline_image: Sentinel-2 composite for baseline period
        current_image: Sentinel-2 composite for current period
        geometry: Region of interest
        ndvi_threshold: NDVI loss threshold (default -0.15)
        ndti_threshold: NDTI increase threshold (default +0.08)

    Returns:
        Tuple of:
        - candidates: FeatureCollection of candidate change polygons with spectral stats
        - ndvi_delta: NDVI change image (for map visualization)
        - ndti_delta: NDTI change image (for map visualization)

    Raises:
        ValueError: If either image is empty (no bands available)
    """
    # Validate images have the required bands before proceeding
    baseline_bands = baseline_image.bandNames().getInfo()
    current_bands  = current_image.bandNames().getInfo()

    for label, bands in [("Baseline", baseline_bands), ("Current", current_bands)]:
        if not bands:
            raise ValueError(
                f"{label} image has no bands. "
                "This usually means no cloud-free imagery was found for this date range. "
                "Try extending the date range (e.g. use a 3–6 month window) or "
                "increase the cloud cover threshold."
            )
        required = {'B3', 'B4', 'B8', 'B11', 'B12'}
        missing = required - set(bands)
        if missing:
            raise ValueError(
                f"{label} image is missing bands: {missing}. "
                f"Available bands: {bands}. "
                "Ensure you are using the COPERNICUS/S2_SR_HARMONIZED collection."
            )

    print("Computing NDVI and NDTI change...")
    ndvi_delta = compute_ndvi_change(baseline_image, current_image)
    ndti_delta = compute_ndti_change(baseline_image, current_image)

    print("Generating candidate change mask...")
    candidate_mask = generate_candidate_change_mask(
        ndvi_delta, ndti_delta,
        ndvi_threshold=ndvi_threshold,
        ndti_threshold=ndti_threshold
    )

    print("Vectorizing candidate change regions...")
    candidates = mask_to_vectors(candidate_mask, geometry)

    print("Extracting spectral statistics for candidate polygons...")
    candidates_with_stats = extract_band_stats_for_candidates(
        candidates, baseline_image, current_image, ndvi_delta, ndti_delta
    )

    count = candidates_with_stats.size().getInfo()
    print(f"Change detection complete. {count} candidate change regions identified.")

    return candidates_with_stats, ndvi_delta, ndti_delta
