"""
classification.py — Mining vs. other change classification for GalamseySentinel

Distinguishes likely illegal mining (galamsey) activity from other land-cover changes
such as agricultural clearing, construction, and natural deforestation.

METHODOLOGY — RULE-BASED WEIGHTED SCORING
==========================================
This module uses a documented, explainable rule-based scoring approach rather than
a trained ML classifier.

Reason: A properly trained classifier requires labeled training data (confirmed
mining sites vs. confirmed agricultural/construction sites, geotagged and dated).
Acquiring such a labeled dataset requires collaboration with research partners or
government sources (Ghana EPA, Minerals Commission, etc.). We do NOT simulate
or fabricate training labels here — that would produce a system that looks
accurate but is meaningless.

What we DO use are three documented signals from remote-sensing literature that
differentiate mining activity from other land cover change:

1. SHAPE IRREGULARITY (spatial signal)
   - Mining excavations produce characteristically irregular, non-geometric patches
     with high perimeter-to-area ratios and lobate, pitted shapes.
   - Agricultural clearings are geometrically regular (rectangular or long linear
     strips following field boundaries).
   - We compute the "Shape Index" = perimeter / (2 * sqrt(π * area)), where a
     perfect circle = 1.0 and more irregular shapes score higher.
   - Reference: Carr & Zwick (2007), Smart Land-Use Analysis using LUCIS.
   - NOTE: This is computed from the GEE-derived polygon geometry.

2. WATER PROXIMITY (spatial + risk signal)
   - Mining near rivers is a strong predictor because (a) miners use river water,
     (b) mining typically targets alluvial gold deposits in river sediments, and
     (c) proximity to water amplifies environmental harm (direct contamination).
   - We use JRC Global Surface Water dataset to measure distance to mapped water
     bodies within the region.
   - Reference: Pekel et al. (2016), High-resolution mapping of global surface water.
     Nature, 540, 418–422.

3. BARE-SOIL SPECTRAL SIGNATURE (spectral signal)
   - Mining exposes mineral-rich subsoil (often iron-oxide-stained or lateritic)
     with a distinct spectral signature compared to freshly-tilled agricultural soil.
   - Agricultural bare soil shows moderate SWIR1/SWIR2 reflectance relative to
     visible bands. Mining tailings and subsoil exposures show elevated SWIR2
     reflectance and distinctly high B4 (red) due to iron oxide content.
   - We use the NDBI (Normalized Difference Bare-soil Index) approximation:
       Bare soil index (BSI) = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
     A high BSI confirms bare mineral soil exposure.
   - Additionally, the B11/B4 ratio distinguishes iron-stained (mining) bare soil
     (lower ratio) from agricultural bare soil (higher ratio due to higher SWIR
     relative to red). Reference: Deng et al. (2015), BCI: A combined spectral 
     index for barren lands mapping. Remote Sensing of Environment, 163, 15–25.
   - NOTE: Sentinel-2 B2 = Blue band, B4 = Red, B8 = NIR, B11 = SWIR1

IMPORTANT CAVEAT:
This scoring produces a PROBABILITY INDICATOR, not a definitive classification.
The output is intended to rank candidates by mining likelihood and surface which
sites warrant priority human review — it is not a binary "is mining / is not mining"
determination. Ground-truthing by field staff or cross-referencing with known
enforcement records is essential before any operational use.

An ML classifier with labeled training data from field surveys or government records
would improve accuracy significantly and is the intended next step if this
prototype advances to an operational deployment.

Scoring weights (tunable, see DEFAULT_CLASSIFICATION_WEIGHTS):
- Shape irregularity: 35% — strong signal but not exclusive to mining
- Water proximity: 40% — strongest single indicator for artisanal gold mining  
- Spectral signature: 25% — useful confirmation but can be noisy at Sentinel-2 resolution
"""

import ee
import numpy as np
from typing import Dict

# Scoring weights — these are documented assumptions based on literature review.
# A field expert or trained ML model should inform future adjustments.
DEFAULT_CLASSIFICATION_WEIGHTS = {
    "shape_irregularity": 0.35,  # Higher = more irregular patch shape (mining-like)
    "water_proximity": 0.40,     # Higher = closer to water (stronger mining indicator)
    "spectral_bare_soil": 0.25,  # Higher = more mining-like spectral signature
}

# Thresholds for normalizing raw metrics into [0, 1] scores
SHAPE_INDEX_TYPICAL_MINING = 2.5      # Shape index ≥ this → score approaches 1.0
SHAPE_INDEX_TYPICAL_AGRICULTURE = 1.3 # Shape index ≤ this → score approaches 0.0
WATER_PROXIMITY_MAX_M = 3000          # Distance > 3km → water proximity score = 0
WATER_PROXIMITY_HIGH_M = 500          # Distance ≤ 500m → water proximity score = 1.0


def compute_shape_irregularity_score(feature: ee.Feature) -> ee.Feature:
    """
    Compute a shape irregularity score for a candidate polygon.
    
    Shape Index = perimeter / (2 * sqrt(π * area))
    A circle (most compact shape) = 1.0; irregular/elongated patches score higher.
    
    Mining excavations are lobate and pitted; agricultural fields tend to be
    rectangular (low shape index). Score is normalized to [0, 1].
    
    Args:
        feature: Candidate change polygon with 'area_m2' property
    
    Returns:
        Feature with added 'shape_index' and 'shape_irregularity_score' [0,1] properties
    """
    area = ee.Number(feature.get('area_m2'))
    perimeter = feature.geometry().perimeter(maxError=1)
    
    # Shape Index: 1.0 for circle, higher for irregular shapes
    # Numerically: SI = perimeter / (2 * sqrt(pi * area))
    shape_index = perimeter.divide(
        area.multiply(ee.Number(np.pi)).sqrt().multiply(2)
    )
    
    # Normalize to [0, 1]:
    # shape_index <= 1.3 → score = 0 (compact/rectangular → not mining-like)
    # shape_index >= 2.5 → score = 1 (very irregular → mining-like)
    # Linear interpolation between
    min_si = ee.Number(SHAPE_INDEX_TYPICAL_AGRICULTURE)
    max_si = ee.Number(SHAPE_INDEX_TYPICAL_MINING)
    
    normalized_score = (
        shape_index.subtract(min_si)
        .divide(max_si.subtract(min_si))
        .max(ee.Number(0))
        .min(ee.Number(1))
    )
    
    return feature.set({
        'shape_index': shape_index,
        'shape_irregularity_score': normalized_score
    })


def compute_water_proximity_score(
    feature: ee.Feature,
    geometry: ee.Geometry
) -> ee.Feature:
    """
    Compute a water proximity score using JRC Global Surface Water dataset.
    
    Closer to permanent/seasonal water bodies → higher score (stronger mining indicator).
    Uses JRC Monthly Water History dataset to identify water presence.
    
    Reference: Pekel et al. (2016), Nature 540, 418–422.
    
    Args:
        feature: Candidate change polygon
        geometry: Analysis region (used to limit JRC dataset query area)
    
    Returns:
        Feature with added 'water_distance_m' and 'water_proximity_score' [0,1] properties
    
    Note:
        GEE computes distance to nearest water pixel at ~30m scale.
        If no water found within 3km, score = 0.
    """
    # JRC Global Surface Water — use "occurrence" layer (% of time the pixel was water)
    # Pixels with >20% occurrence treated as "water body" for proximity analysis
    jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
    water_presence = jrc.select('occurrence').gte(20)
    
    # Compute distance from each land pixel to the nearest water pixel
    # fastDistanceTransform returns distance in number of pixels
    water_distance = (
        water_presence.Not()  # non-water pixels
        .fastDistanceTransform()
        .sqrt()
        .multiply(ee.Image.pixelArea().sqrt())  # approximate metres
        .rename('water_distance_m')
    )
    
    # Sample the water distance at the centroid of the candidate polygon
    centroid = feature.geometry().centroid(maxError=1)
    distance_stats = water_distance.reduceRegion(
        reducer=ee.Reducer.min(),
        geometry=centroid.buffer(100),
        scale=30,
        maxPixels=1e6,
        bestEffort=True
    )
    
    dist_m = ee.Number(distance_stats.get('water_distance_m'))
    
    # Normalize: 0–500m → score 1.0; 500m–3000m → linear decay; >3000m → score 0
    max_dist = ee.Number(WATER_PROXIMITY_MAX_M)
    high_dist = ee.Number(WATER_PROXIMITY_HIGH_M)
    
    proximity_score = (
        max_dist.subtract(dist_m)
        .divide(max_dist.subtract(high_dist))
        .max(ee.Number(0))
        .min(ee.Number(1))
    )
    
    return feature.set({
        'water_distance_m': dist_m,
        'water_proximity_score': proximity_score
    })


def compute_spectral_bare_soil_score(feature: ee.Feature) -> ee.Feature:
    """
    Compute a spectral score distinguishing mining bare soil from agricultural bare soil.
    
    Uses the Bare Soil Index (BSI):
        BSI = ((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))
    
    High BSI confirms bare mineral soil.
    
    Additionally uses B11/B4 ratio to separate mining subsoil (iron-stained, low SWIR:Red
    ratio) from agricultural bare soil (higher SWIR:Red ratio from organic/mineral mix).
    
    Reference: Deng et al. (2015), Remote Sensing of Environment, 163, 15–25.
    
    Note: This approach uses mean band values extracted per candidate polygon
    (computed in change_detection.py). B2 (Blue) not extracted there; we approximate
    using the spectral information we do have (B3, B4, B8, B11, B12).
    
    A high bare-soil index combined with elevated NDVI loss confirms that the
    signal is true bare-earth exposure, not just seasonal vegetation change.
    
    Args:
        feature: Candidate polygon with spectral properties from extract_band_stats_for_candidates
                 (expects: NDVI_delta, B4, B8, B11, B12 as properties)
    
    Returns:
        Feature with added 'bsi_proxy' and 'spectral_bare_soil_score' [0,1] properties
    """
    # Pull spectral means extracted earlier by change_detection.py
    # These are mean reflectance values [0–1] for the candidate polygon
    b4 = ee.Number(feature.get('B4'))    # Red
    b8 = ee.Number(feature.get('B8'))    # NIR
    b11 = ee.Number(feature.get('B11'))  # SWIR1
    b12 = ee.Number(feature.get('B12'))  # SWIR2
    ndvi_delta = ee.Number(feature.get('NDVI_delta'))
    
    # BSI proxy without B2 (Blue) — use B3 (Green) as substitute
    # BSI_proxy = ((B11 + B4) - (B8 + B3)) / ((B11 + B4) + (B8 + B3))
    b3 = ee.Number(feature.get('B3'))    # Green (substituting for Blue in BSI)
    
    numerator = b11.add(b4).subtract(b8.add(b3))
    denominator = b11.add(b4).add(b8.add(b3))
    
    # Guard against zero denominator
    bsi_proxy = numerator.divide(
        denominator.add(ee.Number(1e-9))
    )
    
    # B11/B4 ratio: mining subsoil tends to have lower SWIR1/Red (iron oxide)
    # vs agricultural bare soil. Ratio < 1.5 suggests mining-like signature.
    swir_red_ratio = b11.divide(b4.add(ee.Number(1e-9)))
    
    # Normalize BSI proxy: higher = more bare soil exposed
    # Typical range: -0.3 to +0.3; values > 0.1 indicate strong bare soil
    bsi_norm = bsi_proxy.add(0.3).divide(0.6).max(0).min(1)
    
    # SWIR/Red ratio score: lower ratio = more mining-like
    # Ratio < 1.0 → score 1.0; Ratio > 2.5 → score 0
    swir_score = ee.Number(2.5).subtract(swir_red_ratio).divide(1.5).max(0).min(1)
    
    # Combined spectral score: average of BSI and SWIR/Red indicator
    spectral_score = bsi_norm.multiply(0.5).add(swir_score.multiply(0.5))
    
    return feature.set({
        'bsi_proxy': bsi_proxy,
        'swir_red_ratio': swir_red_ratio,
        'spectral_bare_soil_score': spectral_score
    })


def compute_mining_likelihood_score(
    feature: ee.Feature,
    weights: Dict[str, float] = None
) -> ee.Feature:
    """
    Combine the three sub-scores into a final mining likelihood score.
    
    Final score = (shape_weight × shape_score) + (water_weight × water_score)
                + (spectral_weight × spectral_score)
    
    Score is in [0, 1]:
    - 0.0–0.35: Low likelihood — probable agricultural/construction/natural change
    - 0.35–0.6: Medium likelihood — ambiguous, warrants review
    - 0.6–1.0: High likelihood — likely mining activity
    
    These thresholds are provisional — calibration against known sites would
    improve their accuracy.
    
    Args:
        feature: Candidate polygon with shape, water proximity, and spectral sub-scores
        weights: Dict of weights (defaults to DEFAULT_CLASSIFICATION_WEIGHTS)
    
    Returns:
        Feature with added 'mining_likelihood' [0,1] and 'mining_class' properties
    """
    if weights is None:
        weights = DEFAULT_CLASSIFICATION_WEIGHTS
    
    shape_score = ee.Number(feature.get('shape_irregularity_score'))
    water_score = ee.Number(feature.get('water_proximity_score'))
    spectral_score = ee.Number(feature.get('spectral_bare_soil_score'))
    
    # Weighted sum
    mining_likelihood = (
        shape_score.multiply(weights["shape_irregularity"])
        .add(water_score.multiply(weights["water_proximity"]))
        .add(spectral_score.multiply(weights["spectral_bare_soil"]))
    )
    
    # Classify into interpretable categories
    mining_class = (
        ee.Algorithms.If(mining_likelihood.gte(0.60), 'high_likelihood',
            ee.Algorithms.If(mining_likelihood.gte(0.35), 'medium_likelihood',
                'low_likelihood'))
    )
    
    return feature.set({
        'mining_likelihood': mining_likelihood,
        'mining_class': mining_class
    })


def classify_candidates(
    candidates: ee.FeatureCollection,
    geometry: ee.Geometry,
    weights: Dict[str, float] = None
) -> ee.FeatureCollection:
    """
    Run the full classification pipeline on candidate change polygons.
    
    Pipeline:
    1. Compute shape irregularity score per polygon
    2. Compute water proximity score per polygon  
    3. Compute spectral bare-soil score per polygon
    4. Combine into a final mining likelihood score
    
    Args:
        candidates: FeatureCollection from change_detection.run_change_detection()
                    (must include spectral properties from extract_band_stats_for_candidates)
        geometry: Analysis region geometry
        weights: Optional custom classification weights
    
    Returns:
        FeatureCollection with full classification scores added to each feature
    """
    print("Computing shape irregularity scores...")
    candidates = candidates.map(compute_shape_irregularity_score)
    
    print("Computing water proximity scores...")
    # ee.FeatureCollection.map() doesn't allow closures easily with geometry argument
    # We pass geometry via ee.Algorithms.If workaround: use a server-side constant
    candidates = candidates.map(
        lambda f: compute_water_proximity_score(f, geometry)
    )
    
    print("Computing spectral bare-soil scores...")
    candidates = candidates.map(compute_spectral_bare_soil_score)
    
    print("Computing combined mining likelihood scores...")
    candidates = candidates.map(
        lambda f: compute_mining_likelihood_score(f, weights)
    )
    
    return candidates


def get_score_explanation(feature_properties: dict) -> str:
    """
    Generate a human-readable explanation of why a site scored the way it did.
    
    This is important for institutional credibility — analysts should understand
    *why* a site was flagged, not just that it scored highly.
    
    Args:
        feature_properties: Dict of properties from a classified candidate feature
    
    Returns:
        Formatted explanation string
    """
    shape = feature_properties.get('shape_irregularity_score', 0)
    water = feature_properties.get('water_proximity_score', 0)
    spectral = feature_properties.get('spectral_bare_soil_score', 0)
    likelihood = feature_properties.get('mining_likelihood', 0)
    mining_class = feature_properties.get('mining_class', 'unknown')
    water_dist = feature_properties.get('water_distance_m', None)
    ndvi_delta = feature_properties.get('NDVI_delta', None)
    
    explanations = []
    
    # Shape analysis
    if shape >= 0.7:
        explanations.append(f"Patch shape is highly irregular (score {shape:.2f}) — consistent with excavation activity")
    elif shape >= 0.4:
        explanations.append(f"Patch shape is moderately irregular (score {shape:.2f}) — ambiguous")
    else:
        explanations.append(f"Patch shape is relatively regular (score {shape:.2f}) — more consistent with agricultural field")
    
    # Water proximity
    if water_dist is not None:
        dist_km = water_dist / 1000
        if water >= 0.8:
            explanations.append(f"Site is {dist_km:.1f}km from water — very close, significant contamination risk")
        elif water >= 0.4:
            explanations.append(f"Site is {dist_km:.1f}km from water — moderate proximity")
        else:
            explanations.append(f"Site is {dist_km:.1f}km from water — distant from waterways")
    
    # Spectral
    if spectral >= 0.7:
        explanations.append(f"Spectral signature (score {spectral:.2f}) suggests mineral subsoil exposure")
    elif spectral >= 0.4:
        explanations.append(f"Spectral signature (score {spectral:.2f}) is ambiguous between mining and agricultural bare soil")
    else:
        explanations.append(f"Spectral signature (score {spectral:.2f}) more consistent with agricultural or topsoil exposure")
    
    # NDVI
    if ndvi_delta is not None:
        explanations.append(f"Vegetation loss index (NDVI Δ): {ndvi_delta:.3f}")
    
    class_labels = {
        'high_likelihood': '⚠ HIGH likelihood of mining activity',
        'medium_likelihood': '⚡ MEDIUM likelihood — human review recommended',
        'low_likelihood': '✓ LOW likelihood of mining activity'
    }
    summary = class_labels.get(mining_class, f"Score: {likelihood:.2f}")
    
    return f"{summary}\n" + "\n".join(f"  • {e}" for e in explanations)
