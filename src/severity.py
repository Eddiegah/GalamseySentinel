"""
severity.py — Environmental severity and urgency scoring for GalamseySentinel

Combines multiple environmental impact signals into a ranked severity score per
flagged site. The goal is to surface which sites warrant priority enforcement
attention — not just which sites are likely mining, but which are causing (or
are at highest risk of causing) the most environmental harm.

METHODOLOGY — SEVERITY SCORING
================================
Three weighted signals feed the severity score:

1. PROXIMITY TO DRINKING-WATER SOURCES (weight: 45%)
   - Highest weight because direct threat to drinking water is the primary public
     health dimension. Mercury contamination from artisanal gold mining (typically
     using mercury-gold amalgamation) enters river systems and affects downstream
     communities.
   - We use the JRC Global Surface Water dataset to identify water bodies, and
     assume communities downstream on major river corridors are at risk.
     No community-level water-intake data is available without government
     partnership, so we use proximity to named water bodies as a proxy.
   - Limitation: this does not account for flow direction. A site upstream of a
     major intake is more dangerous than an equidistant site downstream. River
     flow-direction data (e.g. from HydroRivers dataset) would improve this.

2. RATE OF AREA EXPANSION (weight: 30%)
   - An actively expanding site represents ongoing and escalating harm; a static
     or shrinking site may already be abandoned or under enforcement action.
   - Requires historical records in the SQLite database (trends.py) to compute.
     If no prior record exists, this component defaults to a neutral score (0.5).
   - Computed as: area_change_rate = (current_area - prior_area) / prior_area

3. PROXIMITY TO FOREST RESERVES AND PROTECTED AREAS (weight: 25%)
   - Ghana has designated Forest Reserves and the Atewa Range Forest Reserve
     (among others) that represent critical biodiversity and watershed values.
     Mining inside or adjacent to reserves is particularly ecologically damaging
     and is also illegal under Ghanaian law (Minerals Act, 2006).
   - We use the WDPA (World Database of Protected Areas) dataset available via
     GEE as the global reference for protected area boundaries.

SEVERITY SCALE:
   - 0.0–0.35: Low environmental severity
   - 0.35–0.60: Moderate — warrants monitoring
   - 0.60–0.80: High — priority for agency response
   - 0.80–1.00: Critical — immediate attention recommended

NOTE: This severity score ranks sites relative to each other within the analysed
region and time period. It is not calibrated as an absolute measure of ecological
damage in ha, kg of mercury, or other quantified units. Quantified impact would
require field sampling, which is beyond remote-sensing scope.
"""

import ee
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

# Scoring weights — documented assumptions, see methodology note above
DEFAULT_SEVERITY_WEIGHTS = {
    "drinking_water_proximity": 0.45,  # Highest weight: direct public health risk
    "area_expansion_rate": 0.30,       # Active/growing sites = ongoing harm
    "protected_area_proximity": 0.25,  # Biodiversity and legal severity
}

# Distance thresholds for scoring
DRINKING_WATER_HIGH_PROXIMITY_M = 500    # ≤ 500m → max score (1.0)
DRINKING_WATER_MAX_PROXIMITY_M = 5000   # ≥ 5km → score 0.0
PROTECTED_AREA_HIGH_PROXIMITY_M = 1000  # ≤ 1km → max score (1.0)
PROTECTED_AREA_MAX_PROXIMITY_M = 10000  # ≥ 10km → score 0.0


def compute_drinking_water_proximity_score(
    feature: ee.Feature,
) -> ee.Feature:
    """
    Score a site by proximity to water bodies used or potentially used for drinking.
    
    Uses JRC Global Surface Water "max_extent" layer as proxy for all permanent
    and seasonal water bodies. Proximity computed as minimum distance from the
    candidate polygon to any water pixel.
    
    Limitation:
        This does not distinguish drinking-water intakes from other water bodies.
        River proximity alone is used as a proxy. A site on the Pra River
        (which supplies water to communities including Twifo Atti Morkwa district)
        scores higher than a site near a seasonal pond.
    
    Args:
        feature: Candidate polygon with geometry
    
    Returns:
        Feature with added 'drinking_water_dist_m' and 'drinking_water_score' [0,1]
    """
    # JRC surface water maximum extent (any pixel ever observed as water)
    jrc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
    water_max_extent = jrc.select('max_extent')
    
    # Distance transform: pixels in metres to nearest water
    water_distance = (
        water_max_extent.Not()
        .fastDistanceTransform()
        .sqrt()
        .multiply(ee.Image.pixelArea().sqrt())
        .rename('water_distance')
    )
    
    # Minimum distance within the candidate polygon
    dist_stats = water_distance.reduceRegion(
        reducer=ee.Reducer.min(),
        geometry=feature.geometry(),
        scale=30,
        maxPixels=1e7,
        bestEffort=True
    )
    
    dist_m = ee.Number(dist_stats.get('water_distance'))
    
    # Normalize: ≤500m → 1.0, ≥5000m → 0.0, linear between
    high = ee.Number(DRINKING_WATER_HIGH_PROXIMITY_M)
    max_d = ee.Number(DRINKING_WATER_MAX_PROXIMITY_M)
    
    score = (
        max_d.subtract(dist_m)
        .divide(max_d.subtract(high))
        .max(ee.Number(0))
        .min(ee.Number(1))
    )
    
    return feature.set({
        'drinking_water_dist_m': dist_m,
        'drinking_water_score': score
    })


def compute_protected_area_proximity_score(feature: ee.Feature) -> ee.Feature:
    """
    Score a site by proximity to protected areas and forest reserves.
    
    Uses WDPA (World Database on Protected Areas) dataset available in GEE.
    Sites inside or immediately adjacent to protected areas score higher.
    
    Reference: WDPA data from IUCN and UNEP-WCMC.
    GEE dataset: 'WCMC/WDPA/current/polygons'
    
    Args:
        feature: Candidate polygon
    
    Returns:
        Feature with added 'protected_area_dist_m' and 'protected_area_score' [0,1]
    """
    # WDPA protected area polygons — filter to Ghana (ISO3 = GHA)
    wdpa = (
        ee.FeatureCollection('WCMC/WDPA/current/polygons')
        .filter(ee.Filter.eq('ISO3', 'GHA'))
    )
    
    # Rasterize WDPA to compute distance
    # Paint protected areas onto an empty image
    empty = ee.Image(0).byte()
    protected_raster = empty.paint(wdpa, 1).rename('protected')
    
    # Distance from candidate to nearest protected area pixel
    protected_distance = (
        protected_raster.Not()
        .fastDistanceTransform()
        .sqrt()
        .multiply(ee.Image.pixelArea().sqrt())
        .rename('protected_dist')
    )
    
    dist_stats = protected_distance.reduceRegion(
        reducer=ee.Reducer.min(),
        geometry=feature.geometry(),
        scale=100,
        maxPixels=1e7,
        bestEffort=True
    )
    
    dist_m = ee.Number(dist_stats.get('protected_dist'))
    
    # If inside protected area (dist ≈ 0), score = 1.0
    # ≤1km → 1.0; ≥10km → 0.0; linear between
    high = ee.Number(PROTECTED_AREA_HIGH_PROXIMITY_M)
    max_d = ee.Number(PROTECTED_AREA_MAX_PROXIMITY_M)
    
    score = (
        max_d.subtract(dist_m)
        .divide(max_d.subtract(high))
        .max(ee.Number(0))
        .min(ee.Number(1))
    )
    
    return feature.set({
        'protected_area_dist_m': dist_m,
        'protected_area_score': score
    })


def compute_area_expansion_score(
    feature: ee.Feature,
    prior_records: Optional[List[Dict]] = None
) -> ee.Feature:
    """
    Score a site by its rate of area expansion relative to a prior recorded area.
    
    If no prior record exists in the historical database, returns a neutral score
    (0.5) — indicating we cannot determine whether this site is new, expanding, or
    stable.
    
    Expansion rate is computed as:
        rate = (current_area_ha - prior_area_ha) / prior_area_ha
    
    A site that has doubled in area gets a high expansion score.
    A site that has shrunk (enforcement success?) gets a low score.
    
    Args:
        feature: Candidate polygon with 'area_ha' property
        prior_records: List of dicts from trends database matching this approximate
                       location (passed in from the dashboard/app.py call, already
                       queried by trends.py)
    
    Returns:
        Feature with added 'expansion_rate' and 'expansion_score' [0,1] properties
    """
    current_area_ha = ee.Number(feature.get('area_ha'))
    
    if prior_records and len(prior_records) > 0:
        # Use most recent prior record
        latest_prior = sorted(prior_records, key=lambda r: r['detection_date'])[-1]
        prior_area_ha = latest_prior['area_ha']
        
        # Server-side computation not possible here since prior_records is Python-side
        # Compute locally and set as client-side property
        if prior_area_ha > 0:
            # We'll compute this client-side via getInfo and set back
            # For GEE server-side flow, this is handled in the dashboard by
            # getting the area first, then computing
            expansion_rate_placeholder = None  # resolved in score_and_rank_sites
        else:
            expansion_rate_placeholder = None
    
    # Default to neutral score when no history available
    return feature.set({
        'expansion_rate': None,
        'expansion_score': 0.5,
        'expansion_note': 'No prior record — cannot determine trend'
    })


def compute_expansion_score_from_values(
    current_area_ha: float,
    prior_area_ha: Optional[float]
) -> tuple:
    """
    Compute expansion rate and score from Python-side area values.
    
    Called after ee.Feature properties have been evaluated (getInfo) so we
    can work with actual Python floats.
    
    Args:
        current_area_ha: Current detected area in hectares
        prior_area_ha: Prior recorded area, or None if no history
    
    Returns:
        (expansion_rate, expansion_score, note) tuple
    """
    if prior_area_ha is None or prior_area_ha <= 0:
        return (None, 0.5, "No prior record — cannot determine trend")
    
    expansion_rate = (current_area_ha - prior_area_ha) / prior_area_ha
    
    # Normalize: rate ≥ +1.0 (doubled) → score 1.0; rate ≤ -0.5 → score 0.0
    # Rate of 0 → score 0.5 (no change)
    score = (expansion_rate + 0.5) / 1.5
    score = max(0.0, min(1.0, score))
    
    if expansion_rate > 0.5:
        note = f"Expanding rapidly (+{expansion_rate*100:.0f}% since last record)"
    elif expansion_rate > 0.1:
        note = f"Moderately expanding (+{expansion_rate*100:.0f}%)"
    elif expansion_rate < -0.1:
        note = f"Shrinking or stable ({expansion_rate*100:.0f}% — possible enforcement effect)"
    else:
        note = f"Approximately stable ({expansion_rate*100:+.0f}%)"
    
    return (expansion_rate, score, note)


def compute_final_severity_score(
    drinking_water_score: float,
    expansion_score: float,
    protected_area_score: float,
    weights: Dict[str, float] = None
) -> float:
    """
    Compute the final weighted severity score.
    
    Args:
        drinking_water_score: [0,1] proximity to water score
        expansion_score: [0,1] area expansion score
        protected_area_score: [0,1] proximity to protected areas
        weights: Custom weights dict (defaults to DEFAULT_SEVERITY_WEIGHTS)
    
    Returns:
        Final severity score in [0, 1]
    """
    if weights is None:
        weights = DEFAULT_SEVERITY_WEIGHTS
    
    score = (
        drinking_water_score * weights["drinking_water_proximity"]
        + expansion_score * weights["area_expansion_rate"]
        + protected_area_score * weights["protected_area_proximity"]
    )
    return round(min(1.0, max(0.0, score)), 4)


def classify_severity_level(score: float) -> str:
    """Return a human-readable severity label for a score."""
    if score >= 0.80:
        return "CRITICAL"
    elif score >= 0.60:
        return "HIGH"
    elif score >= 0.35:
        return "MODERATE"
    else:
        return "LOW"


def score_and_rank_sites(
    classified_candidates: list,
    prior_records_map: Optional[Dict[str, List[Dict]]] = None,
    weights: Dict[str, float] = None
) -> pd.DataFrame:
    """
    Compute severity scores for all sites and return a ranked DataFrame.
    
    This function works with the client-side (Python-evaluated) properties from
    classified candidates. After GEE classification, properties are extracted
    via getInfo() calls in app.py and passed here.
    
    Args:
        classified_candidates: List of dicts, each representing a candidate site
                               with all classification and severity sub-scores
        prior_records_map: Dict mapping site_id (or approximate location key) to
                           list of historical records from trends.py
        weights: Custom severity weights
    
    Returns:
        pandas DataFrame with all sites, sorted by severity_score descending
    """
    if weights is None:
        weights = DEFAULT_SEVERITY_WEIGHTS
    
    results = []
    
    for site in classified_candidates:
        site_id = site.get('system:index', 'unknown')
        area_ha = site.get('area_ha', 0)
        
        # Retrieve expansion history
        prior_records = (prior_records_map or {}).get(site_id, None)
        prior_area = None
        if prior_records:
            latest = sorted(prior_records, key=lambda r: r['detection_date'])[-1]
            prior_area = latest.get('area_ha', None)
        
        expansion_rate, expansion_score, expansion_note = compute_expansion_score_from_values(
            current_area_ha=area_ha,
            prior_area_ha=prior_area
        )
        
        # Sub-scores (computed server-side, now available as evaluated properties)
        drinking_water_score = site.get('drinking_water_score', 0.5)
        protected_area_score = site.get('protected_area_score', 0.0)
        
        severity = compute_final_severity_score(
            drinking_water_score=drinking_water_score,
            expansion_score=expansion_score,
            protected_area_score=protected_area_score,
            weights=weights
        )
        
        severity_level = classify_severity_level(severity)
        
        results.append({
            'site_id': site_id,
            'area_ha': area_ha,
            'mining_likelihood': site.get('mining_likelihood', 0),
            'mining_class': site.get('mining_class', 'unknown'),
            'severity_score': severity,
            'severity_level': severity_level,
            'drinking_water_score': drinking_water_score,
            'drinking_water_dist_m': site.get('drinking_water_dist_m', None),
            'expansion_score': expansion_score,
            'expansion_rate': expansion_rate,
            'expansion_note': expansion_note,
            'protected_area_score': protected_area_score,
            'protected_area_dist_m': site.get('protected_area_dist_m', None),
            'shape_irregularity_score': site.get('shape_irregularity_score', 0),
            'water_proximity_score': site.get('water_proximity_score', 0),
            'spectral_bare_soil_score': site.get('spectral_bare_soil_score', 0),
            'ndvi_delta': site.get('NDVI_delta', None),
            'ndti_delta': site.get('NDTI_delta', None),
            'geometry': site.get('.geo', None)  # GeoJSON geometry from GEE
        })
    
    df = pd.DataFrame(results)
    
    if not df.empty:
        # Primary sort: severity score; secondary: mining likelihood
        df = df.sort_values(
            ['severity_score', 'mining_likelihood'],
            ascending=False
        ).reset_index(drop=True)
        df.insert(0, 'rank', range(1, len(df) + 1))
    
    return df


def get_severity_explanation(site: dict) -> str:
    """
    Generate a human-readable explanation of the severity score for a site.
    
    Args:
        site: Dict of site properties (from ranked DataFrame row or dict)
    
    Returns:
        Formatted explanation string suitable for dashboard display
    """
    severity = site.get('severity_score', 0)
    level = site.get('severity_level', 'UNKNOWN')
    
    explanations = []
    
    # Water
    water_score = site.get('drinking_water_score', 0)
    water_dist = site.get('drinking_water_dist_m', None)
    if water_dist is not None:
        dist_km = water_dist / 1000
        explanations.append(
            f"Water proximity: {dist_km:.1f}km (score {water_score:.2f}) — "
            + ("high risk of contamination" if water_score >= 0.7 else "moderate risk")
        )
    
    # Expansion
    expansion_score = site.get('expansion_score', 0.5)
    expansion_note = site.get('expansion_note', 'No history available')
    explanations.append(f"Activity trend: {expansion_note} (score {expansion_score:.2f})")
    
    # Protected areas
    pa_score = site.get('protected_area_score', 0)
    pa_dist = site.get('protected_area_dist_m', None)
    if pa_dist is not None:
        pa_km = pa_dist / 1000
        if pa_score >= 0.7:
            explanations.append(f"Protected area proximity: {pa_km:.1f}km — ecologically critical zone")
        elif pa_score >= 0.3:
            explanations.append(f"Protected area proximity: {pa_km:.1f}km — moderate concern")
        else:
            explanations.append(f"Protected area proximity: {pa_km:.1f}km — distant from reserves")
    
    severity_icons = {
        'CRITICAL': '🔴 CRITICAL',
        'HIGH': '🟠 HIGH',
        'MODERATE': '🟡 MODERATE',
        'LOW': '🟢 LOW'
    }
    level_str = severity_icons.get(level, level)
    
    return f"Severity: {level_str} ({severity:.2f})\n" + "\n".join(f"  • {e}" for e in explanations)
