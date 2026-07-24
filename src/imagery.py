"""
imagery.py — Google Earth Engine data fetching for GalamseySentinel

Fetches cloud-masked Sentinel-2 imagery for specified regions and date ranges.
Provides utility functions for region selection (preset corridors + custom bounding boxes).
"""

import ee
import datetime
from typing import Tuple, Dict, List

# Preset region definitions — known illegal mining hotspots along major river corridors
# (coordinates: [west, south, east, north] bounding box)
PRESET_REGIONS = {
    "pra_river_corridor": {
        "name": "Pra River Corridor",
        "bounds": [-1.8, 5.6, -1.2, 6.2],
        "description": "Heavily affected mining corridor along Pra River basin"
    },
    "ankobra_river_corridor": {
        "name": "Ankobra River Corridor",
        "bounds": [-2.3, 4.9, -1.7, 5.5],
        "description": "Southwestern mining region, Ankobra River basin"
    },
    "birim_river_corridor": {
        "name": "Birim River Corridor",
        "bounds": [-0.9, 5.9, -0.3, 6.5],
        "description": "Eastern region mining hotspot, Birim River basin"
    },
    "offin_river_corridor": {
        "name": "Offin River Corridor",
        "bounds": [-1.9, 6.4, -1.3, 7.0],
        "description": "Central region mining area, Offin River tributary"
    },
    "volta_basin_north": {
        "name": "Volta Basin (Northern)",
        "bounds": [-1.1, 9.5, -0.4, 10.2],
        "description": "Northern Ghana mining pressure zone, upper Volta basin"
    },
    "tano_river_corridor": {
        "name": "Tano River Corridor",
        "bounds": [-2.6, 6.8, -2.0, 7.4],
        "description": "Western corridor with growing artisanal activity, Tano River"
    }
}


def initialize_earth_engine():
    """
    Initialize Earth Engine API.
    
    Requires prior authentication via:
        earthengine authenticate
    
    Raises:
        Exception: If authentication has not been completed or fails
    """
    try:
        ee.Initialize(project='galamsey-sentinel-503406')
        print("Earth Engine initialized successfully.")
    except Exception as e:
        raise Exception(
            f"Failed to initialize Earth Engine: {e}\n"
            "Please run 'earthengine authenticate' first and complete the browser authentication flow."
        )


def get_region_geometry(region_key: str = None, custom_bounds: List[float] = None) -> ee.Geometry:
    """
    Get an Earth Engine Geometry object for the specified region.
    
    Args:
        region_key: Key from PRESET_REGIONS (e.g. "pra_river_corridor"), or None
        custom_bounds: Custom [west, south, east, north] bounding box, or None
    
    Returns:
        ee.Geometry.Rectangle for the specified region
    
    Raises:
        ValueError: If neither region_key nor custom_bounds provided, or invalid region_key
    """
    if region_key:
        if region_key not in PRESET_REGIONS:
            raise ValueError(
                f"Unknown region_key '{region_key}'. "
                f"Available: {', '.join(PRESET_REGIONS.keys())}"
            )
        bounds = PRESET_REGIONS[region_key]["bounds"]
    elif custom_bounds:
        if len(custom_bounds) != 4:
            raise ValueError("custom_bounds must be [west, south, east, north]")
        bounds = custom_bounds
    else:
        raise ValueError("Must provide either region_key or custom_bounds")
    
    return ee.Geometry.Rectangle(bounds)


def fetch_sentinel2_composite(
    geometry: ee.Geometry,
    start_date: str,
    end_date: str,
    cloud_threshold: int = 20
) -> ee.Image:
    """
    Fetch a cloud-masked, median-composite Sentinel-2 image for the given region and date range.

    Automatically relaxes cloud threshold (up to 80%) if no images are found at the
    requested threshold — common in Ghana's wet season (April–October).

    Args:
        geometry: Earth Engine geometry defining the region of interest
        start_date: Start date string in 'YYYY-MM-DD' format
        end_date: End date string in 'YYYY-MM-DD' format
        cloud_threshold: Maximum cloud cover percentage to include (default 20%)

    Returns:
        ee.Image: Median composite of Sentinel-2 imagery with cloud masking applied

    Raises:
        ValueError: If no imagery found even at maximum cloud threshold
    """

    def mask_clouds_s2(image):
        """Apply cloud mask using QA60 band (bits 10 & 11)"""
        qa = image.select('QA60')
        cloud_mask = qa.bitwiseAnd(1 << 10).eq(0).And(
            qa.bitwiseAnd(1 << 11).eq(0)
        )
        return image.updateMask(cloud_mask).divide(10000)  # Scale to [0-1] reflectance

    # Try progressively more permissive cloud thresholds
    thresholds_to_try = sorted(set([cloud_threshold, 35, 50, 70, 80, 90]))

    for threshold in thresholds_to_try:
        collection = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(geometry)
            .filterDate(start_date, end_date)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', threshold))
            .map(mask_clouds_s2)
        )

        count = collection.size().getInfo()
        if count > 0:
            if threshold > cloud_threshold:
                print(f"  ⚠ Cloud threshold relaxed to {threshold}% — found {count} image(s).")
            else:
                print(f"  Found {count} image(s) at ≤{threshold}% cloud cover.")
            return collection.median().clip(geometry)

    raise ValueError(
        f"No Sentinel-2 imagery found for {start_date}–{end_date} in this region, "
        f"even at 80% cloud cover. Try a longer date range or different period."
    )


def fetch_image_pair(
    region_key: str = None,
    custom_bounds: List[float] = None,
    baseline_start: str = None,
    baseline_end: str = None,
    current_start: str = None,
    current_end: str = None
) -> Tuple[ee.Image, ee.Image, ee.Geometry]:
    """
    Fetch a baseline and current image pair for change detection.
    
    Args:
        region_key: Preset region identifier (e.g. "pra_river_corridor")
        custom_bounds: Custom [west, south, east, north] bounding box
        baseline_start: Baseline period start date 'YYYY-MM-DD'
        baseline_end: Baseline period end date 'YYYY-MM-DD'
        current_start: Current period start date 'YYYY-MM-DD'
        current_end: Current period end date 'YYYY-MM-DD'
    
    Returns:
        Tuple of (baseline_image, current_image, geometry)
    
    Example:
        >>> baseline, current, geom = fetch_image_pair(
        ...     region_key="pra_river_corridor",
        ...     baseline_start="2023-01-01",
        ...     baseline_end="2023-03-31",
        ...     current_start="2024-01-01",
        ...     current_end="2024-03-31"
        ... )
    """
    geometry = get_region_geometry(region_key=region_key, custom_bounds=custom_bounds)
    
    print(f"Fetching baseline imagery: {baseline_start} to {baseline_end}...")
    baseline_image = fetch_sentinel2_composite(geometry, baseline_start, baseline_end)
    
    print(f"Fetching current imagery: {current_start} to {current_end}...")
    current_image = fetch_sentinel2_composite(geometry, current_start, current_end)
    
    print("Image pair fetched successfully.")
    return baseline_image, current_image, geometry


def test_earth_engine_connection():
    """
    Test Earth Engine connection with a minimal query.
    
    Fetches basic information about a single Sentinel-2 image to verify authentication
    and API access are working correctly.
    
    Returns:
        bool: True if connection successful
    
    Raises:
        Exception: If connection test fails
    """
    try:
        # Test query: fetch one Sentinel-2 image from a known location (Accra, Ghana)
        test_point = ee.Geometry.Point([-0.1969, 5.6037])  # Accra coordinates
        test_collection = (
            ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(test_point)
            .filterDate('2024-01-01', '2024-01-15')
            .limit(1)
        )
        
        # Force server evaluation
        image_count = test_collection.size().getInfo()
        
        if image_count > 0:
            first_image = test_collection.first()
            image_id = first_image.get('system:id').getInfo()
            print(f"✓ Earth Engine connection test passed.")
            print(f"  Sample image retrieved: {image_id}")
            return True
        else:
            print("⚠ Earth Engine connection test: No images found in test query (possible, but unusual).")
            return True
    except Exception as e:
        raise Exception(f"Earth Engine connection test failed: {e}")


if __name__ == "__main__":
    # Test script — verifies authentication and basic imagery fetch
    print("Testing Earth Engine connection...")
    initialize_earth_engine()
    test_earth_engine_connection()
    
    print("\nTesting image fetch for Pra River corridor...")
    try:
        baseline, current, geom = fetch_image_pair(
            region_key="pra_river_corridor",
            baseline_start="2023-06-01",
            baseline_end="2023-08-31",
            current_start="2024-06-01",
            current_end="2024-08-31"
        )
        print("✓ Image pair fetch successful — imagery module ready.")
    except Exception as e:
        print(f"✗ Image fetch failed: {e}")
