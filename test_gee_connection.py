"""
test_gee_connection.py — Quick Earth Engine authentication and imagery test

Run this AFTER completing `earthengine authenticate` to verify everything works
before launching the main Streamlit app.

Usage:
    python test_gee_connection.py
"""

import sys

print("=" * 60)
print("GalamseySentinel — Earth Engine Connection Test")
print("=" * 60)

# Step 1: Import
print("\n[1/4] Importing earthengine-api...")
try:
    import ee
    print("    ✓ earthengine-api imported successfully")
except ImportError:
    print("    ✗ earthengine-api not installed.")
    print("      Run: pip install earthengine-api==1.0.0")
    sys.exit(1)

# Step 2: Initialize
print("\n[2/4] Initializing Earth Engine (requires prior earthengine authenticate)...")
try:
    ee.Initialize(project='galamsey-sentinel-503406')
    print("    ✓ Earth Engine initialized")
except Exception as e:
    print(f"    ✗ Initialization failed: {e}")
    print()
    print("    Action required:")
    print("    1. Run: earthengine authenticate")
    print("    2. Follow the browser link and complete Google login")
    print("    3. Paste the authorization code back into the terminal")
    print("    4. Re-run this test script")
    sys.exit(1)

# Step 3: Trivial test query — Accra area
print("\n[3/4] Running test query (Sentinel-2 image near Accra)...")
try:
    test_point = ee.Geometry.Point([-0.1969, 5.6037])
    collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(test_point)
        .filterDate('2024-01-01', '2024-03-31')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
        .limit(3)
    )
    count = collection.size().getInfo()
    print(f"    ✓ Query returned {count} image(s) for Jan–Mar 2024 near Accra")
    
    if count > 0:
        first = collection.first()
        image_id = first.get('system:id').getInfo()
        date_str = ee.Date(first.get('system:time_start')).format('YYYY-MM-dd').getInfo()
        print(f"    ✓ First image: {image_id}")
        print(f"    ✓ Image date: {date_str}")
except Exception as e:
    print(f"    ✗ Test query failed: {e}")
    print("      Your authentication may have expired. Run: earthengine authenticate")
    sys.exit(1)

# Step 4: Test Pra River corridor imagery
print("\n[4/4] Testing fetch for Pra River corridor (known mining area)...")
try:
    pra_bounds = [-1.8, 5.6, -1.2, 6.2]
    pra_geometry = ee.Geometry.Rectangle(pra_bounds)
    
    pra_collection = (
        ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
        .filterBounds(pra_geometry)
        .filterDate('2024-01-01', '2024-03-31')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
    )
    
    pra_count = pra_collection.size().getInfo()
    print(f"    ✓ Pra River corridor: {pra_count} images available (Jan–Mar 2024)")
    
    if pra_count > 0:
        # Quick NDVI test
        composite = pra_collection.median().divide(10000)
        ndvi = composite.normalizedDifference(['B8', 'B4']).rename('NDVI')
        
        ndvi_stats = ndvi.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=pra_geometry,
            scale=500,  # coarse scale for quick test
            maxPixels=1e6
        ).getInfo()
        
        mean_ndvi = ndvi_stats.get('NDVI', None)
        if mean_ndvi is not None:
            print(f"    ✓ Mean NDVI for Pra corridor: {mean_ndvi:.4f}")
            if mean_ndvi > 0.3:
                print(f"      (Healthy forest/vegetation baseline — expected for this region)")
            elif mean_ndvi > 0.1:
                print(f"      (Mixed vegetation/degraded — some mining/agriculture visible)")
        
except Exception as e:
    print(f"    ✗ Pra River test failed: {e}")
    sys.exit(1)

print()
print("=" * 60)
print("✓ ALL TESTS PASSED — Earth Engine is working correctly")
print("  You can now run the Streamlit app:")
print("  streamlit run app.py")
print("=" * 60)
