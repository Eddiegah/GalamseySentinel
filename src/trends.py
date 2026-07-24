"""
trends.py — Historical trend tracking for GalamseySentinel

Stores detected sites and severity scores over time in a local SQLite database,
enabling trend analysis: is a region getting worse, has enforcement been effective,
which corridors are newly active?

Database schema:
- detections: One row per detected site per analysis run
- analysis_runs: Metadata about each analysis session

The local DB file is gitignored (data/*.db) since it contains exact site coordinates
and should not be published without institutional review.
"""

import sqlite3
import json
import os
import pandas as pd
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

# Database location — kept outside src/ so it's not bundled into the package
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
DB_PATH = os.path.join(DATA_DIR, 'galamsey_sentinel.db')


def get_connection() -> sqlite3.Connection:
    """
    Get a SQLite connection, creating the database and tables if they don't exist.
    
    Returns:
        sqlite3.Connection with row_factory set to sqlite3.Row for dict-like access
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    _create_tables_if_needed(conn)
    return conn


def _create_tables_if_needed(conn: sqlite3.Connection):
    """Create database schema if it doesn't already exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS analysis_runs (
            run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date        TEXT NOT NULL,          -- ISO datetime of this analysis
            region_key      TEXT NOT NULL,          -- e.g. "pra_river_corridor"
            baseline_start  TEXT NOT NULL,
            baseline_end    TEXT NOT NULL,
            current_start   TEXT NOT NULL,
            current_end     TEXT NOT NULL,
            ndvi_threshold  REAL NOT NULL,
            ndti_threshold  REAL NOT NULL,
            site_count      INTEGER,
            notes           TEXT
        );
        
        CREATE TABLE IF NOT EXISTS detections (
            detection_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id          INTEGER NOT NULL REFERENCES analysis_runs(run_id),
            site_id         TEXT NOT NULL,          -- GEE feature system:index or generated ID
            detection_date  TEXT NOT NULL,          -- Date of the current imagery period end
            region_key      TEXT NOT NULL,
            area_ha         REAL,
            centroid_lon    REAL,
            centroid_lat    REAL,
            geometry_json   TEXT,                   -- GeoJSON polygon string (sensitive!)
            ndvi_delta      REAL,
            ndti_delta      REAL,
            mining_likelihood REAL,
            mining_class    TEXT,
            severity_score  REAL,
            severity_level  TEXT,
            drinking_water_score  REAL,
            drinking_water_dist_m REAL,
            expansion_score REAL,
            expansion_rate  REAL,
            protected_area_score  REAL,
            protected_area_dist_m REAL,
            shape_irregularity_score REAL,
            water_proximity_score   REAL,
            spectral_bare_soil_score REAL
        );
        
        CREATE INDEX IF NOT EXISTS idx_detections_region_date 
            ON detections(region_key, detection_date);
        CREATE INDEX IF NOT EXISTS idx_detections_site 
            ON detections(site_id, region_key);
    """)
    conn.commit()


def record_analysis_run(
    region_key: str,
    baseline_start: str,
    baseline_end: str,
    current_start: str,
    current_end: str,
    ndvi_threshold: float,
    ndti_threshold: float,
    site_count: int,
    notes: str = None
) -> int:
    """
    Record metadata about an analysis run.
    
    Returns:
        run_id of the newly inserted row
    """
    conn = get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO analysis_runs 
                (run_date, region_key, baseline_start, baseline_end, 
                 current_start, current_end, ndvi_threshold, ndti_threshold, 
                 site_count, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                region_key, baseline_start, baseline_end,
                current_start, current_end,
                ndvi_threshold, ndti_threshold,
                site_count, notes
            )
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def save_detections(
    run_id: int,
    sites_df: pd.DataFrame,
    region_key: str,
    current_end: str
):
    """
    Save detected sites from a ranked DataFrame to the database.
    
    Args:
        run_id: The analysis_run ID for this detection batch
        sites_df: DataFrame from severity.score_and_rank_sites()
        region_key: Region identifier
        current_end: Current period end date (used as detection_date)
    """
    conn = get_connection()
    try:
        for _, row in sites_df.iterrows():
            # Extract centroid from GeoJSON geometry if available
            centroid_lon, centroid_lat = None, None
            if row.get('geometry'):
                try:
                    geom = row['geometry']
                    if isinstance(geom, str):
                        geom = json.loads(geom)
                    coords = geom.get('coordinates', [])
                    if geom.get('type') == 'Polygon' and coords:
                        flat = coords[0]
                        centroid_lon = sum(p[0] for p in flat) / len(flat)
                        centroid_lat = sum(p[1] for p in flat) / len(flat)
                except Exception:
                    pass
            
            conn.execute(
                """
                INSERT INTO detections (
                    run_id, site_id, detection_date, region_key, area_ha,
                    centroid_lon, centroid_lat, geometry_json,
                    ndvi_delta, ndti_delta, mining_likelihood, mining_class,
                    severity_score, severity_level,
                    drinking_water_score, drinking_water_dist_m,
                    expansion_score, expansion_rate,
                    protected_area_score, protected_area_dist_m,
                    shape_irregularity_score, water_proximity_score, spectral_bare_soil_score
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    run_id,
                    str(row.get('site_id', '')),
                    current_end,
                    region_key,
                    row.get('area_ha'),
                    centroid_lon,
                    centroid_lat,
                    json.dumps(row.get('geometry')) if row.get('geometry') else None,
                    row.get('ndvi_delta'),
                    row.get('ndti_delta'),
                    row.get('mining_likelihood'),
                    row.get('mining_class'),
                    row.get('severity_score'),
                    row.get('severity_level'),
                    row.get('drinking_water_score'),
                    row.get('drinking_water_dist_m'),
                    row.get('expansion_score'),
                    row.get('expansion_rate'),
                    row.get('protected_area_score'),
                    row.get('protected_area_dist_m'),
                    row.get('shape_irregularity_score'),
                    row.get('water_proximity_score'),
                    row.get('spectral_bare_soil_score'),
                )
            )
        conn.commit()
        print(f"Saved {len(sites_df)} detections to database (run_id={run_id}).")
    finally:
        conn.close()


def get_prior_records_for_region(
    region_key: str,
    before_date: str
) -> Dict[str, List[Dict]]:
    """
    Get historical detection records for a region before a given date.
    
    Used by severity.py to compute expansion rates by comparing current vs. prior area.
    
    Args:
        region_key: Region identifier
        before_date: ISO date string; only return records before this date
    
    Returns:
        Dict mapping site_id to list of prior detection dicts (sorted by date)
    """
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT site_id, detection_date, area_ha, severity_score, mining_likelihood
            FROM detections
            WHERE region_key = ? AND detection_date < ?
            ORDER BY detection_date ASC
            """,
            (region_key, before_date)
        ).fetchall()
        
        result: Dict[str, List[Dict]] = {}
        for row in rows:
            sid = row['site_id']
            if sid not in result:
                result[sid] = []
            result[sid].append(dict(row))
        
        return result
    finally:
        conn.close()


def get_regional_trend_summary(region_key: str) -> pd.DataFrame:
    """
    Return a time-series summary of aggregate activity for a region.
    
    Each row represents one analysis run: total sites flagged, aggregate area,
    average severity, and counts by severity level.
    
    Args:
        region_key: Region identifier (or 'all' for all regions combined)
    
    Returns:
        DataFrame with columns: detection_date, total_sites, total_area_ha,
        avg_severity, critical_count, high_count, moderate_count, low_count
    """
    conn = get_connection()
    try:
        query = """
            SELECT 
                detection_date,
                COUNT(*) as total_sites,
                ROUND(SUM(area_ha), 2) as total_area_ha,
                ROUND(AVG(severity_score), 3) as avg_severity,
                SUM(CASE WHEN severity_level = 'CRITICAL' THEN 1 ELSE 0 END) as critical_count,
                SUM(CASE WHEN severity_level = 'HIGH' THEN 1 ELSE 0 END) as high_count,
                SUM(CASE WHEN severity_level = 'MODERATE' THEN 1 ELSE 0 END) as moderate_count,
                SUM(CASE WHEN severity_level = 'LOW' THEN 1 ELSE 0 END) as low_count
            FROM detections
        """
        params = []
        if region_key != 'all':
            query += " WHERE region_key = ?"
            params.append(region_key)
        
        query += " GROUP BY detection_date ORDER BY detection_date ASC"
        
        rows = conn.execute(query, params).fetchall()
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


def get_all_detections_for_map(
    region_key: str = None,
    date_start: str = None,
    date_end: str = None,
    min_severity: float = 0.0
) -> pd.DataFrame:
    """
    Retrieve detections for map display, with optional filters.
    
    Used by the institutional dashboard view to show all historical detections
    with their precise coordinates.
    
    Args:
        region_key: Filter to specific region (None = all regions)
        date_start: Start of date range filter (ISO format)
        date_end: End of date range filter (ISO format)
        min_severity: Minimum severity score threshold
    
    Returns:
        DataFrame with detection records including centroid coordinates
    """
    conn = get_connection()
    try:
        conditions = ["severity_score >= ?"]
        params = [min_severity]
        
        if region_key:
            conditions.append("region_key = ?")
            params.append(region_key)
        if date_start:
            conditions.append("detection_date >= ?")
            params.append(date_start)
        if date_end:
            conditions.append("detection_date <= ?")
            params.append(date_end)
        
        where = " AND ".join(conditions)
        
        rows = conn.execute(
            f"""
            SELECT detection_id, site_id, detection_date, region_key, area_ha,
                   centroid_lon, centroid_lat, mining_likelihood, mining_class,
                   severity_score, severity_level, ndvi_delta, ndti_delta,
                   drinking_water_dist_m, protected_area_dist_m, expansion_rate
            FROM detections
            WHERE {where}
            ORDER BY severity_score DESC
            """,
            params
        ).fetchall()
        
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()


def get_public_aggregate_stats(
    region_key: str = None,
    quarter_start: str = None
) -> Dict:
    """
    Compute aggregate statistics suitable for the public-facing dashboard view.
    
    Returns regional summaries WITHOUT precise coordinates — only aggregate figures
    (total area, count by severity level, trend direction).
    
    This is the responsibly-scoped public output: no precise actionable coordinates.
    
    Args:
        region_key: Region to summarize (None = all)
        quarter_start: ISO date for the start of the current quarter to report on
    
    Returns:
        Dict with public-safe aggregate statistics
    """
    conn = get_connection()
    try:
        conditions = []
        params = []
        
        if region_key:
            conditions.append("region_key = ?")
            params.append(region_key)
        if quarter_start:
            conditions.append("detection_date >= ?")
            params.append(quarter_start)
        
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        
        row = conn.execute(
            f"""
            SELECT 
                COUNT(*) as total_sites,
                ROUND(SUM(area_ha), 1) as total_area_ha,
                ROUND(AVG(severity_score), 3) as avg_severity,
                MAX(detection_date) as latest_detection,
                SUM(CASE WHEN severity_level IN ('CRITICAL', 'HIGH') THEN 1 ELSE 0 END) as high_severity_count
            FROM detections
            {where}
            """,
            params
        ).fetchone()
        
        if row:
            return {
                'total_sites_flagged': row['total_sites'] or 0,
                'estimated_area_ha': row['total_area_ha'] or 0,
                'avg_severity': row['avg_severity'] or 0,
                'latest_detection': row['latest_detection'],
                'high_severity_count': row['high_severity_count'] or 0,
                'region': region_key or 'all regions'
            }
        return {}
    finally:
        conn.close()


def get_recent_runs(limit: int = 20) -> pd.DataFrame:
    """Return recent analysis runs for the admin/diagnostic view."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT run_id, run_date, region_key, current_start, current_end, 
                   site_count, notes
            FROM analysis_runs 
            ORDER BY run_date DESC 
            LIMIT ?
            """,
            (limit,)
        ).fetchall()
        return pd.DataFrame([dict(r) for r in rows])
    finally:
        conn.close()
