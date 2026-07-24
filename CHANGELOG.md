# Changelog

All notable changes to GalamseySentinel are documented here.

## [Unreleased]

### Added
- Volta Basin (Northern) and Tano River monitoring corridor presets
- Improved detection defaults calibrated for Ghana river corridors
- CONTRIBUTING.md guide for new contributors
- MIT License

## [1.0.0] - 2024-07-24

### Added
- Initial release of GalamseySentinel
- Sentinel-2 change detection via Google Earth Engine (NDVI + NDTI)
- Mining vs other-change classification using shape, water proximity, and spectral BSI
- Environmental severity ranking (water risk, expansion rate, protected areas)
- Dual-view Streamlit dashboard: institutional (precise) + public (aggregate)
- SQLite historical trend tracking across multiple analysis runs
- 4 preset monitoring corridors: Pra, Ankobra, Birim, Offin
- Auto cloud-threshold relaxation for Ghana wet season imagery
- GEE service account support for Streamlit Community Cloud deployment
