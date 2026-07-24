# Contributing to GalamseySentinel

Thank you for your interest in contributing to GalamseySentinel.

## Ways to Contribute

### 🐛 Bug Reports
Open an issue with:
- A clear description of the problem
- Steps to reproduce
- Expected vs actual behaviour
- Your OS and Python version

### 💡 Feature Requests
Open an issue tagged `enhancement`. High-value contributions include:
- Labeled training data for mining site classification
- Additional river corridor presets
- HydroRivers flow-direction integration for upstream/downstream risk scoring

### 🔧 Code Contributions

1. Fork the repository
2. Create a branch: `git checkout -b feature/your-feature-name`
3. Make your changes with clear commit messages
4. Run `python test_gee_connection.py` to verify Earth Engine still works
5. Push and open a Pull Request against `master`

### 📋 Pull Request Guidelines
- Keep PRs focused — one feature or fix per PR
- Add comments to any changes in `classification.py` or `severity.py` — the methodology transparency matters
- Do not commit `data/*.db`, `venv/`, or any GEE credential files

## Development Setup

See the [Setup section in README.md](README.md#%EF%B8%8F-setup) for full instructions.

## Code of Conduct

Be respectful. This project touches on a sensitive real-world issue affecting Ghanaian communities — keep discussion constructive and grounded in the facts.
