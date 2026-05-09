# glow-experiment-1

Generative art using a CPU path tracer written in numpy. Each piece is a 3×4 grid of independently rendered "glow rooms" — a half-sphere light source crammed into a dark box, with randomised orientation and brightness per cell.

## How it works

- **Half-sphere geometry**: the sphere is split into a glowing dome and a jet-black flat face
- **Path tracing**: next-event estimation (NEE) directly samples the dome as an area light, giving fast convergence at low sample counts
- **Bloom**: multi-scale Gaussian blur post-process via PIL
- **ACES tonemapping** + gamma 2.2

## Scripts

| File | Purpose |
|---|---|
| `glow_grid.py` | Renders the Klein-blue original at 3000×4000px (≈7 min) |
| `glow_variant.py` | Parametrized by colour preset: `green`, `orange`, `purple`, `mixed` |
| `render_all_variants.py` | Renders all 4 colour presets sequentially at 1800×2400px (≈8 min total) |

## Usage

```bash
pip install numpy Pillow

# Original blue, full resolution (3000×4000)
python3 glow_grid.py

# Single colour variant (1800×2400)
python3 glow_variant.py green
python3 glow_variant.py orange
python3 glow_variant.py purple
python3 glow_variant.py mixed

# All 4 colour variants in one run
python3 render_all_variants.py
```

Output PNGs are saved alongside the scripts (excluded from git via `.gitignore`).
