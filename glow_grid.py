"""
3x3 grid of half-sphere glow rooms.
Dome side emits Klein-blue night light. Flat face is jet black.
Each cell has a randomly rotated half-sphere.
"""
import numpy as np
from PIL import Image, ImageFilter
import time, warnings
warnings.filterwarnings('ignore')

CELL    = 1000         # px per cell — 3000×4000 final
GAP     = 0            # no gap needed at this scale; dark box walls provide separation
N_COLS  = 3
N_ROWS  = 4
IMG_W   = N_COLS * CELL + (N_COLS-1) * GAP   # 3000
IMG_H   = N_ROWS * CELL + (N_ROWS-1) * GAP   # 4000

SPP     = 10           # fewer samples — NEE carries quality; keeps render under ~8 min
BOUNCES = 4

# ── Scene — sphere crammed into tight box ─────────────────────────────────────
GLOW_C = np.array([0.,  0.0, -0.5])
GLOW_R = 1.2                                   # slightly smaller — a touch of breathing room
GLOW_E = np.array([0.01, 0.08, 0.45]) * 2.0   # dim Klein-blue emission
GLOW_A = np.array([0.03, 0.05, 0.12])          # dome: dark rubber
FLAT_A = np.array([0.01, 0.01, 0.01])          # flat face: jet black

WALLS = [   # (axis-index, value, inward-normal-sign, albedo)
    (1, -2.0, +1., np.array([.22,.22,.24])),   # floor
    (1,  2.0, -1., np.array([.10,.10,.12])),   # ceiling
    (0, -2.1, +1., np.array([.12,.12,.15])),   # left
    (0,  2.1, -1., np.array([.12,.12,.15])),   # right
    (2, -3.8, +1., np.array([.11,.11,.13])),   # back
]

# Camera — slightly above centre, looking straight in
_cam  = np.array([0., 0.2, 4.5])
_targ = np.array([0., 0.0, -0.5])
_fwd  = (_targ - _cam); _fwd /= np.linalg.norm(_fwd)
_rgt  = np.cross(_fwd, [0.,1.,0.]); _rgt /= np.linalg.norm(_rgt)
_up   = np.cross(_rgt, _fwd)
FOV   = 0.60           # tighter FOV to fill frame with sphere
INF   = 1e9

# ── One random axis + brightness per cell ────────────────────────────────────
_ax_rng     = np.random.default_rng(314159)
CELL_AX     = []
CELL_BRIGHT = []   # random scale in [0.20, 1.00]
for _ in range(N_COLS * N_ROWS):
    v = _ax_rng.standard_normal(3).astype(np.float32)
    CELL_AX.append(v / np.linalg.norm(v))
    CELL_BRIGHT.append(float(_ax_rng.uniform(0.20, 1.00)))


# ── Per-cell render ───────────────────────────────────────────────────────────
def render_cell(W, H, axis, brightness, rng):
    """
    axis       : unit vec (3,) — points from flat face toward glowing dome.
    brightness : float in [0.2, 1.0] — scales emission for this cell.
    Returns linear HDR image array (H, W, 3).
    """
    ax        = axis[None, None, :]    # (1,1,3) — broadcasts with (H,W,3)
    cell_emit = GLOW_E * brightness    # dimmed emission for this cell

    # ── helpers ──────────────────────────────────────────────────────────────
    def vdot(a, b): return np.sum(a * b, axis=-1, keepdims=True)
    def vlen(a):    return np.sqrt(np.maximum(vdot(a, a), 0.))
    def vnorm(a):   l = vlen(a); return np.where(l > 1e-10, a / l, a)
    def randhemi(n):
        v = vnorm(rng.standard_normal((H, W, 3)).astype(np.float32))
        return np.where(vdot(v, n) < 0., -v, v)

    def make_rays():
        x, y = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        xx += rng.random((H, W), dtype=np.float32) - .5
        yy += rng.random((H, W), dtype=np.float32) - .5
        u = (xx / W - .5) * 2.
        v = -(yy / H - .5) * 2.
        rd = vnorm(_fwd[None,None,:] + u[:,:,None]*FOV*_rgt[None,None,:] + v[:,:,None]*FOV*_up[None,None,:])
        return np.broadcast_to(_cam, (H, W, 3)).copy(), rd

    # ── half-sphere intersection ──────────────────────────────────────────────
    def isect_half_sphere(ro, rd):
        """Returns (t, normal, is_dome) for the half-sphere.
        is_dome=True  → rounded glowing side
        is_dome=False → flat jet-black disk
        """
        oc   = ro - GLOW_C
        b    = vdot(oc, rd)
        disc = b*b - vdot(oc, oc) + GLOW_R**2
        sq   = np.sqrt(np.maximum(disc, 0.))
        t1, t2 = -b - sq, -b + sq

        # Dome: sphere surface on the positive-axis side
        p1, p2 = ro + rd*t1, ro + rd*t2
        dome1 = (vdot(p1 - GLOW_C, ax) >= 0.) & (t1 > 1e-4) & (disc > 0.)
        dome2 = (vdot(p2 - GLOW_C, ax) >= 0.) & (t2 > 1e-4) & (disc > 0.)
        t_dome = np.where(dome1, t1, np.where(dome2, t2, INF))

        # Flat disk: plane dot(p - GLOW_C, axis) = 0, within radius
        denom  = vdot(rd, ax)
        t_disk = np.where(np.abs(denom) > 1e-6, -vdot(oc, ax) / denom, INF)
        t_disk = np.where(t_disk > 1e-4, t_disk, INF)
        pd     = ro + rd * t_disk
        in_disk = vdot(pd - GLOW_C, pd - GLOW_C) <= GLOW_R**2
        t_disk = np.where(in_disk, t_disk, INF)

        # Closest valid hit
        use_disk = t_disk < t_dome
        t_best   = np.minimum(t_dome, t_disk)

        pb      = ro + rd * t_best
        n_dome  = vnorm(pb - GLOW_C)                          # outward sphere normal
        n_disk  = np.ones((H, W, 1), np.float32) * (-ax)     # flat face points away from dome
        n_best  = np.where(use_disk, n_disk, n_dome)
        is_dome = ~use_disk & (t_best < INF * 0.9)

        return t_best, n_best, is_dome

    # ── scene intersection ────────────────────────────────────────────────────
    def scene_hit(ro, rd, skip_glow=False):
        bt = np.full((H, W, 1), INF, np.float32)
        bn = np.zeros((H, W, 3), np.float32)
        ba = np.zeros((H, W, 3), np.float32)
        be = np.zeros((H, W, 3), np.float32)

        if not skip_glow:
            ts, ns, is_dome = isect_half_sphere(ro, rd)
            h  = ts < bt
            bt = np.where(h, ts, bt)
            bn = np.where(h, ns, bn)
            ba = np.where(h, np.where(is_dome, GLOW_A, FLAT_A), ba)
            be = np.where(h, np.where(is_dome, cell_emit, 0.),  be)

        for idx, val, ndir, alb in WALLS:
            d = rd[..., idx:idx+1]
            t = np.where(np.abs(d) > 1e-6, (val - ro[..., idx:idx+1]) / d, INF)
            t = np.where(t > 1e-4, t, INF)
            h = t < bt
            nv = np.zeros(3); nv[idx] = ndir
            bt = np.where(h, t,   bt)
            bn = np.where(h, nv,  bn)
            ba = np.where(h, alb, ba)
            be = np.where(h, 0.,  be)

        return bt, bn, ba, be

    # ── NEE: direct sample from dome hemisphere ───────────────────────────────
    def nee(p, faceN, alb, alive):
        # Sample uniformly on dome hemisphere (reflect negative-side samples)
        rs = vnorm(rng.standard_normal((H, W, 3)).astype(np.float32))
        neg = vdot(rs, ax) < 0.
        rs  = np.where(neg, rs - 2. * vdot(rs, ax) * ax, rs)   # reflect to dome side
        rs  = vnorm(rs)

        sp   = GLOW_C + rs * GLOW_R
        toS  = sp - p
        dist = vlen(toS) + 1e-8
        ld   = toS / dist
        cos_in = vdot(faceN, ld)
        valid  = alive & (cos_in > 0.) & (dist > GLOW_R + 1e-3)

        # Include sphere body in shadow test — it's opaque, blocks light behind the flat face
        st, _, _, _ = scene_hit(p + ld * 1e-3, ld, skip_glow=False)
        blocked = st < (dist - 0.08)
        vis     = np.where(valid & ~blocked, 1., 0.)

        # Weight by how much the sample faces the dome axis (cosine-lobe focus)
        dome_facing = np.maximum(0., vdot(rs, ax))
        A    = 2. * np.pi * GLOW_R**2    # dome area (half sphere)
        geom = A * cos_in * dome_facing / (dist**2 + 1e-4)
        return (alb / np.pi) * cell_emit * vis * geom * 2.0

    # ── path trace ────────────────────────────────────────────────────────────
    total = np.zeros((H, W, 3), np.float32)

    for _ in range(SPP):
        ro, rd = make_rays()
        accum  = np.zeros((H, W, 3), np.float32)
        thru   = np.ones( (H, W, 3), np.float32)
        alive  = np.ones( (H, W, 1), bool)

        for bounce in range(BOUNCES):
            if not alive.any(): break
            t, n, alb, em = scene_hit(ro, rd)
            miss  = t >= INF * 0.9
            alive = alive & ~miss
            if not alive.any(): break

            p     = ro + rd * t
            faceN = np.where(vdot(n, -rd) > 0., n, -n)
            is_em = np.any(em > 0., axis=-1, keepdims=True)

            # Camera sees the glowing dome directly
            if bounce == 0:
                accum += np.where(alive & is_em, thru * em, 0.)
            alive = alive & ~is_em
            if not alive.any(): break

            # Direct illumination from dome
            accum += thru * nee(p, faceN, alb, alive)

            # Diffuse bounce
            new_rd = randhemi(faceN)
            cos_w  = np.maximum(0., vdot(new_rd, faceN))
            thru  *= alb * 2.0 * cos_w
            ro     = np.where(alive, p + new_rd * 1e-4, ro)
            rd     = np.where(alive, new_rd, rd)

            pmax  = np.max(thru, axis=-1, keepdims=True)
            kill  = (rng.random((H, W, 1), dtype=np.float32) > pmax) & alive
            alive = alive & ~kill
            thru  = np.where(alive & (pmax > 1e-3), thru / np.maximum(pmax, 1e-3), thru)

        total += accum

    return total / SPP


# ── Post-process ──────────────────────────────────────────────────────────────
def bloom(hdr):
    thresh = np.maximum(hdr - 0.15, 0.)
    out    = np.zeros_like(hdr)
    for sigma, w in [(5, 0.50), (14, 0.30), (35, 0.20)]:
        for c in range(3):
            ch  = (np.clip(thresh[:,:,c], 0, 1) * 255).astype(np.uint8)
            blr = np.asarray(
                Image.fromarray(ch, 'L').filter(ImageFilter.GaussianBlur(radius=sigma)),
                np.float32) / 255.
            out[:,:,c] += blr * w
    return hdr + out * 2.2

def aces(x):
    return np.clip((x*(2.51*x+.03))/(x*(2.43*x+.59)+.14), 0., 1.)


# ── Main ──────────────────────────────────────────────────────────────────────
total_cells = N_COLS * N_ROWS
print(f"Rendering {N_COLS}×{N_ROWS} portrait grid — {CELL}px cells, {GAP}px gap → {IMG_W}×{IMG_H}")
print(f"Each cell: {SPP} spp, {BOUNCES} bounces, random half-sphere  ({total_cells} cells total)\n")

t0  = time.time()
hdr = np.zeros((IMG_H, IMG_W, 3), np.float32)

for row in range(N_ROWS):
    for col in range(N_COLS):
        idx  = row * N_COLS + col
        ax   = CELL_AX[idx]
        br   = CELL_BRIGHT[idx]
        seed = idx + 42
        print(f"  Cell {idx+1:02d}/{total_cells}  brightness={br:.0%}  ...", end=' ', flush=True)
        tc   = time.time()
        cell = render_cell(CELL, CELL, ax, br, np.random.default_rng(seed))
        y0   = row * (CELL + GAP)
        x0   = col * (CELL + GAP)
        hdr[y0:y0+CELL, x0:x0+CELL] = cell
        print(f"{time.time()-tc:.1f}s")

print(f"\nAll cells done in {time.time()-t0:.1f}s — compositing …")

img = aces(bloom(hdr * 6.0))
img = np.clip(img, 0., 1.) ** (1./2.2)
img = (img * 255).astype(np.uint8)

out = '/sessions/cool-beautiful-mendel/mnt/outputs/glow_grid_3x4.png'
Image.fromarray(img, 'RGB').save(out)
print(f"Saved → {out}  (total {time.time()-t0:.1f}s)")
