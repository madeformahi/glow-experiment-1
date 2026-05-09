"""
Glow-sphere grid renderer — colour-preset variant.
Usage: python3 glow_variant.py <preset>
Presets: green | orange | purple | mixed
"""
import sys, numpy as np, time, warnings
from PIL import Image, ImageFilter
warnings.filterwarnings('ignore')

PRESET = sys.argv[1] if len(sys.argv) > 1 else 'green'

CELL    = 1000
GAP     = 0
N_COLS  = 3
N_ROWS  = 4
IMG_W   = N_COLS * CELL
IMG_H   = N_ROWS * CELL
SPP     = 10
BOUNCES = 4

GLOW_C = np.array([0.,  0.0, -0.5])
GLOW_R = 1.2
GLOW_A = np.array([0.03, 0.05, 0.04])   # dark rubber dome (tint adapted per preset below)
FLAT_A = np.array([0.01, 0.01, 0.01])

# ── Colour palettes ───────────────────────────────────────────────────────────
_BLUE   = np.array([0.01, 0.08, 0.45]) * 2.0
_GREEN  = np.array([0.02, 0.45, 0.03]) * 2.0
_ORANGE = np.array([0.45, 0.22, 0.01]) * 2.2
_PURPLE = np.array([0.32, 0.01, 0.48]) * 2.0
_PINK   = np.array([0.45, 0.02, 0.25]) * 2.0
_CYAN   = np.array([0.01, 0.38, 0.45]) * 2.0

# For per-cell dome-rubber tint — very subtle complement
_RUBBER = {
    'green':  np.array([0.02, 0.05, 0.02]),
    'orange': np.array([0.06, 0.03, 0.01]),
    'purple': np.array([0.04, 0.01, 0.06]),
    'mixed':  np.array([0.03, 0.03, 0.03]),
}

MIXED_PALETTE = [_GREEN, _ORANGE, _PURPLE, _BLUE, _PINK, _CYAN,
                 _ORANGE, _PURPLE, _GREEN, _CYAN, _BLUE, _PINK]

def preset_emit(idx):
    if PRESET == 'green':  return _GREEN
    if PRESET == 'orange': return _ORANGE
    if PRESET == 'purple': return _PURPLE
    if PRESET == 'mixed':  return MIXED_PALETTE[idx % len(MIXED_PALETTE)]
    return _BLUE

GLOW_A = _RUBBER.get(PRESET, np.array([0.03, 0.04, 0.04]))

WALLS = [
    (1, -2.0, +1., np.array([.22,.22,.24])),
    (1,  2.0, -1., np.array([.10,.10,.12])),
    (0, -2.1, +1., np.array([.12,.12,.15])),
    (0,  2.1, -1., np.array([.12,.12,.15])),
    (2, -3.8, +1., np.array([.11,.11,.13])),
]

_cam  = np.array([0., 0.2, 4.5])
_targ = np.array([0., 0.0, -0.5])
_fwd  = (_targ - _cam); _fwd /= np.linalg.norm(_fwd)
_rgt  = np.cross(_fwd, [0.,1.,0.]); _rgt /= np.linalg.norm(_rgt)
_up   = np.cross(_rgt, _fwd)
FOV   = 0.60
INF   = 1e9

_ax_rng     = np.random.default_rng(314159)
CELL_AX, CELL_BRIGHT = [], []
for _ in range(N_COLS * N_ROWS):
    v = _ax_rng.standard_normal(3).astype(np.float32)
    CELL_AX.append(v / np.linalg.norm(v))
    CELL_BRIGHT.append(float(_ax_rng.uniform(0.20, 1.00)))


def render_cell(W, H, axis, brightness, emit_color, rng):
    ax        = axis[None, None, :]
    cell_emit = emit_color * brightness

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

    def isect_half_sphere(ro, rd):
        oc   = ro - GLOW_C
        b    = vdot(oc, rd)
        disc = b*b - vdot(oc, oc) + GLOW_R**2
        sq   = np.sqrt(np.maximum(disc, 0.))
        t1, t2 = -b - sq, -b + sq
        p1, p2 = ro + rd*t1, ro + rd*t2
        dome1 = (vdot(p1 - GLOW_C, ax) >= 0.) & (t1 > 1e-4) & (disc > 0.)
        dome2 = (vdot(p2 - GLOW_C, ax) >= 0.) & (t2 > 1e-4) & (disc > 0.)
        t_dome = np.where(dome1, t1, np.where(dome2, t2, INF))
        denom  = vdot(rd, ax)
        t_disk = np.where(np.abs(denom) > 1e-6, -vdot(oc, ax) / denom, INF)
        t_disk = np.where(t_disk > 1e-4, t_disk, INF)
        pd     = ro + rd * t_disk
        in_disk = vdot(pd - GLOW_C, pd - GLOW_C) <= GLOW_R**2
        t_disk = np.where(in_disk, t_disk, INF)
        use_disk = t_disk < t_dome
        t_best   = np.minimum(t_dome, t_disk)
        pb      = ro + rd * t_best
        n_dome  = vnorm(pb - GLOW_C)
        n_disk  = np.ones((H, W, 1), np.float32) * (-ax)
        n_best  = np.where(use_disk, n_disk, n_dome)
        is_dome = ~use_disk & (t_best < INF * 0.9)
        return t_best, n_best, is_dome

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

    def nee(p, faceN, alb, alive):
        rs  = vnorm(rng.standard_normal((H, W, 3)).astype(np.float32))
        neg = vdot(rs, ax) < 0.
        rs  = np.where(neg, rs - 2. * vdot(rs, ax) * ax, rs)
        rs  = vnorm(rs)
        sp   = GLOW_C + rs * GLOW_R
        toS  = sp - p
        dist = vlen(toS) + 1e-8
        ld   = toS / dist
        cos_in = vdot(faceN, ld)
        valid  = alive & (cos_in > 0.) & (dist > GLOW_R + 1e-3)
        st, _, _, _ = scene_hit(p + ld * 1e-3, ld, skip_glow=False)
        blocked = st < (dist - 0.08)
        vis     = np.where(valid & ~blocked, 1., 0.)
        dome_facing = np.maximum(0., vdot(rs, ax))
        A    = 2. * np.pi * GLOW_R**2
        geom = A * cos_in * dome_facing / (dist**2 + 1e-4)
        return (alb / np.pi) * cell_emit * vis * geom * 2.0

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
            if bounce == 0:
                accum += np.where(alive & is_em, thru * em, 0.)
            alive = alive & ~is_em
            if not alive.any(): break
            accum += thru * nee(p, faceN, alb, alive)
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


total_cells = N_COLS * N_ROWS
print(f"[{PRESET}] Rendering {N_COLS}×{N_ROWS} grid → {IMG_W}×{IMG_H}, {SPP} spp")

t0  = time.time()
hdr = np.zeros((IMG_H, IMG_W, 3), np.float32)

for row in range(N_ROWS):
    for col in range(N_COLS):
        idx  = row * N_COLS + col
        ax   = CELL_AX[idx]
        br   = CELL_BRIGHT[idx]
        ec   = preset_emit(idx)
        seed = idx + 42
        print(f"  [{PRESET}] Cell {idx+1:02d}/{total_cells}  br={br:.0%}  ...", end=' ', flush=True)
        tc   = time.time()
        cell = render_cell(CELL, CELL, ax, br, ec, np.random.default_rng(seed))
        y0   = row * (CELL + GAP)
        x0   = col * (CELL + GAP)
        hdr[y0:y0+CELL, x0:x0+CELL] = cell
        print(f"{time.time()-tc:.1f}s")

print(f"[{PRESET}] compositing …")
img = aces(bloom(hdr * 6.0))
img = np.clip(img, 0., 1.) ** (1./2.2)
img = (img * 255).astype(np.uint8)

out = f'/sessions/cool-beautiful-mendel/mnt/outputs/glow_grid_{PRESET}.png'
Image.fromarray(img, 'RGB').save(out)
print(f"[{PRESET}] Saved → {out}  ({time.time()-t0:.1f}s total)")
