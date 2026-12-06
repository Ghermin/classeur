"""Zones d'une carte pour l'outil d'édition des masques (tools/detourage.py) : l'image de base sans texte découpée en
morceaux, qu'un clic ajoute au masque du personnage ou en retire d'un coup.

    python tools/zones.py [<carte>…] [--refaire]   # sans carte : les R3 / R4 qui ont une image de base et pas de zones
                                                    # (carte = « GCG01B-C001(3) »)

Découpage, sur l'image de base ramenée à 688 × 960 : SAM (sam_vit_b, tools/.cache/sam/, sur la carte graphique par
DirectML) sur une grille de points, sur la carte entière puis sur ses quatre quarts agrandis (un petit élément pâle qui
se fond dans le fond, croissant de glace ou flocon, s'y détache), les petits morceaux par-dessus les grands ; chaque
morceau recoupé là où passe le masque actuel du personnage, puis le long des contours nets qui l'enferment ; dans les
grandes zones du fond, les traînées que SAM y laisse (ce qui s'écarte de la couleur du fond tout autour : croissant de
glace, flocon, filet de vent, volute pâle) deviennent leurs propres zones ; les miettes et les lisières rejoignent leur
voisin, un petit morceau net reste. Puis, en pleine taille (1376 × 1920) : une zone de deux couleurs nettement
séparées par un bord net coupée (SAM met parfois la corne et les cheveux ensemble), bords recalés sur l'image ; puis
le lineart solide d'abord : ces morceaux posés dans les aires fermées par les traits sombres bien marqués (seau de
peinture ; coupures de 1 à 2 px refermées), recoupés aussi le long des bords de couleur nets (Canny : le trait clair
d'une mèche) ; puis les morceaux voisins réunis, la frontière la plus faible d'abord, seulement si ce n'est pas un vrai
bord et si les couleurs de part et d'autre de la frontière sont proches (un éclat de glace pâle reste à part, deux
morceaux d'un même dégradé se rejoignent, plus de frontière qui traverse un aplat) ; les traînées du fond restent à
part ; les miettes et les traits eux-mêmes reviennent aux zones voisines : ce sont les zones fines (<carte>.png,
celles de l'outil par défaut). Les grosses (<carte>.gros.png) : les fines réunies selon le morceau de SAM où elles sont
surtout.
SAM est la partie lente (~1 min par carte) : ses masques sont gardés dans
tools/.cache/zones/sam/<carte>.npz (refaits si l'image de base change), le reste se refait en quelques secondes
(--refaire, ou « Recalculer les zones » dans l'outil, après avoir corrigé le masque).
Sorties : tools/.cache/zones/<carte>.png (fines) et <carte>.gros.png, 1376 × 1920, numéro de la zone = rouge + 256 ×
vert. Porté de l'ancien
tools/zones.py (tag calques-en-pause), sur les nouvelles images de base.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import personnage  # noqa: E402

ROOT = personnage.ROOT
ZONES = ROOT / 'tools' / '.cache' / 'zones'
SAMC = ZONES / 'sam'
SAM = ROOT / 'tools' / '.cache' / 'sam'
W, H = personnage.CARD  # 688 × 960
NX, NY = 22, 31     # grille de points posés à SAM, sur la carte entière
NXC, NYC = 14, 20   # et sur chacun des quatre quarts agrandis
STRONG, WEAK = .15, .07  # écart de couleur (RGB, 0 à 1) au fond de la zone tout autour : nettement, un peu
BIG = .015               # une zone de fond : au moins 1,5 % de la carte
SOLID, LINE_MIN = 24, 60  # lineart solide : chapeau haut de forme > 24 (luminance Lab), traits d'au moins 60 px
EDGE = 45                # dans une aire fermée par le lineart, frontière de SAM gardée si son bord est plus fort
CANNY = (30, 70)         # seuils des bords de couleur nets
DE = 6                   # ou si les couleurs de part et d'autre de la frontière s'écartent de plus (Lab)
DE_ALL = 40              # jamais réunis : deux morceaux de couleurs moyennes plus éloignées
SPECK = 250              # miettes (px, pleine taille) rendues aux voisines

_sess = {}


def session(name):
    import onnxruntime as ort
    if name not in _sess:
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        prov = [p for p in ('DmlExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
        if prov[0] == 'DmlExecutionProvider':
            so.enable_mem_pattern = False
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # les nœuds fusionnés plantent
        _sess[name] = ort.InferenceSession(str(SAM / name), so, providers=prov)
    return _sess[name]


def image(stem):
    return np.asarray(Image.open(personnage.BASE / f'{stem}.png').convert('RGB').resize((W, H), Image.LANCZOS))


def current(stem):
    """Le masque actuel du personnage (édité, sinon automatique), à la taille des zones."""
    return cv2.resize(personnage.mask(stem), (W, H), interpolation=cv2.INTER_AREA) > .5


def _sam_grid(il, nx, ny):
    """Un masque par point de la grille (ceux dont SAM est sûr), avec sa note."""
    h, w = il.shape[:2]
    enc = session('sam_vit_b_01ec64.encoder.onnx')
    dec = session('sam_vit_b_01ec64.decoder.onnx')
    IH, IW = 684, 1024  # cadre de l'encodeur (paysage) : la carte y entre tournée d'un quart de tour
    k = min(IW / h, IH / w)
    canvas = np.zeros((IH, IW, 3), np.float32)
    small = np.asarray(Image.fromarray(np.ascontiguousarray(np.rot90(il))).resize((round(h * k), round(w * k)), Image.BILINEAR), np.float32)
    canvas[:small.shape[0], :small.shape[1]] = small
    e = enc.run(None, {'input_image': canvas})[0]
    found = []
    for gy in range(ny):
        for gx in range(nx):
            x, y = (gx + .5) / nx, (gy + .5) / ny
            m, iou, _ = dec.run(None, {'image_embeddings': e,
                                       'point_coords': np.array([[[y * h * k, (w - 1 - x * w) * k], [0, 0]]], np.float32),
                                       'point_labels': np.array([[1, -1]], np.float32),
                                       'mask_input': np.zeros((1, 1, 256, 256), np.float32),
                                       'has_mask_input': np.zeros(1, np.float32),
                                       'orig_im_size': np.array((IH, IW), np.float32)})
            m = np.rot90(cv2.resize(m[0, 0][:round(w * k), :round(h * k)], (h, w)), -1)
            stab = (m > 1).sum() / max((m > -1).sum(), 1)  # le masque bouge peu si on déplace le seuil
            area = (m > 0).mean()
            if iou[0, 0] >= .8 and stab >= .85 and .0006 < area < .4:
                found.append((float(iou[0, 0]) * stab, m > 0))
    return found


def sam_masks(il):
    """Les masques de SAM sur la carte entière, puis sur quatre quarts agrandis (chacun un peu plus d'un quart) ; sans
    doublons."""
    found = _sam_grid(il, NX, NY)
    ch, cw = round(H * .58), round(W * .58)
    for y0 in (0, H - ch):
        for x0 in (0, W - cw):
            # un masque coupé par le bord du morceau (pas celui de la carte) n'est qu'un bout : écarté
            inner = [b for b, on in ((0, y0 > 0), (1, y0 + ch < H), (2, x0 > 0), (3, x0 + cw < W)) if on]
            for s, m in _sam_grid(il[y0:y0 + ch, x0:x0 + cw], NXC, NYC):
                if any((m[0].any(), m[-1].any(), m[:, 0].any(), m[:, -1].any())[b] for b in inner):
                    continue
                full = np.zeros((H, W), bool)
                full[y0:y0 + ch, x0:x0 + cw] = m
                found.append((s, full))
    found.sort(key=lambda t: -t[0])
    kept = []  # (masque, cadre)
    for _, m in found:
        ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
        if not len(ys):
            continue
        b = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1)
        same = False
        for o, c in kept:
            if max(b[0], c[0]) >= min(b[1], c[1]) or max(b[2], c[2]) >= min(b[3], c[3]):
                continue
            y0, y1, x0, x1 = min(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), max(b[3], c[3])
            mm, oo = m[y0:y1, x0:x1], o[y0:y1, x0:x1]
            if (mm & oo).sum() / (mm | oo).sum() >= .7:
                same = True
                break
        if not same:
            kept.append((m, b))
    return [m for m, _ in kept]


def masks_of(stem, il):
    """Les masques de SAM de la carte, gardés dans zones/sam/<carte>.npz (refaits si l'image de base a changé)."""
    f = SAMC / f'{stem}.npz'
    t = (personnage.BASE / f'{stem}.png').stat().st_mtime_ns
    if f.exists():
        d = np.load(f)
        if int(d['t']) == t:
            n, shape = int(d['n']), tuple(d['shape'])
            return list(np.unpackbits(d['bits'], count=n * shape[0] * shape[1]).reshape(n, *shape).astype(bool))
    ms = sam_masks(il)
    SAMC.mkdir(parents=True, exist_ok=True)
    a = np.array(ms, bool).reshape(len(ms), H, W)
    np.savez_compressed(f, bits=np.packbits(a), n=len(ms), shape=np.array((H, W)), t=t)
    return ms


def split(lab, cut):
    """Chaque zone coupée en morceaux d'un seul tenant selon cut (entiers) ; numéros neufs."""
    key = lab.astype(np.int64) * (int(cut.max()) + 1) + cut
    out = np.zeros(lab.shape, np.int32)
    for v in np.unique(key):
        n, cl = cv2.connectedComponents((key == v).astype(np.uint8), connectivity=8)
        out[cl > 0] = cl[cl > 0] + out.max()
    return out


def edge_split(lab, il, minA):
    """Chaque zone recoupée le long des contours nets de l'image qui l'enferment ; un morceau trop petit (moins de
    minA pixels) ne compte pas et retourne au morceau voisin."""
    lum = cv2.GaussianBlur(cv2.cvtColor(il, cv2.COLOR_RGB2LAB), (3, 3), 0)
    edges = np.zeros(lab.shape, bool)
    for c in range(3):
        edges |= cv2.Canny(lum[..., c], 25, 60) > 0
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    out = lab.copy()
    top = lab.max()
    for t in np.unique(lab):
        z = lab == t
        if z.sum() < 3 * minA:
            continue
        ys, xs = np.nonzero(z)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        zz = z[y0:y1, x0:x1]
        n, cl, st, _ = cv2.connectedComponentsWithStats((zz & ~edges[y0:y1, x0:x1]).astype(np.uint8), connectivity=4)
        big = [c for c in range(1, n) if st[c, 4] >= minA]
        if len(big) < 2:
            continue
        seed = np.zeros(zz.shape, np.int32)
        for c in big:
            seed[cl == c] = c
        # le reste de la zone (traits, petits morceaux) au morceau le plus proche
        _, near = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        sy, sx = np.nonzero(seed)
        part = seed[sy, sx][near - 1]
        sub = out[y0:y1, x0:x1]
        for c in big[1:]:
            top += 1
            sub[zz & (part == c)] = top
    return out


def trails(lab, il, minA, cur):
    """Les traînées que SAM laisse dans le fond (croissant de glace, flocon, filet de vent ou d'eau, volute pâle) : dans
    chaque grande zone du fond (hors du masque actuel), la couleur du fond tout autour (moyenne de la zone seule, sur
    ~3 % de la largeur, refaite sans ce qui s'en écarte) ; les morceaux qui s'en écartent, d'un seul tenant avec un
    endroit qui s'en écarte nettement, deviennent leurs propres zones, avec leur bord adouci. Une zone toute en détails
    (plus d'un tiers qui s'écarte : un motif) n'est pas recoupée. Rend les zones et le premier numéro de ces traînées."""
    rgb = il.astype(np.float32) / 255
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), .03 * W)
    out = lab.copy()
    top = first = int(lab.max()) + 1
    ids, cnt = np.unique(lab, return_counts=True)
    for t in ids[cnt >= BIG * H * W]:
        z = lab == t
        if cur[z].mean() > .5:
            continue
        ys, xs = np.nonzero(z)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        z, c = z[y0:y1, x0:x1], rgb[y0:y1, x0:x1]
        w = z.astype(np.float32)
        for _ in range(3):  # la couleur du fond, puis sans ce qui s'en écarte
            bg = blur(c * w[..., None]) / np.maximum(blur(w), 1e-4)[..., None]
            dev = np.linalg.norm(c - bg, axis=-1)
            w = (z & (dev < WEAK)).astype(np.float32)
        weak = z & (dev > WEAK)
        if weak.sum() > z.sum() / 3:
            continue
        n, cl, st, _ = cv2.connectedComponentsWithStats(weak.astype(np.uint8), connectivity=8)
        hit = np.zeros(n, bool)
        hit[cl[z & (dev > STRONG)]] = True
        hit[0] = False
        hit &= (st[:, 4] >= minA / 32) & (st[:, 4] <= z.sum() / 4)
        sub = out[y0:y1, x0:x1]
        for k in np.nonzero(hit)[0]:
            bx, by, bw, bh = st[k, :4]
            a0, a1, b0, b1 = max(by - 3, 0), by + bh + 3, max(bx - 3, 0), bx + bw + 3
            m = cv2.dilate((cl[a0:a1, b0:b1] == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            ss = sub[a0:a1, b0:b1]
            ss[m & (ss == t)] = top
            top += 1
    return out, first


def drop_small(lab, minA, keep_from=None):
    """Les morceaux qui ne comptent pas, rendus à leur voisin le plus proche : les tout petits (moins d'un quart de
    minA), et les lisières (moins de 5 px d'épaisseur, jusqu'à deux fois minA). Une traînée (numéros à partir de
    keep_from), même fine et petite, reste à partir d'un seizième de minA."""
    ids, cnt = np.unique(lab, return_counts=True)
    tr = ids >= keep_from if keep_from is not None else np.zeros(len(ids), bool)
    drop = set(ids[cnt < np.where(tr, minA / 16, minA / 4)].tolist())
    for t in ids[(cnt >= minA / 4) & (cnt < 2 * minA) & ~tr]:
        z = lab == t
        ys, xs = np.nonzero(z)
        zz = np.pad(z[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 1).astype(np.uint8)
        if cv2.distanceTransform(zz, cv2.DIST_L2, 3).max() < 2.5:
            drop.add(int(t))
    lab = lab.copy()
    lab[np.isin(lab, list(drop))] = 0
    if (lab == 0).any() and lab.any():
        _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(lab)
        lab[lab == 0] = lab[zy, zx][near[lab == 0] - 1]
    return lab


def lineart(img):
    """Les traits sombres et fins du dessin (chapeau haut de forme noir sur la luminance), sans les miettes."""
    L = cv2.cvtColor(cv2.bilateralFilter(img, 5, 20, 3), cv2.COLOR_RGB2LAB)[..., 0]
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, cl, st, _ = cv2.connectedComponentsWithStats((bh > 18).astype(np.uint8), connectivity=8)
    keep = st[:, 4] >= 40
    keep[0] = False
    return keep[cl]


def snap(lab, img, r):
    """Bords recalés sur les contours de l'image : chaque zone rétrécie de r px, puis ligne de partage des eaux."""
    markers = np.zeros(lab.shape, np.int32)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    for t in np.unique(lab):
        z = (lab == t).astype(np.uint8)
        e = cv2.erode(z, k)
        markers[(e if e.any() else z) > 0] = t
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), markers)
    bad = markers <= 0
    if bad.any():
        _, near = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(~bad)
        markers[bad] = markers[zy, zx][near[bad] - 1]
    return markers


def ordered(lab):
    """Numéros dans l'ordre de lecture : bandes d'un dixième de la hauteur, de gauche à droite."""
    h, w = lab.shape
    ids = np.unique(lab)
    cnt = np.maximum(np.bincount(lab.ravel()), 1)
    yy, xx = np.indices((h, w))
    cy = np.bincount(lab.ravel(), yy.ravel()) / cnt
    cx = np.bincount(lab.ravel(), xx.ravel()) / cnt
    order = sorted(ids, key=lambda t: (int(cy[t] / h * 10), cx[t]))
    new = np.zeros(lab.max() + 1, np.int32)
    new[order] = np.arange(1, len(order) + 1)
    return new[lab].astype(np.uint16), len(order)


def write(lab, f):
    rgb = np.stack([lab & 255, lab >> 8, np.zeros_like(lab)], -1).astype(np.uint8)
    tmp = f.with_name(f.name + '.tmp')
    Image.fromarray(rgb).save(tmp, 'PNG', optimize=True)
    tmp.replace(f)


def _grad(img):
    """Force des bords de l'image (Sobel sur Lab, image adoucie en gardant les bords), canal le plus fort."""
    labc = cv2.cvtColor(cv2.bilateralFilter(img, 7, 30, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    g = np.zeros(img.shape[:2], np.float32)
    for c in range(3):
        g = np.maximum(g, np.hypot(cv2.Sobel(labc[..., c], cv2.CV_32F, 1, 0), cv2.Sobel(labc[..., c], cv2.CV_32F, 0, 1)))
    return g


def color_split(lab, img, minA, depth=2):
    """Une zone de deux couleurs nettement différentes (écart Lab > 22), séparées par un bord net (gradient le long de
    la frontière bien plus fort qu'ailleurs dans la zone : pas un dégradé de ciel), coupée en ses morceaux ; deux fois.
    (SAM met parfois la corne et les cheveux dans le même morceau.)"""
    labc = cv2.cvtColor(cv2.bilateralFilter(img, 7, 30, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    grad = _grad(img)
    out = lab.copy()
    top = out.max()
    rng = np.random.default_rng(0)
    for _ in range(depth):
        for t in np.unique(out):
            z = out == t
            if z.sum() < 3 * minA:
                continue
            ys, xs = np.nonzero(z)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            zz = z[y0:y1, x0:x1]
            px = labc[y0:y1, x0:x1][zz]
            samp = px[rng.choice(len(px), min(len(px), 20000), replace=False)]
            _, _, cen = cv2.kmeans(samp, 2, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, .5), 2, cv2.KMEANS_PP_CENTERS)
            if np.linalg.norm(cen[0] - cen[1]) < 22:
                continue
            k = np.zeros(zz.shape, np.uint8)
            k[zz] = 1 + (np.linalg.norm(px - cen[1], axis=1) < np.linalg.norm(px - cen[0], axis=1))
            k = cv2.medianBlur(k, 5) * zz
            bd = (cv2.dilate((k == 1).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (k == 2)
            g = grad[y0:y1, x0:x1]
            if bd.sum() < 20 or np.median(g[bd]) < max(40, 2.5 * np.median(g[zz])):
                continue
            parts = []
            for v in (1, 2):
                n, cl, st, _ = cv2.connectedComponentsWithStats((k == v).astype(np.uint8), connectivity=8)
                parts += [cl == i for i in range(1, n) if st[i, 4] >= minA]
            if len(parts) < 2:
                continue
            seed = np.zeros(zz.shape, np.int32)
            for i, m in enumerate(parts, 1):
                seed[m] = i
            # le reste de la zone (traits, miettes) au morceau le plus proche
            _, near = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            sy, sx = np.nonzero(seed)
            part = seed[sy, sx][near - 1]
            sub = out[y0:y1, x0:x1]
            for c in range(2, len(parts) + 1):
                top += 1
                sub[zz & (part == c)] = top
    return out


def solid_lines(img):
    """Le lineart solide : les traits sombres bien marqués (chapeau haut de forme noir > SOLID), d'un seul tenant sur
    au moins LINE_MIN px ; les petites coupures du trait (1 à 2 px) refermées."""
    L = cv2.cvtColor(cv2.bilateralFilter(img, 5, 20, 3), cv2.COLOR_RGB2LAB)[..., 0]
    bh = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    on = (bh > SOLID).astype(np.uint8)
    on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, cl, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    keep = st[:, 4] >= LINE_MIN
    keep[0] = False
    return keep[cl]


def _pairs(lab, valid, g, col, d=4):
    """Frontières entre zones voisines (pixels voisins valides de numéros différents) : paires (a, b) avec a < b, force
    médiane du bord le long de la frontière, longueur, et sommes des couleurs (Lab) prises de chaque côté à d px de la
    frontière (dans la même zone, sinon au bord même) : côté a, côté b."""
    codes, vals, ca, cb = [], [], [], []
    h, w = lab.shape
    for axis in (1, 0):
        n = lab.shape[axis]
        sl = lambda a, b: (slice(None), slice(a, b)) if axis == 1 else (slice(a, b), slice(None))
        a, b = lab[sl(0, n - 1)], lab[sl(1, n)]
        m = valid[sl(0, n - 1)] & valid[sl(1, n)] & (a != b)
        # couleurs à d px en arrière du premier pixel, à d px en avant du second
        back = np.concatenate([np.repeat(lab[sl(0, 1)], d - 1, axis), lab[sl(0, n - d)]], axis)
        cback = np.concatenate([np.repeat(col[sl(0, 1)], d - 1, axis), col[sl(0, n - d)]], axis)
        fwd = np.concatenate([lab[sl(d, n)], np.repeat(lab[sl(n - 1, n)], d - 1, axis)], axis)
        cfwd = np.concatenate([col[sl(d, n)], np.repeat(col[sl(n - 1, n)], d - 1, axis)], axis)
        c1 = np.where((back == a)[..., None], cback, col[sl(0, n - 1)])
        c2 = np.where((fwd == b)[..., None], cfwd, col[sl(1, n)])
        am, bm, c1m, c2m = a[m], b[m], c1[m], c2[m]
        sw = am > bm
        lo, hi = np.where(sw, bm, am).astype(np.int64), np.where(sw, am, bm).astype(np.int64)
        codes.append(lo << 32 | hi)
        vals.append(np.maximum(g[sl(0, n - 1)][m], g[sl(1, n)][m]))
        ca.append(np.where(sw[:, None], c2m, c1m))
        cb.append(np.where(sw[:, None], c1m, c2m))
    codes, vals, ca, cb = np.concatenate(codes), np.concatenate(vals), np.concatenate(ca), np.concatenate(cb)
    if not len(codes):
        z = np.zeros((0, 3))
        return np.zeros((0, 2), np.int64), np.zeros(0), np.zeros(0, np.int64), z, z
    o = np.lexsort((vals, codes))
    codes, vals, ca, cb = codes[o], vals[o], ca[o], cb[o]
    start = np.r_[0, np.nonzero(np.diff(codes))[0] + 1]
    cnt = np.diff(np.r_[start, len(codes)])
    med = vals[start + cnt // 2]
    sa, sb = np.add.reduceat(ca, start, 0), np.add.reduceat(cb, start, 0)
    u = codes[start]
    return np.stack([u >> 32, u & 0xffffffff], 1), med, cnt, sa, sb


def _merge(lab, valid, img, g, trail):
    """Les morceaux voisins réunis, la frontière la plus faible d'abord : seulement si leur frontière n'est pas un vrai
    bord (force médiane < EDGE) et si les couleurs de part et d'autre de la frontière sont proches (écart Lab < DE : un
    éclat de glace pâle reste à part, deux morceaux d'un même dégradé se rejoignent) ; et jamais deux morceaux de
    couleurs moyennes très différentes (> DE_ALL), même de proche en proche. Une traînée du fond n'est jamais réunie.
    Rend, pour chaque numéro, celui du morceau où il a fini."""
    import heapq
    n = int(lab.max()) + 1
    labf = cv2.cvtColor(cv2.bilateralFilter(img, 7, 30, 5).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    v = lab[valid]
    cnt = np.maximum(np.bincount(v, minlength=n).astype(np.float64), 1)
    sums = np.stack([np.bincount(v, labf[..., c][valid], minlength=n) for c in range(3)], 1)
    trail = trail.copy()
    pairs, med, length, sa, sb = _pairs(lab, valid, g, labf)
    adj = [dict() for _ in range(n)]  # voisin c -> [somme force × longueur, longueur, couleurs côté soi, côté c]
    heap = []
    for k, ((a, b), m, ln) in enumerate(zip(pairs.tolist(), med.tolist(), length.tolist())):
        adj[a][b] = [m * ln, ln, sa[k], sb[k]]
        adj[b][a] = [m * ln, ln, sb[k], sa[k]]
        heap.append((m, a, b))
    heapq.heapify(heap)
    par = np.arange(n)
    while heap:
        m, a, b = heapq.heappop(heap)
        if m >= EDGE:
            break
        e = adj[a].get(b)
        if e is None or abs(e[0] / e[1] - m) > 1e-6 or trail[a] or trail[b]:
            continue
        if np.linalg.norm((e[2] - e[3]) / e[1]) > DE:
            continue
        if np.linalg.norm(sums[a] / cnt[a] - sums[b] / cnt[b]) > DE_ALL:
            continue
        if cnt[b] > cnt[a]:
            a, b = b, a
        par[b] = a
        sums[a] += sums[b]
        cnt[a] += cnt[b]
        del adj[a][b]
        for c, (sm, ln, cs, cc) in adj[b].items():
            if c == a:
                continue
            del adj[c][b]
            o = adj[a].get(c)
            if o is None:
                adj[a][c], adj[c][a] = [sm, ln, cs, cc], [sm, ln, cc, cs]
            else:
                adj[a][c] = [o[0] + sm, o[1] + ln, o[2] + cs, o[3] + cc]
                adj[c][a] = [o[0] + sm, o[1] + ln, o[3] + cc, o[2] + cs]
        adj[b] = {}
        for c, e in adj[a].items():  # a a grandi : ses frontières sont revues
            heapq.heappush(heap, (e[0] / e[1], min(a, c), max(a, c)))
    for i in range(n):  # chaque numéro vers le morceau où il a fini
        r = i
        while par[r] != r:
            r = par[r]
        par[i] = r
    return par


def _components(lab):
    """Chaque zone coupée en ses morceaux d'un seul tenant (numéros neufs)."""
    flat = lab.ravel()
    o = np.argsort(flat, kind='stable')
    vals = flat[o]
    start = np.r_[0, np.nonzero(np.diff(vals))[0] + 1, len(vals)]
    out = np.zeros(lab.shape, np.int32)
    top = 0
    w = lab.shape[1]
    for i in range(len(start) - 1):
        idx = o[start[i]:start[i + 1]]
        ys, xs = idx // w, idx % w
        y0, x0 = ys.min(), xs.min()
        z = np.zeros((ys.max() - y0 + 1, xs.max() - x0 + 1), np.uint8)
        z[ys - y0, xs - x0] = 1
        n, cl = cv2.connectedComponents(z, connectivity=8)
        out[ys, xs] = cl[ys - y0, xs - x0] + top
        top += n - 1
    return out


def color_edges(img):
    """Les bords de couleur nets (Canny sur chaque canal Lab de l'image adoucie) : le trait clair d'une mèche, le bord
    d'un éclat de glace pâle."""
    labc = cv2.cvtColor(cv2.bilateralFilter(img, 7, 30, 5), cv2.COLOR_RGB2LAB)
    e = np.zeros(img.shape[:2], bool)
    for c in range(3):
        e |= cv2.Canny(labc[..., c], CANNY[0], CANNY[1]) > 0
    return e


def lineart_zones(img, sam, keep):
    """Zones fines, le lineart solide d'abord : les aires fermées par les traits (seau de peinture) ; dans une aire, un
    morceau de SAM ne reste à part que si sa frontière est un vrai bord de couleur (force médiane > EDGE), sinon il
    rejoint son voisin (les traînées pâles du fond, numéros de keep, restent à part) ; les miettes (< SPECK px) et les
    traits eux-mêmes reviennent à leurs voisins par ligne de partage des eaux sur l'image."""
    lines = solid_lines(img)
    edges = color_edges(img) & ~lines
    n, area = cv2.connectedComponents((~(lines | edges)).astype(np.uint8), connectivity=4)
    key = area.astype(np.int64) * (int(sam.max()) + 1) + sam
    _, lab = np.unique(key, return_inverse=True)
    lab = lab.reshape(sam.shape).astype(np.int32) + 1
    lab[lines | edges] = 0
    # les bords de couleur rendus aux morceaux de part et d'autre : la fusion juge alors la frontière (le trait reste à part)
    lab[lines] = -1
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), lab)
    lab[lab < 0] = 0
    lab[lines] = 0
    valid = lab > 0
    trail = np.zeros(lab.max() + 1, bool)
    np.logical_or.at(trail, lab[valid], keep[valid])
    root = _merge(lab, valid, img, _grad(img), trail)
    lab = np.where(valid, root[lab], 0).astype(np.int32)
    lab = np.where(valid, _components(lab), 0)
    size = np.bincount(lab.ravel())
    small = size < SPECK
    small[0] = True
    lab[small[lab]] = 0
    markers = lab.copy()
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), markers)
    bad = markers <= 0
    if bad.any():
        _, near = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(~bad)
        markers[bad] = markers[zy, zx][near[bad] - 1]
    return markers


def grouped(fine, sam):
    """Grosses zones : les zones fines réunies selon le morceau de SAM où elles sont surtout, d'un seul tenant."""
    key = fine.astype(np.int64) * (int(sam.max()) + 1) + sam
    u, c = np.unique(key, return_counts=True)
    f, s = u // (int(sam.max()) + 1), u % (int(sam.max()) + 1)
    o = np.lexsort((-c, f))
    first = np.r_[True, np.diff(f[o]) != 0]
    major = np.zeros(fine.max() + 1, np.int64)
    major[f[o][first]] = s[o][first]
    return _components(major[fine].astype(np.int32))


def segment(stem):
    """Les zones de la carte (fines et grosses), écrites dans zones/ ; rend le nombre de zones fines."""
    il = image(stem)
    lab = np.zeros((H, W), np.int32)
    for n, m in enumerate(sorted(masks_of(stem, il), key=lambda m: -m.sum())):
        lab[m] = n + 1  # les petits par-dessus les grands
    cur = current(stem)
    lab = split(lab, cur.astype(np.int32))
    minA = .0008 * W * H
    lab = edge_split(lab, il, minA)
    lab, first = trails(lab, il, minA, cur)
    lab = drop_small(lab, minA, first)
    # en pleine taille : le lineart solide d'abord (zones fines), les morceaux de SAM réunis par-dessus (grosses)
    img = np.asarray(Image.open(personnage.BASE / f'{stem}.png').convert('RGB'))
    big = cv2.resize(lab.astype(np.uint16), personnage.SIZE, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    keep = big >= first
    big = snap(color_split(big, img, .0008 * big.size), img, 4)  # deux couleurs nettement séparées : coupées ; bords de SAM (en escalier une fois agrandis) recalés sur l'image
    fine = lineart_zones(img, big, keep)
    gros = grouped(fine, big)
    ZONES.mkdir(parents=True, exist_ok=True)
    write(ordered(gros)[0], ZONES / f'{stem}.gros.png')
    fine, n = ordered(fine)
    write(fine, ZONES / f'{stem}.png')
    return n


def stems():
    return [f'{c}({g})' for c in personnage.personnages() for g in '34' if (personnage.BASE / f'{c}({g}).png').exists()]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    again = '--refaire' in sys.argv
    todo = args or [s for s in stems() if again or not (ZONES / f'{s}.gros.png').exists()]
    import time
    for i, s in enumerate(todo, 1):
        t = time.time()
        n = segment(s)
        print(f'{s} : {n} zones, {time.time() - t:.0f} s ({i}/{len(todo)})', flush=True)


if __name__ == '__main__':
    main()
