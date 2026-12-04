"""Zones d'une R4, pour l'outil de détourage (tools/detourage.py) : l'illustration sans texte découpée en morceaux, qu'un
clic ajoute au tracé du personnage ou en retire d'un coup. Aussi celles d'une R3 (« <numéro>(3) »), pour la première
version de ses finitions (tools/finitions.py).

    python tools/zones.py [<numéro>…] [--refaire]        sans numéro : les R4 qui n'ont pas encore leurs zones
    python tools/zones.py --r3 [--refaire]                 les R3 des personnages
    python tools/zones.py --planche <numéro> <sortie.jpg>  l'illustration et ses zones numérotées

Découpage : SAM (le même que tools/r4.py) sur une grille de points, les petits morceaux par-dessus les grands ; chaque
morceau recoupé là où passe le tracé actuel (ou le calque actuel) et ToonOut s'il est là, puis le long des contours
nets qui l'enferment (un voile de la couleur du fond, bordé d'un trait fin, se détache du fond) ; les trop petits
rejoignent leur voisin. Gardées dans tools/.cache/zones/<numéro>.png, à la taille des tracés (860 × 1198) : numéro
de la zone = rouge + 256 × vert.
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4  # noqa: E402

ZONES = r4.ROOT / 'tools' / '.cache' / 'zones'
TOON = r4.ROOT / 'tools' / '.cache' / 'toonout'
TW, TH = 860, 1198  # taille des tracés de l'outil
NX, NY = 22, 31     # grille de points posés à SAM


def stem(i):
    """« <numéro> » : la R4 ; « <numéro>(3) » : la R3 (zones pour tools/finitions.py)."""
    return i if i.endswith(')') else f'{i}(4)'


def illustration(i):
    return np.asarray(Image.open(r4.CACHE / f'{stem(i)}.illustration.webp').convert('RGB'))


def current(i, W, H):
    """Le tracé à la main s'il existe, sinon le calque personnage actuel."""
    if i.endswith('(3)'):  # R3 : son détourage (tools/calques.py)
        return np.asarray(Image.open(r4.CACHE / f'{i}.personnage.png').convert('L').resize((W, H))) > 127
    m = r4.MAINS / f'{i}.png'
    if m.exists():
        return np.asarray(Image.open(m).convert('L').resize((W, H), Image.NEAREST)) > 127
    return np.asarray(Image.open(r4.CACHE / f'{i}(4).couche-p.png').convert('RGBA').resize((W, H)))[..., 3] > 127


def sam_masks(il):
    """Un masque par point de la grille (ceux dont SAM est sûr), sans doublons, les meilleurs d'abord."""
    import cv2
    H, W = il.shape[:2]
    enc = r4.session(r4.SAM / 'sam_vit_b_01ec64.encoder.onnx', gpu=False)
    dec = r4.session(r4.SAM / 'sam_vit_b_01ec64.decoder.onnx', gpu=False)
    IH, IW = 684, 1024  # cadre de l'encodeur (paysage) : la carte y entre tournée d'un quart de tour
    k = min(IW / H, IH / W)
    canvas = np.zeros((IH, IW, 3), np.float32)
    small = np.asarray(Image.fromarray(np.ascontiguousarray(np.rot90(il))).resize((round(H * k), round(W * k)), Image.BILINEAR), np.float32)
    canvas[:small.shape[0], :small.shape[1]] = small
    e = enc.run(None, {'input_image': canvas})[0]
    found = []
    for gy in range(NY):
        for gx in range(NX):
            x, y = (gx + .5) / NX, (gy + .5) / NY
            m, iou, _ = dec.run(None, {'image_embeddings': e,
                                       'point_coords': np.array([[[y * H * k, (W - 1 - x * W) * k], [0, 0]]], np.float32),
                                       'point_labels': np.array([[1, -1]], np.float32),
                                       'mask_input': np.zeros((1, 1, 256, 256), np.float32),
                                       'has_mask_input': np.zeros(1, np.float32),
                                       'orig_im_size': np.array((IH, IW), np.float32)})
            m = np.rot90(cv2.resize(m[0, 0][:round(W * k), :round(H * k)], (H, W)), -1)
            stab = (m > 1).sum() / max((m > -1).sum(), 1)  # le masque bouge peu si on déplace le seuil
            area = (m > 0).mean()
            if iou[0, 0] >= .8 and stab >= .85 and .0006 < area < .4:
                found.append((float(iou[0, 0]) * stab, m > 0))
    found.sort(key=lambda t: -t[0])
    kept = []
    for _, m in found:
        if all((m & o).sum() / (m | o).sum() < .7 for o in kept):
            kept.append(m)
    return kept


def split(lab, cut):
    """Chaque zone coupée en morceaux d'un seul tenant selon cut (entiers) ; numéros neufs."""
    import cv2
    key = lab.astype(np.int64) * (int(cut.max()) + 1) + cut
    out = np.zeros(lab.shape, np.int32)
    for v in np.unique(key):
        n, cl = cv2.connectedComponents((key == v).astype(np.uint8), connectivity=8)
        out[cl > 0] = cl[cl > 0] + out.max()
    return out


def edge_split(lab, il, minA):
    """Chaque zone recoupée le long des contours nets de l'image qui l'enferment ; un morceau trop petit (moins de
    minA pixels) ne compte pas et retourne au morceau voisin."""
    import cv2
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


def segment(i):
    import cv2
    il = illustration(i)
    H, W = il.shape[:2]
    lab = np.zeros((H, W), np.int32)
    for n, m in enumerate(sorted(sam_masks(il), key=lambda m: -m.sum())):
        lab[m] = n + 1  # les petits par-dessus les grands
    cut = current(i, W, H).astype(np.int32)
    t = TOON / f'{stem(i)}.png'
    if t.exists():
        cut += 2 * (np.asarray(Image.open(t).convert('L').resize((W, H))) > 127)
    lab = split(lab, cut)
    minA = .0008 * W * H
    lab = edge_split(lab, il, minA)
    # les trop petits rejoignent leur voisin le plus proche
    ids, cnt = np.unique(lab, return_counts=True)
    lab[np.isin(lab, ids[cnt < minA])] = 0
    if (lab == 0).any():
        _, near = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(lab)
        lab[lab == 0] = lab[zy, zx][near[lab == 0] - 1]
    # numéros dans l'ordre de lecture : bandes d'un dixième de la hauteur, de gauche à droite
    ids = np.unique(lab)
    cy = np.bincount(lab.ravel(), np.indices((H, W))[0].ravel()) / np.maximum(np.bincount(lab.ravel()), 1)
    cx = np.bincount(lab.ravel(), np.indices((H, W))[1].ravel()) / np.maximum(np.bincount(lab.ravel()), 1)
    order = sorted(ids, key=lambda t: (int(cy[t] / H * 10), cx[t]))
    new = np.zeros(lab.max() + 1, np.int32)
    new[order] = np.arange(1, len(order) + 1)
    out = cv2.resize(new[lab].astype(np.uint16), (TW, TH), interpolation=cv2.INTER_NEAREST)
    ZONES.mkdir(parents=True, exist_ok=True)
    rgb = np.stack([out & 255, out >> 8, np.zeros_like(out)], -1).astype(np.uint8)
    Image.fromarray(rgb).save(ZONES / f'{i}.png', optimize=True)
    return len(order)


def load(i):
    a = np.asarray(Image.open(ZONES / f'{i}.png').convert('RGB')).astype(np.int32)
    return a[..., 0] + 256 * a[..., 1]


def planche(i, out):
    """L'illustration sans texte, et la même avec ses zones numérotées (dans le tracé actuel : contour cyan, chiffres
    blancs ; dehors : voilée, contour orange, chiffres jaunes)."""
    import cv2
    from PIL import ImageDraw, ImageFont
    lab = load(i)
    il = np.asarray(Image.fromarray(illustration(i)).resize((TW, TH), Image.LANCZOS)).astype(np.float32)
    cur = current(i, TW, TH)
    n = lab.max() + 1
    inn = np.bincount(lab.ravel(), cur.ravel(), n) / np.maximum(np.bincount(lab.ravel(), minlength=n), 1) > .5
    reg = inn[lab]
    right = il.copy()
    right[~reg] = right[~reg] * .3 + np.array([40, 20, 0])
    edge = np.zeros((TH, TW), bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:] |= lab[1:] != lab[:-1]
    right[edge & reg] = (0, 230, 255)
    right[edge & ~reg] = (255, 140, 0)
    im = Image.fromarray(right.astype(np.uint8))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype('arialbd.ttf', 14)
    for t in range(1, n):
        m = (lab == t).astype(np.uint8)
        if not m.any():
            continue
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(dt.argmax(), dt.shape)
        d.text((int(x), int(y)), str(t), fill=(255, 255, 255) if inn[t] else (255, 200, 60), stroke_width=3,
               stroke_fill=(0, 0, 0), font=f, anchor='mm')
    sheet = Image.new('RGB', (TW * 2, TH))
    sheet.paste(Image.fromarray(il.astype(np.uint8)), (0, 0))
    sheet.paste(im, (TW, 0))
    sheet.save(out, quality=88)


def todo(names, again, r3=False):
    if names:
        return names
    if r3:
        ids = sorted(f.name.split('.')[0] for f in r4.CACHE.glob('*-C*(3).illustration.webp'))
    else:
        ids = sorted(f.name.split('(')[0] for f in r4.CACHE.glob('*(4).illustration.webp'))
    return [i for i in ids if again or not (ZONES / f'{i}.png').exists()]


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--planche']:
        planche(args[1], args[2])
    else:
        again = '--refaire' in args
        for i in todo([a for a in args if not a.startswith('--')], again, '--r3' in args):
            t = time.time()
            print(i, segment(i), 'zones', f'{time.time() - t:.0f} s', flush=True)
