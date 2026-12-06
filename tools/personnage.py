"""Fin de l'étape 1 : le masque du personnage (et de ce qui est au premier plan) de chaque carte de personnage, puis la
face de la carte refaite à partir de ses calques.

    python tools/personnage.py [<numéro>…]          # sans numéro : toutes les cartes qui ont une image de base
    python tools/personnage.py --auto [<numéro>…]   # refait aussi le détourage automatique (sinon gardé)

Pour chaque personnage qui a ses images de base (tools/.cache/base/, tools/base.py) :
1. Détourage automatique de la R3 et de la R4 sur l'image de base sans texte (1376 × 1920) : union de deux modèles de
   segmentation, chacun sur l'image et son miroir, isnetis (anime-seg) et BiRefNet (prend mieux le premier plan : eau,
   livre, arc, lanterne) : tools/.cache/masques/<carte>.auto.png.
2. Le masque de la carte : celui de l'outil d'édition (tools/detourage.py), <carte>.png, sinon l'automatique.
3. Face refaite (R3 / R4) : l'image de base, le calque des textes par-dessus (et les textes nets du scan de la face
   avant : tools/textes.py), img/<série>/<carte>@2x.webp en 1376 × 1920 (tools/agrandir.py ne la refait plus).
4. Masques par rareté, à la taille des @2x (688 × 960), <carte>.perso.png : R3 et R4 leur masque ; R1 et R2 (même
   illustration, au même endroit que la R3) celui de la R3, seulement là où la carte montre l'illustration : ni le
   cadre (contour des R1, liseré des R2), ni le rectangle blanc du texte, ni le bandeau du nom, la goutte des PV, les
   icônes du coin. R2 aussi <carte>(2).texte.png : tout le texte à l'intérieur du liseré (le grain n'y va pas).
Puis lancer tools/masques.py (img/…m.webp), que tools/detourage.py lance lui-même.
"""
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'tools' / '.cache'
BASE = CACHE / 'base'
MASQUES = CACHE / 'masques'
IMG = ROOT / 'img'
MODELS = CACHE / 'modele'
SIZE = (1376, 1920)  # images de base
CARD = (688, 960)    # les @2x des R1 / R2, et les masques publiés
LISERE = 33          # R2 : l'intérieur du liseré (trait du cadre à 29,5 px du bord, sur 688)
BOX_ALPHA = .3       # rectangle blanc du texte des R1 / R2 : un voile blanc à ~62 %

_isn = _bir = None


def _sessions():
    global _isn, _bir
    if _isn is None:
        import os
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        _isn = ort.InferenceSession(str(MODELS / 'isnetis.onnx'), so, providers=['CPUExecutionProvider'])
        _bir = ort.InferenceSession(str(MODELS / 'BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx'), so,
                                    providers=['CPUExecutionProvider'])
    return _isn, _bir


def isnetis(im):
    isn, _ = _sessions()
    s = 1024
    w0, h0 = im.size
    h, w = s, int(s * w0 / h0)
    pw = (s - w) // 2
    x = np.zeros((s, s, 3), np.float32)
    x[:, pw:pw + w] = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255
    run = lambda a: isn.run(None, {'img': np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[0][0, 0]
    m = (run(x) + run(x[:, ::-1])[:, ::-1]) / 2
    return cv2.resize(np.clip(m[:, pw:pw + w], 0, 1), (w0, h0), interpolation=cv2.INTER_CUBIC)


def birefnet(im):
    _, bir = _sessions()
    x = np.asarray(im.resize((1024, 1024), Image.BICUBIC), np.float32) / 255
    x = ((x - [.485, .456, .406]) / [.229, .224, .225]).astype(np.float32)
    run = lambda a: 1 / (1 + np.exp(-bir.run(None, {bir.get_inputs()[0].name: np.ascontiguousarray(a.transpose(2, 0, 1)[None])})[-1][0, 0]))
    m = (run(x) + run(x[:, ::-1])[:, ::-1]) / 2
    return cv2.resize(m, im.size, interpolation=cv2.INTER_CUBIC)


def save_l(m, f):
    Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)).save(f)


def load_l(f, size=None):
    im = Image.open(f).convert('L')
    if size and im.size != size:
        im = im.resize(size, Image.BILINEAR)
    return np.asarray(im, np.float32) / 255


def auto(stem, force=False):
    """Détourage automatique d'une R3 / R4 sur son image de base (union isnetis + BiRefNet)."""
    out = MASQUES / f'{stem}.auto.png'
    src = BASE / f'{stem}.png'
    if not force and out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    im = Image.open(src).convert('RGB')
    save_l(np.maximum(isnetis(im), birefnet(im)), out)
    return out


def mask(stem):
    """Le masque du personnage d'une R3 / R4 (1376 × 1920) : celui de l'outil d'édition, sinon l'automatique."""
    edited = MASQUES / f'{stem}.png'
    return load_l(edited if edited.exists() else MASQUES / f'{stem}.auto.png', SIZE)


def card(cid, g):
    return IMG / cid.split('-')[0] / f'{cid}({g})@2x.webp'


def face(stem):
    """La face d'une R3 / R4 refaite : l'image de base et, par-dessus, le calque des textes (et les textes nets du scan
    de la face avant, s'il y en a : tools/textes.py)."""
    import textes
    base = Image.open(BASE / f'{stem}.png').convert('RGBA')
    text = Image.open(BASE / f'{stem}.texte.png').convert('RGBA')
    out = IMG / stem.split('-')[0] / f'{stem}@2x.webp'
    tmp = out.with_name(out.name + '.tmp')
    textes.apply(base, stem, text).convert('RGB').save(tmp, 'WEBP', quality=85, method=6)
    tmp.replace(out)


# ------------------------------------------------------------------ R1 / R2 : où la carte montre l'illustration

_sift = None


def homography(a, b):
    """De la R3 à la R1 / R2 (en pratique presque l'identité : même illustration, au même endroit)."""
    global _sift
    _sift = _sift or cv2.SIFT_create(3000)
    ka, da = _sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), None)
    kb, db = _sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY), None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .7 * n.distance]
    if len(good) < 30:
        return np.eye(3)
    h, _ = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 2)
    return h if h is not None else np.eye(3)


def rgb(f):
    return np.asarray(Image.open(f).convert('RGB').resize(CARD, Image.BICUBIC))


def compare(cid, g):
    """(écart à la R3 recalée, homographie, image de la carte, R3 recalée) pour la R1 ou la R2 d'une carte."""
    r3, r = rgb(card(cid, 3)), rgb(card(cid, g))
    h = homography(r3, r)
    w = cv2.warpPerspective(r3, h, CARD, borderMode=cv2.BORDER_REPLICATE)
    d = cv2.GaussianBlur(np.abs(r.astype(np.float32) - w).sum(-1), (0, 0), 1.5)
    return d, h, r.astype(np.float32), w.astype(np.float32)


def text_box(r, w):
    """Le rectangle blanc du texte (R1 / R2) : là où la carte est la R3 sous un voile blanc (~62 %). Son haut dépend de la
    longueur du texte ; ses côtés et son bas sont les mêmes partout."""
    den = 255 - w
    a = np.where(den > 40, (r - w) / np.maximum(den, 1), np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        a = np.nanmedian(a, -1)
        rows = np.nanmedian(a[:, 60:630], 1)
        cols = np.nanmedian(a[620:880], 0)
    H, W = a.shape
    ys = [y for y in range(500, H) if rows[y] > BOX_ALPHA]
    xs = [x for x in range(W) if cols[x] > BOX_ALPHA]
    box = np.zeros((H, W), np.uint8)
    if not ys or not xs:
        return box
    y0, x0, x1 = ys[0], max(xs[0], 30), min(xs[-1], W - 31)
    bottom = [y for y in range(y0, H) if rows[y] > BOX_ALPHA]
    y1 = min(max(bottom), H - 31)
    cv2.rectangle(box, (x0, y0), (x1, y1), 1, -1)
    return box


def frame_template(g, ids):
    """Ce qui n'est pas l'illustration et ne change pas d'une carte à l'autre (cadre, bandeau, goutte, icônes) : là où la
    carte diffère de sa R3 sur plus de la moitié des cartes, hors du rectangle du texte (sa hauteur change)."""
    f = MASQUES / f'cadre-{g}.png'
    if f.exists():
        return load_l(f) > .5
    acc = np.zeros(CARD[::-1], np.float32)
    n = 0
    for cid in ids:
        if card(cid, g).exists() and card(cid, 3).exists():
            d, _, r, w = compare(cid, g)
            acc += (d > 60) & ~text_box(r, w).astype(bool)
            n += 1
    t = acc / max(n, 1) > .5
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    save_l(t.astype(np.float32), f)
    return t


def outside_illustration(cid, g, ids):
    """Ce que la R1 / R2 montre à la place de l'illustration (1 : cadre, rectangle du texte, bandeau, goutte, icônes,
    ligne du bas), et l'homographie R3 → carte."""
    d, h, r, w = compare(cid, g)
    H, W = d.shape
    out = frame_template(g, ids) | text_box(r, w).astype(bool)
    # les icônes du coin et la goutte changent un peu d'une carte à l'autre : l'écart propre à la carte, en haut
    yy, xx = np.mgrid[:H, :W]
    top = (yy < 260) & ((xx < 170) | (xx > 520) | (yy < 130))
    out |= (d > 90) & top
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # trous refermés : ce qui ne touche pas le centre de l'illustration n'en fait pas partie
    free = (1 - out).astype(np.uint8)
    n, lab = cv2.connectedComponents(free)
    keep = np.zeros(n, bool)
    for y, x in ((H // 3, W // 2), (H // 2, W // 2), (H // 4, W // 3), (H // 4, 2 * W // 3)):
        if lab[y, x]:
            keep[lab[y, x]] = True
    illus = keep[lab]
    if g == '1':  # bas du cadre des R1 : tout ce qui est sous le rectangle du texte
        rows = np.where(text_box(r, w).any(1))[0]
        if len(rows):
            illus[rows.max():] = False
    o = cv2.dilate((~illus).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(o, (0, 0), 1), h


def derive(cid, ids):
    """Les masques par rareté d'un personnage (<carte>.perso.png, 688 × 960) et le texte des R2."""
    m3 = None
    for g in '34':
        stem = f'{cid}({g})'
        if (BASE / f'{stem}.png').exists():
            m = cv2.resize(mask(stem), CARD, interpolation=cv2.INTER_AREA)
            save_l(m, MASQUES / f'{stem}.perso.png')
            if g == '3':
                m3 = m
    if m3 is None:
        return
    for g in '12':
        if not card(cid, g).exists():
            continue
        out, h = outside_illustration(cid, g, ids)
        per = cv2.warpPerspective(m3, h, CARD) * (1 - out)
        save_l(per, MASQUES / f'{cid}({g}).perso.png')
        if g == '2':
            inside = np.zeros_like(out)
            inside[LISERE:-LISERE, LISERE:-LISERE] = 1
            save_l(out * inside, MASQUES / f'{cid}(2).texte.png')


def personnages():
    return sorted({f.name.split('(')[0] for f in BASE.glob('*(3).png')} | {f.name.split('(')[0] for f in BASE.glob('*(4).png')})


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    force = '--auto' in sys.argv
    MASQUES.mkdir(parents=True, exist_ok=True)
    ids = personnages()
    todo = args or ids
    for i, cid in enumerate(todo, 1):
        for g in '34':
            stem = f'{cid}({g})'
            if (BASE / f'{stem}.png').exists():
                auto(stem, force)
                face(stem)
        derive(cid, ids)
        print(f'\r{cid} {i}/{len(todo)}', end='', flush=True)
    print()


if __name__ == '__main__':
    main()
