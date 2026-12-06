"""Textes nets des cartes de personnage, pris sur le scan de la face avant de la R1 et posés sur les faces des quatre
raretés (les images d'origine font 344 à 430 px de large : leurs petits caractères sont flous, même agrandis).

    python tools/textes.py [<numéro>…]   # sans numéro : toutes les cartes dont la face avant est scannée

L'utilisateur a les R1 ; leur face avant scannée (tools/scans.py decoupe : tools/.cache/scans/faces/<numéro>(1).png,
2752 × 3840) montre les mêmes textes que les R2, R3 et R4, au même endroit. Pour chaque rareté :
1. Zone : les textes de la carte (alpha du calque des textes de l'étape 1, tools/.cache/base/<carte>.texte.png ; R1 et
   R2 : celui de la R3) : paragraphes, coûts, icônes du coin, ligne du bas. Le bandeau du nom, la goutte des PV
   (calques/<carte>.formes.png) et le numéro de rareté, propres à chaque rareté, gardent l'ancien calque, sauf sur la R1
   (le scan, c'est elle).
2. Recalage du scan sur l'image d'origine de la rareté : homographie (points SIFT, à 688 px de large), puis affine
   (ECC) sur la zone des textes ; le calque est fait à 4 × 688 (2752 × 3840) directement depuis le scan.
3. Traits : ce qui s'écarte du fond (fermeture puis ouverture, disque de 31 px) en clarté (plus sombre de 22) ou en
   couleur (écart de 18) ; morceaux de moins de 12 px enlevés, et ceux qui sortent du calque d'origine ou (R3 / R4) ne
   se voient pas sur l'image d'origine de la rareté (des bouts de l'illustration de la R1). Le calque couvre les traits élargis de R px, trous (intérieur d'une icône, d'une lettre)
   bouchés, bord adouci : le scan tel quel sur les R1 / R2 (fond du texte : le voile blanc, le même) ; sur les R3 / R4
   le scan sur les traits et les trous, et autour le liseré blanc de leurs textes (le fond de la R1 y ferait des taches).
4. Icônes d'élément du texte (glace, physique…) : remplacées par celles du jeu (tools/.cache/icones-jeu/, 128 px,
   UI_Gcg_Buff_Common_Element_* ; sans leur lueur), trouvées par corrélation dans la zone, l'ancienne effacée et la
   nouvelle ramenée aux couleurs de la carte.
5. Couleurs : le scan est plus terne ; polynôme du 2e degré (scans.poly) appris sur toute la R1 scannée recalée sur la
   R1 d'origine.
Sorties : tools/.cache/textes/<carte>.png (RGBA 2752 × 3840) et <carte>.zone.png (la zone, 1376 × 1920 : l'ancien
calque y est retiré). tools/personnage.py (R3 / R4) et tools/agrandir.py (R1 / R2, alors en 1376 × 1920) les posent
sur la face ; ce script refait ces faces lui-même.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scans  # noqa: E402

ROOT = HERE.parent
CACHE = ROOT / 'tools' / '.cache'
BASE = CACHE / 'base'
CALQUES = CACHE / 'calques'
TEXTES = CACHE / 'textes'
ICONES = CACHE / 'icones-jeu'   # icônes du jeu (dossier Drive de l'utilisateur)
IMG = ROOT / 'img'
F = 4                   # calque à 4 × 688
W688, H688 = 688, 960
SIZE = (W688 * F, H688 * F)
FACE = (1376, 1920)     # faces refaites
R = 6                   # zone autour des traits (px du calque)
OUT = 9                 # R3 / R4 : liseré blanc autour des traits (px du calque, ~4,5 px sur la face)


def layer_path(stem):
    return TEXTES / f'{stem}.png'


def original(stem):
    return IMG / stem.split('-')[0] / f'{stem}.webp'


def _alpha688(stem):
    f = BASE / f'{stem}.texte.png'
    a = np.asarray(Image.open(f).getchannel('A').resize((W688, H688), Image.BOX))
    return a > 60


def zone(cid, g):
    """La zone des textes de la rareté g (688 × 960) et le calque d'origine (pour écarter ce qui en sort)."""
    src = f'{cid}({g})' if g in '34' and (BASE / f'{cid}({g}).texte.png').exists() else f'{cid}(3)'
    ta = _alpha688(src)
    roi = ta.copy()
    if g != '1':
        fo = CALQUES / f'{src}.formes.png'
        if fo.exists():
            formes = np.asarray(Image.open(fo).convert('L').resize((W688, H688))) > 60
            roi &= ~cv2.dilate(formes.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
        n, cl, st, _ = cv2.connectedComponentsWithStats(roi.astype(np.uint8))
        bot = [i for i in range(1, n) if st[i, 1] > .92 * H688]
        if bot:  # le numéro de rareté : le dernier morceau de la ligne du bas
            roi &= cl != max(bot, key=lambda i: st[i, 0])
    return roi, ta


def register(face, f688, kf, o, roi):
    """Pixel du calque (4 × 688) -> pixel du scan, pour l'image d'origine o (688 × 960)."""
    s = scans.sift()
    k1, d1 = kf
    k3, d3 = s.detectAndCompute(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), None)
    Hm, n = scans.homography(k1, d1, k3, d3)
    if Hm is None or n < 40:
        raise RuntimeError(f'recalage : {n} points')
    w = cv2.warpPerspective(f688, Hm, (W688, H688), flags=cv2.INTER_LINEAR)
    g1 = cv2.GaussianBlur(cv2.cvtColor(w, cv2.COLOR_RGB2GRAY), (0, 0), 1).astype(np.float32)
    g3 = cv2.GaussianBlur(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), (0, 0), 1).astype(np.float32)
    A = np.eye(2, 3, dtype=np.float32)
    try:
        _, A = cv2.findTransformECC(g3, g1, A, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7),
                                    cv2.dilate(roi.astype(np.uint8), np.ones((9, 9), np.uint8)), 3)
    except cv2.error:
        A = np.eye(2, 3, dtype=np.float32)
    k = face.shape[1] / W688
    return np.diag([k, k, 1.]) @ np.linalg.inv(Hm) @ np.vstack([A, [0, 0, 1]]) @ np.diag([1 / F, 1 / F, 1.]), n


def colors(cid, face):
    """Polynôme des couleurs : la R1 scannée -> la R1 d'origine."""
    o1 = np.asarray(Image.open(original(f'{cid}(1)')).convert('RGB'))
    h, w = o1.shape[:2]
    small = cv2.resize(cv2.GaussianBlur(face, (0, 0), 3), (w, h), interpolation=cv2.INTER_AREA)
    s = scans.sift()
    ka, da = s.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), None)
    kb, db = s.detectAndCompute(cv2.cvtColor(o1, cv2.COLOR_RGB2GRAY), None)
    H1, _ = scans.homography(ka, da, kb, db)
    warped = cv2.warpPerspective(small, H1, (w, h)).astype(np.float32) / 255
    valid = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H1, (w, h)) > 250
    valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    t = cv2.GaussianBlur(o1, (0, 0), 1).astype(np.float32) / 255
    coef, *_ = np.linalg.lstsq(scans.poly(warped[valid]), t[valid], rcond=None)
    return coef


_icons = None


def game_icons():
    """Icônes d'élément du texte (UI_Gcg_Buff_Common_Element_*) : nom -> (RGB 0..1, alpha sans la lueur du jeu)."""
    global _icons
    if _icons is None:
        _icons = {}
        for f in sorted(ICONES.glob('UI_Gcg_Buff_Common_Element_*.png')):
            ic = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32) / 255
            _icons[f.stem.split('Element_')[1]] = (ic[..., :3], np.clip((ic[..., 3] - .6) / .3, 0, 1))
    return _icons


def _gray_on(rgb, a, v=.92):
    return cv2.cvtColor((rgb * a[..., None] + v * (1 - a[..., None])).astype(np.float32), cv2.COLOR_RGB2GRAY)


def find_icons(rgb, roi):
    """Les icônes d'élément dans le texte (corrélation, en niveaux de gris) : [(nom, x, y, taille)] en px du calque.
    Cherchées à 688 px de large (26 à 38 px : la taille des icônes du texte), centre dans la zone des textes et sous
    52 % de la hauteur, puis recalées à pleine taille."""
    icons = game_icons()
    if not icons:
        return []
    g = cv2.cvtColor(cv2.resize(rgb, (W688, H688), interpolation=cv2.INTER_AREA).astype(np.float32), cv2.COLOR_RGB2GRAY)
    y0 = int(.52 * H688)
    hits = []
    for name, (ic, a) in icons.items():
        gi = _gray_on(ic, a)
        for s in range(26, 40, 2):
            t = cv2.resize(gi, (s, s), interpolation=cv2.INTER_AREA)
            m = (cv2.resize(a, (s, s), interpolation=cv2.INTER_AREA) > .3).astype(np.float32)
            r = cv2.matchTemplate(g[y0:], t, cv2.TM_CCOEFF_NORMED, mask=m)
            r[~np.isfinite(r)] = -1
            for y, x in zip(*np.where(r > .62)):
                if not roi[y + y0 + s // 2, x + s // 2]:
                    continue
                hits.append((float(r[y, x]), name, s, int(x), int(y) + y0))
    hits.sort(reverse=True)
    keep = []
    for h in hits:
        c = (h[3] + h[2] / 2, h[4] + h[2] / 2)
        if all(abs(c[0] - k[3] - k[2] / 2) > 12 or abs(c[1] - k[4] - k[2] / 2) > 12 for k in keep):
            keep.append(h)
    out = []
    G = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    for _, name, s, x, y in keep:  # recalage fin à pleine taille
        ic, a = icons[name]
        gi = _gray_on(ic, a)
        best = None
        for S in range(s * F - 10, s * F + 11, 2):
            t = cv2.resize(gi, (S, S), interpolation=cv2.INTER_AREA)
            m = (cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA) > .3).astype(np.float32)
            X0, Y0 = max(x * F - 16, 0), max(y * F - 16, 0)
            win = G[Y0:y * F + S + 16 + (s * F - S), X0:x * F + S + 16 + (s * F - S)]
            if win.shape[0] < S or win.shape[1] < S:
                continue
            r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=m)
            r[~np.isfinite(r)] = -1
            yy, xx = np.unravel_index(r.argmax(), r.shape)
            if best is None or r[yy, xx] > best[0]:
                best = (r[yy, xx], X0 + xx, Y0 + yy, S)
        if best:
            out.append((name, best[1], best[2], best[3]))
    return out


def put_icons(rgb, alpha, found, scan, white=False):
    """Les icônes du jeu à la place de celles du scan : l'ancienne effacée (comblée par ce qui l'entoure), la nouvelle
    posée, ses couleurs ramenées à celles de la carte (droite par canal, apprise sur l'icône du scan)."""
    icons = game_icons()
    ica = np.zeros_like(alpha)
    gone = np.zeros(alpha.shape, bool)  # là où l'icône du scan était
    for name, x, y, S in found:
        ic, a = icons[name]
        ic = cv2.resize(ic, (S, S), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (S, S), interpolation=cv2.INTER_AREA)
        H, W = alpha.shape
        if x < 0 or y < 0 or x + S > W or y + S > H:
            continue
        sl = np.s_[y:y + S, x:x + S]
        core = a > .95
        if core.sum() > 50:
            src = scan[sl][core]
            for c in range(3):
                A = np.vstack([ic[..., c][core], np.ones(core.sum())]).T
                k, b = np.linalg.lstsq(A, src[:, c], rcond=None)[0]
                ic[..., c] = np.clip(ic[..., c] * k + b, 0, 1) if .5 < k < 1.5 else ic[..., c]
        # l'ancienne icône effacée : comblée par ce qui l'entoure (le liseré, le voile)
        pad = 20
        Y0, X0, Y1, X1 = max(y - pad, 0), max(x - pad, 0), min(y + S + pad, H), min(x + S + pad, W)
        foot = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
        foot[y - Y0:y - Y0 + S, x - X0:x - X0 + S] = (a > .05).astype(np.uint8)
        d = 25 if white else 13  # R3 / R4 : plus large (l'ombre du scan autour de l'icône)
        foot = cv2.dilate(foot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
        if white:  # R3 / R4 : sur le liseré blanc
            rgb[Y0:Y1, X0:X1][foot > 0] = 1
            gone[Y0:Y1, X0:X1] |= foot > 0
        else:
            patch = (rgb[Y0:Y1, X0:X1] * 255 + .5).astype(np.uint8)
            rgb[Y0:Y1, X0:X1] = cv2.inpaint(patch, foot, 7, cv2.INPAINT_TELEA).astype(np.float32) / 255
        rgb[sl] = ic * a[..., None] + rgb[sl] * (1 - a[..., None])
        alpha[sl] = np.maximum(alpha[sl], cv2.GaussianBlur(a, (0, 0), 1))
        ica[sl] = np.maximum(ica[sl], a)
    return rgb, alpha, ica, gone


def extract(lay, roi, ta, coef, white=False, ref=None):
    """Le calque RGBA (4 × 688) : traits du scan recalé lay dans la zone roi (688), avec leur liseré."""
    up = lambda m: cv2.resize(m.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    roiF = cv2.dilate(up(roi), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))).astype(bool)
    L = cv2.cvtColor(lay, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.GaussianBlur(cv2.morphologyEx(cv2.morphologyEx(lay, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k), (0, 0), 4)
    B = cv2.cvtColor(bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    dL = B[..., 0] - L[..., 0]
    dC = np.linalg.norm(L[..., 1:] - B[..., 1:], axis=-1)
    strokes = roiF & ((dL > 22) | ((dC > 18) & (dL > -10)))
    # morceaux trop petits, ou qui sortent du calque d'origine (illustration de la R1 autour des icônes)
    inside = up(ta).astype(bool)
    n, cl, st, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8), connectivity=8)
    ins = np.bincount(cl[inside], minlength=n)
    keep = (st[:, 4] >= 12) & (ins >= .6 * st[:, 4])
    if ref is not None:  # R3 / R4 : un morceau doit se voir aussi sur l'image d'origine (sinon : l'illustration
        # de la R1) : écart moyen à son fond (même fermeture-ouverture) sur l'image d'origine agrandie
        r4 = cv2.resize(ref, SIZE, interpolation=cv2.INTER_CUBIC)
        rb = cv2.morphologyEx(cv2.morphologyEx(r4, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        de = np.linalg.norm(cv2.cvtColor(r4, cv2.COLOR_RGB2LAB).astype(np.float32)
                            - cv2.cvtColor(rb, cv2.COLOR_RGB2LAB).astype(np.float32), axis=-1)
        seen = np.bincount(cl.ravel(), de.ravel(), n) / np.maximum(st[:, 4], 1)
        # et y être plus sombre que son entourage (le liseré blanc) : un trait de l'illustration de la R1 qui passe
        # entre deux mots tombe, sur la R3 / R4, dans leur liseré
        Lr = cv2.cvtColor(r4, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
        dark = cv2.dilate(Lr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) - Lr
        darkm = np.bincount(cl.ravel(), dark.ravel(), n) / np.maximum(st[:, 4], 1)
        keep &= (seen >= 8) & (darkm >= 12)
    keep[0] = False
    strokes = keep[cl].astype(np.uint8)
    mask = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1, 2 * R + 1)))
    n, cl, st, _ = cv2.connectedComponentsWithStats((1 - mask).astype(np.uint8), connectivity=4)
    hole = st[:, 4] < 1500
    hole[0] = False
    hole = hole[cl]
    alpha = cv2.GaussianBlur((mask | hole).astype(np.float32), (0, 0), 1.0)
    rgb = np.clip(scans.poly(lay.astype(np.float32) / 255) @ coef, 0, 1)
    scan, found = rgb.copy(), find_icons(rgb, roi)
    if white:
        # R3 / R4 : le fond de la R1 autour des traits (le voile blanc sur son illustration) est estimé sur l'anneau
        # autour des traits, prolongé dessous
        full = ((mask > 0) | hole).astype(np.uint8)  # l'anneau : le bord extérieur (pas l'intérieur d'une icône)
        ring = (full > 0) & ~(cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0)
        ring &= ~(cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0)
        wgt = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 12)
        bg2 = cv2.GaussianBlur(rgb * ring[..., None], (0, 0), 12) / np.maximum(wgt, 1e-4)[..., None]
        lab = lambda x: cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2LAB)  # noqa: E731
        bg2 = np.where((wgt > .005)[..., None], np.clip(bg2, 0, 1), rgb)
        de = np.linalg.norm(lab(rgb) - lab(bg2), axis=-1)
        # traits redessinés : leur cœur (couleur du scan), leur bord adouci (part du trait g, projection de l'écart au
        # fond sur l'écart couleur du trait - fond), sur blanc
        # sans le grain de l'illustration de la R1 sous son voile : les morceaux de moins de 40 px, ou trop proches du
        # fond (écart moyen < 25) quand ils sont petits (< 900 px : un caractère fait plus)
        n, cl, st, _ = cv2.connectedComponentsWithStats(strokes, connectivity=8)
        mde = np.bincount(cl.ravel(), de.ravel(), n) / np.maximum(st[:, 4], 1)
        big = (st[:, 4] >= 40) & ((mde >= 25) | (st[:, 4] >= 900))
        # un trait de texte a un cœur sombre (clarté < 45) ou est coloré (texte bleu, icônes) ; un trait gris moyen
        # de l'illustration de la R1 (entre deux mots, dans leur liseré) non
        Lab = lab(rgb)
        chroma = np.hypot(Lab[..., 1], Lab[..., 2])
        ndark = np.bincount(cl.ravel(), (Lab[..., 0] < 45).ravel(), n)
        ncol = np.bincount(cl.ravel(), (chroma > 18).ravel(), n)
        big &= (ndark >= 15) | (ncol >= .3 * st[:, 4])
        big[0] = False
        strokes = big[cl].astype(np.uint8)
        sk = strokes > 0
        # petits trous dans un trait (grain plus clair du scan) : bouchés
        n, cl, st, _ = cv2.connectedComponentsWithStats((~sk).astype(np.uint8), connectivity=4)
        pin = st[:, 4] < 30
        pin[0] = False
        sk |= pin[cl]
        strokes = sk.astype(np.uint8)
        core = (cv2.erode(strokes, np.ones((3, 3), np.uint8)) > 0) | (sk & (de > 45))
        cw = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 2.5)
        tc = cv2.GaussianBlur(rgb * core[..., None], (0, 0), 2.5) / np.maximum(cw, 1e-4)[..., None]
        tc = np.where((cw > .02)[..., None], tc, rgb)
        v = tc - bg2
        vv = (v * v).sum(-1)
        g = np.clip(((rgb - bg2) * v).sum(-1) / np.maximum(vv, 1e-3), 0, 1)
        near = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        g = np.where(core, 1, g * near * (vv > .006))
        rgb = np.where(core[..., None], rgb, tc) * g[..., None] + (1 - g[..., None])
    rgb, alpha, ica, gone = put_icons(rgb, alpha, found, scan, white)
    if white:
        # liseré blanc de largeur constante (OUT px) autour des traits et des icônes, trous bouchés
        # l'ombre grise de l'icône imprimée, un peu au-delà : blanche aussi (pas le texte bleu ni le noir qui suit)
        ext = (cv2.dilate(gone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))) > 0) & ~gone
        grey = ext & (chroma < 15) & (Lab[..., 0] > 40)
        rgb[grey & (ica < .05)] = 1
        gone |= grey
        glyph = np.maximum(np.where(gone, 0, g), ica)
        dist = cv2.distanceTransform((glyph < .5).astype(np.uint8), cv2.DIST_L2, 5)
        alpha = np.maximum(glyph, np.clip(OUT + .5 - dist, 0, 1))
        alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, cl, st, _ = cv2.connectedComponentsWithStats((alpha < .5).astype(np.uint8), connectivity=4)
        hole = st[:, 4] < 1500
        hole[0] = False
        alpha = np.maximum(alpha, hole[cl])
    print('   icônes :', ', '.join(f[0] for f in found) or 'aucune', flush=True)
    return np.dstack([(rgb * 255 + .5).astype(np.uint8), (alpha * 255 + .5).astype(np.uint8)]), roiF


def make(cid):
    """Les calques des textes des quatre raretés d'une carte. Renvoie les raretés faites."""
    face = np.asarray(Image.open(scans.FACES / f'{cid}(1).png').convert('RGB'))
    f688 = cv2.resize(cv2.GaussianBlur(face, (0, 0), 1.5), (W688, H688), interpolation=cv2.INTER_AREA)
    kf = scans.sift().detectAndCompute(cv2.cvtColor(f688, cv2.COLOR_RGB2GRAY), None)
    coef = colors(cid, face)
    TEXTES.mkdir(parents=True, exist_ok=True)
    done = []
    for g in '1234':
        stem = f'{cid}({g})'
        if not original(stem).exists() or not (BASE / f'{cid}(3).texte.png').exists():
            continue
        o = np.asarray(Image.open(original(stem)).convert('RGB').resize((W688, H688), Image.BICUBIC))
        roi, ta = zone(cid, g)
        M, _ = register(face, f688, kf, o, roi)
        lay = cv2.warpPerspective(face, M, SIZE, flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        rgba, roiF = extract(lay, roi, ta, coef, white=g in '34', ref=o if g in '34' else None)
        Image.fromarray(rgba).save(layer_path(stem), optimize=True)
        z = cv2.resize(roiF.astype(np.uint8) * 255, FACE, interpolation=cv2.INTER_AREA)
        Image.fromarray(z).save(TEXTES / f'{stem}.zone.png')
        done.append(g)
    return done


def apply(im, stem, old=None):
    """La face im (RGBA) avec les textes nets par-dessus ; old : l'ancien calque des textes (RGBA, à la taille de im),
    retiré dans la zone des nouveaux. Sans calque pour cette carte : im (et old) tels quels."""
    f = layer_path(stem)
    if not f.exists():
        return Image.alpha_composite(im, old) if old is not None else im
    if old is not None:
        z = np.asarray(Image.open(TEXTES / f'{stem}.zone.png').convert('L').resize(im.size, Image.BILINEAR)) / 255
        o = np.asarray(old).copy()
        o[..., 3] = (o[..., 3] * (1 - z)).astype(np.uint8)
        im = Image.alpha_composite(im, Image.fromarray(o))
    new = Image.open(f).convert('RGBA').resize(im.size, Image.LANCZOS)
    return Image.alpha_composite(im, new)


def cards():
    return sorted(f.name.split('(')[0] for f in scans.FACES.glob('*(1).png'))


def main():
    import agrandir
    import personnage
    todo = [a for a in sys.argv[1:] if not a.startswith('--')] or cards()
    for i, cid in enumerate(todo, 1):
        done = make(cid)
        for g in done:
            stem = f'{cid}({g})'
            if g in '34' and (BASE / f'{stem}.png').exists():
                personnage.face(stem)
            elif g in '12':
                agrandir.run_models([original(stem)])
                agrandir.finish(original(stem))
        print(f'{cid} {i}/{len(todo)} : R{", R".join(done)}', flush=True)


if __name__ == '__main__':
    main()
