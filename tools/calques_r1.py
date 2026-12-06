"""Calques des R1 des personnages dont l'étape 1 est faite : où va chaque partie de la carte, à la taille des @2x (688 × 960).

    python tools/calques_r1.py [<numéro>…]     # sans numéro : tous les personnages qui ont leur masque de l'étape 1
    python tools/calques_r1.py --planche <numéro>   # planche de contrôle dans le dossier temporaire
    python tools/calques_r1.py --gabarits …        # refait les gabarits de la goutte et du bandeau

Ce que la R1 pose sur l'illustration se voit en la comparant à l'image de base sans texte de sa R3 (même illustration,
au même endroit ; tools/base.py), recalée sur la R1 : partout ailleurs l'écart est presque nul. Cet écart est partagé
par endroits :
- contour : le cadre beige tout autour (sa bande et les ornements des coins) ; pas de holo ;
- pv : la goutte des PV, en haut à gauche (elle déborde sur le cadre) ; pas d'effet ;
- nom : le bandeau du nom (sa forme n'est pas celle des R3 / R4) ; pas d'effet ;
- icones : les icônes du coin en haut à droite (élément, région, arme) ; pas d'effet ;
- texte : le rectangle du texte et la ligne du bas (marques, numéro, rareté) ; pas de holo ;
- perso : le masque du personnage de la R3 (tools/personnage.py) en entier, aussi sous le texte et en bas de la carte ;
- fond : toute la carte, sous le reste ; il reçoit le holo, que les calques posés dessus cachent là où ils sont
  (empilement : fond, perso, puis texte, contour, pv, nom, icones ; .m.webp en est le résultat aplati).
Le cadre, la goutte, le bandeau et la rareté sont les mêmes sur toutes les R1 : ceux de Ganyu (cadre : ref_frame ; les
autres : gabarits()), posés sur chaque carte d'après le décalage de son cadre (frame_offsets, follow : les cartes ne
sont pas toutes rognées pareil). Icônes et marques : seulement les dessins et les caractères, jusqu'à leur contour
foncé ; si le cadre de Ganyu doit changer, supprimer masques/gabarit-r1.cadre.png.
Sorties tools/.cache/masques/<carte>(1).<calque>.png (0 à 1), lues par tools/masques.py.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import personnage as P

CALQUES = ('fond', 'perso', 'texte', 'contour', 'pv', 'nom', 'icones')
W, H = P.CARD
SEUIL = 45  # écart (somme des trois couleurs, lissé) au-delà duquel la R1 a posé quelque chose


def out_path(cid, k):
    return P.MASQUES / f'{cid}(1).{k}.png'


def fill(m):
    """Trous bouchés : ce qui n'est pas relié au bord de l'image."""
    m = m.astype(np.uint8)
    f = np.pad(m, 1)
    mask = np.zeros((f.shape[0] + 2, f.shape[1] + 2), np.uint8)
    cv2.floodFill(f, mask, (0, 0), 1)
    return (m | (1 - f[1:-1, 1:-1])).astype(bool)


def fill_small(m, area=600):
    """Seulement les petits trous bouchés (les étoiles des coins dans le cadre), pas l'intérieur qu'il entoure."""
    m = m.astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    small = [i for i in range(1, k) if st[i, 4] < area]
    return m.astype(bool) | np.isin(lab, small)


def biggest(m, n=1):
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if k < 2:
        return np.zeros_like(m, bool)
    keep = 1 + np.argsort(st[1:, 4])[::-1][:n]
    return np.isin(lab, keep)


def box(x0, y0, x1, y1):
    b = np.zeros((H, W), bool)
    b[y0:y1, x0:x1] = True
    return b


def soft(m, r=1.):
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), r)


def compare(cid):
    """La R1, son écart à l'image de base sans texte de sa R3 recalée (lissé, et brut), l'homographie R3 → R1, l'alpha."""
    r1 = P.rgb(P.card(cid, 1)).astype(np.float32)
    r3 = P.rgb(P.card(cid, 3))
    h = P.homography(r3, r1.astype(np.uint8))
    base = np.asarray(Image.open(P.BASE / f'{cid}(3).png').convert('RGB').resize(P.CARD, Image.LANCZOS))
    w = cv2.warpPerspective(base, h, P.CARD, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    raw = np.abs(r1 - w).sum(-1)
    alpha = np.asarray(Image.open(P.card(cid, 1)).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3] > 127
    return r1, cv2.GaussianBlur(raw, (0, 0), 1.2), raw, h, alpha


def bands(o):
    """Largeur du cadre de chaque côté : tant que l'écart reste plein sur le milieu du côté."""
    def width(prof):
        i = 0
        while i < 80 and prof[i] > .9:
            i += 1
        return i
    return (width(o[300:600, :].mean(0)), width(o[:, 250:450].mean(1)),
            width(o[300:600, ::-1].mean(0)), width(o[::-1, 250:450].mean(1)))


def one_line(m, r1, half=9):
    """Une ligne de caractères : seulement ses rangées (la plus chargée, ± half), et les morceaux qui ont un cœur
    blanc comme les caractères imprimés (pas un bout de l'illustration foncé : une chaussure, le sceau)."""
    rows = m.sum(1).astype(np.float32)
    if rows.max() == 0:
        return m
    c = int(np.argmax(np.convolve(rows, np.ones(2 * half + 1), 'same')))
    m = m & box(0, c - half, W, c + half + 1)
    white = r1.mean(-1) > 225
    k, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    keep = [i for i in range(1, k) if (white & (lab == i)).sum() >= .2 * st[i, 4]]
    return np.isin(lab, keep)


GABARITS = ('contour', 'pv', 'nom', 'marques', 'rarete')


def r1_cards():
    """Toutes les R1 de personnage (tous les boosters) qui ont leur image @2x."""
    import re
    cat = (P.ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    ids = sorted(set(re.findall(r'"(GCG\d\dB-C\d{3})"', cat)))
    return [c for c in ids if P.card(c, 1).exists()]


def straight_frame(f, c=72):
    """Le cadre net : ses quatre côtés droits (le bord intérieur de chaque côté, la médiane le long de sa partie
    droite) ; ses coins (arrondi, encoche, étoile), un seul dessin pour le haut (le coin en haut à droite, en miroir
    à gauche : la goutte cache l'autre) et un pour le bas (la moyenne des deux, en miroir), bord lissé."""
    edge = _edge
    xl = edge(f[250:700, :W // 2])
    xr = W - edge(f[250:700, ::-1][:, :W // 2])
    yt = edge(f[:H // 2, 220:470].T)
    yb = H - edge(f[::-1][:H // 2, 220:470].T)
    out = ~box(xl, yt, xr, yb)
    tr = f[:c, W - c:].astype(np.float32)
    bot = (f[H - c:, W - c:].astype(np.float32) + f[H - c:, :c][:, ::-1]) / 2
    tr = cv2.GaussianBlur(tr, (0, 0), .8) > .5
    bot = cv2.GaussianBlur(bot, (0, 0), .8) > .5
    out[:c, W - c:] = tr
    out[:c, :c] = tr[:, ::-1]
    out[H - c:, W - c:] = bot
    out[H - c:, :c] = bot[:, ::-1]
    return out


def _edge(rows):
    """Premier pixel hors du cadre, depuis le bord, sur chaque rangée ; la médiane."""
    return int(np.median([np.argmin(r) if not r.all() else len(r) for r in rows]))


REF = 'GCG01B-C001'  # Ganyu : son cadre validé à l'œil (bord intérieur du trait à 31 px de chaque bord)
REF_EDGE = 31


def _profiles(r1):
    """Luminance moyenne depuis chaque bord (gauche, droite, haut, bas), le long de la partie droite du côté."""
    lum = r1.astype(np.float32).mean(-1)
    return (lum[250:700, :60].mean(0), lum[250:700, ::-1][:, :60].mean(0),
            lum[:60, 220:470].mean(1), lum[::-1][:60, 220:470].mean(1))


_ref_profiles = None


def frame_offsets(r1):
    """De combien le cadre de cette carte est rentré de chaque côté par rapport à Ganyu (au dixième de pixel) : le
    dehors du trait (le beige, puis le début du trait), imprimé pareil sur toutes les cartes, calé sur celui de
    Ganyu. (Le dedans ne sert pas : une illustration plus sombre que le trait le ferait paraître plus large.) Les
    cartes ne sont pas toutes rognées pareil : jusqu'à ~2 px de plus de chaque côté."""
    global _ref_profiles
    if _ref_profiles is None:
        _ref_profiles = _profiles(P.rgb(P.card(REF, 1)))
    idx = np.arange(14, 30, dtype=np.float32)
    out = []
    for p, q in zip(_ref_profiles, _profiles(r1)):
        errs = [(((np.interp(idx + s, np.arange(len(q)), q) - p[14:30]) ** 2).mean(), s) for s in np.arange(-5, 5.01, .1)]
        out.append(float(min(errs)[1]))
    return out  # gauche, droite, haut, bas


def follow(m, offs, border=0.):
    """Un calque du gabarit (calé sur Ganyu) posé sur cette carte : étiré d'un bord intérieur du cadre à l'autre."""
    ol, orr, ot, ob = offs
    e = REF_EDGE
    sx = (W - 2 * e - ol - orr) / (W - 2 * e)
    sy = (H - 2 * e - ot - ob) / (H - 2 * e)
    a = np.float32([[sx, 0, e + ol - e * sx], [0, sy, e + ot - e * sy]])
    return cv2.warpAffine(m.astype(np.float32), a, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=border)


def ref_frame():
    """Le cadre de Ganyu, validé à l'œil (côtés calés sur le trait, coins tracés sur le trait par hug), gardé dans
    masques/gabarit-r1.cadre.png : le même pour toutes les R1, posé sur chacune par follow (là où l'illustration a
    la couleur du trait, le tracer carte par carte se tromperait)."""
    path = gabarit_path('cadre')
    if not path.exists():
        r1, *_ = compare(REF)
        P.save_l(soft(hug(r1, snap_frame(r1, gabarits()['contour'], (0, 0, 0, 0))), .4), path)
    return P.load_l(path, P.CARD)


def snap_frame(r1, f, offs):
    """Le cadre du gabarit calé sur le trait de la carte : chaque côté droit va jusqu'au bord intérieur du trait de
    cette carte (celui de Ganyu, décalé de frame_offsets) ; les coins suivent, décalés d'autant."""
    b = f > .5
    xl, yt = _edge(b[250:700, :W // 2]), _edge(b[:H // 2, 220:470].T)
    xr, yb = _edge(b[250:700, ::-1][:, :W // 2]), _edge(b[::-1][:H // 2, 220:470].T)
    cl, cr, ct, cb = (int(round(REF_EDGE + o)) for o in offs)
    out = (~box(cl, ct, W - cr, H - cb)).astype(np.float32)
    c = 72
    for (ys, xs, dx, dy) in ((slice(0, c), slice(0, c), cl - xl, ct - yt), (slice(0, c), slice(W - c, W), xr - cr, ct - yt),
                             (slice(H - c, H), slice(0, c), cl - xl, yb - cb), (slice(H - c, H), slice(W - c, W), xr - cr, yb - cb)):
        moved = cv2.warpAffine(f, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        out[ys, xs] = moved[ys, xs]
    return out


def hug(r1, f, c=72, r=4):
    """Les coins du cadre au pixel près : dans une bande de ±r pixels autour du bord du gabarit, chaque pixel est au
    trait s'il est au moins à mi-chemin de l'illustration qui le borde vers le creux du trait tout proche ; l'illustration va jusqu'au trait, d'un seul tenant depuis l'intérieur, le reste est au cadre."""
    img = r1.astype(np.float32)
    lum = img.mean(-1)
    m = f > .5
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inner = cv2.erode((~m).astype(np.uint8), k).astype(bool)
    band = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~cv2.erode(m.astype(np.uint8), k).astype(bool)
    # la couleur du trait : le creux de chaque rangée du côté gauche
    # (le plus sombre des pixels bruns, rouge > vert > bleu : pas un fond sombre bleu ou vert de l'illustration)
    xl = _edge(m[250:700, :W // 2])
    seg = img[250:700, xl - 7:xl + 7]
    brun = (seg[..., 0] > seg[..., 1] + 10) & (seg[..., 1] > seg[..., 2] + 10)
    cols = xl - 7 + np.argmin(np.where(brun, seg.mean(-1), 999), 1)
    line = np.median(img[np.arange(250, 700), cols], 0)
    # la couleur de l'illustration qui borde chaque pixel (moyenne locale de l'intérieur)
    wi = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), 3) + 1e-6
    ill = cv2.GaussianBlur(img * inner[..., None], (0, 0), 3) / wi[..., None]
    # t : où en est chaque pixel entre l'illustration (0) et le trait (1) ; le trait des coins, plus fin, est plus
    # clair que celui des côtés : au trait, au moins à mi-chemin du creux du trait le plus proche
    span = line - ill
    t = ((img - ill) * span).sum(-1) / ((span * span).sum(-1) + 1e-6)
    t = np.where(band, np.clip(t, 0, 1.2), 0).astype(np.float32)
    creux = cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    trait = (creux > .35) & (t >= .5 * creux) & (np.linalg.norm(img - line, axis=-1) < 90)
    free = inner | (band & ~trait)
    n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    keep = np.unique(lab[inner])
    traced = fill_small(~np.isin(lab, keep[keep > 0]), 20)
    # sans crochet ni entaille d'un pixel (pixels mêlés trait/illustration dans le creux des encoches)
    traced = cv2.medianBlur(traced.astype(np.uint8) * 255, 3) > 127
    out = m.copy()
    for ys, xs in ((slice(0, c), slice(0, c)), (slice(0, c), slice(W - c, W)), (slice(H - c, H), slice(0, c)),
                   (slice(H - c, H), slice(W - c, W))):
        out[ys, xs] = traced[ys, xs]
    return out


def refine(m, ok, r=3):
    """Le bord d'un calque du gabarit ajusté sur la carte : dans une bande de ±r pixels autour de son bord, il prend
    exactement ce que la carte pose sur l'illustration (ok), d'un seul tenant avec son cœur ; trous de quelques
    pixels bouchés."""
    m = m > .5
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.erode(m.astype(np.uint8), k).astype(bool)
    band = cv2.dilate(m.astype(np.uint8), k).astype(bool) & ~core
    grown = core | (band & ok)
    n, lab = cv2.connectedComponents(grown.astype(np.uint8))
    keep = np.unique(lab[core])
    return fill_small(np.isin(lab, keep[keep > 0]), 20)


def gabarit_path(k):
    return P.MASQUES / f'gabarit-r1.{k}.png'


def gabarits(force=False):
    """Ce qui est le même sur toutes les R1, au même endroit : le cadre (contour), la goutte des PV, le bandeau du
    nom, les marques (©miHoYo ©SHININGSOUL) et la rareté. Relevé sur la médiane de toutes les R1 de personnage (90,
    tous boosters, ramenées à 688 × 960) : là où presque toutes les cartes ont la même couleur que la médiane, c'est
    le gabarit ; l'illustration, elle, change d'une carte à l'autre.
    - l'illustration : la zone qui change, d'un seul tenant depuis le centre, ses îlots compris (bandeau, marques…) ;
      son bord est le bord intérieur du trait du cadre, au pixel près ;
    - contour : le reste de la carte, sauf la goutte ; sous la goutte, le coin en haut à droite en miroir (le cadre
      est symétrique) ;
    - goutte : en haut à gauche, ce qui diffère du coin d'en face en miroir (sa pointe sur le cadre comprise) ;
    - bandeau, marques, rareté : les îlots du gabarit à leur place.
    Gardés dans tools/.cache/masques/gabarit-r1.<calque>.png (et la médiane, gabarit-r1.mediane.png) ; --gabarits
    les refait."""
    if not force and all(gabarit_path(k).exists() for k in GABARITS):
        return {k: P.load_l(gabarit_path(k), P.CARD) for k in GABARITS}
    ids = r1_cards()
    st = np.stack([np.asarray(Image.open(P.card(c, 1)).convert('RGBA').resize(P.CARD, Image.LANCZOS), np.int16)
                   for c in ids])
    med = np.median(st, 0)
    near = (np.abs(st[..., :3] - med[..., :3]).sum(-1) < 40).mean(0)
    alpha = med[..., 3] > 127
    rgb = med[..., :3]
    Image.fromarray(rgb.astype(np.uint8)).save(P.MASQUES / 'gabarit-r1.mediane.png')
    # stable : presque toutes les cartes y ont la couleur de la médiane ; les fentes d'un pixel (contours des chiffres,
    # décalés d'un pixel d'une carte à l'autre) refermées, sinon l'illustration s'infiltre dans la goutte
    stable = cv2.morphologyEx((near > .5).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
    _, lab = cv2.connectedComponents((~stable & alpha).astype(np.uint8), connectivity=4)
    raw_inner = lab == lab[H // 2, W // 2]
    inner = fill(raw_inner)
    corner = box(0, 0, 180, 180)
    mirror = inner[:, ::-1]
    differs = np.abs(rgb - rgb[:, ::-1]).sum(-1) > 60
    frame = straight_frame(~inner | ~alpha)
    # La goutte, au pixel près : sur chaque carte du booster 1 (qui a son image sans texte), ce qui diffère de
    # l'illustration dans le coin ; gardé là où la plupart des cartes le montrent (une pointe blanche sur un ciel
    # clair ne se voit pas sur une carte, mais sur les autres). Hors du cadre en miroir (le cadre sans la goutte) ;
    # sur le cadre, sa pointe : ce qui y diffère du coin d'en face.
    seen = []
    for c in [c for c in ids if (P.BASE / f'{c}(3).png').exists()]:
        _, _, raw, _, _ = compare(c)
        seen.append(cv2.GaussianBlur(raw, (0, 0), .6) > SEUIL)
    frac = np.mean(seen, 0)
    mframe = frame[:, ::-1]
    wide = cv2.dilate(mframe.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)  # le trait du cadre, pas la goutte
    pv = ((frac > .5) & ~wide | wide & differs & (frac > .5)) & corner
    pv = fill(biggest(cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))))
    pv = cv2.GaussianBlur(pv.astype(np.float32), (0, 0), .7) > .5
    islands = inner & ~raw_inner & stable
    nom = fill(biggest(islands & box(150, 30, 560, 140)))
    nom = cv2.GaussianBlur(cv2.morphologyEx(nom.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
                           .astype(np.float32), (0, 0), .8) > .5
    lum, sat = rgb.mean(-1), rgb.max(-1) - rgb.min(-1)
    ink = islands & ((lum < 120) | (lum > 215)) & (sat < 60)
    marques = one_line(fill(ink & box(40, 890, 330, 935)), rgb)
    rarete = fill(biggest(fill(ink & box(585, 890, 650, 935))))
    out = {'contour': soft(frame, .5), 'pv': soft(pv, .5), 'nom': soft(nom, .5), 'marques': soft(marques, .4),
           'rarete': soft(rarete, .4)}
    for k, m in out.items():
        P.save_l(m, gabarit_path(k))
    print(f'gabarits refaits sur {len(ids)} cartes')
    return out


def outlined(r1, raw, zone, maxh, min_area=3, cores_only=False):
    """Ce qui est imprimé cerné de gris foncé (caractères, icônes), au pixel près : le contour foncé (là où la carte
    diffère de l'illustration, en morceaux pas plus hauts que maxh), et ce qu'il enferme seulement si c'est blanc (le
    cœur d'un trait, l'intérieur d'une icône) ; l'intérieur d'un « o » ou le ciel entre une flèche et sa légende
    restent l'illustration."""
    lum, sat = r1.mean(-1), r1.max(-1) - r1.min(-1)
    white = (lum > 200) & (sat < 50)
    dark = (lum < 135) & (sat < 70) & (raw > SEUIL) & zone
    k, lab, st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    d = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= min_area and st[i, 3] <= maxh])
    closed = cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    k, lab, st, _ = cv2.connectedComponentsWithStats((1 - closed) * zone.astype(np.uint8), connectivity=4)
    y0, y1 = np.where(zone.any(1))[0][[0, -1]]
    x0, x1 = np.where(zone.any(0))[0][[0, -1]]
    cores = np.zeros((H, W), bool)
    for i in range(1, k):
        x, y, bw, bh, a = st[i]
        if x <= x0 or y <= y0 or x + bw > x1 or y + bh > y1:
            continue  # touche le bord de la zone : le dehors
        part = lab == i
        if (white & part).sum() >= .5 * a:
            cores |= part
    return cores if cores_only else d | cores


def icons(r1, raw, zone, frame):
    """Les icônes du coin et leurs légendes : blanches cernées de gris foncé. Leur blanc : l'encre blanche neutre que
    la carte pose sur l'illustration (sur un fond sombre, le contour foncé s'y perd), sans les longs traits d'un pixel
    (le bord d'une forme blanche de l'illustration, recalée à un pixel près), plus le blanc qu'enferme un contour foncé
    (outlined : sur un fond pâle, le blanc ne diffère pas de l'illustration). Morceaux réunis, petits trous bouchés
    (détails foncés dans l'icône), puis leur contour foncé (~2 px). (Les icônes du jeu du Drive,
    icones-jeu/UI_Gcg_Tag_*, ne collent pas au trait près : plus fines, dessinées autrement.)"""
    lum, sat = r1.mean(-1), r1.max(-1) - r1.min(-1)
    wi = ((lum > 170) & (sat < 28) & (raw > SEUIL) & zone & ~frame).astype(np.uint8)
    dt = cv2.distanceTransform(np.pad(wi, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    k, lab, st, _ = cv2.connectedComponentsWithStats(wi)
    mx = np.zeros(k)
    np.maximum.at(mx, lab.ravel(), dt.ravel())
    wi = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= 3 and not (mx[i] < 1.4 and max(st[i, 2], st[i, 3]) >= 20)])
    wi |= outlined(r1, raw, zone, 80, 20, cores_only=True) & ~frame
    ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    g = fill_small(cv2.morphologyEx(wi.astype(np.uint8), cv2.MORPH_CLOSE, ell(5)).astype(bool), 150)
    k, lab, st, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8))
    g = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= 15])
    return cv2.dilate(g.astype(np.uint8), ell(5)).astype(bool) & ~frame


def layers(cid):
    r1, d, raw, h, alpha = compare(cid)
    o = d > SEUIL
    left, top, right, bottom = bands(o)
    g = gabarits()  # cadre, goutte, bandeau, marques et rareté : les mêmes sur toutes les R1

    # Icônes du coin : chaque dessin et sa légende, jusqu'à leur contour foncé.
    offs = frame_offsets(r1)  # le cadre de cette carte par rapport à celui de Ganyu
    g['rarete'] = follow(g['rarete'], offs)  # la rareté suit le cadre, comme la goutte et le bandeau
    cadre_doux = follow(ref_frame(), offs, 1.)  # le cadre de Ganyu posé sur cette carte
    cadre = cadre_doux > .5
    icones = icons(r1, raw, box(W - right - 95, top + 4, W - right, 250), cadre)

    # Rectangle du texte (le voile blanc) : ses bords gauche, droit et bas sont ceux de Ganyu (40, 647, 890), posés
    # d'après le cadre de cette carte ; son haut change avec la longueur du texte : le bord du voile, la rangée où la
    # carte s'éclaircit d'un coup sur toute la largeur (pas l'écart à l'illustration : sur une illustration pâle, le
    # voile en diffère à peine), 3 px au-dessus comme sur Ganyu (le liseré et l'ombre du bord compris).
    ol, orr, ot, ob = offs
    sx, sy = (W - 2 * REF_EDGE - ol - orr) / (W - 2 * REF_EDGE), (H - 2 * REF_EDGE - ot - ob) / (H - 2 * REF_EDGE)
    fx = lambda x: int(round(REF_EDGE + ol + (x - REF_EDGE) * sx))
    fy = lambda y: int(round(REF_EDGE + ot + (y - REF_EDGE) * sy))
    lum = r1.mean(-1)[:, 60:630]
    step = [((lum[y + 1:y + 4].mean(0) - lum[y - 3:y].mean(0)) > 6).mean() for y in range(520, 860)]
    y0, y1, x0, x1 = 520 + int(np.argmax(step)) - 3, fy(890), fx(40), fx(647)
    rect = np.zeros((H, W), np.uint8)
    rad = 10
    cv2.rectangle(rect, (x0 + rad, y0), (x1 - rad, y1), 1, -1)
    cv2.rectangle(rect, (x0, y0 + rad), (x1, y1 - rad), 1, -1)
    for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad), (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
        cv2.circle(rect, (cx, cy), rad, 1, -1, cv2.LINE_AA)
    # Ligne du bas : les marques et le numéro, caractère par caractère sur la carte ; la rareté, du gabarit.
    rarete = cv2.dilate((g['rarete'] > .3).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    # seulement là où elles sont imprimées sur toutes les cartes (marques à gauche, numéro à droite) : pas un trait
    # de l'illustration entre les deux
    ys = (y1 + 3, H - bottom - 2)
    zones = box(50, ys[0], 260, ys[1]) | box(486, ys[0], 604, ys[1])
    ligne = (outlined(r1, raw, box(50, ys[0], 260, ys[1]), 18) | outlined(r1, raw, box(486, ys[0], 604, ys[1]), 18)) & ~rarete
    # ces caractères sont gris foncé cernés de blanc : leur liseré blanc (~2 px) en fait partie (pas d'effet dessus)
    # seulement les morceaux tout entiers dans la hauteur de la ligne (pas une traînée ni un bord de chaussure)
    rows = ligne.sum(1).astype(np.float32)
    c = int(np.argmax(np.convolve(rows, np.ones(13), 'same')))
    k, lab, st, _ = cv2.connectedComponentsWithStats(ligne.astype(np.uint8))
    ligne = np.isin(lab, [i for i in range(1, k) if st[i, 1] >= c - 9 and st[i, 1] + st[i, 3] <= c + 10])
    halo = cv2.dilate(ligne.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
    ligne = halo & zones & ~rarete
    # caractères pleins : leurs trous bouchés (un trait du contour interrompu laissait des trous dans les lettres)
    ligne = fill(cv2.morphologyEx(ligne.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))))
    k, lab, st, _ = cv2.connectedComponentsWithStats(ligne.astype(np.uint8))
    ligne = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= 10])  # pas une miette
    texte = np.maximum.reduce([rect.astype(np.float32), soft(ligne, .35), g['rarete']])

    # Cadre : celui de Ganyu, posé sur le trait de cette carte (ref_frame, follow).
    # la goutte : le gabarit tel quel (relevé au pixel près sur toutes les cartes du booster 1)
    pv = follow(g['pv'], offs) > .5

    m3 = P.load_l(P.MASQUES / f'{cid}(3).perso.png', P.CARD)
    perso = cv2.warpPerspective(m3, h, P.CARD)

    a = alpha.astype(np.float32)
    out = {
        'fond': a,  # toute la carte : les autres calques se posent dessus et y cachent l'effet
        'perso': perso * a,
        'texte': texte * a,
        'contour': np.maximum(cadre_doux, 1 - a),
        'pv': soft(pv, .5) * a,
        'nom': follow(g['nom'], offs) * a,
        'icones': soft(icones, .6) * a,
    }
    return out, r1.astype(np.uint8)


def holo(ls):
    """Où va le holo : le fond, là où rien n'est posé dessus."""
    m = ls['fond'].copy()
    for k in CALQUES[1:]:
        m *= 1 - ls[k]
    return m


def has_layers(cid):
    return all(out_path(cid, k).exists() for k in CALQUES)


def load(cid):
    return {k: P.load_l(out_path(cid, k), P.CARD) for k in CALQUES}


COULEURS = {'fond': (80, 200, 255), 'perso': (255, 80, 200), 'texte': (255, 214, 10), 'contour': (255, 170, 0),
            'pv': (255, 60, 60), 'nom': (120, 255, 120), 'icones': (170, 120, 255)}


def planche(cid, ls, r1):
    tiles = [r1]
    for k in CALQUES:
        t = r1.astype(np.float32) * .45 + np.array(COULEURS[k]) * ls[k][..., None] * .55
        tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    t = r1.astype(np.float32) * .45 + np.array((255, 255, 0)) * holo(ls)[..., None] * .55
    tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    tiles = [cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)], 0)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    ids = args or [c for c in P.personnages() if (P.MASQUES / f'{c}(3).perso.png').exists() and P.card(c, 1).exists()]
    gabarits('--gabarits' in sys.argv)
    for cid in ids:
        ls, r1 = layers(cid)
        for k, m in ls.items():
            P.save_l(m, out_path(cid, k))
        if '--planche' in sys.argv:
            import tempfile
            f = Path(tempfile.gettempdir()) / f'{cid}(1).calques.jpg'
            Image.fromarray(planche(cid, ls, r1)).save(f, quality=88)
            print(f)
        print(cid)


if __name__ == '__main__':
    main()
