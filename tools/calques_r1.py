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
La goutte et le bandeau sont les mêmes sur toutes les R1 : un gabarit commun (gabarits()). Icônes, rareté et marques :
seulement les caractères, jusqu'à leur contour foncé.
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


def detect_shapes(cid):
    """La goutte des PV et le bandeau du nom vus sur une carte (des cheveux ou un bout d'illustration peuvent s'y
    coller : le gabarit commun les écarte)."""
    r1, d, _, _, alpha = compare(cid)
    o = d > SEUIL
    left, top, right, bottom = bands(o)
    band = ~box(left, top, W - right, H - bottom)
    beige = np.median(r1[band & alpha & box(0, 300, W, 600)], 0)
    off_beige = np.abs(r1 - beige).sum(-1) > 60
    # goutte : en haut à gauche, ce que la R1 a posé, sauf le beige du cadre (ouverture : l'ombre du cadre s'en détache)
    pv = biggest(cv2.morphologyEx((o & box(0, 0, 175, 175) & ~(band & ~off_beige)).astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))))
    pv = fill(cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    nom = biggest(o & box(150, top + 4, 560, 140))
    nom = fill(cv2.morphologyEx(nom.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    return {'pv': pv, 'nom': nom}


def gabarit_path(k):
    return P.MASQUES / f'gabarit-r1.{k}.png'


def gabarits(force=False):
    """La goutte des PV et le bandeau du nom sont les mêmes sur toutes les R1, au même endroit : leur forme est la
    médiane de ce qu'on voit sur toutes les R1 du booster 1 (les cheveux qui passent devant n'y restent pas), bord
    lissé. Gardés dans tools/.cache/masques/gabarit-r1.<pv|nom>.png ; --gabarits les refait."""
    if not force and all(gabarit_path(k).exists() for k in ('pv', 'nom')):
        return {k: P.load_l(gabarit_path(k), P.CARD) for k in ('pv', 'nom')}
    ids = [c for c in P.personnages() if P.card(c, 1).exists() and (P.BASE / f'{c}(3).png').exists()]
    seen = [detect_shapes(c) for c in ids]
    out = {}
    for k in ('pv', 'nom'):
        med = np.median(np.stack([s[k] for s in seen]).astype(np.float32), 0)
        med = cv2.GaussianBlur(med, (0, 0), 2) > .5  # bord lissé (les marches de la médiane)
        out[k] = soft(fill(biggest(med)), .7)
        P.save_l(out[k], gabarit_path(k))
    print(f'gabarits refaits sur {len(ids)} cartes')
    return out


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


def glyphs(r1, raw, zone, min_area=6):
    """Les caractères et icônes imprimés (blancs cernés de gris foncé) : leurs pixels foncés ou blancs là où la R1
    diffère de l'illustration, refermés et bouchés, sans les élargir ; un ensemble par caractère."""
    lum = r1.mean(-1)
    sat = r1.max(-1) - r1.min(-1)
    ink = ((lum < 110) | (lum > 225)) & (sat < 60) & (raw > SEUIL) & zone
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(ink)
    ink = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= min_area])
    return fill(ink) & zone


def layers(cid):
    r1, d, raw, h, alpha = compare(cid)
    o = d > SEUIL
    left, top, right, bottom = bands(o)
    g = gabarits()
    pv, nom = g['pv'], g['nom']

    # Icônes du coin : chaque icône et sa légende, jusqu'à leur contour foncé.
    icones = glyphs(r1, raw, box(W - right - 95, top + 4, W - right, 250), 25)

    # Rectangle du texte : la grande tache du bas (le voile blanc), ramenée à un rectangle aux coins arrondis.
    low = o & box(left, 520, W - right, H - bottom)
    low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    blob = biggest(low)
    rows, cols = blob.mean(1), blob.mean(0)
    ys = np.where(rows > .5 * rows.max())[0]
    xs = np.where(cols > .5 * cols.max())[0]
    y0, y1, x0, x1 = ys[0], ys[-1], xs[0], xs[-1]
    rect = np.zeros((H, W), np.uint8)
    rad = 10
    cv2.rectangle(rect, (x0 + rad, y0), (x1 - rad, y1), 1, -1)
    cv2.rectangle(rect, (x0, y0 + rad), (x1, y1 - rad), 1, -1)
    for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad), (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
        cv2.circle(rect, (cx, cy), rad, 1, -1, cv2.LINE_AA)
    # Ligne du bas (marques, numéro, rareté) : seulement les caractères, pas de rectangle autour.
    lignes = one_line(glyphs(r1, raw, box(left + 4, y1 + 3, W - right - 4, H - bottom - 2)), r1)
    texte = rect.astype(bool) | lignes

    # Cadre : ce qui touche le bord de la carte une fois retirés goutte, bandeau, icônes, texte et rareté (les
    # ornements des coins y restent, la rareté et les icônes non).
    pose = (pv > .5) | (nom > .5) | icones | texte
    pose = cv2.dilate(pose.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    k, lab = cv2.connectedComponents((o & ~pose).astype(np.uint8))
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    contour = np.isin(lab, edge[edge > 0])
    # seulement le cadre : près de sa bande (ou dans un coin) et de ses couleurs, beige ou brun (pas une chaussure
    # de l'illustration qui touche le bord)
    band = ~box(left, top, W - right, H - bottom)
    near = cv2.dilate(band.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    near |= box(0, 0, 70, 70) | box(W - 70, 0, W, 70) | box(0, H - 70, 70, H) | box(W - 70, H - 70, W, H)
    beige = np.median(r1[band & alpha & box(0, 300, W, 600)], 0)
    rr, gg, bb = r1[..., 0], r1[..., 1], r1[..., 2]
    framecol = (np.abs(r1 - beige).sum(-1) < 90) | ((rr >= gg) & (gg >= bb) & (rr - bb > 30) & (r1.mean(-1) < 200))
    contour = (contour & near & framecol) | band | ~alpha
    contour = fill_small(cv2.morphologyEx(contour.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))

    m3 = P.load_l(P.MASQUES / f'{cid}(3).perso.png', P.CARD)
    perso = cv2.warpPerspective(m3, h, P.CARD)

    a = alpha.astype(np.float32)
    out = {
        'fond': a,  # toute la carte : les autres calques se posent dessus et y cachent l'effet
        'perso': perso * a,
        'texte': soft(texte, .6) * a,
        'contour': soft(contour, .6) * a,
        'pv': pv * a,
        'nom': nom * a,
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


COULEURS = {'fond': (80, 200, 255), 'perso': (255, 80, 200), 'texte': (255, 255, 255), 'contour': (255, 170, 0),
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
