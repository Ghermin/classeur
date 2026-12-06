"""Calques des R1 des personnages dont l'étape 1 est faite : où va chaque partie de la carte, à la taille des @2x (688 × 960).

    python tools/calques_r1.py [<numéro>…]     # sans numéro : tous les personnages qui ont leur masque de l'étape 1
    python tools/calques_r1.py --planche <numéro>   # planche de contrôle dans le dossier temporaire

Ce que la R1 pose sur l'illustration se voit en la comparant à l'image de base sans texte de sa R3 (même illustration,
au même endroit ; tools/base.py), recalée sur la R1 : partout ailleurs l'écart est presque nul. Cet écart est partagé
par endroits :
- contour : le cadre beige tout autour (sa bande et les ornements des coins) ; pas de holo ;
- pv : la goutte des PV, en haut à gauche (elle déborde sur le cadre) ; pas d'effet ;
- nom : le bandeau du nom (sa forme n'est pas celle des R3 / R4) ; pas d'effet ;
- icones : les icônes du coin en haut à droite (élément, région, arme) ; pas d'effet ;
- texte : le rectangle du texte et la ligne du bas (marques, numéro, rareté) ; pas de holo ;
- perso : le masque du personnage de la R3 (tools/personnage.py) en entier, aussi sous le texte et en bas de la carte ;
- fond : tout l'intérieur du cadre, sous le reste ; c'est lui qui reçoit le holo, là où rien n'est posé dessus.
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


def layers(cid):
    r1 = P.rgb(P.card(cid, 1)).astype(np.float32)
    r3 = P.rgb(P.card(cid, 3))
    h = P.homography(r3, r1.astype(np.uint8))
    base = np.asarray(Image.open(P.BASE / f'{cid}(3).png').convert('RGB').resize(P.CARD, Image.LANCZOS))
    w = cv2.warpPerspective(base, h, P.CARD, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    d = cv2.GaussianBlur(np.abs(r1 - w).sum(-1), (0, 0), 1.2)
    o = d > SEUIL
    alpha = np.asarray(Image.open(P.card(cid, 1)).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3] > 127

    # Cadre : la bande au bord, aussi large que l'écart reste plein sur le milieu de chaque côté.
    def width(prof):
        i = 0
        while i < 80 and prof[i] > .9:
            i += 1
        return i
    left = width(o[300:600, :].mean(0))
    right = width(o[300:600, ::-1].mean(0))
    top = width(o[:, 250:450].mean(1))
    bottom = width(o[::-1, 250:450].mean(1))
    band = ~box(left, top, W - right, H - bottom)
    beige = np.median(r1[band & alpha & box(0, 300, W, 600)], 0)
    off_beige = np.abs(r1 - beige).sum(-1) > 60

    # Goutte des PV : en haut à gauche, ce que la R1 a posé, sauf le beige du cadre ; trous bouchés.
    zone = box(0, 0, 175, 175)
    # (ouverture 9 × 9 : l'ombre du cadre, fine, ne s'y rattache pas)
    pv = biggest(cv2.morphologyEx((o & zone & ~(band & ~off_beige)).astype(np.uint8), cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))))
    pv = fill(cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))

    # Bandeau du nom : en haut au milieu, la plus grande tache, fermée puis bouchée.
    zone = box(150, top + 4, 560, 140)
    nom = biggest(o & zone)
    nom = fill(cv2.morphologyEx(nom.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))

    # Icônes du coin : en haut à droite, hors du cadre, chaque icône bouchée et un peu élargie.
    zone = box(W - right - 95, top + 4, W - right, 250)
    ic = cv2.morphologyEx((o & zone).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(ic)
    ic = np.isin(lab, [i for i in range(1, k) if st[i, 4] >= 25])
    icones = fill(cv2.dilate(ic.astype(np.uint8), np.ones((3, 3), np.uint8)))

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
    # Ligne du bas (marques, numéro, rareté) : les traits nets sous le rectangle, regroupés en mots.
    strip = box(left, y1 + 2, W - right, H - bottom)
    trait = (d > 2.2 * SEUIL) & strip & off_beige
    trait = cv2.morphologyEx(trait.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(trait)
    lignes = np.zeros((H, W), bool)
    for i in range(1, k):
        x, y, bw, bh, a = st[i]
        if a >= 15 and bh <= 30:  # des caractères, pas une tache de l'illustration
            lignes[y:y + bh, x:x + bw] = True
    lignes = cv2.dilate(lignes.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    texte = rect.astype(bool) | lignes

    # Cadre : la bande, et ce qui y touche dans les coins (les ornements), hors de la goutte.
    corners = box(0, 0, 70, 70) | box(W - 70, 0, W, 70) | box(0, H - 70, 70, H) | box(W - 70, H - 70, W, H)
    orn = o & corners & ~cv2.dilate(pv.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    contour = (band | orn) & ~pv

    m3 = P.load_l(P.MASQUES / f'{cid}(3).perso.png', P.CARD)
    perso = cv2.warpPerspective(m3, h, P.CARD)

    a = alpha.astype(np.float32)
    out = {
        'fond': (1 - soft(contour)) * a,
        'perso': perso * a,
        'texte': soft(texte, .8) * a,
        'contour': soft(contour, .8) * a,
        'pv': soft(pv, .8) * a,
        'nom': soft(nom, .8) * a,
        'icones': soft(icones, .8) * a,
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
