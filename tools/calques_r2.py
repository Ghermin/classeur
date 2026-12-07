"""Calques des R2 : les mêmes que ceux des R1 (tools/calques_r1.py), sauf le contour, à la taille des @2x (688 × 960).

    python tools/calques_r2.py [<numéro>…]          # sans numéro : toutes les R2 dont la R1 a ses calques
    python tools/calques_r2.py --planche <numéro>…  # planche de contrôle dans le dossier temporaire
    python tools/calques_r2.py --doux               # en douceur (on joue à côté) : priorité basse, 2 processus

La R2 est la même impression que la R1, sauf le cadre : l'illustration va jusqu'au bord, cernée d'un fin liseré doré
(demandé le 2026-12-07). Les calques, de bas en haut (le personnage et la goutte passent par-dessus le liseré) :
- fond : toute la carte ; il reçoit le grain, en plein là où rien n'est posé dessus, à 10 % ailleurs (GRAIN_DESSOUS :
  comme vu au travers des calques posés dessus) ; .m.webp en est le résultat aplati ;
- contour : pas de cadre plein, seulement le liseré et les 4 pictos des coins (img/cadre-2.webp, le même pour toutes
  les R2 ; les légendes ont le leur, aux coins en crochets : masques/gabarit-r2.legende.contour.png) ;
- perso : le masque de la R3 s'il a été édité (tools/detourage.py), recalé ; sinon le détourage de la R2
  (tools/.cache/personnages/<carte>(2).png, fait par tools/masques.py : l'illustration déborde du cadre des R1), uni
  pour les personnages à celui de la R3 sur la carte aux textes bouchés, recalé (personnages/textes-bouches/ : la
  même illustration ; il reprend ce qui passe sous et derrière le rectangle du texte, les jambes de Ganyu) ;
- texte, pv, nom, icones : ceux de la R1, recalés sur la R2 (homographie sur l'illustration commune).
Sorties tools/.cache/masques/<carte>(2).<calque>.png (0 à 1), lues par tools/masques.py.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import calques_r1 as C1
import personnage as P

CALQUES = ('fond', 'contour', 'perso', 'texte', 'pv', 'nom', 'icones')
DE_LA_R1 = ('texte', 'pv', 'nom', 'icones')
GRAIN_DESSOUS = .1  # part du grain qui se voit au travers des calques posés sur le fond
CADRE = P.IMG / 'cadre-2.webp'
W, H = P.CARD


def out_path(cid, k):
    return P.MASQUES / f'{cid}(2).{k}.png'


def cartes():
    """Les R2 dont la R1 a ses calques, et leur disposition."""
    return {c: d for c, d in C1.cartes().items() if P.card(c, 2).exists() and C1.has_layers(c)}


_cadres = {}


def _net(m):
    """Le trait seul, sans le halo de points pâles : seuillé, élargi d'un pixel, bord adouci."""
    m = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), .7)


def cadre(dispo):
    """Le liseré et les 4 pictos des coins : img/cadre-2.webp (étoiles) ; les légendes ont le leur (crochets dorés),
    relevé une fois sur leurs R2 (gabarit-r2.legende.contour.png) : l'or (rouge − bleu) de la médiane, gardé là où il
    est aussi à ses trois symétriques (le cadre est symétrique, l'illustration non), près du bord."""
    key = 'legende' if dispo == 'legende' else 'carte'
    if key not in _cadres:
        if key == 'carte':
            a = np.asarray(Image.open(CADRE).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3]
            _cadres[key] = _net(a > 60)
        else:
            f = P.MASQUES / 'gabarit-r2.legende.contour.png'
            if not f.exists():
                ids = [c for c, d in cartes().items() if d == 'legende']
                g = np.median(np.stack([(lambda r: r[..., 0] - r[..., 2])(P.rgb(P.card(c, 2)).astype(np.float32))
                                        for c in ids]), 0)
                s = np.minimum.reduce([g, g[:, ::-1], g[::-1], g[::-1, ::-1]])
                yy, xx = np.mgrid[:H, :W]
                bord = np.minimum.reduce([xx, yy, W - 1 - xx, H - 1 - yy]) < 70
                P.save_l(_net((s > 40) & bord), f)
            _cadres[key] = P.load_l(f, P.CARD)
    return _cadres[key]


R3_AUTO = P.CACHE / 'personnages' / 'textes-bouches'  # détourages des R3 sur la carte aux textes bouchés (masques.seg_34)


def perso(cid, r2):
    if C1.edited_r3(cid):
        h = P.homography(P.rgb(P.card(cid, 3)), r2)
        return cv2.warpPerspective(P.load_l(P.MASQUES / f'{cid}(3).perso.png', P.CARD), h, P.CARD)
    m = P.load_l(P.CACHE / 'personnages' / f'{cid}(2).png', P.CARD)
    auto3 = R3_AUTO / f'{cid}(3).png'
    if auto3.exists() and P.card(cid, 3).exists():
        # la même illustration, détourée sans le texte : le personnage sous et derrière le rectangle du texte (jambes)
        h = P.homography(P.rgb(P.card(cid, 3)), r2)
        if not np.allclose(h, np.eye(3)):  # (l'identité : recalage raté, trop peu de points communs)
            m = np.maximum(m, cv2.warpPerspective(P.load_l(auto3, P.CARD), h, P.CARD))
    return m


def layers(cid, dispo):
    r1, r2 = P.rgb(P.card(cid, 1)), P.rgb(P.card(cid, 2))
    a = (np.asarray(Image.open(P.card(cid, 2)).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3] > 127).astype(np.float32)
    h = P.homography(r1, r2)
    l1 = C1.load(cid)
    warp = lambda m: cv2.warpPerspective(m, h, P.CARD)
    out = {
        'fond': a,
        'contour': cadre(dispo) * a,  # seulement le liseré et les 4 pictos des coins
        'perso': perso(cid, r2) * a,
    }
    out.update({k: warp(l1[k]) * a for k in DE_LA_R1})
    return out, r2


def holo(ls):
    """Où va le grain : en plein sur le fond là où rien n'est posé dessus, à GRAIN_DESSOUS ailleurs."""
    libre = ls['fond'].copy()
    for k in CALQUES[1:]:
        libre *= 1 - ls[k]
    return ls['fond'] * (GRAIN_DESSOUS + (1 - GRAIN_DESSOUS) * libre)


def has_layers(cid):
    return all(out_path(cid, k).exists() for k in CALQUES)


def load(cid):
    return {k: P.load_l(out_path(cid, k), P.CARD) for k in CALQUES}


def planche(ls, r2):
    tiles = [r2]
    for k in CALQUES:
        t = r2.astype(np.float32) * .45 + np.array(C1.COULEURS[k]) * ls[k][..., None] * .55
        tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    t = r2.astype(np.float32) * .45 + np.array((255, 255, 0)) * holo(ls)[..., None] * .55
    tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    tiles = [cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)], 0)


def one(args):
    cid, dispo, sheet = args
    ls, r2 = layers(cid, dispo)
    for k, m in ls.items():
        P.save_l(m, out_path(cid, k))
    if sheet:
        import tempfile
        f = Path(tempfile.gettempdir()) / f'{cid}(2).calques.jpg'
        Image.fromarray(planche(ls, r2)).save(f, quality=88)
        return str(f)
    return cid


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    doux = '--doux' in sys.argv
    if doux:
        import masques
        masques.gentle()
    cs = cartes()
    ids = args or sorted(cs)
    sheet = '--planche' in sys.argv
    jobs = [(c, cs[c], sheet) for c in ids]
    if len(jobs) > 4:
        from multiprocessing import Pool
        cv2.setNumThreads(1)
        with Pool(2 if doux else None) as pool:
            for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
                if i % 100 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)}', flush=True)
    else:
        for j in jobs:
            print(one(j))


if __name__ == '__main__':
    main()
