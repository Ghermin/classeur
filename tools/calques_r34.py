"""Calques des R3 et des R4 (demandé le 2026-12-07 : texte, PV, nom et icônes comme sur les R1 / R2), à la taille des
@2x (688 × 960). Utilisé par tools/calques_r3.py et tools/calques_r4.py (un module par rareté, pour tools/masques.py).

    python tools/calques_r3.py [<numéro>…] [--planche] [--doux]   # sans numéro : toutes les R3 dont la R2 a ses calques
    python tools/calques_r4.py [<numéro>…] [--planche] [--doux]

Les R3 et R4 sont imprimées comme les R2 (goutte, bandeau, icônes, texte, ligne du bas au même endroit), sans liseré
ni voile blanc sous le texte : il est posé sur l'illustration. La R4 a sa propre illustration. Les calques, de bas en
haut (pas de contour) :
- fond : toute la carte ; il reçoit le holo, que les calques posés dessus cachent là où ils sont (.m.webp) ;
- perso : R3, le personnage commun aux R1, R2 et R3 (calques_r1.commun) ; R4, son détourage aux textes bouchés
  (personnages/textes-bouches/, tools/masques.py) ou son masque édité (tools/.cache/masques/<carte>(4).perso.png) ;
- texte : les lignes de texte elles-mêmes (le détecteur de tools/masques.py), là où la R2 a son rectangle du texte,
  pas tout le rectangle (l'illustration se voit entre les lignes) ; et la ligne du bas (marques, numéro, rareté) de la
  R2 ;
- pv, nom, icones : ceux de la R2, recalés sur la carte (homographie sur toute la carte : ce qui est imprimé pareil,
  cadre, goutte, bandeau, l'emporte, même quand l'illustration change) ; nom : plus le bandeau des R3 / R4, plus large,
  aux bouts en losange (bandeau : relevé sur les R3, masques/gabarit-formes.png).
Sorties tools/.cache/masques/<carte>(<rareté>).<calque>.png (0 à 1), lues par tools/masques.py.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import calques_r1 as C1
import calques_r2 as C2
import personnage as P

CALQUES = ('fond', 'perso', 'texte', 'pv', 'nom', 'icones')
DE_LA_R2 = ('pv', 'nom', 'icones')
W, H = P.CARD


def api(g):
    """Les fonctions lues par tools/masques.py, pour la rareté g (3 ou 4)."""
    out_path = lambda cid, k: P.MASQUES / f'{cid}({g}).{k}.png'
    has_layers = lambda cid: all(out_path(cid, k).exists() for k in CALQUES)
    load = lambda cid: {k: P.load_l(out_path(cid, k), P.CARD) for k in CALQUES}
    return dict(CALQUES=CALQUES, out_path=out_path, has_layers=has_layers, load=load, holo=holo,
                cartes=lambda: cartes(g), main=lambda: main(g))


def cartes(g):
    """Les cartes qui ont la rareté g et dont la R2 a ses calques, et leur disposition."""
    return {c: d for c, d in C2.cartes().items() if P.card(c, g).exists() and C2.has_layers(c)}


def holo(ls):
    """Où va le holo : le fond, là où rien n'est posé dessus."""
    m = ls['fond'].copy()
    for k in CALQUES[1:]:
        m *= 1 - ls[k]
    return m


def perso(cid, dispo, g):
    if g == 3:
        return C1.perso(cid, dispo, 3)
    edite = P.MASQUES / f'{cid}(4).perso.png'
    if edite.exists():
        return P.load_l(edite, P.CARD)
    auto = C1.R3_AUTO / f'{cid}(4).png'
    m = P.load_l(auto, P.CARD) if auto.exists() else np.zeros((H, W), np.float32)
    return m if not C1.voile(m) else np.zeros_like(m)


def texte(img, rect, bas):
    """Les lignes de texte de la carte (détecteur), seulement dans le rectangle du texte de la R2 recalé, élargies de
    2 px ; plus la ligne du bas de la R2 (sous BAS)."""
    import masques as M
    lignes = (M.text_lines(img) > .25).astype(np.uint8)
    zone = cv2.dilate((rect > .3).astype(np.uint8), C1.ell(15))
    m = cv2.dilate(lignes * zone, np.ones((5, 5), np.uint8)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), .7)
    y = int(H * M.BAS)
    m[y:] = np.maximum(m[y:], bas[y:])
    return np.clip(m, 0, 1)


_bandeau = None


def bandeau():
    """Le bandeau du nom des R3 / R4 : plus large que celui des R1 / R2, avec une pointe en losange à chaque bout
    (vu le 2026-12-07) ; relevé sur 227 R3 dans masques/gabarit-formes.png (sa grande forme, à droite de la goutte),
    le même sur les personnages, les actions et les légendes, en R3 comme en R4 ; élargi d'un pixel, bord adouci."""
    global _bandeau
    if _bandeau is None:
        import masques as M
        acc = (P.load_l(M.FORMES, P.CARD) > .5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(acc)
        i = max(range(1, n), key=lambda j: st[j][cv2.CC_STAT_WIDTH])
        m = cv2.dilate((lab == i).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        _bandeau = cv2.GaussianBlur(m, (0, 0), .7)
    return _bandeau


def layers(cid, dispo, g):
    img = Image.open(P.card(cid, g)).convert('RGBA').resize(P.CARD, Image.BILINEAR)
    a = (np.asarray(img)[..., 3] > 127).astype(np.float32)
    r2, rg = P.rgb(P.card(cid, 2)), np.asarray(img.convert('RGB'))
    h = P.homography(r2, rg)  # sur toute la carte : ce qui est imprimé pareil l'emporte
    s = np.sqrt(abs(np.linalg.det(h[:2, :2])))
    if not (.95 < s < 1.05 and np.abs(h[:2, 2]).max() < 20):
        h = np.eye(3)
    l2 = C2.load(cid)
    warp = lambda m: cv2.warpPerspective(m, h, P.CARD)
    out = {
        'fond': a,
        'perso': perso(cid, dispo, g) * a,
        'texte': texte(img.convert('RGB'), warp(l2['texte']), warp(l2['texte'])) * a,
    }
    out.update({k: warp(l2[k]) * a for k in DE_LA_R2})
    out['nom'] = np.maximum(out['nom'], bandeau() * a)  # (le bandeau des R3 / R4 dépasse celui de la R2)
    return out, rg


def planche(ls, img):
    tiles = [img]
    for k in CALQUES:
        t = img.astype(np.float32) * .45 + np.array(C1.COULEURS[k]) * ls[k][..., None] * .55
        tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    t = img.astype(np.float32) * .45 + np.array((255, 255, 0)) * holo(ls)[..., None] * .55
    tiles.append(np.clip(t, 0, 255).astype(np.uint8))
    tiles += [np.zeros_like(img)]
    tiles = [cv2.resize(t, (W // 2, H // 2), interpolation=cv2.INTER_AREA) for t in tiles]
    return np.concatenate([np.concatenate(tiles[i:i + 3], 1) for i in (0, 3, 6)], 0)


def one(args):
    cid, dispo, g, sheet = args
    ls, img = layers(cid, dispo, g)
    out = api(g)['out_path']
    for k, m in ls.items():
        C2.save(m, out(cid, k))
    if sheet:
        import tempfile
        f = Path(tempfile.gettempdir()) / f'{cid}({g}).calques.jpg'
        Image.fromarray(planche(ls, img)).save(f, quality=88)
        return str(f)
    return cid


def main(g):
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    doux = '--doux' in sys.argv
    if doux:
        import masques
        masques.gentle()
    cs = cartes(g)
    ids = args or sorted(cs)
    sheet = '--planche' in sys.argv
    jobs = [(c, cs[c], g, sheet) for c in ids]
    if len(jobs) > 4:
        from multiprocessing import Pool
        cv2.setNumThreads(1)
        with Pool(2 if doux else 6) as pool:  # (le détecteur de texte prend de la mémoire dans chaque processus)
            for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
                if i % 50 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)}', flush=True)
    else:
        for j in jobs:
            print(one(j))
