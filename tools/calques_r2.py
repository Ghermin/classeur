"""Calques des R2 : les mêmes que ceux des R1 (tools/calques_r1.py), sauf le contour, à la taille des @2x (688 × 960).

    python tools/calques_r2.py [<numéro>…]          # sans numéro : toutes les R2 dont la R1 a ses calques
    python tools/calques_r2.py --planche <numéro>…  # planche de contrôle dans le dossier temporaire
    python tools/calques_r2.py --doux               # en douceur (on joue à côté) : priorité basse, 2 processus
    python tools/calques_r2.py --couleurs           # seulement js/couleurs.js (refait aussi à la fin de chaque passage)

La R2 est la même impression que la R1, sauf le cadre : l'illustration va jusqu'au bord, cernée d'un fin liseré doré
(demandé le 2026-12-07). Les calques, de bas en haut (le personnage, le texte et la goutte passent par-dessus le
liseré et le cachent là où ils le couvrent) :
- fond : toute la carte ; il reçoit le grain (nuage de points) là où rien n'est posé dessus, et pas sous les calques
  (demandé le 2026-12-07) ; le liseré visible le reçoit aussi ; .m.webp en est le résultat aplati ;
- contour : pas de cadre plein, seulement le liseré et les 4 étoiles des coins, entières (masques/gabarit-r2.contour.png,
  le même pour toutes les R2 : relevé sur la médiane de leurs R2 ; les légendes ont le leur, aux coins en crochets :
  masques/gabarit-r2.legende.contour.png) ; sa partie visible (lisere) est publiée à part, .c.webp, pour le reflet
  du liseré ;
- perso : le personnage commun aux R1, R2 et R3 (calques_r1.commun, demandé le 2026-12-07 : gardé dans le repère de
  la R3, personnages/commun/), recalé sur la R2 ;
- texte, pv, nom, icones : ceux de la R1, recalés sur la R2 (homographie sur l'illustration commune).
Sorties tools/.cache/masques/<carte>(2).<calque>.png (0 à 1), lues par tools/masques.py.
"""
import colorsys
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import calques_r1 as C1
import personnage as P

CALQUES = ('fond', 'contour', 'perso', 'texte', 'pv', 'nom', 'icones')
DE_LA_R1 = ('texte', 'pv', 'nom', 'icones')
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


def gabarit_contour():
    """Le liseré et les 4 étoiles des coins, relevés une fois sur les R2 (sauf les légendes) : sur chaque carte, là où
    elle a la couleur du liseré (lue sur ses côtés droits, à 28 px du bord ; cartes où il se confond avec le fond
    écartées) ; la part des cartes qui l'ont, symétrisée (médiane des 4 symétriques : le numéro et les marques, en bas à
    gauche, ne salissent plus l'étoile). Les étoiles entières, pas seulement leurs pointes (img/cadre-2.webp, la moyenne
    des contours, ne gardait que leur bord ; demandé le 2026-12-07). Seuls le liseré et les étoiles sont gardés."""
    acc, n = np.zeros((H, W), np.float32), 0
    for c, d in cartes().items():
        if d == 'legende':
            continue
        im = P.rgb(P.card(c, 2)).astype(np.float32)
        col = np.median(np.concatenate([im[300:600, 28:31], im[300:600, W - 31:W - 28]]).reshape(-1, 3), 0)
        bg = np.median(im[300:600, 40:50].reshape(-1, 3), 0)
        ecart = np.linalg.norm(col - bg)
        if ecart < 25:
            continue
        acc += np.linalg.norm(im - col, axis=2) < ecart / 2
        n += 1
    acc /= n
    s = np.median(np.stack([acc, acc[:, ::-1], acc[::-1], acc[::-1, ::-1]]), 0)
    m = np.clip((s - .35) / .3, 0, 1)
    k, lab, st, _ = cv2.connectedComponentsWithStats((m > .5).astype(np.uint8))
    garde = np.isin(lab, [i for i in range(1, k) if st[i][4] > 100])
    m *= cv2.dilate(garde.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return cv2.GaussianBlur(m, (0, 0), .5)


def cadre(dispo):
    """Le liseré et les 4 étoiles des coins (gabarit_contour) ; les légendes ont le leur (crochets dorés),
    relevé une fois sur leurs R2 (gabarit-r2.legende.contour.png) : l'or (rouge − bleu) de la médiane, gardé là où il
    est aussi à ses trois symétriques (le cadre est symétrique, l'illustration non), près du bord."""
    key = 'legende' if dispo == 'legende' else 'carte'
    if key not in _cadres:
        if key == 'carte':
            f = P.MASQUES / 'gabarit-r2.contour.png'
            if not f.exists():
                P.save_l(gabarit_contour(), f)
            _cadres[key] = P.load_l(f, P.CARD)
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


def layers(cid, dispo):
    r1, r2 = P.rgb(P.card(cid, 1)), P.rgb(P.card(cid, 2))
    a = (np.asarray(Image.open(P.card(cid, 2)).convert('RGBA').resize(P.CARD, Image.BILINEAR))[..., 3] > 127).astype(np.float32)
    h = P.homography(r1, r2)
    l1 = C1.load(cid)
    warp = lambda m: cv2.warpPerspective(m, h, P.CARD)
    out = {
        'fond': a,
        'contour': cadre(dispo) * a,  # seulement le liseré et les 4 étoiles des coins
        'perso': C1.perso(cid, dispo, 2) * a,  # le personnage commun (calques_r1.commun), recalé
    }
    out.update({k: warp(l1[k]) * a for k in DE_LA_R1})
    return out, r2


def lisere(ls):
    """Le liseré visible : le contour, moins ce qui est posé dessus (personnage, texte, goutte, nom, icônes)."""
    m = ls['contour'].copy()
    for k in CALQUES[CALQUES.index('contour') + 1:]:
        m *= 1 - ls[k]
    return m


def holo(ls):
    """Où va le grain : sur le fond là où rien n'est posé dessus, et sur le liseré visible ; pas sous les calques."""
    libre = ls['fond'].copy()
    for k in CALQUES[1:]:
        libre *= 1 - ls[k]
    return np.maximum(libre, lisere(ls))


EXTRAS = {'c': lisere}  # publiés en plus par tools/masques.py : <carte>(2).c.webp


def couleurs(cid, n=3):
    """Les couleurs dominantes de la carte, pour le reflet du liseré (demandé le 2026-12-07) : k-moyennes (Lab) sur
    l'illustration (fond et personnage, sans texte, goutte, nom, icônes ni liseré), les plus présentes et les plus vives
    d'abord, sans deux teintes trop proches, les gris écartés s'il y a assez de couleurs ; à la clarté du liseré imprimé
    (lue sur ses côtés droits), un peu plus et un peu moins : il ressort sur le fond autant que sur la vraie carte (aux
    couleurs de la carte, sans plus, il se perdait sur un fond pâle comme celui de Ganyu). Et les mêmes teintes, vives
    et à mi-clarté, pour les points du grain (demandé le 2026-12-07 : l'arc-en-ciel mettait du rose sur Ganyu) ; un
    gris reste un gris clair. Rend (liseré, points, [clarté du fond])."""
    ls = load(cid)
    w = ls['fond'] * (1 - np.maximum.reduce([ls[k] for k in ('contour', 'texte', 'pv', 'nom', 'icones')]))
    full = P.rgb(P.card(cid, 2))
    trait = np.median(np.concatenate([full[300:600, 28:31], full[300:600, W - 31:W - 28]]).reshape(-1, 3), 0) / 255
    clair = colorsys.rgb_to_hls(*trait)[1]
    im = cv2.resize(full, (172, 240), interpolation=cv2.INTER_AREA)
    px = im[cv2.resize(w, (172, 240), interpolation=cv2.INTER_AREA) > .9]
    lab = cv2.cvtColor(px[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    cv2.setRNGSeed(1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5)
    _, lb, cen = cv2.kmeans(lab, 6, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    part = np.bincount(lb.ravel(), minlength=6) / len(lb)
    vif = np.hypot(cen[:, 1] - 128, cen[:, 2] - 128)
    hls = [colorsys.rgb_to_hls(*(cv2.cvtColor(c[None, None].astype(np.uint8), cv2.COLOR_LAB2RGB)[0, 0] / 255)) for c in cen]
    choix = []
    for i in np.argsort(-part * (.35 + vif / 40)):
        h, l, sat = hls[i]
        if any(min(abs(h - h2), 1 - abs(h - h2)) < .04 and abs(l - l2) < .2 for h2, l2, _ in choix):
            continue
        choix.append((h, l, sat))
    colores = [c for c in choix if c[2] > .15]
    choix = (colores + [c for c in choix if c[2] <= .15])[:n] if len(colores) < n else colores[:n]
    hexa = lambda h, l, s: '#%02x%02x%02x' % tuple(round(v * 255) for v in colorsys.hls_to_rgb(h, l, s))
    # le liseré : sa propre couleur, celle qui est imprimée (demandé le 2026-12-08 : aux couleurs de l'illustration, il
    # paraissait argenté), plus une nuance plus claire et une plus profonde pour le reflet ; lue sur ses côtés droits,
    # sinon (illustration par-dessus) la médiane de ce qui s'en voit
    vu = full[lisere(ls) > .7]
    if len(vu) > 50 and np.linalg.norm(trait * 255 - np.median(vu, 0)) > 70:
        trait = np.median(vu, 0) / 255
    h0, l0, s0 = colorsys.rgb_to_hls(*trait)
    lis = [hexa(h0, l0, s0), hexa(h0, min(l0 + .2, .9), min(s0 * 1.15, 1)), hexa(h0, max(l0 - .12, .1), min(s0 * 1.2, 1))]
    points = [hexa(h, .58, max(sat, .75)) if sat > .15 else hexa(h, .82, sat) for h, _, sat in choix]
    # la clarté du fond libre (0 sombre, 1 clair) : les points sont moins forts sur un fond sombre, plus sur un clair
    lum = float((im[cv2.resize(w, (172, 240), interpolation=cv2.INTER_AREA) > .9] @ [.2126, .7152, .0722]).mean() / 255)
    return lis, points, [f'{lum:.2f}']


def write_couleurs():
    """js/couleurs.js : pour chaque R2 qui a ses calques, la couleur de son liseré (--c1 à --c3), les couleurs
    dominantes de la carte pour les points du grain (--p1 à --p3) et la clarté de son fond (--lum)."""
    cs = {c: ';'.join(','.join(x) for x in couleurs(c)) for c in sorted(cartes()) if has_layers(c)}
    (P.ROOT / 'js' / 'couleurs.js').write_text('\n'.join((
        '// Généré par tools/calques_r2.py : pour chaque R2 (numéro : « liseré ; points ; clarté »), la couleur de son',
        '// liseré et deux nuances, trois couleurs de la carte pour les points du grain, la clarté de son fond (0 à 1).',
        "'use strict';", '',
        f'const COULEURS_R2 = new Map(Object.entries({json.dumps(cs)}));', '')), encoding='utf-8')
    return len(cs)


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


save = C1.save  # (écriture avec nouvelles tentatives, Errno 22 sous Windows)


def one(args):
    cid, dispo, sheet = args
    ls, r2 = layers(cid, dispo)
    for k, m in ls.items():
        save(m, out_path(cid, k))
    if sheet:
        import tempfile
        f = Path(tempfile.gettempdir()) / f'{cid}(2).calques.jpg'
        Image.fromarray(planche(ls, r2)).save(f, quality=88)
        return str(f)
    return cid


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--couleurs' in sys.argv:
        return print(write_couleurs(), 'R2 dans js/couleurs.js')
    doux = '--doux' in sys.argv
    if doux:
        import masques
        masques.gentle()
    cs = cartes()
    ids = args or sorted(cs)
    C1.precalcul_birefnet([(c, 2) for c in ids if C1.birefnet_r2_requis(c, cs[c])])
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
    print(write_couleurs(), 'R2 dans js/couleurs.js')


if __name__ == '__main__':
    main()
