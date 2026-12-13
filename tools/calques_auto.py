"""Calques relevés d'office, en premier jet, pour les R3 et R4 de personnage qui n'ont pas de calques dessinés
(demandé le 2026-12-11 : « passe un peu sur tous les personnages R3 et R4 et essaye de faire correctement des layers
calques, base-toi sur ceux que j'ai faits à la main […] et tu peux déjà leur appliquer des textures et effets shiny là
où tu penses que ça collerait bien, toujours en te basant sur la carte pour les couleurs et effets cohérents »).

    python tools/calques_auto.py [<carte>|<carte>(<r>)…] [--planche <dossier>] [--procs N]

Pour chaque carte, écrit dans tools/.cache/masques/dessin/ (le dossier des calques de l'outil des masques,
tools/detourage.py) un fichier <carte>(<r>).json marqué « brouillon » et un PNG par calque, du dessous au dessus :

  « Decor back (<élément>) »  c2   ce qui ressort en clair du fond, hors du personnage et du texte : les effets de
                                   l'élément (glace, éclairs, flammes, eau, vent, cristaux, feuilles), les étincelles
  « Personnage »              perso le détourage automatique de la carte (isnetis + BiRefNet, tools/personnage.auto)
  « Sans texture (peau) »     c5   la peau, de la couleur relevée sur le visage
  « Sans texture (cheveux) »  c6   les cheveux, de la couleur relevée autour du visage

et les réglages du holo de la carte dans tools/amazing_auto.json (lu par tools/amazing_faces.py : visage, sourcils,
cheveux, texture du décor et gravure du fond : celle du scan quand on l'a gardée, sinon d'après l'élément de la carte).

Le visage : sur la R3, la tête est repérée par l'avatar du personnage (img/avatars/, un recadrage de l'illustration des
R1 à R3), le visage est la peau au milieu ; sur la R4, une autre illustration, c'est le morceau de peau de la même
couleur, entouré de la couleur des cheveux, qui ressemble le plus à un visage. `tools/calques_auto.corrections.json`
(à la main) corrige ce qui est mal trouvé : {"<carte>(<r>)": {"visage": [x0, y0, x1, y1] | null, "plein": true, "peau": [L, a, b]}}
(« plein » : le visage est le rectangle donné, en ovale, quand une lame le coupe en deux).

Un fichier sans la marque « brouillon » (enregistré dans l'outil des masques : il la retire) n'est jamais réécrit.
"""
import argparse
import io
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
MASQUES = ROOT / 'tools' / '.cache' / 'masques'
DESSIN = MASQUES / 'dessin'
REGLAGES = ROOT / 'tools' / 'amazing_auto.json'
CORRECTIONS = ROOT / 'tools' / 'calques_auto.corrections.json'
W, H = 1376, 1920

# les R3 du booster 1 dont le scan montre le labyrinthe de petits morceaux (redessiné au propre, mosaique_nette)
MOSAIQUES = {'GCG01B-C006(3)', 'GCG01B-C013(3)', 'GCG01B-C015(3)'}

# le style du décor et le motif de la gravure du fond, par élément
ELEMENTS = {
    'cryo': dict(nom='glace', style='glace', glyphe='flocon'),
    'electro': dict(nom='foudre', style='foudre', glyphe='eclair', courant=True),
    'hydro': dict(nom='eau', style='eau', glyphe='goutte', courant=True),
    'pyro': dict(nom='flammes', style='feu', glyphe='flamme', courant=True),
    'anemo': dict(nom='vent', style='vent', glyphe='tourbillon', courant=True),
    'geo': dict(nom='cristaux', style='cristal', glyphe='cristal'),
    'dendro': dict(nom='feuilles', style='feuille', glyphe='feuille'),
}


def catalogue():
    s = (ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    return {c: (n, e) for c, n, e in re.findall(r'\["(GCG[^"]*-C\d+)","([^"]*)","[^"]*","personnage","[^"]*","([^"]*)","\d+"\]', s)}


def image(cid, r):
    f = cv2.imdecode(np.fromfile(str(ROOT / 'img' / cid.split('-C')[0] / f'{cid}({r})@2x.webp'), np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)


def calque(stem, nom):
    p = MASQUES / f'{stem}.{nom}.png'
    if not p.exists():
        return np.zeros((H, W), np.float32)
    m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def lab_de(f, flou=1.5):
    return cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), flou), cv2.COLOR_BGR2LAB).astype(np.float32)


def ecart(lab, c, poids_l=.2):
    """L'écart de couleur à c (Lab d'OpenCV), la clarté comptant peu : une ombre reste de la même couleur."""
    d = lab - np.float32(c)
    return np.sqrt((d[..., 0] * poids_l) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)


def composantes(m, garde):
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return np.isin(lbl, [i for i in range(1, n) if garde(st[i])]).astype(np.uint8)


def plein(m):
    z = np.pad(m.astype(np.uint8), 1)
    cv2.floodFill(z, None, (0, 0), 2)
    return (z[1:-1, 1:-1] != 2).astype(np.uint8)


def rond(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


# ------------------------------------------------------------------ la tête, le visage, la peau, les cheveux

def tete_r3(cid, nom):
    """La boîte de l'avatar du personnage sur sa R3 (repère 1376 × 1920) et le score de la correspondance."""
    av = np.asarray(Image.open(ROOT / 'img' / 'avatars' / (re.sub(r'^-|-$', '', re.sub(r'[^a-z0-9]+', '-', nom.lower())) + '.webp')).convert('RGBA'))
    g = cv2.cvtColor(cv2.resize(image(cid, 3), (W // 2, H // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mieux = (-1.0, None)
    for s in np.arange(.6, 2.6, .05):
        n = int(round(96 * s))
        a = cv2.resize(av, (n, n), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        t = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        yy, xx = np.mgrid[0:n, 0:n]
        m = ((np.hypot(xx - n / 2 + .5, yy - n / 2 + .5) < n * .44) & (a[..., 3] > 200)).astype(np.float32)
        if m.sum() < 50:
            continue
        res = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED, mask=m)
        res[~np.isfinite(res)] = -1
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > mieux[0]:
            mieux = (float(mx), (loc[0] * 2, loc[1] * 2, (loc[0] + n) * 2, (loc[1] + n) * 2))
    return mieux[1], mieux[0]


def kmoyennes(pts, k, graine=0):
    cv2.setRNGSeed(graine)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, .5)
    _, lbl, centres = cv2.kmeans(pts.astype(np.float32), k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return lbl.ravel(), centres


def chaud(lab, pale=False):
    """Ce qui peut être de la peau : clair ou moyen, chaud, pas trop coloré (pale : aussi une peau presque blanche)."""
    L, a, b = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    if pale:
        return (L > 200) & (a > -1) & (a < 14) & (b > 1) & (b < 22)
    return (L > 105) & (a > 1) & (a < 30) & (b > 3) & (b < 40) & (b > .25 * a)


def ton_peau(lab, perso, boite):
    """Le ton de la peau du visage dans la boîte de la tête : parmi les tons chauds du milieu de la boîte, celui qui
    est à la fois nombreux et au centre (les cheveux blonds ou roux sont autour). None s'il n'y a pas de visage."""
    x0, y0, x1, y1 = boite
    s = x1 - x0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + .08 * s
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.hypot(xx - cx, yy - cy)
    cand = (dist < .40 * s) & (perso > 0) & chaud(lab)
    if cand.sum() < .012 * s * s:
        cand = (dist < .40 * s) & (perso > 0) & chaud(lab, True)
    if cand.sum() < .012 * s * s:
        return None
    pts, d = lab[cand], dist[cand]
    lbl, centres = kmoyennes(pts, 3)
    score = [(lbl == k).sum() * np.exp(-(d[lbl == k].mean() / (.2 * s)) ** 2) * (1 + (centres[k][0] > 170)) if (lbl == k).any() else 0 for k in range(3)]
    k = int(np.argmax(score))
    if (lbl == k).sum() < .008 * s * s:
        return None
    return [float(v) for v in centres[k]]


def visage_dans(lab, perso, peau, centre, rayon):
    """Le visage : la peau autour de `centre` (à moins de `rayon`), son plus grand morceau et ceux qui le touchent
    presque ; l'enveloppe convexe prend les yeux, les sourcils et la bouche. Rend le masque (uint8) ou None."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    m = ((ecart(lab, peau) < 9) & (perso > 0) & (np.hypot(xx - centre[0], yy - centre[1]) < rayon)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2 or st[1:, 4].max() < 1500:
        return None
    # le visage lui-même : le plus grand morceau une fois les mèches détachées (des cheveux blonds, de la couleur de la
    # peau, lui tiennent par endroits) ; puis les morceaux pris dans son enveloppe (la joue, de l'autre côté d'un œil)
    gros = cv2.morphologyEx(m, cv2.MORPH_OPEN, rond(8))
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(gros, 8)
    if n2 < 2:
        return None
    coeur = cv2.dilate((lbl2 == 1 + int(np.argmax(st2[1:, 4]))).astype(np.uint8), rond(8)) & m
    v = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(v, cv2.convexHull(cv2.findNonZero(coeur)), 1)
    pres = cv2.dilate(v, rond(14))
    garde = [i for i in range(1, n) if st[i, 4] >= 150 and pres[lbl == i].mean() > .6]
    tout = coeur | np.isin(lbl, garde).astype(np.uint8)
    v = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(v, cv2.convexHull(cv2.findNonZero(tout & pres)), 1)
    return cv2.dilate(v, rond(5)) & (perso > 0).astype(np.uint8)


def zones_de(stem):
    """Les zones fines de l'outil des masques (tools/zones.py : les aires fermées par les traits du dessin), ou None."""
    p = ROOT / 'tools' / '.cache' / 'zones' / f'{stem}.png'
    if not p.exists():
        return None
    zi = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    z = zi[..., 2].astype(np.int32) + 256 * zi[..., 1].astype(np.int32)
    return z if z.shape == (H, W) else cv2.resize(z.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)


def par_zones(zones, masque, dans, seuil):
    """`masque` arrondi aux zones du dessin : les zones (dans `dans`) qu'il couvre à plus de `seuil` ; sans zones,
    `masque` tel quel."""
    if zones is None:
        return ((masque > 0) & (dans > 0)).astype(np.uint8)
    n = int(zones.max()) + 1
    tot = np.bincount(zones[dans > 0], minlength=n).astype(np.float32)
    oui = np.bincount(zones[(dans > 0) & (masque > 0)], minlength=n)
    ok = (tot >= 40) & (oui / np.maximum(tot, 1) >= seuil)
    return (ok[zones] & (dans > 0)).astype(np.uint8)


def tons_cheveux(lab, perso, visage, centre, taille):
    """Les tons des cheveux : la couleur la plus présente du personnage juste autour du haut du visage (la frange,
    les mèches des côtés ; un chapeau est plus haut), et ses voisines (ombre, reflet)."""
    yy = np.mgrid[0:H, 0:W][0]
    z = (cv2.dilate(visage, rond(int(taille * .22))) > 0) & (cv2.dilate(visage, rond(4)) == 0) & (perso > 0) & (yy < centre[1] + .1 * taille)
    if z.sum() < 800:
        return []
    lbl, centres = kmoyennes(lab[z], 3, 1)
    parts = np.bincount(lbl, minlength=3) / len(lbl)
    k0 = int(np.argmax(parts))
    return [[float(v) for v in centres[k0]]] + [[float(v) for v in centres[k]] for k in range(3) if k != k0 and parts[k] > .15 and np.hypot(*(centres[k][1:] - centres[k0][1:])) < 14]


def visage_r4(lab, perso, peau, cheveux):
    """Sur la R4 (une autre illustration) : le morceau de peau, de la couleur relevée sur la R3, qui ressemble le plus
    à un visage : compact, avec des yeux dedans, entouré de la couleur des cheveux, plutôt en haut de la carte."""
    m = ((ecart(lab, peau) < 9) & (perso > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    ch = np.zeros((H, W), bool)
    for c in cheveux:
        ch |= ecart(lab, c, .35) < 13
    mieux = (0, None)
    for i in range(1, n):
        if not 5000 <= st[i][4] <= 130000:
            continue
        x0, y0, w, h = st[i][:4]
        if not .5 <= w / h <= 2.0 or y0 + h / 2 > 1350:
            continue
        c = lbl == i
        coque = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(coque, cv2.convexHull(cv2.findNonZero(c.astype(np.uint8))), 1)
        aire = int(coque.sum())
        solid = st[i][4] / aire
        if solid < .5:
            continue
        t = int(np.sqrt(aire) * .45)
        tour = (cv2.dilate(coque, rond(t)) > 0) & (coque == 0) & (perso > 0)
        autour = ch[tour].mean() if tour.sum() > 200 else 0
        # (au-dessus du visage surtout : la frange)
        haut = tour.copy()
        haut[int(y0 + h * .45):] = False
        dessus = ch[haut].mean() if haut.sum() > 100 else 0
        yeux = 1 - solid
        score = (autour + 1.5 * dessus) * (1 if .04 < yeux < .45 else .5) * min(1, st[i][4] / 15000) * (1.3 - (y0 + h / 2) / H)
        if score > mieux[0]:
            mieux = (score, (x0 + w / 2, y0 + h / 2, max(w, h)))
    return mieux[1], mieux[0]


def peau_et_cheveux(lab, perso, peau, cheveux, visage, centre, taille, zones):
    """La peau du personnage (hors du visage) et ses cheveux, arrondis aux zones du dessin : la peau, les zones de la
    couleur relevée sur le visage ; les cheveux, celles de la couleur relevée autour de lui qui tiennent à la tête, pas
    trop loin d'elle (moins loin encore s'ils sont blancs ou gris : un vêtement blanc leur ressemble). Des cheveux de
    la couleur de la peau (blonds) : ce qui est « peau » autour de la tête, au-dessus du menton, est des cheveux."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dans = ((perso > 0) & (cv2.dilate(visage, rond(4)) == 0)).astype(np.uint8)
    p = par_zones(zones, ecart(lab, peau) < 8, dans, .65)
    p = cv2.morphologyEx(p, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    ch = np.zeros((H, W), np.uint8)
    if cheveux:
        m = np.zeros((H, W), bool)
        for c in cheveux:
            m |= ecart(lab, c, .3) < 11
        ch = par_zones(zones, m, dans, .55)
        neutre = np.hypot(cheveux[0][1] - 128, cheveux[0][2] - 128) < 9
        tete = np.hypot(xx - centre[0], yy - (centre[1] - .2 * taille))
        ys = np.nonzero(visage)[0]
        if ecart(np.float32(cheveux[0])[None, None], peau)[0, 0] < 10:
            blond = p & (tete < 1.3 * taille) & (yy < ys.max() - .15 * taille)
            ch, p = ch | blond, p & (1 - blond)
        ch &= (tete < (1.9 if neutre else 3.0) * taille).astype(np.uint8) & (1 - p)
        ch = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, rond(3))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(ch, 8)
        pres = tete < 1.1 * taille
        ch = np.isin(lbl, [i for i in range(1, n) if st[i][4] >= 400 and pres[lbl == i].any()]).astype(np.uint8)
    p = composantes(p & (1 - ch), lambda st: st[4] >= 700)
    return p, ch


# ------------------------------------------------------------------ le décor : ce qui ressort en clair du fond

def decor_clair(f, lab, perso, imprime):
    """Le décor relevé d'office : ce qui est nettement plus clair que le fond autour de lui, hors du personnage et de
    ce qui est imprimé par-dessus (texte, nom, PV, icônes), avec un bord net (pas la brume ni un dégradé)."""
    libre = ((cv2.dilate(perso, rond(4)) == 0) & (imprime == 0)).astype(np.float32)
    libre[:10], libre[-10:], libre[:, :10], libre[:, -10:] = 0, 0, 0, 0
    L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)

    def autour(v, poids, s):
        return cv2.GaussianBlur(v * poids, (0, 0), s) / (cv2.GaussianBlur(poids, (0, 0), s) + 1e-4)
    # le fond autour : la clarté moyenne de ce qui est libre, puis sans ce qui en ressort (deux passes)
    fond = autour(L, libre, 45)
    calme = libre * (np.abs(L - fond) < 14)
    fond = np.where(cv2.GaussianBlur(calme, (0, 0), 45) > .05, autour(L, calme, 45), fond)
    fond_c = autour(chroma, np.maximum(calme, 1e-3 * libre), 45)
    d = L - fond
    # clair sur le fond ; ou presque blanc sur un fond déjà clair ; ou d'une couleur bien plus vive que le fond et pas
    # plus sombre (une flamme orange sur un ciel orangé terne)
    m = (d > 24) | ((d > 11) & (L > 228)) | ((chroma - fond_c > 26) & (d > 4))
    m = (m & (libre > 0)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, rond(2))
    # un bord net : le long de son bord, la carte change d'un coup
    gx, gy = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    pente = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    bord = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    total = float(libre.sum())
    garde = []
    for i in range(1, n):
        if st[i][4] < 90 or st[i][4] > .2 * total:
            continue
        c = (lbl == i) & bord
        if pente[c].mean() > 55:
            garde.append(i)
    return np.isin(lbl, garde).astype(np.uint8)


# ------------------------------------------------------------------ une carte

def releve(cid, r, cat, memo, corr):
    """Les calques et les réglages d'une carte. memo : ce que la R3 du personnage a appris (peau, cheveux)."""
    stem = f'{cid}({r})'
    nom, element = cat[cid]
    f = image(cid, r)
    lab = lab_de(f)
    perso = (cv2.imdecode(np.fromfile(str(MASQUES / f'{stem}.auto.png'), np.uint8), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
    perso = cv2.resize(perso, (W, H), interpolation=cv2.INTER_NEAREST)
    texte = calque(stem, 'texte')
    bloc = cv2.morphologyEx((texte > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((81, 81), np.uint8))
    autres = np.maximum.reduce([calque(stem, k) for k in ('pv', 'nom', 'icones')])
    imprime = (cv2.dilate(bloc, np.ones((25, 25), np.uint8)) | cv2.dilate((np.maximum(autres, texte) > .2).astype(np.uint8), np.ones((13, 13), np.uint8)))
    # le personnage : sans les miettes, les petits trous bouchés
    perso = composantes(cv2.morphologyEx(perso, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), lambda st: st[4] >= 3000)
    perso = perso | composantes(plein(perso) & (1 - perso), lambda st: st[4] < 400)
    # sous le texte, le détourage automatique suit par endroits les lignes de texte : son bord y est arrondi
    sous = cv2.dilate(bloc, np.ones((31, 31), np.uint8))
    lisse = cv2.morphologyEx(cv2.morphologyEx(perso, cv2.MORPH_CLOSE, rond(14)), cv2.MORPH_OPEN, rond(11))
    perso = np.where(sous > 0, lisse, perso).astype(np.uint8)
    c = corr.get(stem, {})
    info = dict(carte=cid, r=r, nom=nom, element=element)
    visage = np.zeros((H, W), np.uint8)
    peau_m, cheveux_m = visage.copy(), visage.copy()
    tete = None
    if 'visage' in c:
        if c['visage']:
            x0, y0, x1, y1 = c['visage']
            tete = ((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * .65)
            info['tete'] = 'à la main'
    elif r == 3:
        boite, score = tete_r3(cid, nom)
        info['avatar'] = round(score, 3)
        if score > .6:
            s = boite[2] - boite[0]
            tete = ((boite[0] + boite[2]) / 2, (boite[1] + boite[3]) / 2 + .08 * s, .40 * s)
            memo['boite'] = boite
    peau = c.get('peau') or memo.get('peau')
    if c.get('visage') and 'peau' not in c and not (c.get('plein') and peau):
        x0, y0, x1, y1 = c['visage']
        dx, dy = int((x1 - x0) * .3), int((y1 - y0) * .3)
        milieu = lab[y0 + dy:y1 - dy, x0 + dx:x1 - dx].reshape(-1, 3)
        clair = milieu[milieu[:, 0] > np.percentile(milieu[:, 0], 35)]   # (pas les yeux, la bouche, les traits)
        peau = [float(v) for v in np.median(clair, 0)]
        if r == 3:
            memo['peau'] = peau
    if tete is not None and r == 3 and 'peau' not in c and not c.get('visage'):
        boite = memo.get('boite') or (tete[0] - tete[2] / .8, tete[1] - tete[2] / .8, tete[0] + tete[2] / .8, tete[1] + tete[2] / .8)
        peau = ton_peau(lab, perso, [int(v) for v in boite])
        memo['peau'] = peau
    if tete is None and r == 4 and peau and 'visage' not in c:
        trouve, score = visage_r4(lab, perso, peau, memo.get('cheveux', []))
        info['score_r4'] = round(float(score), 3)
        if trouve:
            tete = (trouve[0], trouve[1], trouve[2] * .95)
    if tete is not None and peau:
        v = visage_dans(lab, perso, peau, tete[:2], tete[2])
        if c.get('plein') and c.get('visage'):
            # (quelque chose coupe le visage en deux, une lame : le rectangle donné à la main, en ovale, tel quel)
            x0, y0, x1, y1 = c['visage']
            v = np.zeros((H, W), np.uint8)
            cv2.ellipse(v, ((x0 + x1) // 2, (y0 + y1) // 2), ((x1 - x0) // 2, (y1 - y0) // 2), 0, 0, 360, 1, -1)
            v &= perso
        if v is not None:
            visage = v
            ys, xs = np.nonzero(v)
            centre, taille = (float(xs.mean()), float(ys.mean())), float(max(np.ptp(xs), np.ptp(ys)))
            cheveux = tons_cheveux(lab, perso, v, centre, taille) or memo.get('cheveux', [])
            if r == 3:
                memo['cheveux'] = cheveux
            peau_m, cheveux_m = peau_et_cheveux(lab, perso, peau, cheveux, v, centre, taille, zones_de(stem))
            info.update(peau=[round(x, 1) for x in peau], cheveux=[[round(x, 1) for x in t] for t in cheveux])
    decor = decor_clair(f, lab, perso, imprime)
    return dict(stem=stem, f=f, perso=perso, visage=visage, peau=peau_m, cheveux=cheveux_m, decor=decor, info=info, imprime=imprime)


def reglages(d):
    """Les réglages du holo (VISAGES de tools/amazing_faces.py) d'une carte relevée."""
    e = ELEMENTS[d['info']['element']]
    v = dict(r=d['info']['r'], passepoil=False, peau_traits=True, contour_hors_bloc=True, texture=dict(style=e['style'], calques=['c2']),
             petits=dict(aire=6000, rond=.45, boules=700, force=.6))
    # le fond gravé : la gravure relevée sur le scan de la carte quand on l'a gardée (le labyrinthe des R3 du booster 1
    # redessiné au propre), sinon une gravure d'après le décor, au motif de l'élément
    if (MASQUES / f"{d['stem']}.scan.gravure.png").exists():
        v['gravure_scan'] = True
        if d['stem'] in MOSAIQUES:
            v['mosaique'] = True
    else:
        v['gravure'] = dict(style=e['style'])
    if e.get('courant'):
        v['courant'] = True
    if d['visage'].any():
        ys, xs = np.nonzero(d['visage'])
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        h = y1 - y0
        coque = cv2.convexHull(cv2.findNonZero(d['visage']))
        v['visage'] = [x0, y0, x1, y1]
        v['visage_poly'] = [[int(p[0][0]), int(p[0][1])] for p in cv2.approxPolyDP(coque, 3, True)]
        v['sourcils'] = [x0 + 6, y0 + int(.12 * h), x1 - 6, y0 + int(.36 * h)]
        t = int(max(x1 - x0, h) * .75)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        v['cheveux'] = [max(0, cx - t - 40), max(0, cy - t - 80), min(W, cx + t + 40), min(H, cy + t)]
    else:
        v['visage'] = [0, 0, 1, 1]
        v['sourcils'] = [0, 0, 1, 1]
    return v


def ecrit(d, liste=None):
    """Les calques en brouillon dans le dossier de l'outil des masques : un PNG par calque et les tracés de plume.
    liste : les calques d'une carte qui n'est pas un personnage (tools/calques_actions.py), du dessous au dessus."""
    import detourage
    stem = d['stem']
    DESSIN.mkdir(exist_ok=True)
    if liste is None:
        e = ELEMENTS[d['info']['element']]
        liste = [('c2', f"Decor back ({e['nom']})", '#9dff6b', d['decor'], .9), ('perso', 'Personnage', '#4fd8ff', d['perso'], 1.2),
                 ('c5', 'Sans texture (peau)', '#ffd84f', d['peau'], 1.0), ('c6', 'Sans texture (cheveux)', '#d58bff', d['cheveux'], 1.0)]
    calques = []
    for i, nom, couleur, m, err in liste:
        if i != 'perso' and not m.any():
            continue
        b = io.BytesIO()
        Image.fromarray((m > 0).astype(np.uint8) * 255).save(b, 'PNG')
        (DESSIN / f'{stem}.{i}.png').write_bytes(b.getvalue())
        calques.append(dict(id=i, nom=nom, couleur=couleur, vu=True, objs=detourage.courbes(b.getvalue(), err)))
    garde = {k['id'] for k in calques}
    for p in DESSIN.glob(f'{stem.replace("(", "[(]").replace(")", "[)]")}.*.png'):
        if p.name[len(stem) + 1:-4] not in garde:
            p.unlink()
    (DESSIN / f'{stem}.json').write_text(json.dumps(dict(calques=calques, brouillon=True), ensure_ascii=False, separators=(',', ':')), 'utf-8')


def apercu(d):
    """La carte et ses calques relevés, pour le contrôle à l'œil (demi-taille)."""
    im = (d['f'].astype(np.float32) * .55 + 20)

    def teinte(m, bgr, a=.6):
        w = (m > 0)[..., None] * a
        return im * (1 - w) + np.float32(bgr) * w
    im = teinte(d['decor'], (255, 60, 255))
    im = teinte(d['cheveux'], (255, 220, 60), .5)
    im = teinte(d['peau'], (60, 230, 255), .5)
    im = np.clip(im, 0, 255).astype(np.uint8)
    cv2.drawContours(im, cv2.findContours(d['perso'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (255, 255, 255), 2)
    cv2.drawContours(im, cv2.findContours(d['visage'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (40, 40, 255), 4)
    im = cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    cv2.putText(im, d['stem'][3:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    return im


# premiers jets faits à la main par Claude (Ganyu, Keqing, Chongyun R4, Ayaka) : marqués « brouillon » eux aussi, pas refaits ici
# (2026-12-12 : tous les personnages du booster 1, repris au tracé précis, GCG01B-C001 à C018)
A_LA_MAIN = {f'GCG01B-C{n:03d}({r})' for n in range(1, 19) for r in (3, 4)}


def apercu_grille(d):
    """Le haut de la carte au tiers, avec une grille tous les 100 px (repère 1376 × 1920) et le visage trouvé."""
    im = d['f'].copy()
    cv2.drawContours(im, cv2.findContours(d['visage'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (40, 40, 255), 4)
    im = cv2.resize(im[150:1250], None, fx=.4, fy=.4, interpolation=cv2.INTER_AREA)
    for x in range(100, W, 100):
        cv2.line(im, (int(x * .4), 0), (int(x * .4), im.shape[0]), (255, 255, 255) if x % 500 == 0 else (0, 255, 255), 1)
        cv2.putText(im, str(x // 100), (int(x * .4) + 2, 10), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv2.LINE_AA)
    for y in range(200, 1250, 100):
        cv2.line(im, (0, int((y - 150) * .4)), (im.shape[1], int((y - 150) * .4)), (255, 255, 255) if y % 500 == 0 else (0, 255, 255), 1)
        cv2.putText(im, str(y // 100), (2, int((y - 150) * .4) - 2), cv2.FONT_HERSHEY_SIMPLEX, .35, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(im, d['stem'][3:], (30, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, d['stem'][3:], (30, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def apercu_tete(d):
    """La tête, de près : le visage trouvé (rouge), la peau (jaune) et les cheveux (bleu) ; sans visage, le haut de
    la carte."""
    im = d['f'].astype(np.float32)
    for m, bgr in ((d['cheveux'], (255, 200, 40)), (d['peau'], (40, 220, 255))):
        w = (m > 0)[..., None] * .45
        im = im * (1 - w) + np.float32(bgr) * w
    im = np.clip(im, 0, 255).astype(np.uint8)
    cv2.drawContours(im, cv2.findContours(d['visage'], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (40, 40, 255), 3)
    if d['visage'].any():
        ys, xs = np.nonzero(d['visage'])
        t = int(max(np.ptp(xs), np.ptp(ys)) * 1.5) + 40
        cx, cy = int(xs.mean()), int(ys.mean()) - t // 6
    else:
        t, cx, cy = 560, W // 2, 640
    im = cv2.copyMakeBorder(im, t, t, t, t, cv2.BORDER_CONSTANT)[cy:cy + 2 * t, cx:cx + 2 * t]
    im = cv2.resize(im, (210, 210), interpolation=cv2.INTER_AREA)
    cv2.putText(im, d['stem'][3:], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, d['stem'][3:], (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def brouillon(stem):
    if stem in A_LA_MAIN:
        return False
    j = DESSIN / f'{stem}.json'
    if not j.exists():
        return True
    try:
        return bool(json.loads(j.read_text('utf-8')).get('brouillon'))
    except Exception:
        return False


def fais_personnage(cid, raretes, cat, corr, planche):
    """Un personnage : sa R3 d'abord (elle apprend la peau et les cheveux), puis sa R4."""
    memo, sortie = {}, {}
    for r in (3, 4):
        stem = f'{cid}({r})'
        d = releve(cid, r, cat, memo, corr)
        if r not in raretes or not brouillon(stem):
            continue
        ecrit(d)
        sortie[f'{cid}#{r}'] = reglages(d)
        if planche:
            cv2.imencode('.jpg', apercu(d), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(Path(planche) / f'{stem}.jpg'))
            (Path(planche) / 'tetes').mkdir(exist_ok=True)
            (Path(planche) / 'grilles').mkdir(exist_ok=True)
            cv2.imencode('.jpg', apercu_grille(d), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(Path(planche) / 'grilles' / f'{stem}.jpg'))
            cv2.imencode('.jpg', apercu_tete(d), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(Path(planche) / 'tetes' / f'{stem}.jpg'))
        print(stem, json.dumps(d['info'], ensure_ascii=False), flush=True)
    return sortie


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cartes', nargs='*', help='« <carte>(<r>) » ou « <carte> » ; toutes par défaut')
    ap.add_argument('--planche', help="dossier où écrire un aperçu par carte")
    ap.add_argument('--procs', type=int, default=8)
    args = ap.parse_args()
    cat = catalogue()
    corr = json.loads(CORRECTIONS.read_text('utf-8')) if CORRECTIONS.exists() else {}
    voulu = {}
    for a in args.cartes or list(cat):
        m = re.fullmatch(r'(.+?)(?:\((\d)\))?', a)
        voulu.setdefault(m[1], set()).update({int(m[2])} if m[2] else {3, 4})
    if args.planche:
        Path(args.planche).mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ProcessPoolExecutor
    tout = json.loads(REGLAGES.read_text('utf-8')) if REGLAGES.exists() else {}
    with ProcessPoolExecutor(min(args.procs, len(voulu))) as ex:
        for s in ex.map(fais_personnage, voulu, voulu.values(), [cat] * len(voulu), [corr] * len(voulu), [args.planche] * len(voulu)):
            tout.update(s)
    lignes = [f'{json.dumps(k)}:{json.dumps(v, ensure_ascii=False, separators=(",", ":"))}' for k, v in sorted(tout.items())]
    REGLAGES.write_text('{\n' + ',\n'.join(lignes) + '\n}\n', 'utf-8')


if __name__ == '__main__':
    main()
