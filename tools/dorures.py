"""Dorures des R3 et des R4 (demandé le 2026-12-08 : l'or validé sur Noëlle R4, décliné sur toutes les R3 et R4).

    python tools/dorures.py [<carte>#<rareté>…] [--planche] [--refaire]   # sans carte : toutes les R3 et R4 qui ont leur image

Ce qui brille en or (calque .am-do de la page, css/style.css) :
- R4 : le cadre du nom, les lettres du nom, le chiffre des PV, l'hexagone de la rareté ;
- R3 : les lettres du nom (pas la bordure de la plaque), le chiffre des PV (sur les cartes d'action : le chiffre du
  coût, imprimé pareil au même endroit), l'hexagone de la rareté.

Le bandeau du nom et le chiffre sont imprimés au même endroit sur toutes les cartes (relevé le 2026-12-08 : la moyenne
des 90 R4, des 90 R3 de personnage, des 109 R3 d'action et des 28 R3 promo y est nette au pixel) : leurs zones sont
fixes (PV, LETTRES, à la taille 1376 × 1920), et l'or y est relevé sur la carte elle-même, par sa couleur (un jaune
vif et clair) :
- cadre du nom (R4) : le même sur toutes les R4 ; son gabarit est le vote des 90 R4 (or sur plus de la moitié), hors
  des lettres : l'illustration, jaune sur certaines cartes, ne peut pas s'y mêler ; rendu symétrique, ses traits droits
  et pleins sur toute la longueur (cadre_r4) ; Noëlle R4 le prend aussi (tools/amazing.py) ;
- lettres : l'or de la zone des lettres ; en R3 elles sont sur une plaque crème, sans rien d'autre ; en R4 elles sont
  posées sur l'illustration : seulement sur les lettres de la R3 de la même carte (même nom, même endroit) ;
- chiffre : l'or de la zone du chiffre, en morceaux d'au moins 900 px qui ne touchent pas le bord de la zone (un bout
  d'illustration jaune y entre par le bord), là où les chiffres de sa famille de cartes tombent (gabarits) ; une carte
  sans chiffre (invocations promo) n'en a pas ; un coût posé sur un cristal jaune (résonance Géo : tout y est jaune)
  prend la forme du chiffre d'une autre carte, celle qui tranche le plus sur le cristal ;
- hexagone de la rareté : il suit le numéro de la carte, plus ou moins large : il est cherché sur chaque carte, à
  ± 50 px de sa place moyenne (la forme et l'aspect moyens de l'hexagone des cartes de personnage, gabarits), puis
  doré sans son chiffre, sombre ; une carte sans hexagone (4 promos, pleine illustration) n'a pas de dorure.

Les gabarits (cadre des R4, chiffres, hexagone) sont relevés sur toutes les cartes, une fois (tools/.cache/dorures/,
--refaire pour les reprendre). Noëlle R4 (GCG01B-C014#4) garde son masque, fait par tools/amazing.py d'après ses scans
(un cristal jaune passe derrière son bandeau). Sorties : img/<série>/holo/<carte>(<rareté>).dorure.webp (blanc, l'or
en alpha, 1376 × 1920 ; tout transparent pour une carte sans dorure).
"""
import ctypes
import functools
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'tools' / '.cache' / 'dorures'
W, H = 1376, 1920
PV = (100, 100, 260, 244)       # le chiffre des PV (ou du coût), en haut à gauche (x0, y0, x1, y1)
PLAQUE = (320, 92, 1056, 220)   # le bandeau du nom, cadre compris
LETTRES = (426, 126, 950, 188)  # les lettres du nom, entre les deux étoiles du cadre
SANS_CADRE = (426, 131, 950, 184)  # là, le gabarit du cadre des R4 s'efface
HEXA = (1212, 1792, 1270, 1854)  # l'hexagone de la rareté de Noëlle R4, en bas à droite : sa place moyenne
MARGE = 8                        # autour de l'hexagone, pour le comparer
SANS = {('GCG01B-C014', '4')}   # fait par tools/amazing.py


def doux():
    """Priorité basse (l'utilisateur joue à côté)."""
    if sys.platform == 'win32':
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def chemin(cid, g):
    return ROOT / 'img' / cid.split('-')[0] / f'{cid}({g})@2x.webp'


def cartes():
    """Toutes les R3 et R4 qui ont leur image : (carte, rareté)."""
    out = []
    for f in sorted((ROOT / 'img').glob('GCG*/*@2x.webp')):
        cid, g = f.name[:-len(')@2x.webp')].rsplit('(', 1)
        if g in ('3', '4'):
            out.append((cid, g))
    return out


def famille(cid, g):
    """« 4C », « 3C » (personnages : une goutte et des PV) ou « 3A » (actions et promos : un hexagone et un coût)."""
    return g + ('C' if cid.split('-')[1][0] == 'C' else 'A')


def face(cid, g):
    return cv2.resize(cv2.imread(str(chemin(cid, g))), (W, H), interpolation=cv2.INTER_CUBIC)


def lab(im, flou=.7):
    l = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), flou), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = l[..., 1] - 128, l[..., 2] - 128
    return l[..., 0], np.degrees(np.arctan2(b, a)), np.hypot(a, b), a


def composantes(m, garde):
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return np.isin(lbl, [i for i in range(1, n) if garde(st[i])])


def dans(boite):
    x0, y0, x1, y1 = boite
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def or_(f):
    """L'or imprimé : un jaune vif et clair (la règle du masque validé de Noëlle R4). Rend (or, clarté, chroma, a*)."""
    lum, teinte, chroma, a = lab(f)
    return (teinte > 55) & (teinte < 102) & (chroma > 40) & (lum > 140), lum, chroma, a


def chiffre(jaune, chroma, g):
    """L'or du chiffre dans sa zone (rognée à PV) : en morceaux assez gros, qui ne touchent pas le bord de la zone.
    Rend (le chiffre, tout l'or de la zone en px)."""
    x0, y0, x1, y1 = PV
    b = jaune[y0:y1, x0:x1] & (chroma[y0:y1, x0:x1] > 50) if g == '4' else jaune[y0:y1, x0:x1]
    mini = 900  # (le plus petit chiffre, un « 1 », en fait 1 500 à 1 900 ; un bout d'illustration jaune au bord de l'hexagone du coût, 200 à 300)
    hb, wb = b.shape
    return composantes(b, lambda st: st[4] >= mini and st[0] > 0 and st[1] > 0 and st[0] + st[2] < wb and st[1] + st[3] < hb), int(b.sum())


@functools.lru_cache(maxsize=4)
def encre_nom(cid):
    """Les lettres du nom telles que la R1 (sinon la R2) les imprime : en encre brune, nette, au même endroit que l'or
    des R3 et R4 (bool, ou None si la carte n'a ni R1 ni R2, ou pas d'encre dans la zone des lettres)."""
    x0, y0, x1, y1 = LETTRES
    for g in '12':
        if chemin(cid, g).exists():
            lum = lab(face(cid, g))[0]
            encre = composantes((lum < np.median(lum[y0:y1, x0:x1]) - 30) & dans(LETTRES), lambda st: st[4] >= 12)
            if encre.sum() >= 200:
                return encre
    return None


def lettres_nettes(cid, let, mini):
    """La forme nette des lettres du nom (demandé le 2026-12-11 : « fix tous les nameplates où on n'arrive pas à lire
    les noms, toutes raretés confondues ») : sur l'image des R3 et des R4, l'or des caractères aux traits serrés est un
    pâté (leurs creux sont bouchés sur la plupart des cartes), que le masque doré recouvrait en bloc ; la forme vient
    donc de l'encre de la R1 (encre_nom), recalée sur l'or `let` de la carte à 3 px près. None si la carte n'a pas de
    R1 / R2 ou si moins de `mini` de l'encre tombe sur l'or (mesuré sur 28 cartes : 0,91 à 0,99 en R3, 0,78 à 1 en R4,
    dont l'or est plus fin)."""
    encre = encre_nom(cid)
    if encre is None or not let.any():
        return None
    essais = [(int((np.roll(encre, (dy, dx), (0, 1)) & let).sum()), dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)]
    n, dx, dy = max(essais, key=lambda e: (e[0], -abs(e[1]) - abs(e[2])))
    return np.roll(encre, (dy, dx), (0, 1)) if n / encre.sum() > mini else None


def lettres_r4(cid, jaune):
    """Les lettres du nom d'une R4 (or), et une note s'il y a lieu : la forme nette de la R1 (lettres_nettes ; elle
    écarte aussi l'illustration, jaune sur certaines cartes) ; sinon l'or de la zone des lettres, seulement sur les
    lettres de la R3 (plaque crème : rien que les lettres), recalées à 3 px près : mesuré le 2026-12-08, elles couvrent
    98 à 100 % de l'or des lettres de la R4 (plus fin, cerné de sombre)."""
    let = composantes(jaune & dans(LETTRES), lambda st: st[4] >= 12)
    nettes = lettres_nettes(cid, let, .7)
    if nettes is not None:
        return nettes, ''
    if not chemin(cid, '3').exists():
        return let, 'lettres : or de la zone tel quel (ni R1 ni R3)'
    r3 = lettres_r3(or_(face(cid, '3'))[0])
    essais = [(int((np.roll(r3, (dy, dx), (0, 1)) & let).sum()), dx, dy) for dx in range(-3, 4) for dy in range(-3, 4)]
    _, dx, dy = max(essais, key=lambda e: (e[0], -abs(e[1]) - abs(e[2])))
    pres = cv2.dilate(np.roll(r3, (dy, dx), (0, 1)).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    accord = (let & pres).sum() / max(1, r3.sum())
    if accord > .45:
        return let & pres, 'lettres : or de la R4 sur celles de la R3 (encre de la R1 mal retrouvée)'
    return let, f'lettres de la R3 mal retrouvées ({accord:.2f}) : or de la zone tel quel'


def lettres_r3(jaune, cid=None):
    """Les lettres du nom d'une R3 : leur forme nette, celle de la R1 (lettres_nettes ; relevé le 2026-12-11 sur
    Chongyun : « la nameplate est illisible », « 重 » était un pâté jaune ; étendu le même jour à toutes les cartes) ;
    sinon, ou sans `cid`, l'or de la zone des lettres tel quel."""
    let = composantes(jaune & dans(LETTRES), lambda st: st[4] >= 12)
    nettes = lettres_nettes(cid, let, .75) if cid else None
    return let if nettes is None else nettes


def enveloppe_hexa():
    """L'hexagone de la rareté, plein : l'enveloppe de celui du masque validé de Noëlle R4 (tools/amazing.py), rogné
    à HEXA élargi de MARGE."""
    p = ROOT / 'tools' / '.cache' / 'masques' / 'GCG01B-C014(4).holo.dorure.png'
    src = np.asarray(Image.open(p).convert('L').resize((W, H), Image.BILINEAR)) if p.exists() else \
        np.asarray(Image.open(ROOT / 'img' / 'GCG01B' / 'holo' / 'GCG01B-C014(4).dorure.webp').convert('RGBA'))[..., 3]
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(((src > 127) & dans(HEXA)).astype(np.uint8))), 1)
    x0, y0, x1, y1 = HEXA
    return m[y0 - MARGE:y1 + MARGE, x0 - MARGE:x1 + MARGE] > 0


def gabarits(refaire=False):
    """Relevés une fois sur toutes les cartes : le cadre du nom des R4 (vote de l'or, 0 à 1, bord doux) ; par famille,
    la zone où tombent les chiffres (leur union, élargie) ; les formes des chiffres du coût (R3 d'action) ; l'aspect
    moyen de l'hexagone de la rareté des cartes de personnage, par rareté (il y est au même endroit, à 1 ou 2 px
    près), et sa forme pleine."""
    p = CACHE / 'gabarits.npz'
    if p.exists() and not refaire:
        z = np.load(p)
        return {k: z[k] for k in z.files}
    x0, y0, x1, y1 = PV
    hx0, hy0, hx1, hy1 = HEXA[0] - MARGE, HEXA[1] - MARGE, HEXA[2] + MARGE, HEXA[3] + MARGE
    vote, n4 = np.zeros((H, W), np.float32), 0
    zone = {k: np.zeros((y1 - y0, x1 - x0), bool) for k in ('4C', '3C', '3A')}
    formes = []
    patch = {'3': [np.zeros((hy1 - hy0, hx1 - hx0, 3), np.float32), 0], '4': [np.zeros((hy1 - hy0, hx1 - hx0, 3), np.float32), 0]}
    lot = cartes()
    for i, (cid, g) in enumerate(lot):
        f = face(cid, g)
        jaune, _, chroma, _ = or_(f)
        fam = famille(cid, g)
        if g == '4':
            vote += jaune
            n4 += 1
        c, _ = chiffre(jaune, chroma, g)
        if 1500 <= c.sum() <= 8000:
            zone[fam] |= c
            if fam == '3A' and not any((c & t).sum() / (c | t).sum() > .85 for t in formes):
                formes.append(c)
        if fam != '3A':
            patch[g][0] += f[hy0:hy1, hx0:hx1]
            patch[g][1] += 1
        if (i + 1) % 80 == 0:
            print(f'gabarits : {i + 1} / {len(lot)}')
    cadre = np.clip((vote / n4 * dans(PLAQUE) * ~dans(SANS_CADRE) - .3) / .4, 0, 1)
    out = dict(cadre=cadre.astype(np.float32), formes=np.array(formes), hexa=enveloppe_hexa(),
               patch3=patch['3'][0] / patch['3'][1], patch4=patch['4'][0] / patch['4'][1],
               **{f'zone{k}': cv2.dilate(z.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0 for k, z in zone.items()})
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    print(f'gabarits : cadre des R4 {int((cadre > .5).sum())} px ({n4} cartes), {len(formes)} formes de chiffres du coût')
    return out


def cadre_r4(gab):
    """Le cadre du nom des R4, net (demandé le 2026-12-09 : il ne doit pas s'amincir au milieu ; ses traits sont
    droits, lisses et entiers sur toute leur longueur ; il passe par-dessus tout). Le vote des R4 (gab['cadre'])
    laissait les deux traits fins pâles et troués (l'or n'y est relevé que sur une carte sur deux, un trait fin cerné
    de sombre) : le cadre est rendu symétrique (moyenne avec son miroir, autour de l'axe où ils s'accordent le mieux),
    puis sa partie droite (entre les étoiles) reprend partout le profil médian de ses colonnes, chaque trait porté à
    son plein (sa crête à 1, ses bords adoucis), comme ceux des ornements des bouts."""
    c = gab['cadre'].astype(np.float32)
    x0, y0, x1, y1 = PLAQUE
    miroir = lambda m, ax: cv2.warpAffine(m, np.float32([[-1, 0, 2 * ax], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)
    axe = max(np.arange(670, 706, .5), key=lambda ax: float((c * miroir(c, ax)).sum()))
    c = (c + miroir(c, axe)) / 2
    # les traits fins (et ceux des ornements des bouts), relevés à moitié par le vote, portés à leur plein
    c = np.clip((c - .08) / .3, 0, 1)
    xa, xb = 440, int(round(2 * axe - 440))
    p = np.median(c[y0:y1, xa:xb], axis=1)
    q = np.zeros_like(p)
    n, lbl = cv2.connectedComponents((p > .15).astype(np.uint8)[:, None])
    for i in range(1, n):
        r = lbl[:, 0] == i
        q[r] = np.clip((p[r] / p[r].max() - .25) / .5, 0, 1)
    droit = np.zeros_like(c)
    droit[y0:y1, :] = q[:, None]
    # raccord adouci sur 16 px à chaque bout de la partie droite
    k = np.clip(np.minimum(np.arange(W) - xa, xb - np.arange(W)) / 16, 0, 1).astype(np.float32)[None, :]
    c = c * (1 - k) + droit * k
    return np.clip(c, 0, 1) * dans(PLAQUE)


def trouve_hexa(f, g, gab, rayon=(50, 8)):
    """L'hexagone de la rareté sur la carte : là où elle ressemble le plus à son aspect moyen (corrélation dans la
    forme de l'hexagone, en gris), à ± rayon px de sa place moyenne. Rend (son masque plein sur la carte, la
    corrélation : 0,93 et plus sur les cartes qui en ont un, 0,54 au plus sur les autres)."""
    forme = gab['hexa']
    ref = cv2.cvtColor(gab[f'patch{g}'].astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)[forme]
    ref = (ref - ref.mean()) / (ref.std() + 1e-6)
    gris = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hh, ww = forme.shape
    x0, y0 = HEXA[0] - MARGE, HEXA[1] - MARGE
    best = (-1, 0, 0)
    for dy in range(-rayon[1], rayon[1] + 1):
        for dx in range(-rayon[0], rayon[0] + 1):
            if x0 + dx + ww > W or y0 + dy + hh > H:
                continue
            v = gris[y0 + dy:y0 + dy + hh, x0 + dx:x0 + dx + ww][forme]
            c = float(((v - v.mean()) / (v.std() + 1e-6) * ref).mean())
            if c > best[0]:
                best = (c, dx, dy)
    c, dx, dy = best
    m = np.zeros((H, W), bool)
    m[y0 + dy:y0 + dy + hh, x0 + dx:x0 + dx + ww] = forme
    return m, c, (dx, dy)


def dorure(cid, g, gab):
    """Le masque des dorures de la carte (0 à 1), ses mesures (px des lettres, du chiffre) et une note s'il y a lieu."""
    f = face(cid, g)
    jaune, lum, chroma, a = or_(f)
    fam, notes = famille(cid, g), []
    x0, y0, x1, y1 = PV
    hexa, corr, _ = trouve_hexa(f, g, gab)
    if corr < .75:
        return np.zeros((H, W), np.float32), (0, 0), f'pas d\'hexagone de rareté ({corr:.2f}) : pas de dorure', f
    if g == '4':
        let, note = lettres_r4(cid, jaune)
        if note:
            notes.append(note)
    else:
        let = lettres_r3(jaune, cid)
        if lettres_nettes(cid, composantes(jaune & dans(LETTRES), lambda st: st[4] >= 12), .75) is None:
            notes.append('lettres : or de la zone tel quel (encre de la R1 absente ou mal retrouvée)')
    c, brut = chiffre(jaune, chroma, g)
    c &= gab[f'zone{fam}']
    if fam == '3A' and not c.any() and brut >= 6000 and len(gab['formes']):
        # tout est jaune sous le chiffre (coût sur un cristal Géo) : la forme de chiffre qui tranche le plus, en
        # rouge (a*), sur ce qui l'entoure
        def tranche(t):
            autour = (cv2.dilate(t.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0) & ~(cv2.dilate(t.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
            return float(a[y0:y1, x0:x1][t].mean() - a[y0:y1, x0:x1][autour].mean())
        notes_ = [tranche(t) for t in gab['formes']]
        c = gab['formes'][int(np.argmax(notes_))]
        notes.append(f'chiffre sur fond jaune : forme d\'une autre carte (écart a* {max(notes_):.1f})')
    pv = np.zeros((H, W), bool)
    pv[y0:y1, x0:x1] = c
    if int(let.sum()) < 600:
        notes.append(f'peu de lettres ({int(let.sum())} px)')
    if fam != '3A' and not c.any():
        notes.append('pas de chiffre')
    doux_ = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), .7)
    parts = [doux_(let), doux_(pv), doux_(hexa & (lum > 105))]
    if g == '4':
        parts.append(cadre_r4(gab))
    return np.maximum.reduce(parts), (int(let.sum()), int(c.sum())), ' ; '.join(notes), f


def sauve(m, cid, g):
    d = ROOT / 'img' / cid.split('-')[0] / 'holo'
    d.mkdir(exist_ok=True)
    a = (np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)
    a = ((a.astype(np.int32) + 2) // 4 * 4).clip(0, 255).astype(np.uint8)
    p = d / f'{cid}({g}).dorure.webp'
    Image.fromarray(np.dstack([np.full_like(a, 255)] * 3 + [a]), 'RGBA').save(p, lossless=True, quality=100, method=4)
    import holo_petits  # la copie en demi-taille, pour les téléphones
    holo_petits.petit(p)


def vignette(f, m):
    """Pour la planche : le haut de la carte et son coin du bas à droite, tels quels puis l'or en magenta."""
    t = f.astype(np.float32) * (1 - m[..., None] * .85) + np.array((255, 0, 255), np.float32) * m[..., None] * .85
    haut = lambda im: im[80:260, 60:1100]
    coin = lambda im: np.pad(cv2.resize(im[HEXA[1] - 20:HEXA[3] + 20, HEXA[0] - 90:HEXA[2] + 30], None, fx=1.5, fy=1.5), ((0, 27), (0, 0), (0, 0)))
    ligne = lambda im: np.concatenate([haut(im), coin(im)], 1)
    return cv2.resize(np.concatenate([ligne(f.astype(np.float32)), ligne(t)], 1).astype(np.uint8), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def main():
    doux()
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    planche = '--planche' in sys.argv
    gab = gabarits('--refaire' in sys.argv)
    lot = [tuple(a.split('#')) for a in args] or cartes()
    lot = [c for c in lot if c not in SANS]
    vues, notes = [], []
    for i, (cid, g) in enumerate(lot):
        m, (n_let, n_pv), note, f = dorure(cid, g, gab)
        sauve(m, cid, g)
        if note:
            notes.append(f'{cid}#{g} : {note}')
        if planche:
            v = vignette(f, m)
            cv2.putText(v, f'{cid} R{g}  lettres {n_let}  chiffre {n_pv}', (6, 14), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
            vues.append(v)
        if (i + 1) % 40 == 0:
            print(f'{i + 1} / {len(lot)}')
    print(f'{len(lot)} dorures dans img/<série>/holo/')
    for n in notes:
        print('  ', n)
    if planche:
        import tempfile
        for k in range(0, len(vues), 16):
            p = Path(tempfile.gettempdir()) / f'dorures-{k // 16:02d}.jpg'
            cv2.imwrite(str(p), np.concatenate(vues[k:k + 16], 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f'planches : {Path(tempfile.gettempdir()) / "dorures-NN.jpg"} ({(len(vues) + 15) // 16})')


if __name__ == '__main__':
    main()
