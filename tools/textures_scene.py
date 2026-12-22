"""La gravure du fond des R3 et R4 de personnage dont on n'a pas le scan, imaginée d'après la scène de la carte.

Demandé le 2026-12-22 : « pour toutes les r3 et r4 dont on n'a pas les textures, […] faire de ton mieux pour imaginer des
textures en te basant sur ce qu'on a déja mis en place », puis « les textures du fond des personnages doivent matcher
avec ce qu'il se passe sur la carte, la direction, les points de fuite, les zones highlights des attaques ».

Le vocabulaire est celui des gravures relevées sur les vraies cartes : des morceaux de 45 à 90 px rayés de lignes droites
ou d'arcs, qui se touchent sans filet entre eux ; les traits imprimés de l'illustration (arbres, rochers, murs) restent
sans gravure, on les lit donc à travers. Ce qui est propre à chaque carte est dans tools/textures_scenes.json :
  m       le motif : rayons, cercles, spirale, eclats, mosaique, losanges, hexa, zigzag, flammes, flot
  c       son centre : le point de fuite, d'où part l'attaque, la lune, l'orbe… (repère 1376 × 1920)
  e, t    (cercles, spirale) aplatissement de l'ellipse et son inclinaison en degrés : une onde au sol, vue de biais
  sens    (mosaique, losanges, flot…) la direction du mouvement, en degrés (0 : vers la droite, 90 : vers le bas)
  f       les zones de lumière : [x, y, rayon, genre] ; genre « r » : un éclat qui rayonne, « c » : des anneaux
  halo    largeur du halo de lignes qui longe les effets de l'élément (px ; 34 par défaut, 0 : pas de halo)
Appelé par amazing_faces.py (`gravure=dict(style='scene')`)."""
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 1376, 1920
SCENES = Path(__file__).with_name('textures_scenes.json')
_TRI = lambda t: 2 * np.abs(t - np.floor(t + .5))


def scene_de(cle):
    return json.loads(SCENES.read_text(encoding='utf-8')).get(cle) if SCENES.exists() else None


def _grille():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return xx, yy


def _hash(a, n, graine):
    """Un tirage 0 à n-1 par valeur entière de `a` (le même pour la même valeur)."""
    a = a.astype(np.int64)
    h = (a * 2654435761 + graine * 40503) & 0xffffffff
    h ^= h >> 15
    h = (h * 2246822519) & 0xffffffff
    h ^= h >> 13
    return (h % n).astype(np.int32)


def _voronoi(px, py, pas, rng):
    """Les cellules d'un pavage irrégulier d'environ `pas` px, lues aux coordonnées (px, py) de chaque pixel."""
    px, py = px - px.min(), py - py.min()
    w, h = int(px.max()) + 2, int(py.max()) + 2
    gx, gy = np.meshgrid(np.arange(pas / 2, w, pas), np.arange(pas / 2, h, pas))
    gx = np.clip(gx + rng.uniform(-.42, .42, gx.shape) * pas, 0, w - 1).astype(np.int32)
    gy = np.clip(gy + rng.uniform(-.42, .42, gy.shape) * pas, 0, h - 1).astype(np.int32)
    g = np.ones((h, w), np.uint8)
    g[gy, gx] = 0
    lbl = cv2.distanceTransformWithLabels(g, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    return lbl[py.astype(np.int32), px.astype(np.int32)].astype(np.int64)


def rayons(cx, cy, lam, graine, r0=56.0, n0=8):
    """Un éclat qui part d'un point : des bandes qui rayonnent, dédoublées à mesure qu'elles s'élargissent, rayées tour à
    tour en long, en biais d'un côté et de l'autre (les chevrons du ciel de Xingqiu, les bandes de Ningguang)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X) + .13 + (graine % 7) * .1
    # l'anneau où les bandes se dédoublent est en dents : une étoile plutôt qu'un cercle
    rs = r * (1 + .16 * _TRI(phi * n0 / (2 * np.pi)))
    j = np.maximum(np.floor(np.log2(rs / r0)), 0)
    n = n0 * 2.0 ** j
    a = phi * n / (2 * np.pi)
    k = np.floor(a)
    t = (a - k - .5) * 2 * np.pi / n * r
    genre = np.mod(k + j, 3)
    th = np.radians(38.0)
    u = np.where(genre == 0, t, r * np.sin(th) + np.where(genre == 1, 1, -1) * t * np.cos(th))
    return u, (j * 100000 + np.mod(k, n)).astype(np.int64)


def cercles(cx, cy, lam, graine, e=1.0, t=0.0, bande=11, pur=False, tourne=0.0):
    """Des ondes autour d'un point (une lune, une épée qui tourne, une onde sur l'eau : `e`, l'aplatissement) : un anneau
    sur deux en cercles, les autres rayés en travers, dans un sens puis dans l'autre. `tourne` : les anneaux montent en
    spirale (le vent)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    a = np.radians(t)
    X, Y = X * np.cos(a) + Y * np.sin(a), (-X * np.sin(a) + Y * np.cos(a)) / e
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X)
    if tourne:
        q = np.log(r / 30.0) - tourne * phi                       # constant le long d'un bras
        larg = .30
        b = np.floor(q / larg)
        rm = r
        s = (q / larg - b - .5) * larg                            # l'écart au milieu du bras
        nb = np.sqrt(1 + tourne ** 2)
        en_long = s * rm / nb
        # en travers : la distance le long du bras, à pas constant par tronçon
        tron = np.floor((phi + 2 * np.pi) / (2 * np.pi) * np.maximum(4, np.round(2 * np.pi * r / 110)))
        gen = np.mod(b + (graine % 2), 3)
        el = (phi * tourne * 0 + np.log(r / 30.0) * tourne + phi) / nb
        u = np.where(gen == 0, en_long, np.where(gen == 1, .62 * en_long + .78 * el * _plat(r), .62 * en_long - .78 * el * _plat(r)))
        return u, (b * 100000 + tron * 0 + np.round(np.log2(_plat(r)) * 8)).astype(np.int64)
    if pur:
        return r * (np.sqrt(e) if e < 1 else 1), np.zeros_like(r, np.int64)
    ep = bande * lam
    b = np.floor(r / ep)
    rb = (b + .5) * ep
    gen = np.mod(b + graine % 3, 3)
    al = np.where(gen == 0, 0.0, np.radians(52.0))
    n = np.round(np.sin(al) * 2 * np.pi * rb / lam)
    u = r * np.cos(al) + np.where(gen == 1, 1, -1) * n * lam * phi / (2 * np.pi)
    return u, b.astype(np.int64)


def _plat(r):
    """Le rayon, par paliers (d'un quart d'octave) : le pas des lignes en travers reste à 10 % près celui de la gravure."""
    return 2.0 ** (np.floor(np.log2(np.maximum(r, 2)) * 4 + .5) / 4)


def eclats(cx, cy, lam, graine, rng, pas=.30):
    """Des éclats projetés depuis un point (glace qui jaillit, explosion) : des cellules allongées vers l'extérieur, de
    plus en plus grandes, rayées dans leur longueur ou en biais."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 8)
    phi = np.arctan2(Y, X)
    # repère (angle, log du rayon) : la taille suit la distance, bornée (au-delà de 420 px, les éclats ne grandissent plus)
    n = 2.0 ** np.maximum(np.floor(np.log2(np.maximum(r, 60) / 300.0)), -2)
    cel = _voronoi(phi * 300 * 1.0, np.log(r) * 105, 300 * pas * .55, rng)
    sous = np.floor((phi + np.pi) * 300 / (300 * pas * .55) * n)
    sect = cel * 64 + np.mod(sous, 64).astype(np.int64)
    # le sens d'un éclat est constant : celui du rayon en son milieu, tourné d'un cran
    ids, inv = np.unique(sect, return_inverse=True)
    inv = inv.reshape(sect.shape)
    nb = np.bincount(inv.ravel())
    mx = np.bincount(inv.ravel(), X.ravel()) / nb
    my = np.bincount(inv.ravel(), Y.ravel()) / nb
    ang = np.arctan2(my, mx) + np.radians(np.array([0, 0, 35, -35, 90])[_hash(ids, 5, graine)])
    ang = ang[inv]
    return (-X * np.sin(ang) + Y * np.cos(ang)).astype(np.float32), sect


def mosaique(theta, lam, graine, rng, pas=62.0, libre=None):
    """Le labyrinthe des R3 du booster 1 (Diluc, Collei) : de petits morceaux rayés chacun dans un sens. Les sens sont
    pris autour de celui de la scène à cet endroit (`theta`) : le regard suit le mouvement."""
    xx, yy = _grille()
    sect = _voronoi(xx + 6 * np.sin(yy / 41), yy + 6 * np.sin(xx / 37), pas, rng)
    ids, inv = np.unique(sect, return_inverse=True)
    inv = inv.reshape(sect.shape)
    nb = np.bincount(inv.ravel())
    c2 = np.bincount(inv.ravel(), np.cos(2 * theta).ravel()) / nb
    s2 = np.bincount(inv.ravel(), np.sin(2 * theta).ravel()) / nb
    dev = np.radians(np.array([0, 0, 0, 45, -45, 90, 30, -30])[_hash(ids, 8, graine)])
    ang = (.5 * np.arctan2(s2, c2) + dev)[inv]
    return (-xx * np.sin(ang) + yy * np.cos(ang)).astype(np.float32), sect


def losanges(cx, cy, sens, lam, cote=118.0):
    """Le pavage de Candace, Diona et Xiangling : des losanges concentriques, un sur deux rayé droit."""
    xx, yy = _grille()
    a = np.radians(sens)
    X, Y = xx - cx, yy - cy
    X, Y = X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)
    p, q = (X + Y) / np.sqrt(2) + cote / 2, (-X + Y) / np.sqrt(2) + cote / 2
    i, j = np.floor(p / cote), np.floor(q / cote)
    lp, lq = p - (i + .5) * cote, q - (j + .5) * cote
    droit = np.mod(i + j, 2) != 0
    u = np.where(droit, np.where(np.mod(i, 2) != 0, X, Y), np.maximum(np.abs(lp), np.abs(lq)))
    return u, (i * 5000 + j).astype(np.int64) * 4 + (~droit) * (np.abs(lp) > np.abs(lq))


def hexa(cx, cy, sens, lam, cote=52.0):
    """Le pavage de Baizhu : des hexagones, chacun fait de trois losanges rayés dans trois sens (un cube vu d'angle)."""
    xx, yy = _grille()
    a = np.radians(sens)
    X, Y = xx - cx, yy - cy
    X, Y = X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)
    # coordonnées axiales, arrondies à l'hexagone le plus proche
    q, r = (np.sqrt(3) / 3 * X - Y / 3) / cote, (2 / 3 * Y) / cote
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    rq = np.where((dq > dr) & (dq > ds), -rr - rs, rq)
    rr = np.where((dr >= dq) & (dr > ds) & ~((dq > dr) & (dq > ds)), -rq - rs, rr)
    hx, hy = cote * np.sqrt(3) * (rq + rr / 2), cote * 1.5 * rr
    lx, ly = X - hx, Y - hy
    tiers = np.floor(np.mod(np.arctan2(ly, lx) - np.pi / 6 - np.pi / 3, 2 * np.pi) / (2 * np.pi / 3))
    ang = np.pi / 6 + np.pi / 3 + tiers * 2 * np.pi / 3 + np.pi / 3 + np.where(np.mod(rq - rr, 3) == 0, np.pi / 2, 0)
    u = lx * np.cos(ang) + ly * np.sin(ang)
    return u, ((rq * 3001 + rr) * 3 + tiers).astype(np.int64)


def colonnes(cx, cy, lam, graine, genre):
    """Des colonnes qui partent d'un point de fuite : en zigzag, rayées en chevrons (la foudre), ou en langues ondulées
    rayées en pointe (les flammes)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X)
    j = np.maximum(np.floor(np.log2(r / 420.0)), 0) if genre == 'zigzag' else np.maximum(np.floor(np.log2(r / 520.0)), 0)
    n = {'zigzag': 34, 'flammes': 44}[genre] * 2.0 ** j
    if genre == 'zigzag':
        dev = 34.0 * (_TRI(r / 170.0) - .5)
    else:
        dev = 15.0 * np.sin(2 * np.pi * r / 300.0 + phi * 5)
    a = (phi + dev / r) * n / (2 * np.pi)
    k = np.floor(a)
    t = (a - k - .5) * 2 * np.pi / n * r
    if genre == 'zigzag':
        th = np.radians(30.0)
        u = r * np.cos(th) + np.where(np.mod(k, 2) == 0, 1, -1) * t * np.sin(th)
    else:
        th = np.radians(40.0)
        u = r * np.cos(th) + np.abs(t) * np.sin(th)
    return u, (j * 100000 + np.mod(k, n)).astype(np.int64)


def champ(sc, elem, centre):
    """Le sens de la scène en chaque point (radians) : celui du mouvement (`sens`, ou autour du centre), tiré vers celui
    des effets de l'élément tout près d'eux, et vers les zones de lumière."""
    xx, yy = _grille()
    cx, cy = sc.get('c', centre)
    if 'sens' in sc:
        th = np.full((H, W), np.radians(sc['sens']), np.float32)
    elif sc.get('autour'):
        th = np.arctan2(yy - cy, xx - cx) + np.pi / 2
    else:
        th = np.arctan2(yy - cy, xx - cx)
    c2, s2 = .25 * np.cos(2 * th), .25 * np.sin(2 * th)
    if elem.any():
        # le bord des effets : la tangente, étendue autour d'eux à trois échelles
        d = cv2.GaussianBlur(elem.astype(np.float32), (0, 0), 5)
        gx, gy = cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1)
        m2 = gx * gx + gy * gy + 1e-9
        a2, b2 = -(gx * gx - gy * gy) / np.sqrt(m2), -2 * gx * gy / np.sqrt(m2)
        for sig, p in ((14, 9.0), (45, 12.0), (120, 9.0)):
            c2 = c2 + p * cv2.GaussianBlur(a2, (0, 0), sig)
            s2 = s2 + p * cv2.GaussianBlur(b2, (0, 0), sig)
    for x, y, r, g in sc.get('f', []):
        w = 3 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (1.2 * r) ** 2))
        a = np.arctan2(yy - y, xx - x) + (np.pi / 2 if g == 'c' else 0)
        c2, s2 = c2 + w * np.cos(2 * a), s2 + w * np.sin(2 * a)
    return .5 * np.arctan2(s2, c2)


def flot(theta, lam, graine, tours=7):
    """Des lignes qui suivent un champ de directions, au pas de la gravure (l'eau de Kokomi, le vent) : du bruit filtré
    plusieurs fois dans le sens des lignes, jusqu'à ce qu'elles se rejoignent. Rend un cosinus, -1 à 1."""
    rng = np.random.default_rng(graine)
    x = rng.standard_normal((H, W)).astype(np.float32)
    n = 20
    k = np.mod(np.round(theta / np.pi * n), n).astype(np.int32)
    noy = []
    for i in range(n):
        g = cv2.getGaborKernel((25, 25), lam * .62, i * np.pi / n + np.pi / 2, lam, .75, 0, cv2.CV_32F)
        noy.append((g - g.mean()) / np.abs(g).sum())
    for _ in range(tours):
        y = np.zeros_like(x)
        for i in range(n):
            m = k == i
            if m.any():
                ys, xs = np.nonzero(m)
                y0, y1, x0, x1 = max(ys.min() - 13, 0), ys.max() + 14, max(xs.min() - 13, 0), xs.max() + 14
                z = cv2.filter2D(x[y0:y1, x0:x1], cv2.CV_32F, noy[i])
                y[y0:y1, x0:x1][m[y0:y1, x0:x1]] = z[m[y0:y1, x0:x1]]
        x = np.tanh(y / (cv2.GaussianBlur(np.abs(y), (0, 0), 8) + 1e-6) * .9)
    return x / (np.sqrt(2 * cv2.GaussianBlur(x * x, (0, 0), 6)) + 1e-6)


def encre(f, hors):
    """Les traits imprimés de l'illustration du fond (contours d'arbres, de rochers, de murs) : ils restent sans
    gravure, comme sur les vraies cartes. Rend 0 à 1 (1 : un trait)."""
    L = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = cv2.GaussianBlur(L, (0, 0), 1.6)
    # le bord de deux aplats, ou un trait fin plus sombre ou plus clair que ce qui l'entoure
    g = np.zeros((H, W), np.float32)
    for i, p in ((0, 1.0), (1, 1.4), (2, 1.4)):
        g = np.maximum(g, p * np.hypot(cv2.Scharr(L[..., i], cv2.CV_32F, 1, 0), cv2.Scharr(L[..., i], cv2.CV_32F, 0, 1)) / 32)
    # relevé par rapport au contraste ordinaire du fond de cette carte
    q = np.percentile(g[hors > 0][::13], 82) if hors.any() else 3
    fort = (g > max(3.4, 1.9 * q)).astype(np.uint8)
    faible = (g > max(1.9, 1.05 * q)).astype(np.uint8)
    # des lignes seulement : prolongées tant qu'elles restent visibles, sans les petits grains
    n, lbl, st, _ = cv2.connectedComponentsWithStats(faible, 8)
    vu = np.zeros(n, bool)
    vu[np.unique(lbl[(fort > 0) & (faible > 0)])] = True
    grand = np.maximum(st[:, 2], st[:, 3]) > 70
    vu &= grand
    vu[0] = False
    m = vu[lbl].astype(np.uint8)
    cv2.circle(m, (190, 1745), 215, 0, -1)          # le cachet « Shining Soul » : un filigrane, pas l'illustration
    return np.clip(cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(np.float32), (0, 0), 1.3) * 1.5, 0, 1)


def texture(f, perso, decor, elem, lam, sc, graine):
    """La gravure du fond d'une carte d'après sa scène. `decor` : tout le décor dessiné, `elem` : ses effets d'élément.
    Rend (lignes 0 à 1, le foil : un niveau par sens des lignes)."""
    rng = np.random.default_rng(graine)
    g = int(graine) % 9973
    xx, yy = _grille()
    ys, xs = np.nonzero(perso)
    centre = (float(xs.mean()), float(ys.mean())) if len(xs) else (W / 2, H / 2)
    cx, cy = sc.get('c', centre)
    m = sc['m']
    th = champ(sc, elem, centre)
    onde = None
    if m == 'rayons':
        u, s = rayons(cx, cy, lam, g)
    elif m in ('cercles', 'arcs'):
        u, s = cercles(cx, cy, lam, g, sc.get('e', 1.0), sc.get('t', 0.0), pur=m == 'arcs')
    elif m == 'spirale':
        u, s = cercles(cx, cy, lam, g, sc.get('e', 1.0), sc.get('t', 0.0), tourne=.42 * (1 if sc.get('dir', 1) > 0 else -1))
    elif m == 'eclats':
        u, s = eclats(cx, cy, lam, g, rng)
    elif m == 'losanges':
        u, s = losanges(cx, cy, sc.get('sens', 0), lam)
    elif m == 'hexa':
        u, s = hexa(cx, cy, sc.get('sens', 0), lam)
    elif m in ('zigzag', 'flammes'):
        u, s = colonnes(cx, cy, lam, g, m)
    elif m == 'flot':
        onde = flot(th, lam, g)
        u, s = np.zeros((H, W), np.float32), np.zeros((H, W), np.int64)
    else:
        u, s = mosaique(th, lam, g, rng)
    u = np.asarray(u, np.float32)
    co = np.cos(2 * np.pi * u / lam) if onde is None else onde
    gy, gx = np.gradient(u)
    sens = np.arctan2(gy, gx) + np.pi / 2 if onde is None else th
    # les zones de lumière : une étoile qui rayonne, ou des anneaux
    for i, (x, y, r, ge) in enumerate(sc.get('f', [])):
        X, Y = xx - x, yy - y
        rr = np.hypot(X, Y)
        if ge == 'c':
            z = rr < r
            ui = rr.astype(np.float32)
        else:
            z = rr < r * (.72 + .28 * _TRI(np.arctan2(Y, X) * (7 + i % 3) / (2 * np.pi)) ** 1.0)
            ui = np.asarray(rayons(x, y, lam, g + i, r0=max(34.0, r / 5), n0=12)[0], np.float32)
        gy, gx = np.gradient(ui)
        co = np.where(z, np.cos(2 * np.pi * ui / lam), co)
        sens = np.where(z, np.arctan2(gy, gx) + np.pi / 2, sens)
    # le halo des attaques : quelques lignes qui longent les effets de l'élément, comme un écho de leur forme
    halo = sc.get('halo', 34)
    if halo and elem.any():
        n, lbl, st, _ = cv2.connectedComponentsWithStats(elem.astype(np.uint8), 8)
        gros = np.zeros(n, np.uint8)
        gros[1:] = (st[1:, 4] > 2500) & (np.maximum(st[1:, 2], st[1:, 3]) > 90)
        ge_ = gros[lbl]
        if ge_.any():
            lisse = (cv2.GaussianBlur(ge_.astype(np.float32), (0, 0), 4) > .5).astype(np.uint8) | ge_
            d = cv2.GaussianBlur(cv2.distanceTransform(1 - lisse, cv2.DIST_L2, 5), (0, 0), 1.5)
            z = d < round(halo / lam) * lam
            gy, gx = np.gradient(d)
            co = np.where(z, -np.cos(2 * np.pi * d / lam), co)
            sens = np.where(z, np.arctan2(gy, gx) + np.pi / 2, sens)
    lignes = np.clip((co - .02) / .62, 0, 1).astype(np.float32)
    hors = ((perso == 0) & (decor == 0)).astype(np.uint8)
    lignes *= 1 - encre(f, hors)
    niveau = ((np.round(np.degrees(sens) / 15) * 15 + 30) % 180) / 180
    niveau = cv2.medianBlur((niveau * 255).astype(np.uint8), 5).astype(np.float32) / 255
    return lignes, niveau
