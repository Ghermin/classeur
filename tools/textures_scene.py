"""La gravure du fond des R3 et R4 de personnage dont on n'a pas le scan, imaginée d'après la scène de la carte.

Demandé le 2026-12-22 : « pour toutes les r3 et r4 dont on n'a pas les textures, […] faire de ton mieux pour imaginer des
textures en te basant sur ce qu'on a déja mis en place », puis « les textures du fond des personnages doivent matcher
avec ce qu'il se passe sur la carte, la direction, les points de fuite, les zones highlights des attaques ».

Le vocabulaire est celui des gravures relevées sur les vraies cartes : des morceaux de 45 à 90 px rayés de lignes droites
ou d'arcs, qui se touchent sans filet entre eux ; les traits imprimés de l'illustration (arbres, rochers, murs) restent
sans gravure, on les lit donc à travers. Ce qui est propre à chaque carte est dans tools/textures_scenes.json :
  m       le motif : rayons, cercles, spirale, eclats, mosaique, losanges, hexa, zigzag, flammes, eclairs, anneaux, diaphragme, cristaux
  large, corps, pointe (cristaux, Chongyun) la largeur d'un cristal, la hauteur de son corps droit et de ses pointes, en px ;
          sens : le pavage penché d'autant de degrés autour de `c` ; biais : les traits en arêtes de poisson, à tant de degrés de l'axe
  joint   la largeur en px d'un filet sombre entre les pièces d'un pavage (là où `s` change) ; plus utilisé
  base, lames (diaphragme, Keqing R4 et R3) rayon du cercle de base ; une ligne par lame : [début, normale, large, phase]
  origine (diaphragme) le centre pour lequel les lames ont été relevées, quand `c` le met ailleurs (Keqing R3)
  elargi  (diaphragme) les bandes de chaque lame élargies d'autant (1.3 : 30 % plus larges, moins de rectangles par lame)
  large, dec  (anneaux, Keqing R4) la largeur des anneaux en px et leur phase
  c       son centre : le point de fuite, d'où part l'attaque, la lune, l'orbe… (repère 1376 × 1920)
  e, t    (cercles, spirale) aplatissement de l'ellipse et son inclinaison en degrés : une onde au sol, vue de biais
  sens    (mosaique, losanges, eclairs…) la direction du mouvement, en degrés (0 : vers la droite, 90 : vers le bas)
  f       les zones de lumière : [x, y, rayon, genre] ; genre « r » : un éclat qui rayonne, « c » : des anneaux
  un      (Keqing R3) des bandes d'un seul tenant, du centre au bord de la carte
  bandes  (Keqing R3) [a, b, c] : les niveaux de reflet des bandes, tour à tour. Toutes les lignes sont gravées pareil ;
          ce sont les bandes qui s'allument l'une après l'autre, à bord net, « comme les hexagones de Noëlle ». Trois
          niveaux bien écartés : il y a toujours des bandes allumées (à deux, elles s'éteignaient ensemble)
textures soient bien géométriques sur toutes les cartes pour le décor, car des fois c'est étrange ». Retirés ce jour-là :
le halo de lignes qui longeait les effets de l'élément (« pourquoi il y a des contours de gravure de fond autour de la
foudre ? faut jamais faire ça » : la gravure du fond passe tout droit derrière les effets, elle ne les contourne jamais), les lignes ondulées de « flot », les bras cassés de « spirale »,
les morceaux irréguliers de « mosaique ».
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


def _facettes(cel, ang, X, Y):
    """Des lignes droites dans chaque cellule : son sens est celui de `ang` (radians) en son milieu."""
    ids, inv = np.unique(cel, return_inverse=True)
    inv = inv.reshape(cel.shape)
    nb = np.bincount(inv.ravel())
    c2, s2 = np.bincount(inv.ravel(), np.cos(2 * ang).ravel()) / nb, np.bincount(inv.ravel(), np.sin(2 * ang).ravel()) / nb
    a = (.5 * np.arctan2(s2, c2))[inv]
    mx, my = (np.bincount(inv.ravel(), X.ravel()) / nb)[inv], (np.bincount(inv.ravel(), Y.ravel()) / nb)[inv]
    return (-(X - mx) * np.sin(a) + (Y - my) * np.cos(a)).astype(np.float32)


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
    X0, Y0 = xx - cx, yy - cy
    a = np.radians(t)
    X, Y = X0 * np.cos(a) + Y0 * np.sin(a), (-X0 * np.sin(a) + Y0 * np.cos(a)) / e
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X)

    def vers_carte(b):
        return np.arctan2(e * np.sin(b), np.cos(b)) + a          # une direction de l'onde, vue sur la carte
    if tourne:
        # neuf bras en spirale, de même largeur partout, coupés en facettes : des lignes droites, le long du bras ou en biais
        larg, m = 95.0, 9 * np.sign(tourne)
        b = np.floor(r / larg - m * phi / (2 * np.pi))
        o = np.clip(np.floor(np.log2(r / 90.0)), 0, 3)            # les facettes se dédoublent en s'éloignant
        n = 12 * 2.0 ** o
        k = np.floor((phi + np.pi) / (2 * np.pi) * n)
        bras = phi + np.arctan2(r, m * larg / (2 * np.pi))        # la tangente au bras
        gen = np.mod(b, 3)
        ang = vers_carte(bras) + np.radians(np.where(gen == 0, 0, np.where(gen == 1, 50, -50)))
        cel = ((b - b.min()) * 100 + o).astype(np.int64) * 4096 + k.astype(np.int64)
        return _facettes(cel, ang, X0, Y0), cel
    if e < 1:
        # une onde au sol, vue de biais : des anneaux en facettes, au même pas partout (en courbes, les lignes se
        # tassaient en haut et en bas de l'ellipse)
        b = np.floor(r / (bande * lam * 1.7))
        n = 16 * 2.0 ** np.clip(np.floor(np.log2((b + 1) / 3)), 0, 2)
        k = np.floor((phi + np.pi) / (2 * np.pi) * n)
        gen = np.mod(b + graine % 3, 3)
        ang = vers_carte(phi + np.pi / 2) + np.radians(np.where(gen == 0, 0, np.where(gen == 1, 50, -50)))
        cel = b.astype(np.int64) * 4096 + k.astype(np.int64)
        return _facettes(cel, ang, X0, Y0), cel
    if pur:
        return r, np.zeros_like(r, np.int64)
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
    """Des éclats projetés depuis un point (glace qui jaillit, explosion) : des pointes régulières, en étoile, emboîtées
    d'une couronne à l'autre et dédoublées en s'éloignant, rayées dans leur longueur ou en biais ; que des droites."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X) + np.pi + (graine % 7) * .1
    n = 12 * 2.0 ** np.clip(np.floor(np.log2(r / 190.0)), 0, 4)
    dent = _TRI(phi * n / (2 * np.pi))                            # 0 au bord d'un secteur, 1 en son milieu
    b = np.floor(r / 190.0 - .75 * dent)
    k = np.floor(phi * n / (2 * np.pi))
    axe = (k + .5) * 2 * np.pi / n - np.pi - (graine % 7) * .1
    ang = axe + np.radians(np.array([0.0, 40.0, -40.0])[np.mod(k + b, 3).astype(np.int64)])
    sect = ((b + 2) * 100000 + k).astype(np.int64) * 8 + np.log2(n / 12).astype(np.int64)
    return (-X * np.sin(ang) + Y * np.cos(ang)).astype(np.float32), sect


def mosaique(theta, lam, graine, rng, pas=132.0, libre=None):
    """Un pavage régulier de triangles (2026-12-27 : « que les textures soient bien géométriques ») : un triangle sur deux
    en triangles emboîtés, l'autre rayé droit le long d'un de ses côtés, tour à tour ; comme les losanges, qui alternent
    de même. Le pavage est tourné dans le sens de la scène (`theta`) : le regard suit le mouvement."""
    xx, yy = _grille()
    a = .5 * np.arctan2(np.sin(2 * theta).mean(), np.cos(2 * theta).mean())
    X, Y = (xx - W / 2) * np.cos(a) + (yy - H / 2) * np.sin(a), -(xx - W / 2) * np.sin(a) + (yy - H / 2) * np.cos(a)
    h = pas * np.sqrt(3) / 2
    j = np.floor(Y / h)
    s = X / pas - Y / h / 2
    i = np.floor(s)
    fa, fb = s - i, Y / h - j
    haut = fa + fb > 1
    # emboîtés : la distance au côté le plus proche
    dedans = h * np.where(haut, np.minimum.reduce([1 - fa, 1 - fb, fa + fb - 1]), np.minimum.reduce([fa, fb, 1 - fa - fb]))
    k = np.mod(i - j + graine % 3, 3)
    ang = np.radians(k * 60.0)
    droit = -X * np.sin(ang) + Y * np.cos(ang)
    sect = ((i + 500) * 4000 + (j + 500) * 2 + haut).astype(np.int64)
    return np.where(haut, dedans, droit).astype(np.float32), sect


def anneaux(cx, cy, large=37.8, dec=0.0, pas=22.5):
    """Des anneaux ronds de `large` px autour d'un centre, chacun hachuré de droites toutes parallèles, dans un sens
    qui tourne de `pas` degrés d'un anneau au suivant : la gravure du fond de Keqing R4, mesurée sur le relevé de son
    scan (2026-12-27 : huit sens de hachures, tous les 22,5°, en anneaux de 37,8 px autour de (686, 1042) ; « la gravure
    de fond ainsi sur toute la carte, et corriger les coupures dans les traits, bien droits »). `dec` : la phase des
    anneaux, en anneaux. Les hachures d'un anneau sont d'un seul tenant sur toute la carte."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    n = np.floor(np.hypot(X, Y) / large + dec)
    a = np.radians(-pas * n)
    return (-X * np.sin(a) + Y * np.cos(a)).astype(np.float32), np.mod(n, round(180 / pas)).astype(np.int64)


def diaphragme(cx, cy, base, lames, pas=22.5, origine=None, elargi=1.0):
    """Un diaphragme : des lames autour d'un centre, bornées par des droites tangentes à un cercle de rayon `base`
    (comme les lames d'un objectif), chacune rayée de bandes droites en travers de sa longueur ; chaque bande est
    hachurée de droites dans un sens qui tourne de `pas` degrés d'une bande à la suivante. C'est le vrai fond de
    Keqing R4, relu sur le relevé de son scan (2026-12-27 : « les formes sont un peu plus comme avant, des sortes de
    trapèzes liés en cercle […] tout en améliorant la forme pour que ça soit bien droit ») : d'une lame à la
    suivante les bandes tournent d'une vingtaine de degrés et se décalent, chaque bout de bande est un trapèze, et
    les bandes de même rang font un anneau de trapèzes autour du centre.

    `lames` : une ligne par lame, dans l'ordre des angles : [début, normale, large, phase]. `début` : le sens (degrés)
    de la droite tangente qui ouvre la lame, qui va jusqu'au début de la suivante ; ses bandes avancent dans la
    direction `normale` (degrés), larges de `large` px, décalées de `phase` bandes (comptées depuis le coin haut
    gauche de la carte). Les hachures d'un même sens sont d'un seul tenant sur toute la carte.

    `elargi` (2026-12-27 : « les rectangles qui composent la texture du fond peuvent être plus larges pour que ça
    fasse moins de rectangles par ligne ? on les augmente genre de 30 % de largeur ») : les bandes de chaque lame
    sont élargies d'autant, autour du centre du diaphragme (la bande qui y passe reste la même) ; les lames, elles,
    ne changent pas. À 1, ce sont les largeurs relevées sur le scan (41 à 47 px)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 1e-3)
    phi = np.mod(np.degrees(np.arctan2(Y, X)) - np.degrees(np.arcsin(np.clip(base / r, -1, 1))), 360)
    num = np.searchsorted(np.array([l[0] for l in lames], np.float32), phi, side='right') - 1
    num = np.where(num < 0, len(lames) - 1, num)                  # (avant le premier début : la dernière lame)
    # (`origine` : le centre pour lequel les lames ont été relevées ; le motif entier est glissé de là jusqu'à `c`)
    bx, by = (xx - (cx - origine[0]), yy - (cy - origine[1])) if origine else (xx, yy)
    ox, oy = origine if origine else (cx, cy)
    n = np.zeros((H, W), np.float32)
    for k, (_, normale, large, phase) in enumerate(lames):
        t = np.radians(normale)
        p0 = ox * np.cos(t) + oy * np.sin(t)                      # (le centre, compté le long des bandes)
        n = np.where(num == k, np.floor((bx * np.cos(t) + by * np.sin(t) - p0) / (large * elargi) + p0 / large + phase), n)
    q = np.mod(n, round(180 / pas))
    h = np.radians(pas * q)
    return (-xx * np.sin(h) + yy * np.cos(h)).astype(np.float32), q.astype(np.int64)


def cristaux(cx, cy, lam, large=250.0, corps=320.0, pointe=250.0, sens=0.0, biais=0.0):
    """Des cristaux de glace qui pendent (Chongyun R3 et R4, 2026-12-27 : « il faut un effet de stalactite mais subtil,
    un peu comme des cristaux de glace, là c'est des grosses lignes brouillons ») : un pavage régulier de prismes
    debout, des hexagones étirés, larges de `large` px, au corps droit de `corps` px, effilés en pointe (`pointe` px)
    en haut et en bas ; d'un rang au suivant ils sont décalés d'un demi-cristal, et les pointes du bas pendent entre
    les têtes du rang d'en dessous.

    Gravés comme les hexagones de Noëlle (même jour : « varier comme avec Noëlle les effets sur les hexagones », puis
    « les traits internes dans une autre direction, là ça fait étrange ») : dans chaque cristal, les traits suivent
    ses bords, de plus en plus petits vers son cœur ; debout le long des flancs, en biais le long des pointes, ils se
    rejoignent d'un secteur à l'autre. Six secteurs, un par bord (deux flancs, quatre biseaux), qui s'allument l'un
    après l'autre : la lumière tourne dans le cristal. Trois familles de cristaux, tour à tour : deux voisins ne
    s'allument jamais ensemble. Un creux sombre suit le bord de chaque cristal. La largeur est arrondie à un nombre
    impair de traits, pour que ceux des deux flancs se rejoignent proprement sur l'axe. Que des droites.
    `sens` (« pas vertical du coup, là c'est trop droit ») : tout le pavage penché d'autant de degrés autour de
    son centre, la tête des cristaux vers la droite : plus aucun trait n'est debout.
    `biais` (« la direction des lignes internes moins parallèle à la direction globale ») : au lieu de suivre les
    bords, les traits sont en arêtes de poisson, à `biais` degrés de l'axe du cristal, de chaque côté de son arête
    et pointe vers le bas, d'un seul tenant d'un bout à l'autre du cristal ; les six secteurs gardent chacun leur
    niveau de reflet. À 0 : les traits qui suivent les bords.
    Rend (u : la distance au bord du cristal, la pièce : le secteur, 0 à 5 (biseaux du haut, gauche et droite, flancs
    gauche et droite, biseaux du bas), plus six fois la famille du cristal, 0 à 2)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    a = np.radians(sens)
    X, Y = X * np.cos(a) + Y * np.sin(a), -X * np.sin(a) + Y * np.cos(a)
    large = lam * (2 * round((large / lam - 1) / 2) + 1)
    pas, demi = corps + pointe, .5 * large
    j0 = np.floor(Y / pas)
    u = sect = fam = pris = cote = None
    for dj in (0, 1):                                             # (le rang du dessus ou celui du dessous : un seul contient le point)
        j = j0 + dj
        dec = demi * np.mod(j, 2)
        i = np.round((X - dec) / large)
        dx, dy = X - dec - i * large, Y - j * pas
        flanc = demi - np.abs(dx)                                 # (distance au flanc debout)
        biseau = (.5 * corps + pointe * (1 - np.abs(dx) / demi) - np.abs(dy)) * demi / np.hypot(demi, pointe)
        u_ = np.minimum(flanc, biseau)
        s_ = np.where(flanc <= biseau, 2, np.where(dy < 0, 0, 4)) + (dx > 0)
        m_ = np.mod(i - np.floor(j / 2) + 2 * np.mod(j, 2), 3)   # (trois familles : deux voisins n'ont jamais la même)
        if u is None:
            u, sect, fam, pris, cote = u_, s_, m_, biseau >= 0, np.abs(dx)
        else:
            u, sect, fam, cote = np.where(pris, u, u_), np.where(pris, sect, s_), np.where(pris, fam, m_), np.where(pris, cote, np.abs(dx))
    if biais:
        b = np.radians(biais)
        # (un creux sombre de 1,6 px le long du bord de chaque cristal : un demi-trait, là où le cosinus vaut -1)
        u = np.where(u < 1.6, 0, cote * np.cos(b) + Y * np.sin(b))
    return (u + .5 * lam).astype(np.float32), (sect + 6 * fam).astype(np.int64)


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


def colonnes(cx, cy, lam, graine, genre, un=False):
    """Des colonnes qui partent d'un point de fuite : en zigzag, rayées en chevrons (la foudre), ou en langues ondulées
    rayées en pointe (les flammes)."""
    xx, yy = _grille()
    X, Y = xx - cx, yy - cy
    r = np.maximum(np.hypot(X, Y), 1)
    phi = np.arctan2(Y, X)
    j = np.maximum(np.floor(np.log2(r / 420.0)), 0) if genre == 'zigzag' else np.maximum(np.floor(np.log2(r / 520.0)), 0)
    n = {'zigzag': 34, 'flammes': 44}[genre] * 2.0 ** j
    if un:
        # d'un seul tenant : pas de dédoublement, qui cassait les bandes en travers
        j, n = np.zeros_like(r), np.full_like(r, 66)  # (66 : pair pour les chevrons, multiple de 3 pour `bandes`)
    if genre == 'zigzag':
        dev = 34.0 * (_TRI(r / 170.0) - .5)
    else:
        dev = 34.0 * (_TRI(r / 300.0) - .5)  # (des langues en dents droites, plus en vagues)
    a = (phi + dev / r) * n / (2 * np.pi)
    k = np.floor(a)
    t = (a - k - .5) * 2 * np.pi / n * r
    if genre == 'zigzag':
        # des lignes droites d'un bord à l'autre de la colonne, dans le repère de son axe (Keqing R3, 2026-12-27 : « il
        # fallait la rendre plus droite, mais la forme était globalement ok » : elles suivaient des cercles)
        th = np.radians(30.0)
        axe = (k + .5) * 2 * np.pi / n
        R, t = X * np.cos(axe) + Y * np.sin(axe), -X * np.sin(axe) + Y * np.cos(axe)
        u = R * np.cos(th) + np.where(np.mod(k, 2) == 0, 1, -1) * t * np.sin(th)
    else:
        th = np.radians(40.0)
        u = r * np.cos(th) + np.abs(t) * np.sin(th)
    return u, (j * 100000 + np.mod(k, n)).astype(np.int64)


def eclairs(cx, cy, sens, large=92.0, haut=16, lam=5.3):
    """Un pavage d'éclairs (Keqing R3, 2026-12-27 : « la texture du ciel est étrange et pas géométrique ») : des bandes en
    zigzag régulières, toutes pareilles, rayées tour à tour le long du zigzag, en travers et tout droit ; que des lignes
    droites, qui se rejoignent aux angles. `sens` : l'inclinaison des bandes, en degrés."""
    xx, yy = _grille()
    a = np.radians(sens)
    X, Y = (xx - cx) * np.cos(a) + (yy - cy) * np.sin(a), -(xx - cx) * np.sin(a) + (yy - cy) * np.cos(a)
    th = np.radians(38.0)
    zig = large * np.tan(th) * _TRI(X / (2 * large))
    v = (Y + zig) * np.cos(th)
    r = np.floor(v / (haut * lam))
    genre = np.mod(r, 4)
    k = np.floor(X / large)
    u = np.where(genre == 1, (Y - zig) * np.cos(th), np.where(genre == 3, X, v))
    return u, (r * 1000 + k).astype(np.int64)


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


def encre(f, hors, imprime=None):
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
    if imprime is not None:
        # le bord du bandeau, de la goutte et des icônes n'est pas un trait de l'illustration : il laissait une bande vide
        # tout autour (2026-12-27 : « il y a une bordure étrange autour de la nameplate »)
        m[cv2.dilate((imprime > .3).astype(np.uint8), np.ones((17, 17), np.uint8)) > 0] = 0
    cv2.circle(m, (190, 1745), 215, 0, -1)          # le cachet « Shining Soul » : un filigrane, pas l'illustration
    return np.clip(cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(np.float32), (0, 0), 1.3) * 1.5, 0, 1)


def texture(f, perso, decor, elem, lam, sc, graine, imprime=None):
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
    if m == 'rayons':
        u, s = rayons(cx, cy, lam, g)
    elif m in ('cercles', 'arcs'):
        u, s = cercles(cx, cy, lam, g, sc.get('e', 1.0), sc.get('t', 0.0), pur=m == 'arcs')
    elif m == 'spirale':
        u, s = cercles(cx, cy, lam, g, sc.get('e', 1.0), sc.get('t', 0.0), tourne=.42 * (1 if sc.get('dir', 1) > 0 else -1))
    elif m == 'eclats':
        u, s = eclats(cx, cy, lam, g, rng)
    elif m == 'cristaux':
        u, s = cristaux(cx, cy, lam, sc.get('large', 250.0), sc.get('corps', 320.0), sc.get('pointe', 250.0), sc.get('sens', 0.0), sc.get('biais', 0.0))
    elif m == 'losanges':
        u, s = losanges(cx, cy, sc.get('sens', 0), lam)
    elif m == 'hexa':
        u, s = hexa(cx, cy, sc.get('sens', 0), lam)
    elif m in ('zigzag', 'flammes'):
        u, s = colonnes(cx, cy, lam, g, m, bool(sc.get('un')))
    elif m == 'diaphragme':
        u, s = diaphragme(cx, cy, sc.get('base', 220), sc['lames'], sc.get('pas', 22.5), sc.get('origine'), sc.get('elargi', 1.0))
    elif m == 'anneaux':
        u, s = anneaux(cx, cy, sc.get('large', 37.8), sc.get('dec', 0.0), sc.get('pas', 22.5))
    elif m == 'eclairs':
        u, s = eclairs(cx, cy, sc.get('sens', 0), lam=lam)
    else:
        u, s = mosaique(th, lam, g, rng)
    u = np.asarray(u, np.float32)
    co = np.cos(2 * np.pi * u / lam)
    gy, gx = np.gradient(u)
    sens = np.arctan2(gy, gx) + np.pi / 2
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
    lignes = np.clip((co - .02) / .62, 0, 1).astype(np.float32)
    if sc.get('joint'):
        # un filet sombre entre les pièces du pavage et sur leurs arêtes : chacune bien délimitée (cristaux de Chongyun)
        k = int(sc['joint'])
        lignes[cv2.morphologyEx(np.asarray(s, np.float32), cv2.MORPH_GRADIENT, np.ones((k, k), np.uint8)) > 0] = 0
    hors = ((perso == 0) & (decor == 0)).astype(np.uint8)
    lignes *= 1 - encre(f, hors, imprime)
    niveau = ((np.round(np.degrees(sens) / 15) * 15 + 30) % 180) / 180
    niveau = cv2.medianBlur((niveau * 255).astype(np.uint8), 5).astype(np.float32) / 255
    if 'bandes' in sc:
        # un niveau de reflet par bande, à bord net : elles s'allument tour à tour, chacune bien délimitée
        niveau = np.asarray(sc['bandes'], np.float32)[np.mod(s, len(sc['bandes'])).astype(int)]
    return lignes, niveau
