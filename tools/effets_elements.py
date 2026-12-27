"""Les effets brillants des calques d'élément (feu, foudre, glace, roche, vent, eau, feuilles) autour des personnages.

Demandé le 2026-12-22 : « sur les personnages essaye un peu de faire des effets sur les calques où on a des éléments
style du feu, de la foudre, ça doit être shiny un peu comme quand on a fait en mode eau les épées aquatiques de Xingqiu
ou les cristaux brillants de Noëlle ». Ce que les deux modèles ont, et que les effets d'office n'avaient pas :
  une arête brillante au bord de chaque forme (pas là où le personnage ou une icône la coupe) ;
  des lignes qui suivent la forme (avant : droites, le long de son grand axe, même dans une flamme courbe) ;
  des facettes qui s'allument une par une quand on bouge la carte (glace, roche, feuilles : pas de lumière avant).
Appelé par amazing_faces.py ; Noëlle, Xingqiu et Chongyun gardent leurs effets à eux."""
import cv2
import numpy as np

H, W = 1920, 1376
_trait = lambda d: np.clip((np.cos(2 * np.pi * d) - .35) / .5, 0, 1)
from textures_scene import eclairs

_TRI = lambda t: 2 * np.abs(t - np.floor(t + .5))


def _dist(z):
    return cv2.distanceTransform(z.astype(np.uint8), cv2.DIST_L2, 5)


def facettes(zone, zones_imprimees, rng, pas):
    """Les facettes d'un cristal : les plans imprimés (zones de l'illustration), les grands refendus par un pavage."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = np.meshgrid(np.arange(pas / 2, W, pas), np.arange(pas / 2, H, pas))
    gx = np.clip(gx + rng.uniform(-.45, .45, gx.shape) * pas, 0, W - 1).astype(np.int32)
    gy = np.clip(gy + rng.uniform(-.45, .45, gy.shape) * pas, 0, H - 1).astype(np.int32)
    g = np.ones((H, W), np.uint8)
    g[gy, gx] = 0
    cel = cv2.distanceTransformWithLabels(g, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1].astype(np.int64)
    fac = cel if zones_imprimees is None else zones_imprimees.astype(np.int64) * 100000 + cel
    fac = np.where(zone > 0, fac + 1, 0)
    ids, inv = np.unique(fac, return_inverse=True)
    inv = inv.reshape(fac.shape).astype(np.int32)
    # les miettes (moins de 160 px) prennent la facette voisine
    nb = np.bincount(inv.ravel())
    petite = (nb < 160)[inv] & (zone > 0)
    if petite.any():
        src = (petite | (zone == 0)).astype(np.uint8)
        if (src == 0).any():
            _, pr = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(src == 0)
            t = np.zeros(int(pr.max()) + 1, np.int32)
            t[pr[ys, xs]] = inv[ys, xs]
            inv = np.where(petite, t[pr], inv)
    return inv


SOUS_TEXTE = {}  # où l'illustration a été reconstituée sous le texte (amazing_faces.sans_texte), par la carte en cours


def foudre_pleine(f, zone, plein, lam, devant):
    """La foudre de Keqing (2026-12-27 : « il faut que les parties claires soient shiny et pas les parties sombres de la
    foudre ») : la brillance suit la clarté imprimée, partout dans la forme dessinée : pleine sur le clair, rien sur
    l'aura violette, à moitié sur les éclairs sombres de derrière, en dégradé entre les deux. Donc ni ligne au bord ni au milieu (« fix les
    doubles contours en haut »), et le clair est rempli jusqu'aux pointes (« la foudre va pas bien remplir tout en bas à
    droite »). Dedans, de fines hachures brisées, droites. Rend (texture, lumière)."""
    L = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) / 2.55
    # la limite du clair (L) : devant, l'aura est à 64-77 et l'éclair à plus de 90 ; derrière, 15-45 et 60 et plus
    bas, haut = (77, 90) if devant else (46, 64)
    c = np.clip((L - bas) / (haut - bas), 0, 1) * zone
    clair = cv2.GaussianBlur(c, (0, 0), 1.0)
    if 't' in SOUS_TEXTE:
        # (sous le texte et entre ses lignes, la couleur n'est qu'approchée : un dégradé plus large)
        w = cv2.GaussianBlur(cv2.dilate(SOUS_TEXTE['t'], np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 6)
        large = cv2.GaussianBlur(c, (0, 0), 7) / (cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 7) + 1e-3)
        clair = clair * (1 - w) + np.clip(large * 1.5 - .25, 0, 1) * w
    if not devant:
        # (les éclairs sombres du haut : un peu quand même, « mets un peu de shiny dans la foudre en haut », puis « un
        # peu plus brillant la foudre du layer décor back » : plancher de .5 à .62, et l'ensemble à 120 %, ce qui
        # rattrape une part du recul des effets de derrière)
        clair = np.clip(np.maximum(clair, .62) * 1.2, 0, 1.2)
    clair = clair * cv2.GaussianBlur(zone.astype(np.float32), (0, 0), .7)
    lg = _trait(eclairs(688, 960, -24, large=46.0, haut=9, lam=lam)[0] / lam)
    return np.clip(.95 * clair * (.74 + .26 * lg), 0, 1), np.clip(.9 * clair * (.6 + .4 * lg), 0, 1)


def effet(f, zone, plein, lam, style, zones_imprimees, parcours, graine, pleine=None):
    """`zone` : les formes ; `plein` : ce qui les prolonge sans être leur bord (le personnage devant elles, le texte, les
    icônes) ; `parcours` : la phase le long de chaque forme (phase_de_la_foudre). Rend (texture 0 à 1, lumière 0 à 1 :
    là où passe la lumière qui bouge, sa phase 0 à 1)."""
    rng = np.random.default_rng(graine)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    zone = zone.astype(np.uint8)
    if pleine is not None:  # (la foudre pleine de Keqing : « devant » ou « derriere »)
        t, lu = foudre_pleine(f, zone, plein, lam, pleine == 'devant')
        return t.astype(np.float32), lu.astype(np.float32), parcours.astype(np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB).astype(np.float32)
    q = np.percentile(lab[..., 0][zone > 0], [30, 99])
    clair = np.clip((lab[..., 0] - q[0]) / (q[1] - q[0] + 1e-6), 0, 1)
    d = _dist(zone | plein.astype(np.uint8))
    ds = cv2.GaussianBlur(d, (0, 0), 2.0)
    # l'arête : 3 à 4 px au bord, et une lueur qui s'éteint vers l'intérieur
    arete = np.clip((4.2 - np.abs(d - 1.8)) / 2.2, 0, 1) * (d < 6)
    lueur = .5 * np.exp(-d / 7.0)
    if style in ('glace', 'cristal'):
        fac = facettes(zone, zones_imprimees, rng, 86.0 if style == 'glace' else 104.0)
        n = int(fac.max()) + 1
        nb = np.maximum(np.bincount(fac.ravel(), minlength=n), 1)
        mx, my = (np.bincount(fac.ravel(), a.ravel(), minlength=n) / nb for a in (xx, yy))
        dx, dy = xx - mx[fac].astype(np.float32), yy - my[fac].astype(np.float32)
        sxx, syy, sxy = (np.bincount(fac.ravel(), a.ravel(), minlength=n) / nb for a in (dx * dx, dy * dy, dx * dy))
        ang = (.5 * np.arctan2(2 * sxy, sxx - syy) + np.radians(rng.choice([0, 0, 30, -30], n))).astype(np.float32)
        u = -dx * np.sin(ang[fac]) + dy * np.cos(ang[fac])
        # chaque plan a son éclat ; l'arête entre deux plans brille ; les lignes de clivage restent légères
        ton = rng.uniform(.12, .46, n).astype(np.float32)[fac]
        fente = (cv2.morphologyEx(fac.astype(np.float32), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.float32)
        fente = np.clip(cv2.GaussianBlur(fente, (0, 0), .8) * 1.5, 0, 1) * (d > 3)
        tex = np.maximum.reduce([ton, .42 * _trait(u / lam) + .12, .85 * fente, .55 * clair ** 1.3])
        phase = rng.random(n).astype(np.float32)[fac]
        # la lumière prend toute la facette, en dégradé : un éclat, pas un aplat
        t = np.clip(.5 + (dx * .7 + dy * .7) / (2.2 * np.sqrt(nb[fac]).astype(np.float32) + 1), 0, 1)
        lum = np.maximum(.45 + .4 * t, fente)
    elif style == 'feuille':
        n, lbl, st, cen = cv2.connectedComponentsWithStats(zone, 8)
        u, v = np.zeros((H, W), np.float32), np.full((H, W), 99, np.float32)
        for i in range(1, n):
            if st[i][4] < 50:
                continue
            x0, y0, w, h = st[i][:4]
            sl = (slice(y0, y0 + h), slice(x0, x0 + w))
            m = lbl[sl] == i
            yi, xi = np.nonzero(m)
            _, vecs = cv2.PCACompute(np.stack([xi, yi], 1).astype(np.float32), mean=None)
            ax = vecs[0]
            X, Y = xx[sl] - cen[i][0], yy[sl] - cen[i][1]
            u[sl] = np.where(m, X * ax[0] + Y * ax[1], u[sl])
            v[sl] = np.where(m, -X * ax[1] + Y * ax[0], v[sl])
        grande = np.maximum(st[:, 2], st[:, 3])[lbl] > 330          # une traînée, pas une feuille : elle suit sa forme
        nerv = np.maximum(_trait((.57 * u - .82 * np.abs(v)) / lam), (np.abs(v) < 1.6).astype(np.float32))
        lg = np.where(grande, _trait(ds / (1.25 * lam)), nerv)
        tex = np.maximum.reduce([lg * (.55 + .35 * clair), clair ** 1.4, .24 + .3 * lueur])
        phase = np.where(grande, parcours, np.mod(rng.random(n).astype(np.float32)[lbl] + .18 * (v > 0), 1))
        lum = np.maximum.reduce([lg, .35 + .5 * clair, arete])
    else:
        if style == 'feu':
            # des langues emboîtées : les courbes d'égale distance au bord, froissées, de plus en plus vives vers le cœur
            ride = 1.8 * np.sin(2 * np.pi * (xx * .6 + yy * .8) / 47 + 1.1 * np.sin(yy / 31)) * np.clip(ds / 12, 0, 1)
            lg = _trait((ds + ride) / (1.35 * lam))
            coeur = np.clip((ds - 6) / 26, 0, 1)
            tex = np.maximum.reduce([lg * (.6 + .4 * np.maximum(clair, coeur)), clair ** 1.2, .26 + .26 * coeur])
            phase = np.mod(parcours * 1.0 + ds / 95.0, 1)            # le front de lumière monte en pointe
        elif style == 'foudre':
            # l'âme de l'éclair (la crête de la forme) brille, des brisures la longent
            crete = np.clip((ds - cv2.GaussianBlur(ds, (0, 0), 4.5)) / 1.1, 0, 1) * (ds > 2)
            zig = 1.9 * (_TRI((xx * .8 + yy * .6) / 41) - .5) + 1.4 * (_TRI((xx * .5 - yy * .87) / 29) - .5)
            lg = _trait((ds + zig * np.clip(ds / 8, 0, 1)) / (1.15 * lam))
            tex = np.maximum.reduce([lg * (.5 + .4 * clair), crete, clair ** 1.2, .2 + .3 * lueur])
            lg = np.maximum(lg, crete)
            phase = parcours
        elif style == 'vent':
            lg = _trait(ds / (1.7 * lam))
            rafale = np.clip(np.sin(2 * np.pi * ds / (6.5 * lam) + 1.2), 0, 1) ** 3
            tex = np.maximum.reduce([.75 * lg, rafale * .9, clair ** 1.3, .2 + .3 * lueur])
            phase = np.mod(parcours + .22 * np.floor(ds / (3.4 * lam)), 1)   # les filets ne passent pas ensemble
        else:  # eau : des filets qui suivent la forme, ondulés, et le réseau des caustiques d'Xingqiu
            onde = 2.2 * np.sin(2 * np.pi * (xx * .7 - yy * .7) / 53) * np.clip(ds / 10, 0, 1)
            lg = _trait((ds + onde) / (1.2 * lam))
            pas = 34
            gx, gy = np.meshgrid(np.arange(0, W, pas), np.arange(0, H, pas))
            gx = np.clip(gx + rng.uniform(-.42, .42, gx.shape) * pas, 0, W - 1).astype(np.int32)
            gy = np.clip(gy + rng.uniform(-.42, .42, gy.shape) * pas, 0, H - 1).astype(np.int32)
            g = np.ones((H, W), np.uint8)
            g[gy, gx] = 0
            c = cv2.distanceTransformWithLabels(g, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1].astype(np.float32)
            c = cv2.remap(c, xx + 5 * np.sin(yy / 17), yy + 5 * np.sin(xx / 13), cv2.INTER_NEAREST)
            web = cv2.GaussianBlur((cv2.morphologyEx(c, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.float32), (0, 0), .9)
            web = np.clip(web * 1.35, 0, 1) * (ds > 5)
            lg = np.maximum(.8 * lg, web)
            tex = np.maximum.reduce([lg * (.65 + .3 * clair), clair ** 1.3, .28 + .2 * lueur])
            phase = np.mod(parcours + ds / 140.0, 1)
        lum = np.maximum.reduce([lg, clair ** 1.2, .8 * arete])
    tex = np.maximum.reduce([tex, arete, lueur])
    return np.clip(tex, 0, 1).astype(np.float32), np.clip(lum, 0, 1).astype(np.float32), phase.astype(np.float32)


def couleur(bgr, style):
    """La couleur du métal irisé : celle du décor imprimé, plus lumineuse et plus vive pour ce qui éclaire (le feu, la
    foudre), un peu plus claire pour le reste."""
    lab = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    mini, vif = {'feu': (165, 1.25), 'foudre': (175, 1.2), 'glace': (190, 1.1), 'cristal': (175, 1.2)}.get(style, (165, 1.12))
    lab = np.array([max(lab[0], mini), 128 + (lab[1] - 128) * vif, 128 + (lab[2] - 128) * vif])
    return cv2.cvtColor(np.uint8([[np.clip(lab, 0, 255)]]), cv2.COLOR_LAB2BGR)[0, 0]
