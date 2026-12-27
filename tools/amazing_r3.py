"""Holo « amazing » des R3 qui n'ont pas de scan, d'après la R4 du même personnage (demandé le 2026-12-09, Noëlle R3 :
l'utilisateur n'a pas la carte). Mêmes masques et même rendu que tools/amazing.py (dont il reprend les fonctions) :

  1. personnage et décor : les calques dessinés dans l'outil des masques (tools/detourage.py) : « Personnage », le décor
     au-dessus de lui (« Décor (par-dessus) » et tout calque rangé au-dessus) et celui de derrière (tout calque rangé
     au-dessous : les cristaux derrière le personnage). Pas de gravure sur le décor ;
  2. lineart, comme sur la R4 : le contour est le tracé « Personnage » lui-même (contour_dessine), sauf sous le décor
     qui passe par-dessus ; les traits intérieurs : crêtes sombres de la carte (traits), pas sous le texte ; tous deux
     brillent dans la couleur du trait imprimé (contour-couleur) ; ni gravure ni foil dessous ;
  3. gravure du fond : seulement sur le fond, le motif hexagonal du haut de la R4 (maille_r4 : sa maille, relevée
     sur la gravure de la R4, recalée maille par maille et débarrassée de ce qui n'est pas répété), répété partout ;
  4. gravure du personnage, d'après celle de la R4, un peu moins visible (FORCE_PERSO) : des hachures au pas de la R4
     (am.PERIODE), dans le sens du dessin de chaque morceau (les grosses zones de l'outil, tools/zones.py) ; la jupe
     noire en rayures verticales, plus marquées ; la robe rouge en grille de points sombres (am.GRILLE), d'un seul
     niveau dans le foil ; rien sur le visage, le blanc plus discret ;
  5. foil : le niveau suit la direction des lignes (am.foil).
Les dorures restent celles de tools/dorures.py. Sorties : img/<série>/holo/<carte>(3).<nom>.webp, et leur copie sans
perte dans tools/.cache/masques/ (l'outil des masques les montre) ; affiche la ligne à reporter dans AMAZING (js/app.js).

    python tools/amazing_r3.py [carte…]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amazing as am

W, H = am.W, am.H
FORCE_PERSO = .65  # la gravure du personnage, moins visible qu'en R4 (demandé le 2026-12-09)
# par carte : le visage (x0, y0, x1, y1), pas de gravure dessus
CARTES = {
    'GCG01B-C014': dict(visage=(540, 440, 780, 660)),
}


def calques_r3():
    """Les calques dessinés de la carte (am.CARTE, am.RARETE) : personnage, décor au-dessus, décor derrière (uint8)."""
    d = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin'
    meta = json.loads((d / f'{am.CARTE}({am.RARETE}).json').read_text(encoding='utf-8'))
    ids = [c['id'] for c in meta['calques']]

    def lit(i):
        p = d / f'{am.CARTE}({am.RARETE}).{i}.png'
        if not p.exists():
            return np.zeros((H, W), np.uint8)
        m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    if 'perso' not in ids:
        raise SystemExit(f'{am.CARTE}({am.RARETE}) : pas de calque « Personnage » dessiné')
    k = ids.index('perso')
    perso = lit('perso')
    dessus = np.zeros_like(perso)
    derriere = np.zeros_like(perso)
    for i in ids[k + 1:]:
        dessus |= lit(i)
    for i in ids[:k]:
        derriere |= lit(i)
    return perso, dessus, derriere & (perso == 0)


# ------------------------------------------------------------------ le motif hexagonal du fond de la R4

def _maille(g, ok):
    """Les deux vecteurs de la maille du motif (px), relevés sur l'orientation des lignes (autocorrélation), puis
    affinés sur les lignes elles-mêmes (corrélation de phase entre une fenêtre et la même, une maille plus loin)."""
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 4) for a in (gx * gx, gy * gy, gx * gy))
    z = (jxx - jyy) + 2j * jxy
    coh = np.abs(z) / (jxx + jyy + 1e-6)
    v = (ok > 0) & (coh > .4)
    zn = np.where(v, z / (np.abs(z) + 1e-6), 0)
    n = 2048
    a = np.abs(np.fft.ifft2(np.abs(np.fft.fft2(zn, s=(n, n))) ** 2))
    nv = np.abs(np.fft.ifft2(np.abs(np.fft.fft2(v.astype(np.float32), s=(n, n))) ** 2))
    a = np.fft.fftshift(a / (nv + 1e3))
    c, r = n // 2, 300
    w = a[c - r:c + r + 1, c - r:c + r + 1].copy()
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    w[(np.hypot(yy, xx) < 50) | (yy < 0) | ((yy == 0) & (xx < 0))] = 0  # un demi-plan : chaque vecteur une fois
    pics = []
    for _ in range(12):
        i = np.unravel_index(w.argmax(), w.shape)
        pics.append(np.array([i[1] - r, i[0] - r], np.float64))
        w[max(0, i[0] - 15):i[0] + 16, max(0, i[1] - 15):i[1] + 16] = 0
    va = min(pics[:6], key=lambda p: np.hypot(*p))
    vb = min((p for p in pics if abs(p[0] * va[1] - p[1] * va[0]) > .5 * np.hypot(*p) * np.hypot(*va)), key=lambda p: np.hypot(*p))
    sz = 140
    win = cv2.createHanningWindow((sz, sz), cv2.CV_32F)

    def affine(vec):
        for _ in range(2):
            d = []
            for y in range(20, H - sz - 20, 30):
                for x in range(20, W - sz - 20, 30):
                    m = np.float32([[1, 0, x + vec[0]], [0, 1, y + vec[1]]])
                    pa, oa = g[y:y + sz, x:x + sz], ok[y:y + sz, x:x + sz]
                    pb = cv2.warpAffine(g, m, (sz, sz), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
                    ob = cv2.warpAffine(ok, m, (sz, sz), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                    if oa.mean() < .8 or ob.mean() < .8:
                        continue
                    (dx, dy), rr = cv2.phaseCorrelate(pa * oa, pb * ob, win)
                    if rr > .3:
                        d.append((dx, dy))
            if len(d) < 5:
                break
            vec = vec + np.median(np.array(d), 0)
        return vec
    va, vb = affine(va), affine(vb)
    if abs(va[0]) < abs(vb[0]):
        va, vb = vb, va
    return va, vb


def maille_r4():
    """Une maille du motif hexagonal du fond de la R4 (sa gravure : tools/.cache/masques/<carte>(4).holo.gravure.png),
    à répéter (np.tile) : les mailles entièrement visibles, recalées sur la plus complète, et pour chaque plage la
    maille qui s'accorde le mieux à leur médiane (les rayures d'un cristal, l'ombre d'une orbe, qui ne sont que dans une
    maille, sont écartées ; les lignes restent nettes). Gardée dans tools/.cache/amazing/<carte>.maille-r4.png."""
    out = am.CACHE / f'{am.CARTE}.maille-r4.png'
    src = am.ROOT / 'tools' / '.cache' / 'masques' / f'{am.CARTE}(4).holo.gravure.png'
    scan = src.with_name(f'{am.CARTE}(4).scan.gravure.png')  # (la gravure du scan, gardée par noelle_hexagones.py)
    src = scan if scan.exists() else src
    if out.exists() and out.stat().st_mtime > src.stat().st_mtime:
        return cv2.imread(str(out), 0).astype(np.float32) / 255
    g = cv2.imread(str(src), 0).astype(np.float32) / 255
    ok = cv2.erode((cv2.GaussianBlur(g, (0, 0), 5) > .05).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    va, vb = _maille(g, ok)
    tw, th = int(round(np.hypot(*va))), int(round(np.hypot(*vb)))
    print(f'motif du fond de la R4 : maille ({va[0]:.2f}, {va[1]:.2f}) × ({vb[0]:.2f}, {vb[1]:.2f}) px, '
          f'répétée en {tw} × {th} px')
    p = 24

    def morceau(im, o, inter):
        # (u, v) de la maille → o + u·va/tw + v·vb/th, avec une marge de p px
        m = np.float32([[va[0] / tw, vb[0] / th, 0], [va[1] / tw, vb[1] / th, 0]])
        m[:, 2] = o - m[:, :2] @ np.array([p, p], np.float32)
        return cv2.warpAffine(im, m, (tw + 2 * p, th + 2 * p), flags=inter | cv2.WARP_INVERSE_MAP)
    o0 = np.array([20., 20.])
    mailles = []
    for j in range(-1, int(H / vb[1]) + 2):
        for i in range(-1, int(W / va[0]) + 2):
            o = o0 + i * va + j * vb
            vu = morceau(ok, o, cv2.INTER_NEAREST)
            q = vu[p:-p, p:-p].mean()
            if q > .75:
                mailles.append((q, morceau(g, o, cv2.INTER_LINEAR), vu))
    mailles.sort(key=lambda t: -t[0])
    ref, ref_vu = mailles[0][1], mailles[0][2]
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    pile = []
    for q, mg, vu in mailles:
        (dx, dy), rr = cv2.phaseCorrelate(ref * ref_vu, mg * vu, win)
        if (pile and rr < .2) or abs(dx) > 4 or abs(dy) > 4:
            continue
        m = np.float32([[1, 0, -dx], [0, 1, -dy]])
        mg = cv2.warpAffine(mg, m, mg.shape[::-1], flags=cv2.INTER_LINEAR)
        vu = cv2.warpAffine(vu, m, mg.shape[::-1], flags=cv2.INTER_NEAREST)
        pile.append(np.where(vu > .5, mg, np.nan))
    pile = np.array(pile)
    print(f'  {len(pile)} mailles entièrement visibles, recalées')
    med = np.nan_to_num(np.nanmedian(pile, 0))
    ecarts = [cv2.GaussianBlur(np.where(np.isnan(m), 1e3, (m - med) ** 2).astype(np.float32), (0, 0), 14) for m in pile]
    k = np.argmin(np.array(ecarts), 0)
    t = np.take_along_axis(np.nan_to_num(pile), k[None], 0)[0][p:p + th, p:p + tw]
    t = np.clip(t / np.percentile(t, 99.5), 0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), (t * 255 + .5).astype(np.uint8))
    return t


# ------------------------------------------------------------------ la gravure du personnage

def secteurs(t, K=4):
    """Les secteurs de la maille, par le sens de leurs lignes (0, 28, 90 et 151° sur Noëlle) : k-moyennes sur les pixels
    nets de la maille répétée 3 × 3 (bords périodiques), chaque pixel au sens majoritaire autour de lui, puis les
    morceaux de moins de 300 px rendus à leur voisin. Rend (étiquettes de la maille 3 × 3, sens en degrés, maille 3 × 3)."""
    big = np.tile(t, (3, 3)).astype(np.float32)
    gx = cv2.Sobel(big, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(big, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 4.0) for a in (gx * gx, gy * gy, gx * gy))
    ligne = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180
    nette = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6) > .5
    z = np.stack([np.cos(np.radians(2 * ligne[nette])), np.sin(np.radians(2 * ligne[nette]))], 1).astype(np.float32)
    _, _, cen = cv2.kmeans(z, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3), 5, cv2.KMEANS_PP_CENTERS)
    sens = (np.degrees(np.arctan2(cen[:, 1], cen[:, 0])) / 2) % 180
    print('maille : sens des lignes ' + ', '.join(f'{a:.0f}°' for a in sorted(sens)))
    lab = np.argmin(np.abs(((ligne[..., None] - sens[None, None]) + 90) % 180 - 90), 2)
    votes = np.stack([cv2.GaussianBlur(((lab == k) & nette).astype(np.float32), (0, 0), 5) for k in range(K)], 2)
    lab = np.argmax(votes, 2)
    for _ in range(2):
        for k in range(K):
            _, cc, st, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), 4)
            petits = np.isin(cc, np.nonzero(st[:, 4] < 300)[0]) & (cc > 0)
            if petits.any():
                v = votes.copy()
                v[..., k] = -1
                lab = np.where(petits, np.argmax(v, 2), lab)
    return lab, sens, big


def maille_nette(t):
    """La maille redessinée au propre (relevé le 2026-12-09 : « des taches étranges sur mes hexagones » : la maille
    relevée sur la R4 garde par endroits un gris flou où les lignes s'effacent, l'ombre d'une orbe ou d'un cristal
    restée dans la médiane, répété à chaque hexagone ; à la frontière des secteurs, am.foil y laissait aussi des
    miettes d'un autre niveau). Dans chaque secteur (secteurs()), des lignes droites et parallèles : sens, pas et phase
    ajustés sur le cœur du secteur dans la maille de la R4 ; leur épaisseur, celle de la R4 (même clarté moyenne).
    Rend (la maille, son foil : un niveau par sens, bien séparés), à répéter ; cache <carte>.maille-r4-nette.png."""
    th, tw = t.shape
    lab, sens, big = secteurs(t)
    yy, xx = np.mgrid[0:3 * th, 0:3 * tw].astype(np.float32)
    cos = np.zeros_like(big)
    centre = np.zeros(big.shape, bool)
    centre[th:2 * th, tw:2 * tw] = True
    pas = np.arange(6.0, 7.6, .02)
    for k in range(len(sens)):
        n, cc, _, _ = cv2.connectedComponentsWithStats((lab == k).astype(np.uint8), 4)
        for i in range(1, n):
            m = cc == i
            if not (m & centre).any():
                continue
            coeur = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if coeur.sum() < 80:
                coeur = m
            v = big[coeur] - big[coeur].mean()
            best = (0, 0, 0, 0)
            for da in np.arange(-3, 3.01, .5):
                a = np.radians(sens[k] + da)
                d = -xx[coeur] * np.sin(a) + yy[coeur] * np.cos(a)
                ph = np.exp(-2j * np.pi * d[None] / pas[:, None])
                amp = np.abs(ph @ v)
                j = int(np.argmax(amp))
                if amp[j] > best[0]:
                    best = (amp[j], a, pas[j], np.angle(ph[j] @ v))
            _, a, p, phi = best
            d = -xx[m] * np.sin(a) + yy[m] * np.cos(a)
            cos[m] = np.cos(2 * np.pi * d / p + phi)
    cos = cos[th:2 * th, tw:2 * tw]
    # l'épaisseur des lignes : la même clarté moyenne que la maille de la R4
    seuils = np.linspace(-.9, .9, 91)
    moy = [np.clip((cos - s0) / .5, 0, 1).mean() for s0 in seuils]
    s0 = seuils[int(np.argmin(np.abs(np.array(moy) - float(t.mean()))))]
    nette = np.clip((cos - s0) / .5, 0, 1).astype(np.float32)
    niveau = (np.argsort(np.argsort(sens)) + .5) / len(sens)
    foil = cv2.GaussianBlur(niveau[lab][th:2 * th, tw:2 * tw].astype(np.float32), (0, 0), .7)
    return nette, foil


def rayures(angle, periode, ox=0., oy=0.):
    """Des lignes gravées (0 à 1) : parallèles à la direction angle (radians), au pas periode."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = (xx - ox) * -np.sin(angle) + (yy - oy) * np.cos(angle)
    s = .5 + .5 * np.cos(2 * np.pi * d / periode)
    return np.clip((s - .3) / .4, 0, 1)


def sens_des_zones(f, zones, dedans):
    """Le sens du dessin de chaque zone (tenseur de structure de la carte, sur la zone) : une image d'angles (radians,
    direction des lignes) et la liste des zones gardées."""
    l = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(l, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 2) for a in (gx * gx, gy * gy, gx * gy))
    ang = np.zeros((H, W), np.float32)
    for z in np.unique(zones[dedans > 0]):
        m = (zones == z) & (dedans > 0)
        if m.sum() < 200:
            continue
        a, b, c = jxx[m].sum(), jyy[m].sum(), jxy[m].sum()
        # le gradient dominant est à .5·atan2(2c, a − b) ; les lignes du dessin lui sont perpendiculaires
        ang[m] = .5 * np.arctan2(2 * c, a - b) + np.pi / 2
    return ang


def main():
    am.doux()
    cartes = sys.argv[1:] or list(CARTES)
    for cid in cartes:
        am.CARTE, am.RARETE = cid, 3
        am.VISAGE = CARTES[cid]['visage']
        une(cid)


def une(cid):
    f = am.face()
    perso, decor, derriere_p = calques_r3()
    decor_tout = np.maximum(decor, derriere_p)
    print(f'{cid}(3) : personnage {int(perso.sum())} px, décor par-dessus {int(decor.sum())} px, derrière {int(derriere_p.sum())} px')
    texte = am.calque('texte')
    do_p = am.ROOT / 'img' / cid.split('-')[0] / 'holo' / f'{cid}(3).dorure.webp'
    do = cv2.imread(str(do_p), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32) / 255 if do_p.exists() else np.zeros((H, W), np.float32)
    autres = cv2.dilate(np.maximum.reduce([am.calque('pv'), am.calque('icones'), (do > .3).astype(np.float32)]), np.ones((5, 5)))
    dessus = 1 - autres

    # lineart : le tracé « Personnage », pas sous le décor qui passe par-dessus ; les traits intérieurs, pas sous le texte
    sous_decor = cv2.GaussianBlur(cv2.dilate(decor, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
    ct = am.contour_dessine(perso) * (1 - sous_decor)
    zone_tr = cv2.dilate(perso, np.ones((9, 9), np.uint8)) * (cv2.dilate(texte, np.ones((9, 9))) < .3) * (decor == 0)
    tr = am.traits(f, f, zone_tr.astype(np.uint8), ct, decor_tout, np.zeros((H, W), np.float32), bloc_texte=None)
    print(f'lineart : contour {int((ct > .5).sum())} px, traits {int((tr > .5).sum())} px')
    lineart = cv2.GaussianBlur(cv2.dilate((np.maximum(ct, tr) > .2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .8)
    loin_traits = cv2.GaussianBlur(1 - cv2.dilate((np.maximum(ct, tr) > .2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1)

    # le fond : le motif hexagonal de la R4, répété
    t, fm = maille_nette(maille_r4())
    th, tw = t.shape
    fond = np.tile(t, (H // th + 2, W // tw + 2))[:H, :W]
    hors_perso = 1 - cv2.GaussianBlur(np.maximum(perso, decor_tout).astype(np.float32), (0, 0), 1.5)
    g_fond = fond * hors_perso

    # le personnage, d'après la R4 : hachures dans le sens de chaque morceau, jupe noire, robe rouge
    dans = (perso > 0) & (decor == 0)
    zp = am.ROOT / 'tools' / '.cache' / 'zones' / f'{cid}(3).gros.png'
    zi = cv2.imread(str(zp))
    zones = zi[..., 2].astype(np.int32) + 256 * zi[..., 1].astype(np.int32)
    ang = sens_des_zones(f, zones, dans.astype(np.uint8))
    # une famille de lignes par sens (8 sens) : les lignes d'une zone sont droites, d'un seul tenant
    hach = np.zeros((H, W), np.float32)
    q = np.round(((ang % np.pi) / np.pi) * 8).astype(int) % 8
    for k in range(8):
        m = (q == k) & dans
        if m.any():
            hach[m] = rayures(k * np.pi / 8, am.PERIODE)[m]
    noire = cv2.GaussianBlur((am.robe_noire(f) & dans).astype(np.float32), (0, 0), 3)
    hach = hach * (1 - noire) + rayures(np.pi / 2, am.PERIODE) * noire * 1.0
    # la grille de points, seulement sur la robe (demandé le 2026-12-09 : pas sur les rubans, qui gardent leurs traits) :
    # les rubans du nœud sont d'un cramoisi plus saturé que la robe (saturation médiane ~200 contre 140 à 166) ; par
    # grosse zone de l'outil, les morceaux de rouge saturés ou petits sont rendus aux hachures
    rr = am.robe_rouge(f, perso, texte)
    sat = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1]
    for k in np.unique(zones[rr > 0]):
        m = (zones == k) & (rr > 0)
        if np.median(sat[m]) > 185 or m.sum() < 1000:
            rr[m] = 0
    rouge = cv2.GaussianBlur(cv2.erode(rr, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    somme = np.cos(2 * np.pi * xx / am.GRILLE) + np.cos(2 * np.pi * yy / am.GRILLE)
    maille = np.clip((somme + 1.3) / .8, 0, 1)
    lum, _, chroma = am.lab(f, 2.0)
    blanc = cv2.GaussianBlur(((lum > 205) & (chroma < 12) & dans).astype(np.float32), (0, 0), 4)
    vis = am.visage(f, perso)
    robe = hach * (.55 + .45 * noire) * (1 - .4 * blanc) * (1 - vis)
    robe = robe * (1 - rouge) + maille * .85 * rouge
    dans_perso = cv2.GaussianBlur(dans.astype(np.float32), (0, 0), 1.5)
    g_perso = robe * loin_traits * dans_perso * FORCE_PERSO

    # le lineart par la texture (demandé le 2026-12-10 : la méthode de Xingqiu R3, amazing_faces.lineart_texture, sur
    # toutes les R3 et R4) : sur la bande du contour et des traits, la texture de dessous (les hachures de chaque
    # zone), à la couleur de ce qu'ils bordent ; ni gravure ni foil dessous
    import amazing_faces as af
    libre_t = (1 - cv2.dilate(texte, np.ones((5, 5)))) * dessus
    cc = am.couleur_trait(f, np.maximum(ct, tr) * dessus)
    ct, tr, cc, bande_l = af.lineart_pose(f, ct * dessus, tr * dessus, perso, vis, am.PERIODE, libre_t, cc, tissu=hach * dans, v={})
    lineart = np.maximum(lineart, bande_l)
    sans_decor = 1 - cv2.GaussianBlur(decor_tout.astype(np.float32), (0, 0), 1.5)
    gravure = np.maximum(g_fond, g_perso) * dessus * (1 - lineart) * np.maximum(sans_decor, dans_perso)
    am.sauve(gravure * (1 - dans_perso), 'gravure')
    am.sauve(gravure * dans_perso * (1 - rouge), 'gravure-perso')
    am.sauve(gravure * dans_perso * rouge, 'gravure-maille')  # la grille de la robe rouge, dorée partout (.am-gm)
    # le foil : sur le fond, celui de la maille, propre et répété (maille_nette) ; sur le personnage, am.foil
    foil_fond = np.tile(fm, (H // th + 2, W // tw + 2))[:H, :W]
    foil = am.foil(gravure.astype(np.float32), (noire > .5).astype(np.uint8)) * dans_perso + foil_fond * (1 - dans_perso)
    am.sauve(foil * (1 - rouge) * (1 - lineart), 'gravure-foil')
    am.sauve(ct * dessus, 'contour')
    am.sauve_couleur(cc, 'contour-couleur')
    am.sauve(tr * dessus, 'traits')
    am.sauve(np.zeros((H, W), np.float32), 'aretes')
    am.garde(perso.astype(np.float32), 'silhouette')
    am.garde(decor_tout.astype(np.float32), 'cristaux')
    # couleurs pour AMAZING (js/app.js) : jaune dominant de la carte, couleur du décor
    lum, teinte, chroma = am.lab(f)
    libre = (texte < .3) & (autres < .5)
    jaunes = (teinte > 70) & (teinte < 100) & (chroma > 35) & libre & (perso == 0)
    jd = np.median(f[jaunes].reshape(-1, 3), axis=0)[::-1]
    c_dec = np.median(f[(decor_tout > 0) & libre].reshape(-1, 3), axis=0)[::-1]
    hexa = lambda c: '#' + ''.join(f'{int(v):02x}' for v in c)
    print(f"AMAZING : ['{cid}#3', '{hexa(jd)},{hexa(c_dec)},cmt']")


if __name__ == '__main__':
    main()
