"""Holo « amazing » d'une R4, d'après le scan de la vraie carte (essai sur Noëlle R4, demandé le 2026-12-08).

Comme le holo « amazing rare » de poke-holo.simey.me (sa technique, pas son code, sous GPL, ni ses images) : une
gravure (la vraie, relevée sur les scans), des paillettes et une brillance dans le jaune dominant de la carte (pas
d'arc-en-ciel, demandé le 2026-12-08), avec la lumière de la souris. En plus : le contour du personnage, lisse et
continu comme un sertissage, ses traits intérieurs principaux (brillants mais légers), et l'arête imprimée des
cristaux triangulaires et le disque des orbes jaunes, rendus brillants (pas redessinés ; leur intérieur reste tel quel).

Deux scans à 1200 dpi, recalés sur la face @2x (homographie SIFT), en 1376 × 1920 (deux fois la face @2x) :
  - la face de la R4 (SCAN, avec le texte) : la gravure y est plus faible, sous une fine toile, mais au même endroit
    que sur le dos, sauf les points de la jupe et les rayures des orbes, qu'elle n'a pas (relevé le 2026-12-08) ;
  - son dos (DOS, l'illustration sans texte) : la même gravure, nette (fond en nid d'abeilles d'hexagones
    concentriques, rayures propres à chaque cristal, arcs du tablier) ; sert aussi aux détourages.
Étapes :
  1. gravure : le dos filtré (passe-bande), puis un banc de filtres de Gabor à la période des traits gravés (6,7 px
     ici), en convolution normalisée (les traits du dessin et le bord du scan ne comptent pas : leurs trous sont
     comblés, au bord de la carte par un filtre large qui prolonge les rayures, sans trait ni coupure) : la phase du
     meilleur filtre donne des traits propres ; leur force suit celle de la gravure sur la face ; sur le personnage,
     seulement où la face en montre une nettement ; sur la robe, les rayures du dos dans une maille à trous en losange (partie noire) et la maille du dos (MAILLE,
     partie rouge) ; sur le
     personnage, dans un masque à part (gravure-perso), pour un reflet plus discret ; pas
     sur les orbes ni sous ce qui est imprimé par-dessus (texte, goutte, nom, icônes) ;
  2. personnage : isnetis et BiRefNet sur le dos ; pour le contour, plus le ruban de droite (rose) et la jambe qui
     passe entre deux cristaux (JAMBE_VUE, resserrée par GrabCut) ; la jambe derrière les cristaux n'a pas de contour ;
  3. cristaux et orbes, sur la face (la vraie carte) : leur teinte jaune ; en bas, où le sol a la même teinte, les
     arêtes du dos ; leurs arêtes : le trait clair imprimé de la face, sur toute son épaisseur ;
  4. traits intérieurs : crêtes sombres (Hessienne) de la face, nette, et du dos sous le bloc de texte, hors des
     aplats sombres (plis de la jupe noire) et loin du contour et des cristaux.
Ce qui est imprimé par-dessus le cache : texte (seulement l'encre, là où la face diffère du dos), goutte, nom, icônes.

Sorties (img/<série>/holo/<carte>(4).<nom>.webp, masques en alpha, 1376 × 1920) : gravure (en gris), contour,
traits, aretes ; et css/paillettes.webp (une tuile de paillettes, dessinée au hasard). Affiche les couleurs à reporter
dans AMAZING (js/app.js). Intermédiaires dans tools/.cache/amazing/.

    python tools/amazing.py [--refaire]

Demande numpy, OpenCV, Pillow et onnxruntime (personnage.py).
"""
import argparse
import ctypes
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / 'tools' / '.cache' / 'amazing'
W, H = 1376, 1920
Image.MAX_IMAGE_PIXELS = None

CARTE = 'GCG01B-C014'
# la face de la R4 (scannée le 2026-12-08) : la gravure, là où elle est vraiment
SCAN = Path.home() / 'Pictures' / 'Numérisations' / 'Numérisation_20261208 (2).png'
ROGNE = (3480, 4980, 6820, 9500)  # la carte dans le scan (x0, y0, x1, y1), avec une marge
# son dos (l'illustration sans texte) : pour les détourages et les traits sous le texte
DOS = Path.home() / 'Pictures' / 'Numérisations' / 'Numérisation_20261205 (7).png'
ROGNE_DOS = (1325, 5068, 4398, 9357)
# période des traits gravés, en px à 1376 de large (14,5 px sur le scan à 1200 dpi)
PERIODE = 6.7
# (en 1376 × 1920) jambes sous la jupe, que les détourages ne prennent pas : pour la gravure et les traits
JAMBES = [[(250, 1400), (490, 1400), (490, 1660), (400, 1760), (340, 1920), (200, 1920), (240, 1700)],
          [(830, 1450), (1020, 1450), (1070, 1920), (880, 1920)]]
# la jambe qui passe entre deux cristaux (cuisse et genouillère), avec contour ; l'autre est derrière les cristaux
JAMBE_VUE = [(898, 1290), (958, 1290), (962, 1480), (992, 1500), (996, 1600), (965, 1650), (955, 1720),
             (912, 1720), (893, 1640), (888, 1500)]  # resserrée sur les vrais bords par GrabCut
RUBAN = (1000, 740, 1300, 1060)  # le ruban rose de droite, que les détourages ne prennent pas
# isnetis prend le grand cristal et le sol en bas à droite
HORS_PERSO = [(990, 1290), (1376, 1560), (1376, 1920), (1000, 1920), (980, 1500)]
ISNETIS_JUSQUA = 1560  # sous cette ligne, seul BiRefNet
SOL_DES = 1450  # sous cette ligne, le sol a la teinte des cristaux
# arêtes que la détection ne prend pas : un départ le long du trait (seul ce qui est vraiment clair s'allume) ;
# le trait fin du cristal qui part de la robe noire et passe derrière le « 2 » du texte
ARETES_EN_PLUS = [((425, 1348), (150, 1465))]
NOIR_DES = 1085  # la partie noire de la robe, sous la ceinture
# texture de la partie rouge de la robe, relevée sur le dos (spectre, le 2026-12-08) : ondes (période en px, angle en °, poids)
MAILLE = [(12.8, 0, 1.0), (12.8, 90, 1.0), (9.05, 45, .6), (9.05, 135, .6)]  # partie rouge : maille claire, points sombres
RAYURES = [(6.7, 6, 1.0), (14.1, 84, .3)]  # partie noire : rayures fines presque verticales
BLOC_TEXTE = (60, 1405, 1300, 1890)
# repère de l'utilisateur (688 × 960, demandé le 2026-12-08) : en vert, les éclats clairs des cristaux du bas à droite à
# remplir (sur toute leur largeur) ; seulement cette zone, ceux de gauche sont bien faits par la détection
REPERE = CACHE / f'{CARTE}.repere.webp'
ECLATS_ZONE = (880, 1300)  # x, y : en bas à droite  # sous le texte, les traits viennent du scan


def doux():
    """Priorité basse (l'utilisateur joue à côté)."""
    if sys.platform == 'win32':
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)


def face():
    f = cv2.imread(str(ROOT / 'img' / CARTE.split('-')[0] / f'{CARTE}(4)@2x.webp'))
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)


def calque(nom):
    p = ROOT / 'tools' / '.cache' / 'masques' / f'{CARTE}(4).{nom}.png'
    return cv2.resize(cv2.imread(str(p), 0), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def poly(points):
    m = np.zeros((H, W), np.uint8)
    for p in points:
        cv2.fillPoly(m, [np.array(p, np.int32)], 1)
    return m


def lab(im, flou=1.0):
    l = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), flou), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = l[..., 1] - 128, l[..., 2] - 128
    return l[..., 0], np.degrees(np.arctan2(b, a)), np.hypot(a, b)


def composantes(m, garde):
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return np.isin(lbl, [i for i in range(1, n) if garde(st[i])]).astype(np.uint8)


def recale(chemin, rogne, nom, refaire):
    """Un scan recalé sur la face (1376 × 1920) et son passe-bande (la gravure brute)."""
    out, bp_out = CACHE / f'{CARTE}.{nom}.png', CACHE / f'{CARTE}.{nom}.passe-bande.npy'
    if out.exists() and bp_out.exists() and not refaire:
        return cv2.imread(str(out)), np.load(bp_out)
    scan = np.asarray(Image.open(chemin).convert('RGB').crop(rogne))[..., ::-1].copy()
    f = face()
    k = W / scan.shape[1]
    petit = cv2.resize(scan, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(8000)
    gris = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 1.2)
    k1, d1 = sift.detectAndCompute(gris(petit), None)
    k2, d2 = sift.detectAndCompute(gris(f), None)
    bons = [a for a, b in cv2.BFMatcher().knnMatch(d1, d2, k=2) if a.distance < .75 * b.distance]
    p1 = np.float32([k1[a.queryIdx].pt for a in bons])
    p2 = np.float32([k2[a.trainIdx].pt for a in bons])
    hm, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0, maxIters=20000, confidence=.999)
    print(f'recalage ({nom}) : {int(inl.sum())} points sur {len(bons)}')
    hf = hm @ np.diag([k, k, 1.0])
    reg = cv2.warpPerspective(cv2.GaussianBlur(scan, (0, 0), 1.0), hf, (W, H), flags=cv2.INTER_LINEAR)
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bp = cv2.GaussianBlur(g, (0, 0), 2.2) - cv2.GaussianBlur(g, (0, 0), 12)
    bp = cv2.warpPerspective(bp, hf, (W, H), flags=cv2.INTER_LINEAR)
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), reg)
    np.save(bp_out, bp)
    return reg, bp


def grad(g, s):
    g = cv2.GaussianBlur(g, (0, 0), s)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def gravure_scan(bp, poids, lam):
    """Phase (-1 à 1) du meilleur filtre de Gabor à la période lam et sa force, en convolution normalisée par poids.
    Les trous (traits du dessin, hors de la carte) sont comblés par les alentours : de près par le filtre serré, plus
    loin (bord de la carte) par un filtre large qui prolonge les rayures."""
    def banc(sig, n=24):
        ks = int(6 * sig) | 1
        env = cv2.getGaussianKernel(ks, sig)
        env = (env @ env.T).astype(np.float32)
        t = bp * poids
        couv = cv2.filter2D(poids, cv2.CV_32F, env)
        best, force = np.zeros_like(t), np.zeros_like(t)
        for i in range(n):
            th = np.pi * i / n
            kr = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, 0, cv2.CV_32F)
            kr -= kr.mean()
            ki = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, np.pi / 2, cv2.CV_32F)
            r = cv2.filter2D(t, cv2.CV_32F, kr) / (couv + 1e-3)
            e = np.hypot(r, cv2.filter2D(t, cv2.CV_32F, ki) / (couv + 1e-3))
            sel = e > force
            best[sel], force[sel] = r[sel], e[sel]
        return best / np.maximum(force, 1e-3), force / sig ** 2, couv  # la réponse croît comme sig²
    p1, f1, c1 = banc(.75 * lam)
    p2, f2, _ = banc(2.5 * lam, 36)
    k = np.clip((c1 - .15) / .45, 0, 1)  # couvert de près : le filtre serré ; sinon le large
    return p1 * k + p2 * (1 - k), cv2.GaussianBlur(f1 * k + f2 * (1 - k), (0, 0), 5)


def motif(bp, poids, zone, ondes, nper=2.0):
    """Une texture périodique relevée sur le scan : la somme de ses ondes (période, angle en °, poids), chacune avec sa
    vraie phase locale (Gabor complexe en convolution normalisée, ~2 périodes de large), ramenée à amplitude ~1."""
    w = poids * cv2.dilate(zone, np.ones((25, 25), np.uint8)).astype(np.float32)
    tot = np.zeros_like(bp)
    for lam, ang, k in ondes:
        sig = nper * lam
        ks = int(6 * sig) | 1
        env = cv2.getGaussianKernel(ks, sig)
        env = (env @ env.T).astype(np.float32)
        kr = cv2.getGaborKernel((ks, ks), sig, np.radians(ang), lam, 1.0, 0, cv2.CV_32F)
        kr -= kr.mean()
        ki = cv2.getGaborKernel((ks, ks), sig, np.radians(ang), lam, 1.0, np.pi / 2, cv2.CV_32F)
        n = cv2.filter2D(w, cv2.CV_32F, env) + 1e-3
        r = cv2.filter2D(bp * w, cv2.CV_32F, kr) / n
        a = np.hypot(r, cv2.filter2D(bp * w, cv2.CV_32F, ki) / n)
        am = np.maximum(cv2.GaussianBlur(a, (0, 0), 3 * lam), 1e-3)
        tot += k * r / am * np.clip(a / am, 0, 1.5)
    return tot / sum(k for _, _, k in ondes)


def maille_losanges(pas=11.0, angle=60, trait=3.2):
    """Maille claire à trous en losange : deux familles de traits croisés à ±angle de l'horizontale."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    out = np.zeros((H, W), np.float32)
    for a in (np.radians(angle), np.radians(180 - angle)):
        u = (x * np.sin(a) - y * np.cos(a)) / pas
        d = np.abs(u - np.round(u)) * pas  # distance au trait le plus proche, en px
        out = np.maximum(out, np.clip(trait / 2 + .5 - d, 0, 1))
    return out


def robe_rouge(f):
    """La partie rouge de la robe (sans le nœud du haut)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2HSV)
    yy = np.arange(H)[:, None]
    m = (((hsv[..., 0] > 150) | (hsv[..., 0] < 8)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60) & (yy > 1040) & (yy < 1700))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return composantes(m, lambda st: st[4] > 8000)


def robe_noire(f):
    """La partie noire de la robe (sous le tablier, sans la ceinture)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2HSV)
    yy = np.arange(H)[:, None]
    n = ((hsv[..., 2] < 85) & (yy > NOIR_DES) & (yy < 1600)).astype(np.uint8)
    n = cv2.morphologyEx(n, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n = cv2.morphologyEx(n, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    return composantes(n, lambda st: st[4] > 8000)


def carte(scan, marge):
    """Ce qui est sur la carte dans un scan recalé (pas le fond blanc du scanner, ni le bord de la carte)."""
    hsv = cv2.cvtColor(scan, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 2] < 200) | (hsv[..., 1] > 40)).astype(np.uint8)
    m[:2], m[-2:], m[:, :2], m[:, -2:] = 0, 0, 0, 0
    return cv2.erode(m, np.ones((2 * marge + 1, 2 * marge + 1), np.uint8)).astype(np.float32)


def personnage(reg, refaire):
    """Détourage du scan (isnetis ∪ BiRefNet, sans les jambes)."""
    out = CACHE / f'{CARTE}.perso-ia.png'
    if out.exists() and not refaire:
        return (cv2.imread(str(out), 0) > 127).astype(np.uint8)
    sys.path.insert(0, str(ROOT / 'tools'))
    import personnage as pe
    im = Image.fromarray(reg[..., ::-1]).resize((688, 960), Image.LANCZOS)
    up = lambda m: cv2.resize(np.clip(m, 0, 1).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    a, b = up(pe.isnetis(im)), up(pe.birefnet(im))
    yy = np.arange(H)[:, None]
    m = ((b > .5) | ((a > .5) & (cristaux_scan(reg)[0] == 0) & (yy < ISNETIS_JUSQUA) & (poly([HORS_PERSO]) == 0)))
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = composantes(m, lambda st: st[4] > 3000)
    cv2.imwrite(str(out), m * 255)
    return m


def ruban(f):
    """Le ruban rose de droite (les détourages ne le prennent pas)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.5), cv2.COLOR_BGR2HSV).astype(np.float32)
    rose = ((hsv[..., 0] > 150) | (hsv[..., 0] < 10)) & (hsv[..., 1] > 35) & (hsv[..., 2] > 120)
    x0, y0, x1, y1 = RUBAN
    m = np.zeros((H, W), np.uint8)
    m[y0:y1, x0:x1] = rose[y0:y1, x0:x1]
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return composantes(m, lambda st: st[4] > 2000)


def jambe_vue(f):
    """La jambe entre deux cristaux : le polygone, resserré sur les bords de la face (GrabCut)."""
    p = poly([JAMBE_VUE])
    g = np.full((H, W), cv2.GC_BGD, np.uint8)
    g[cv2.dilate(p, np.ones((25, 25), np.uint8)) > 0] = cv2.GC_PR_BGD
    g[p > 0] = cv2.GC_PR_FGD
    g[cv2.erode(p, np.ones((19, 19), np.uint8)) > 0] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(f, g, None, bg, fg, 6, cv2.GC_INIT_WITH_MASK)
    m = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return composantes(m, lambda st: st[4] > 3000)


def cristaux_scan(reg):
    """Cristaux d'après la teinte vert-jaune du scan : remplissage, arêtes."""
    lum, teinte, chroma = lab(reg, 1.2)
    vert = np.clip((teinte - 80) / 35, 0, 1) * np.clip((chroma - 10) / 15, 0, 1) * np.clip((lum - 110) / 60, 0, 1)
    rempli = (cv2.medianBlur((vert * 255).astype(np.uint8), 7) > 30).astype(np.uint8)
    rempli = cv2.morphologyEx(rempli, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    rempli = cv2.morphologyEx(rempli, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return rempli, np.clip((cv2.GaussianBlur(vert, (0, 0), .8) - .4) / .25, 0, 1)


def polygones(arete):
    """Intérieur des polygones (3 à 5 côtés) fermés par les arêtes."""
    a8 = cv2.dilate((arete > .3).astype(np.uint8), np.ones((5, 5), np.uint8))
    m = np.zeros((H, W), np.uint8)
    cont, hier = cv2.findContours(a8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(cont):
        if hier[0][i][3] >= 0 and 1500 < cv2.contourArea(c) < 250000 \
                and len(cv2.approxPolyDP(c, .02 * cv2.arcLength(c, True), True)) <= 5:
            cv2.drawContours(m, [c], -1, 1, -1)
    return np.maximum(m, a8)


def cristaux(f, reg):
    """Cristaux et orbes sur la face : remplissage, orbes, arêtes (leur trait clair imprimé)."""
    lum, teinte, chroma = lab(f)
    jaune = np.clip((teinte - 60) / 50, 0, 1) * np.clip((chroma - 15) / 20, 0, 1)
    cr = (cv2.medianBlur((jaune * 255).astype(np.uint8), 9) > 105).astype(np.uint8)
    cr = cv2.morphologyEx(cr, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cr = cv2.morphologyEx(cr, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cr = composantes(cr, lambda st: st[4] > 600)
    # en bas, le sol a leur teinte : seulement les polygones fermés par les arêtes du scan
    rempli_s, arete_s = cristaux_scan(reg)
    bas = polygones(arete_s)
    cr[SOL_DES:] = (cr[SOL_DES:] & bas[SOL_DES:]) | bas[SOL_DES:]
    orbes = ((lum > 222) & (teinte > 88) & (chroma > 18)).astype(np.uint8)
    orbes = cv2.morphologyEx(orbes, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    orbes = composantes(orbes, lambda st: 40 < st[4] < 6000 and .6 < st[2] / max(st[3], 1) < 1.6 and st[4] / (st[2] * st[3]) > .55)
    orbes = cv2.dilate(orbes, np.ones((3, 3), np.uint8))
    # arêtes : crêtes claires de la face, près des cristaux et des orbes
    claires = np.maximum(cretes(255 - lum, 1.2), cretes(255 - lum, 2.0))
    pres = cv2.dilate(np.maximum.reduce([cr, orbes, (arete_s > .3).astype(np.uint8)]), np.ones((9, 9), np.uint8))
    ar = ((claires > 6) & (pres > 0) & (teinte > 78)).astype(np.uint8)
    ar = composantes(ar, lambda st: max(st[2], st[3]) >= 25)
    # le trait clair imprimé lui-même, sur toute son épaisseur (plus clair que ses deux côtés) : pas un trait refait,
    # ni deux bords de part et d'autre (ce que donnait la crête fine sur les traits larges)
    lf = lab(f, .6)[0]
    loc = lf - cv2.GaussianBlur(lf, (0, 0), 6)
    plus = np.zeros_like(ar)
    for a, b in ARETES_EN_PLUS:
        cv2.line(plus, a, b, 1, 7)
    ar = np.maximum(np.clip((loc - 1.5) / 7, 0, 1) * cv2.dilate(ar, np.ones((9, 9), np.uint8)),
                    np.clip((loc - .5) / 4, 0, 1) * plus)  # le long d'un départ, plus sensible (trait peu contrasté)
    ar = cv2.GaussianBlur(ar, (0, 0), .6)
    disque = cv2.GaussianBlur(cv2.erode(orbes, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), .8)
    ar = np.maximum(ar, disque)  # les orbes : le disque lui-même (pas d'arête imprimée)
    ar = np.maximum(ar, eclats_bas_droite(f))
    return np.maximum(cr, orbes), ar, orbes


def eclats_bas_droite(f):
    """Les éclats clairs des cristaux du bas à droite, sur toute leur largeur : là où le repère de l'utilisateur les
    marque en vert, le clair de la carte elle-même (ses bords, pas ceux du repère)."""
    if not REPERE.exists():
        return np.zeros((H, W), np.float32)
    ref = cv2.imread(str(REPERE)).astype(np.float32)
    vert = cv2.resize(np.clip((ref[..., 1] - ref[..., 2] - 60) / 80, 0, 1), (W, H), interpolation=cv2.INTER_LINEAR)
    yy, xx = np.mgrid[:H, :W]
    zone = (xx >= ECLATS_ZONE[0]) & (yy >= ECLATS_ZONE[1])
    guide = cv2.dilate(((vert > .5) & zone).astype(np.uint8), np.ones((11, 11), np.uint8))
    clair = np.clip((lab(f, .7)[0] - 222) / 14, 0, 1) * guide
    clair = cv2.morphologyEx(clair.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(clair, (0, 0), .6)


def contour_dessine(f, silhouette, cr):
    """Le contour du personnage tel qu'il est dessiné sur la carte (demandé le 2026-12-08 : un contour refait d'après
    la silhouette paraissait posé par-dessus) : le trait sombre imprimé, sur toute son épaisseur, dans une bande autour
    du bord de la silhouette ; là où la carte n'a pas de trait (ruban flou de droite), le bord lisse, plus doux."""
    lf = lab(f, .6)[0]
    sombre = cv2.GaussianBlur(lf, (0, 0), 5) - lf  # plus sombre que ses alentours : le trait
    d_in = cv2.distanceTransform(silhouette, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 5)
    bande = np.clip((11 - d_in) / 3, 0, 1) * np.clip((14 - d_out) / 3, 0, 1)
    trait = np.clip((sombre - 3) / 7, 0, 1) * bande
    garde = composantes((trait > .35).astype(np.uint8), lambda st: max(st[2], st[3]) >= 30)
    trait = cv2.GaussianBlur(trait * cv2.dilate(garde, np.ones((5, 5), np.uint8)), (0, 0), .5)
    sans = cv2.dilate((trait > .35).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    lisse = cv2.GaussianBlur(contour(silhouette) * sans, (0, 0), 1.0) * .55
    pres_cr = cv2.GaussianBlur(cv2.dilate(cr, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)
    c = np.maximum(trait, lisse) * (1 - pres_cr)
    c[:4], c[-4:], c[:, :4], c[:, -4:] = 0, 0, 0, 0
    return c


def cretes(lum, s):
    """Traits sombres : courbure forte en travers, faible le long."""
    g = cv2.GaussianBlur(lum, (0, 0), s)
    xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    r = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    return np.maximum((xx + yy + r) / 2 - np.abs((xx + yy - r) / 2) * .5, 0) * s * s


def contour(silhouette, largeur=1.3):
    """Contour lisse et continu (anticrénelé) de la silhouette, ~2,6 px ici (1,3 px à 688)."""
    m = cv2.GaussianBlur(silhouette.astype(np.float32), (0, 0), 3.0)
    g = np.hypot(cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)) / 8
    d = np.abs(m - .5) / np.maximum(g, 1e-4)  # distance (px) au bord lissé
    c = np.clip(largeur + .5 - d, 0, 1)
    c[:4], c[-4:], c[:, :4], c[:, -4:] = 0, 0, 0, 0  # pas le long du bord de la carte
    return c


def traits(f, reg, zone, ct, cr, ar):
    """Traits intérieurs principaux : crêtes sombres, hors aplats sombres et loin du contour."""
    lf, ls = lab(f, .5)[0], lab(reg, .5)[0]
    rf = np.maximum(cretes(lf, 1.6), cretes(lf, 2.6))
    rs = np.maximum(cretes(ls, 2.0), cretes(ls, 3.0))
    bloc = np.zeros((H, W), np.uint8)
    x0, y0, x1, y1 = BLOC_TEXTE
    bloc[y0:y1, x0:x1] = 1
    l_src = np.where(bloc > 0, ls, lf)
    sombre = cv2.GaussianBlur(l_src, (0, 0), 9) < 70  # aplats sombres : les plis de la jupe noire
    rond = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    loin = (cv2.dilate((ct > .3).astype(np.uint8), rond(11)) == 0)         & (cv2.dilate(np.maximum(cr, (ar > .3).astype(np.uint8)), rond(17)) == 0)  # ni le contour ni les cristaux
    ln = np.where(bloc > 0, rs > 12, rf > 34) & (zone > 0) & ~sombre & loin
    ln = composantes(ln, lambda st: max(st[2], st[3]) >= 50 and st[4] >= 110).astype(np.float32)
    return cv2.GaussianBlur(ln, (0, 0), .7)


def paillettes(graine=7, n=1400, cote=384):
    """Tuile de paillettes (se raccorde sur ses bords) : points de 1 à 3 px, blanc chaud, quelques éclats en croix."""
    rng = np.random.default_rng(graine)
    im = np.zeros((cote, cote, 3), np.float32)
    y, x = np.mgrid[-4:5, -4:5].astype(np.float32)
    for _ in range(n):
        cx, cy = rng.uniform(0, cote, 2)
        r = rng.choice([.6, .9, 1.3, 1.8], p=[.45, .3, .17, .08])
        col = np.array([1, rng.uniform(.88, 1), rng.uniform(.62, .92)], np.float32)
        a = np.exp(-((x - (cx % 1)) ** 2 + (y - (cy % 1)) ** 2) / (2 * r * r)) * rng.uniform(.35, 1)
        if r > 1.5:  # éclat : une petite croix
            a = np.maximum(a, np.exp(-np.abs(x) * 3 - y ** 2 / 6) * .5 + np.exp(-np.abs(y) * 3 - x ** 2 / 6) * .5)
        ix = np.ix_((int(cy) - 4 + np.arange(9)) % cote, (int(cx) - 4 + np.arange(9)) % cote)
        im[ix] = np.maximum(im[ix], a[..., None] * col)
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)).save(ROOT / 'css' / 'paillettes.webp', quality=88, method=6)


def foil(t):
    """Le foil du reverse holo (comme sur poke-holo : les formes du masque, chacune à son propre niveau de gris ; demandé
    le 2026-12-08) d'après notre gravure : le niveau suit la direction locale de ses lignes (tenseur de structure). Les
    secteurs de même direction (ceux des hexagones, les rayures d'un cristal) ont le même aplat, comme sur une vraie
    carte gravée où ils s'allument ensemble ; les trois directions des hexagones (0, 60, 120°) loin de la coupure."""
    gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 4.0) for a in (gx * gx, gy * gy, gx * gy))
    ligne = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180
    niveau = ((ligne + 30) % 180) / 180
    nette = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6) > .3
    return cv2.medianBlur((np.where(nette, niveau, .5) * 255).astype(np.uint8), 5).astype(np.float32) / 255


def foil_robe(z, rouge, noire, pas=15.0, angle=60):
    """Le foil de la robe (demandé le 2026-12-08), sur les formes de ses textures, chacune à son propre niveau de gris :
    partie rouge, chaque maille claire autour de son point sombre (les points relevés sur la texture, z ; les mailles
    par le point le plus proche) ; partie noire, chaque segment des bandes de la maille en losange (`maille_losanges`),
    entre deux croisements, les deux familles de bandes dans deux plages de niveaux. Ailleurs, NaN."""
    hache = lambda a, b: (np.sin(a * 12.9898 + b * 78.233) * 43758.5453) % 1
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    proche, noir = np.full((H, W), 9e9, np.float32), np.zeros((H, W), np.float32)
    angles = (np.radians(angle), np.radians(180 - angle))
    for fam, a in enumerate(angles):
        b = angles[1 - fam]
        u = (x * np.sin(a) - y * np.cos(a)) / pas
        v = (x * np.sin(b) - y * np.cos(b)) / pas
        d = np.abs(u - np.round(u))
        niveau = .05 + .4 * hache(np.round(u), np.floor(v)) + .5 * fam
        m = d < proche
        proche, noir = np.where(m, d, proche), np.where(m, niveau, noir)
    points = ((z < -.5) & (z <= cv2.erode(z, np.ones((9, 9)))) & (rouge > 0)).astype(np.uint8)
    _, lbl = cv2.distanceTransformWithLabels(1 - points, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    rouge_n = .1 + .8 * hache(lbl.astype(np.float32), 3.7)
    return np.where(rouge > 0, rouge_n, np.where(noire > 0, noir, np.nan)).astype(np.float32)


def sauve(m, nom):
    d = ROOT / 'img' / CARTE.split('-')[0] / 'holo'
    d.mkdir(exist_ok=True)
    p = d / f'{CARTE}(4).{nom}.webp'
    a = (np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)
    if nom == 'gravure':  # en gris, opaque (masque en luminance)
        Image.fromarray(a).convert('RGB').save(p, quality=86, method=6)
    elif nom == 'gravure-foil':  # niveaux en aplats, en pleine taille : les mailles de la robe sont petites
        Image.fromarray(a).convert('RGB').save(p, quality=86, method=6)
    else:
        a = ((a.astype(np.int32) + 2) // 4 * 4).clip(0, 255).astype(np.uint8)
        Image.fromarray(np.dstack([np.full_like(a, 255)] * 3 + [a]), 'RGBA').save(p, lossless=True, quality=100, method=5)
    print(p.relative_to(ROOT), f'{p.stat().st_size // 1024} Ko')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refaire', action='store_true', help='refait le recalage et les détourages')
    args = ap.parse_args()
    doux()
    reg, bp = recale(SCAN, ROGNE, 'face', args.refaire)
    dos, dbp = recale(DOS, ROGNE_DOS, 'dos', args.refaire)
    f = face()
    ia = personnage(dos, args.refaire)
    perso = np.maximum(ia, poly(JAMBES))  # gravure et traits
    jv = jambe_vue(f)
    silhouette = np.maximum.reduce([ia, jv, ruban(f)])
    cr, ar, orbes = cristaux(f, dos)
    # un reflet dans l'œil passe pour une orbe : pas d'orbe à l'intérieur du personnage
    oeil = cv2.dilate(orbes & cv2.erode(ia, np.ones((15, 15), np.uint8)), np.ones((7, 7), np.uint8))
    ar = ar * (1 - oeil)
    orbes, cr = orbes * (1 - oeil), cr * (1 - oeil)
    # pas de contour sur les jambes derrière les cristaux (seulement sur celle qui passe entre deux)
    derriere = cv2.dilate(poly(JAMBES), np.ones((9, 9), np.uint8)) & (cv2.dilate(jv, np.ones((15, 15), np.uint8)) == 0)
    derriere = cv2.GaussianBlur(derriere.astype(np.float32), (0, 0), 3)

    # ce qui est imprimé par-dessus : texte (l'encre seulement : là où la face diffère du scan), goutte, nom, icônes
    lf, ls = lab(f, 1.0)[0], lab(dos, 1.0)[0]
    encre = calque('texte') * (np.abs(lf - ls) > 22)
    encre = cv2.dilate(encre, np.ones((3, 3)))
    autres = cv2.dilate(np.maximum.reduce([calque(k) for k in ('pv', 'nom', 'icones')]), np.ones((5, 5)))
    libre_traits = 1 - np.maximum(encre, autres)
    libre = 1 - np.maximum(cv2.dilate(calque('texte'), np.ones((5, 5))), autres)

    ct = contour_dessine(f, silhouette, cr) * (1 - derriere)
    tr = traits(f, dos, cv2.dilate(perso, np.ones((9, 9), np.uint8)), ct, cr, ar)

    # gravure : celle du dos (nette : hexagones du fond, rayures des cristaux, arcs du tablier, anneaux derrière le
    # personnage, bas de la carte), que la face montre aussi, plus ou moins fort : sa force suit celle de la face. La
    # face n'a ni les points de la jupe ni les rayures des orbes : retirés. Le bord des scans (bord de la carte, fond
    # blanc du scanner) ne compte pas : comblé par les alentours, sans trait ni coupure.
    gf = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    def poids_de(scan, marge):
        bords = np.maximum(grad(gf, 2.0), grad(cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32), 2.5))
        return cv2.erode(np.exp(-(bords / 40.0) ** 2), np.ones((5, 5))).astype(np.float32) * carte(scan, marge)
    pd, pf = poids_de(dos, 12), poids_de(reg, 6)
    phase, force = gravure_scan(dbp, pd, PERIODE)
    q = np.percentile(force[pd > .5], [10, 90])
    sur = np.clip((force - q[0]) / (q[1] - q[0]), 0, 1) * .6 + .4  # plus net là où la gravure est sûre
    graves = np.clip((phase - .15) / .85, 0, 1) ** 1.4 * sur
    _, ff = gravure_scan(bp, pf, PERIODE)
    fl = cv2.GaussianBlur(ff, (0, 0), 25)
    qf = np.percentile(fl, [15, 85])
    vue = .45 + .55 * np.clip((fl - qf[0]) / (qf[1] - qf[0]), 0, 1)  # la gravure telle que la face la montre
    # sur le personnage, seulement où la face montre nettement une gravure (arcs du tablier, de la jupe…)
    fp = cv2.GaussianBlur(ff, (0, 0), 10)
    qp = np.percentile(fp[perso > 0], [70, 92])
    grave_perso = cv2.GaussianBlur(np.clip((fp - qp[0]) / (qp[1] - qp[0]), 0, 1), (0, 0), 4)
    hors_perso = 1 - cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 1.5)
    hors_perso = np.maximum.reduce([hors_perso, cr.astype(np.float32), grave_perso])  # les cristaux passent devant
    sans_orbes = 1 - cv2.GaussianBlur(cv2.dilate(orbes, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)
    pres = cv2.GaussianBlur(np.clip(cv2.erode(np.maximum(pd, 1 - carte(dos, 12)), np.ones((3, 3))) * 1.6, 0, 1), (0, 0), 1)
    # la robe (demandé le 2026-12-08) : partie noire, les rayures fines du dos, seulement dans une maille dessinée
    # dont les trous en losange restent sans texture ; partie rouge, la maille du dos (claire autour de points sombres),
    # avec sa vraie phase
    fondu = lambda zone: cv2.GaussianBlur(cv2.erode(zone, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)
    z = motif(dbp, pd, robe_rouge(f), MAILLE)
    z = z / (np.sqrt(cv2.GaussianBlur(z * z, (0, 0), 20)) + 1e-3)
    rouge = np.clip(.45 + .4 * z, 0, 1) ** 1.6 * fondu(robe_rouge(f)) * .65
    zn = motif(dbp, pd, robe_noire(f), RAYURES)
    zn = zn / (np.sqrt(cv2.GaussianBlur(zn * zn, (0, 0), 20)) + 1e-3)
    # les losanges sont les trous : la texture (les rayures du dos) ne remplit que la maille entre eux ; discrète
    noir = np.clip(.45 + .4 * zn, 0, 1) ** 1.4 * maille_losanges(pas=15.0, trait=6.5) * fondu(robe_noire(f)) * .55
    robe = np.maximum(rouge, noir) * (1 - tr)
    gravure = np.maximum(graves * hors_perso * pres * vue * sans_orbes, robe) * libre
    # sur le personnage (robe, tablier…), à part : un reflet discret (demandé le 2026-12-08)
    dans_perso = cv2.GaussianBlur((perso * (cr == 0)).astype(np.float32), (0, 0), 1.5)
    sauve(gravure * (1 - dans_perso), 'gravure')
    sauve(gravure * dans_perso, 'gravure-perso')
    fr = foil_robe(z, cv2.dilate(robe_rouge(f), np.ones((9, 9), np.uint8)),
                   cv2.dilate(robe_noire(f), np.ones((9, 9), np.uint8)))
    fo = foil(gravure.astype(np.float32))
    sauve(np.where(np.isnan(fr), fo, fr), 'gravure-foil')
    sauve(ct * libre_traits, 'contour')
    sauve(tr * libre_traits, 'traits')
    sauve(ar * libre_traits, 'aretes')
    for vieux in ('lignes', 'cristaux'):
        (ROOT / 'img' / CARTE.split('-')[0] / 'holo' / f'{CARTE}(4).{vieux}.webp').unlink(missing_ok=True)
    paillettes()
    # couleurs pour AMAZING (js/app.js) : jaune dominant de la carte, couleur des cristaux
    lum, teinte, chroma = lab(f)
    jaunes = (teinte > 70) & (teinte < 100) & (chroma > 35) & (libre > .5)
    jd = np.median(f[jaunes].reshape(-1, 3), axis=0)[::-1]
    cc = np.median(f[(cr > 0) & (orbes == 0) & (libre > .5)].reshape(-1, 3), axis=0)[::-1]
    hexa = lambda c: '#' + ''.join(f'{int(v):02x}' for v in c)
    print(f"AMAZING : ['{CARTE}#4', '{hexa(jd)},{hexa(cc)}']")


if __name__ == '__main__':
    main()
