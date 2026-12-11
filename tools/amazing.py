"""Holo « amazing » d'une R4, d'après le scan de la vraie carte (essai sur Noëlle R4, demandé le 2026-12-08).

Comme le holo « amazing rare » de poke-holo.simey.me (sa technique, pas son code, sous GPL, ni ses images) : une
gravure (la vraie, relevée sur les scans) et une brillance dans le jaune dominant de la carte (l'arc-en-ciel seulement
sur le trait du dessin, et en voile très léger sur la gravure du fond : css/style.css), avec la lumière de la souris
(des paillettes dessinées au hasard ont été retirées le 2026-12-08 : elles faisaient des points dans les secteurs
éteints de la gravure). En plus : le trait de contour imprimé du personnage et ses traits intérieurs principaux, fins,
l'arête imprimée des cristaux triangulaires (ramenée à ses bords droits) et le disque des orbes jaunes, rendus
brillants (pas redessinés ; leur intérieur reste tel quel), et les dorures (cadre du nom, nom, chiffre des PV,
hexagone de la rareté).

Deux scans à 1200 dpi, recalés sur la face @2x (homographie SIFT), en 1376 × 1920 (deux fois la face @2x) :
  - la face de la R4 (SCAN, avec le texte) : la gravure y est plus faible, sous une fine toile, mais au même endroit
    que sur le dos à quelques px près ; elle fait foi (c'est elle qui est bien placée) ; elle n'a pas les rayures des
    orbes ; scannée debout, et noire à cet endroit, elle ne montre presque rien des plis de la jupe noire, que la
    carte porte pourtant (dit par l'utilisateur le 2026-12-08 : même texture devant et derrière) ;
  - son dos (DOS, l'illustration sans texte) : la même gravure, nette (fond en nid d'abeilles d'hexagones
    concentriques, rayures propres à chaque cristal, arcs du tablier) ; sert aussi aux détourages ;
  - le même dos scanné couché (DOS2) : la lumière du scanner ne révèle bien que les traits en travers de sa course ;
    les secteurs à traits verticaux, presque invisibles debout (des trous dans la gravure), y sont nets. En chaque
    endroit, du fond comme du personnage (plis presque verticaux de la jupe noire), la gravure vient de celui des
    deux dos qui la montre le mieux.
Étapes :
  1. gravure : le dos filtré (passe-bande), puis un banc de filtres de Gabor à la période des traits gravés (6,7 px
     ici), en convolution normalisée (les traits du dessin et le bord du scan ne comptent pas : leurs trous sont
     comblés, au bord de la carte par un filtre large qui prolonge les rayures, sans trait ni coupure) : la phase du
     meilleur filtre donne des traits propres ; leur force suit celle de la gravure sur la face ; sur le personnage,
     sur le personnage (manche, buste, tablier, robe, visage…), sa propre gravure, relevée sur le dos en pleine
     résolution par un débruitage spectral adaptatif (texture_personnage : chaque fenêtre garde les pics de son propre
     spectre ; la trame d'impression et les traits du dessin écartés), avec la force que le scan lui donne ; dans un
     masque à part (gravure-perso), pour un reflet plus discret ; pas
     sur les orbes ni sous ce qui est imprimé par-dessus (texte, goutte, nom, icônes) ; la gravure du dos n'est gardée
     que là où celle de la face la confirme (decalage, corrélation locale), ailleurs celle de la face, sauf sur la
     jupe noire et là où le dos couché l'emporte : le dos y fait foi seul ; la robe rouge :
     sa grille régulière de 12,8 px (un fond clair percé de losanges), ajustée d'un bloc sur la face
     (maille_reguliere) ;
  2. personnage : le calque « Personnage » dessiné à la plume dans l'outil des masques s'il existe (calques_dessines :
     il fait foi, et le calque « Décor » avec lui, voir 3) ; sinon la zone peinte à la main (personnage_dessine) ;
     sinon isnetis et BiRefNet sur le dos, plus le ruban de droite (rose), et pour le contour la jambe qui
     passe entre deux cristaux (JAMBE_VUE, resserrée par GrabCut) ; la jambe derrière les cristaux n'a pas de contour ;
     plus la doublure lavande de la jupe, à droite (doublure) ; le contour : une courbe tracée sur le bord imprimé
     (contour_trace : le bord du détourage n'est qu'un départ, chaque point est ramené le long de sa normale sur le
     trait sombre ou le saut de couleur, d'un bloc, puis la courbe est lissée) ; le masque du contour est le trait
     imprimé lui-même, le long de cette courbe (trait_imprime : rien n'est posé par-dessus, c'est le trait de la carte
     qui prend la couleur), pas le long des cristaux ni de leurs arêtes brillantes ; silhouette_calee et contour_fin,
     l'ancienne méthode (un bord de masque, en marches d'escalier), servent encore à amazing_faces.py ;
  3. cristaux et orbes, sur la face (la vraie carte) : leur teinte jaune ; en bas, où le sol a la même teinte, les
     arêtes du dos ; leurs arêtes sont des traits droits (indiqué le 2026-12-08) : les bandes larges (bas de la
     carte) relevées sur le dos, qui les montre d'un vert net sans texte, chacune ramenée à un polygone aux côtés
     droits et glissée sur la face (bandes_larges : le dos est imprimé à 1 à 3 px de la face) ; les traits fins sur la
     face, chacun ramené à sa droite et à ses deux bords droits (aretes_droites), prolongé derrière ce qui le cache
     (la pointe du cristal derrière les icônes) ; les éclats clairs pleins remplis (eclats) ; un calque à part,
     par-dessus le personnage : pas de gravure sur eux, leur brillance seulement (demandé le 2026-12-08) ;
     avec le calque « Décor (par-dessus) » dessiné à la main (demandé le 2026-12-08 : il remplace cette détection,
     en plus précis), plus rien n'est cherché sur la carte : l'effet des cristaux est porté par ses formes mêmes
     (le masque « aretes » publié est ce calque), sans gravure ; sa force seule suit la clarté de ce qui est imprimé
     dedans (traits et aplats clairs à plein, corps des cristaux en voile léger) ; ses ronds (ronds : un morceau
     qui remplit son cercle) sont les orbes, le disque à plein ; le personnage n'a pas de contour sous le décor ;
  4. traits intérieurs : crêtes sombres (Hessienne) de la face, nette, et du dos sous le bloc de texte, hors des
     aplats sombres (plis de la jupe noire) et loin du contour et des cristaux ;
  5. dorures (dorure) : le jaune vif imprimé par-dessus, que le dos n'a pas : cadre du nom (symétrique) et nom, chiffre
     des PV, hexagone de la rareté ; un calque à part, sans gravure.
Le texte ne cache plus rien (demandé le 2026-12-08) : l'appli le repose par-dessus le holo (.am-tx), la gravure et les
traits passent dessous. Ce qui est imprimé par-dessus et cache : goutte, icônes,
dorures ; le fond du bandeau du nom laisse voir la gravure, le cristal et les arêtes qui passent derrière (demandé le
2026-12-08), et l'épée avec son contour.

Sorties (img/<série>/holo/<carte>(4).<nom>.webp, masques en alpha, 1376 × 1920) : gravure (en gris), gravure-perso,
gravure-foil (le niveau de gris de chaque forme, d'après la direction de ses lignes), contour, traits, aretes, dorure ;
contour-couleur (une image : la couleur du trait imprimé le long du contour et des traits, dans laquelle ils brillent).
Chacune est aussi gardée sans perte dans tools/.cache/masques/<carte>(4).holo.<nom>.png, avec la silhouette et les
cristaux (garde) : l'outil des masques (tools/detourage.py) les montre calque par calque.
Affiche les couleurs à reporter dans AMAZING (js/app.js). Intermédiaires dans tools/.cache/amazing/.

    python tools/amazing.py [--refaire]

Demande numpy, OpenCV, Pillow et onnxruntime (personnage.py).
"""
import argparse
import ctypes
import hashlib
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
RARETE = 4  # amazing_faces.py change CARTE et RARETE pour les autres cartes
# la face de la R4 (scannée le 2026-12-08) : la gravure, là où elle est vraiment
SCAN = Path.home() / 'Pictures' / 'Numérisations' / 'Numérisation_20261208 (2).png'
ROGNE = (3480, 4980, 6820, 9500)  # la carte dans le scan (x0, y0, x1, y1), avec une marge
# son dos (l'illustration sans texte) : pour les détourages et les traits sous le texte
DOS = Path.home() / 'Pictures' / 'Numérisations' / 'Numérisation_20261205 (7).png'
ROGNE_DOS = (1325, 5068, 4398, 9357)
# le même dos scanné couché (tourné d'un quart de tour, 2026-12-08) : la lumière du scanner ne révèle bien que les
# traits gravés en travers de sa course ; les secteurs à traits verticaux, presque invisibles sur DOS, y sont nets
DOS2 = Path.home() / 'Pictures' / 'Numérisations' / 'Numérisation_20261208 (5).png'
ROGNE_DOS2 = (2950, 6000, 7280, 9180)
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
GRILLE = 12.8  # période (px) de la grille de losanges de la robe rouge, la même sur la face et le dos (ajustée dans main)
NATIF = 2.4  # le scan en pleine résolution, dans le repère de la face (1376 × 2,4 ≈ 1200 dpi)
BLOC_TEXTE = (60, 1405, 1300, 1890)
# repère de l'utilisateur (688 × 960, demandé le 2026-12-08) : en vert, les éclats clairs des cristaux du bas à droite à
# remplir (sur toute leur largeur) ; seulement cette zone, ceux de gauche sont bien faits par la détection
REPERE = CACHE / f'{CARTE}.repere.webp'
# d'autres éclats clairs à remplir (polygones larges : le clair de la carte décide des bords) : le triangle du bas,
# dont il ne restait que les deux bords (demandé le 2026-12-08)
ECLATS_EN_PLUS = [[(355, 1745), (575, 1855), (560, 1920), (385, 1920)]]
HEXA_RARETE = (1212, 1792, 1270, 1854)  # l'hexagone de la rareté, en bas à droite (x0, y0, x1, y1)
VISAGE = (560, 430, 810, 690)  # le visage (x0, y0, x1, y1) : pas de gravure dessus
DOUBLURE = (1180, 1180, 1376, 1500)  # la doublure lavande de la jupe, à droite, que les détourages ne prennent pas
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
    f = cv2.imread(str(ROOT / 'img' / CARTE.split('-')[0] / f'{CARTE}({RARETE})@2x.webp'))
    return cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC)


def calque(nom):
    p = ROOT / 'tools' / '.cache' / 'masques' / f'{CARTE}({RARETE}).{nom}.png'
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


def homographie(chemin, rogne, quarts=0):
    """Le scan rogné et son homographie vers la face (1376 × 1920). quarts : quarts de tour à lui donner d'abord (une
    carte scannée couchée : sinon elle est comparée à la face à la moitié de sa taille, et mal recalée)."""
    scan = np.rot90(np.asarray(Image.open(chemin).convert('RGB').crop(rogne))[..., ::-1], quarts).copy()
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
    print(f'recalage : {int(inl.sum())} points sur {len(bons)}')
    return scan, hm @ np.diag([k, k, 1.0])


def recale(chemin, rogne, nom, refaire, quarts=0):
    """Un scan recalé sur la face (1376 × 1920) et son passe-bande (la gravure brute)."""
    out, bp_out = CACHE / f'{CARTE}.{nom}.png', CACHE / f'{CARTE}.{nom}.passe-bande.npy'
    if out.exists() and bp_out.exists() and not refaire:
        return cv2.imread(str(out)), np.load(bp_out)
    scan, hf = homographie(chemin, rogne, quarts)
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


def gravure_scan(bp, poids, lam, pres=.75):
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
    p1, f1, c1 = banc(pres * lam)
    p2, f2, _ = banc(2.5 * lam, 36)
    k = np.clip((c1 - .15) / .45, 0, 1)  # couvert de près : le filtre serré ; sinon le large
    return p1 * k + p2 * (1 - k), cv2.GaussianBlur(f1 * k + f2 * (1 - k), (0, 0), 5)


def traits_reguliers(tex, poids, lam, n=36, lissage=16.0):
    """Comme gravure_scan, pour une gravure faible (face seule) : la direction retenue en chaque point est celle dont
    l'énergie de Gabor, lissée autour, l'emporte (des secteurs cohérents, pas une direction par point). Chaque
    direction est d'abord rapportée à son énergie médiane sur la carte : le scan de face porte, à la période de la
    gravure, des lignes horizontales qui ne sont pas la gravure (vérifié le 2026-12-08 sur Keqing et C018, dont le
    dos donne le vrai fond : toutes les directions à parts égales, quand la face seule en donnait la moitié
    d'horizontales). Rend la phase (-1 à 1), la force, et la netteté : de combien la direction retenue dépasse la
    moyenne des directions (1 : aucune ne ressort, on ne sait rien de la gravure à cet endroit)."""
    sig = 1.2 * lam
    ks = int(6 * sig) | 1
    env = cv2.getGaussianKernel(ks, sig)
    env = (env @ env.T).astype(np.float32)
    t = tex * poids
    couv = cv2.filter2D(poids, cv2.CV_32F, env) + 1e-3
    phases = np.zeros((n,) + tex.shape, np.int8)
    energies = np.zeros((n,) + tex[::4, ::4].shape, np.float32)  # lissées : un point sur 4 suffit
    for i in range(n):
        th = np.pi * i / n
        kr = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, 0, cv2.CV_32F)
        kr -= kr.mean()
        ki = cv2.getGaborKernel((ks, ks), sig, th, lam, 1.0, np.pi / 2, cv2.CV_32F)
        r = cv2.filter2D(t, cv2.CV_32F, kr) / couv
        e = np.hypot(r, cv2.filter2D(t, cv2.CV_32F, ki) / couv)
        phases[i] = np.round(r / np.maximum(e, 1e-6) * 127)
        energies[i] = cv2.GaussianBlur(e * e, (0, 0), lissage)[::4, ::4]
    vu = poids[::4, ::4] > .5
    rel = energies / (np.median(energies[:, vu], axis=1)[:, None, None] + 1e-9)
    grand = lambda a, inter: cv2.resize(a, tex.shape[::-1], interpolation=inter)
    choix = grand(np.argmax(rel, axis=0).astype(np.uint8), cv2.INTER_NEAREST)
    phase = np.take_along_axis(phases, choix[None].astype(np.int64), axis=0)[0].astype(np.float32) / 127
    force = np.sqrt(np.maximum(grand(np.take_along_axis(energies, np.argmax(rel, axis=0)[None], axis=0)[0], cv2.INTER_LINEAR), 0))
    return phase, force, grand(rel.max(axis=0) / rel.mean(axis=0), cv2.INTER_LINEAR)


def maille_reguliere(tex, zone, lam):
    """La grille droite et régulière de la robe rouge de Noëlle, ajustée d'un bloc sur toute la robe : pour ses rangées
    puis ses colonnes, la période (lam ± 6 %) et l'angle (± 2°) qui donnent la plus forte composante de Fourier de la
    texture dans la zone, et sa phase. Rend (cos des rangées + cos des colonnes, de -2 à 2 : 2 au croisement des traits
    clairs, -2 au cœur des trous), et le détail de l'ajustement. Le motif relevé en repliant toute la robe sur cette
    maille (scan du dos, 2026-12-08) : un fond clair d'un seul tenant, percé de losanges sombres."""
    ys, xs = np.where(zone > .5)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    t = (tex * zone)[y0:y1:2, x0:x1:2].astype(np.float32)
    yy, xx = np.mgrid[y0:y1:2, x0:x1:2].astype(np.float32)
    somme, detail = np.zeros((H, W), np.float32), []
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    for th0 in (90, 0):  # rangées (traits horizontaux), colonnes
        compo = lambda per, th: np.sum(t * np.exp(-2j * np.pi / per * (xx * np.cos(np.deg2rad(th)) + yy * np.sin(np.deg2rad(th)))))
        essais = [(abs(compo(per, th)), per, th) for per in np.arange(lam * .94, lam * 1.06, .05) for th in np.arange(th0 - 2, th0 + 2.01, .25)]
        _, per, th = max(essais)
        essais = [(abs(compo(pp, tt)), pp, tt) for pp in np.arange(per - .05, per + .051, .01) for tt in np.arange(th - .25, th + .251, .05)]
        ampl, per, th = max(essais)
        phase = np.angle(compo(per, th))
        somme += np.cos(2 * np.pi / per * (gx * np.cos(np.deg2rad(th)) + gy * np.sin(np.deg2rad(th))) + phase)
        detail.append((per, th, ampl / np.median([abs(compo(pp, th)) for pp in (lam * .8, lam * .86, lam * 1.16, lam * 1.24)])))  # netteté
    return somme, detail


def decalage(a, b, pa, pb, rayon=12):
    """Décalage (dx, dy, netteté) qui ramène la texture b sur a : le pic de leur corrélation, à ± rayon px."""
    norme = lambda t: t / (t.std() + 1e-6)
    x = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(norme(a * pa)) * np.conj(np.fft.fft2(norme(b * pb))))))
    v = x[H // 2 - rayon:H // 2 + rayon + 1, W // 2 - rayon:W // 2 + rayon + 1]
    j, i = np.unravel_index(np.argmax(v), v.shape)
    return int(i - rayon), int(j - rayon), float(v.max() / x.std())


def debruite(b, poids, n=128, pas=32, pmin=4.5, pmax=30, k=1.6):
    """Débruitage spectral adaptatif (en pleine résolution) : sur chaque fenêtre, seuls les pics de son propre spectre
    (au-dessus de son fond lissé), entre pmin et pmax px de période (dans le repère 1376 : la trame d'impression, plus
    fine, est écartée), sont gardés ; recouvrement des fenêtres. Les traits du dessin (poids faible) ne comptent pas."""
    hh, ww = b.shape
    r = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None])
    bande = ((r > 1 / (pmax * NATIF)) & (r < 1 / (pmin * NATIF))).astype(np.float32)
    fen = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    out, acc = np.zeros_like(b), np.zeros_like(b)
    bw = b * poids
    for y in range(0, hh - n + 1, pas):
        for x in range(0, ww - n + 1, pas):
            if poids[y:y + n, x:x + n].mean() < .25:
                continue
            t = bw[y:y + n, x:x + n]
            F = np.fft.fft2((t - t.mean()) * fen)
            P = np.abs(F) ** 2
            fond = np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(P), (0, 0), 5))
            rec = np.real(np.fft.ifft2(F * np.clip(1 - k * fond / (P + 1e-6), 0, 1) * bande)) * fen
            out[y:y + n, x:x + n] += rec * fen
            acc[y:y + n, x:x + n] += fen * fen
    return out / (acc + 1e-3)


def texture_personnage(zone, poids, refaire, cote='dos'):
    """La gravure du personnage, relevée sur le dos (le plus net : grille de losanges de la robe rouge, rayures de la
    noire, arcs du tablier, lignes de la manche, cercles du buste, fine grille du visage ; la face montre les mêmes,
    plus faibles ; demandé le 2026-12-08) : le dos en pleine résolution, débruité (debruite), ramené en 1376 × 1920."""
    # le relevé dépend de la zone du personnage (elle peut être redessinée dans l'outil des masques) et des poids
    cle = hashlib.md5(np.packbits(zone > 0).tobytes() + np.packbits(poids > .5).tobytes()).hexdigest()[:10]
    out = CACHE / f'{CARTE}.perso-texture-{cote}-{cle}.npy'
    if out.exists() and not refaire:
        return np.load(out).astype(np.float32)
    for vieux in [*CACHE.glob(f'{CARTE}.perso-texture-{cote}-*.npy'),
                  CACHE / f'{CARTE}.perso-texture{"" if cote == "dos" else "-" + cote}.npy']:
        vieux.unlink(missing_ok=True)
    ys, xs = np.nonzero(cv2.dilate(zone, np.ones((61, 61), np.uint8)))
    x0, y0, x1, y1 = max(xs.min(), 0), max(ys.min(), 0), min(xs.max() + 1, W), min(ys.max() + 1, H)
    scan, hf = {'dos': lambda: homographie(DOS, ROGNE_DOS), 'dos2': lambda: homographie(DOS2, ROGNE_DOS2, 1),
                'face': lambda: homographie(SCAN, ROGNE)}[cote]()
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bp = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 10)
    T = np.array([[1, 0, -x0 * NATIF], [0, 1, -y0 * NATIF], [0, 0, 1]]) @ np.diag([NATIF, NATIF, 1.0]) @ hf
    tw, th = int((x1 - x0) * NATIF), int((y1 - y0) * NATIF)
    bn = cv2.warpPerspective(bp, T, (tw, th), flags=cv2.INTER_LINEAR)
    pn = cv2.resize(poids[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_LINEAR)
    z = np.zeros((H, W), np.float32)
    z[y0:y1, x0:x1] = cv2.resize(debruite(bn, pn), (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    np.save(out, z.astype(np.float16))
    return z


def robe_rouge(f, perso=None, texte=None):
    """La partie rouge de la robe (sans le nœud du haut). Sous le texte (reposé par-dessus dans l'appli), son encre
    coupait la robe en bandes, trop petites pour être gardées : la moitié haute d'un pan, sous la première ligne,
    n'avait pas la grille (relevé le 2026-12-08). La robe est refermée à travers le texte, et dans le personnage
    (perso : le calque dessiné) des morceaux plus petits sont gardés."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2HSV)
    yy = np.arange(H)[:, None]
    m = (((hsv[..., 0] > 150) | (hsv[..., 0] < 8)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 60) & (yy > 1040) & (yy < 1700)).astype(np.uint8)
    if texte is not None:
        # toute la hauteur des lignes, pas seulement la barre fine du calque texte (relevé le 2026-12-09 : un vide sans
        # or sous la première ligne)
        tx = cv2.dilate((texte > .3).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (25, 45)))
        m |= tx & cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    if perso is not None:
        # l'ombre de la robe (le même rouge, plus sombre) : les creux entre les morceaux sont comblés là où le rouge,
        # même sombre, continue (demandé le 2026-12-09 : « du doré sur toute la surface »)
        sombre = (((hsv[..., 0] > 145) | (hsv[..., 0] < 10)) & (hsv[..., 1] > 60) & (hsv[..., 2] > 30)).astype(np.uint8)
        if texte is not None:
            sombre |= tx
        ferme = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
        m |= ferme & sombre & (yy > 1040) & (yy < 1700)
        return composantes(m & perso, lambda st: st[4] > 1500)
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


def doublure(f, sil):
    """La doublure lavande de la jupe, à droite (les détourages s'arrêtent au rouge sombre) : dans son rectangle, ce
    qui n'a pas le jaune du fond (b* < 14) et tient à la silhouette."""
    x0, y0, x1, y1 = DOUBLURE
    b = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.COLOR_BGR2LAB)[..., 2].astype(np.float32) - 128
    m = np.zeros((H, W), np.uint8)
    m[y0:y1, x0:x1] = b[y0:y1, x0:x1] < 14
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) | (sil > 0)
    lab_ = cv2.connectedComponents(m.astype(np.uint8), connectivity=4)[1]
    return np.isin(lab_, np.unique(lab_[sil > 0])).astype(np.uint8)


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


def personnage_dessine():
    """La zone du personnage dessinée à la main dans l'outil des masques (tools/detourage.py : son masque enregistré,
    tools/.cache/masques/<carte>(<rareté>).png), si elle existe : elle fait alors foi pour le contour comme pour la
    gravure du personnage (demandé le 2026-12-08), à la place des détourages automatiques."""
    p = ROOT / 'tools' / '.cache' / 'masques' / f'{CARTE}({RARETE}).png'
    if not p.exists():
        return None
    return (cv2.resize(cv2.imread(str(p), 0), (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)


def calques_dessines():
    """Les calques dessinés à la main dans l'outil des masques (tools/detourage.py, panneau « Calques » ; leurs images
    dans tools/.cache/masques/dessin/<carte>(<rareté>).<calque>.png), s'ils existent (demandé le 2026-12-08 : régler
    les effets à partir d'eux). Rend (personnage, décor) :
      - « Personnage » (perso) : tout le personnage, y compris ce qui passe derrière le décor. Il fait foi, avant le
        masque en pixels et les détourages automatiques : sa gravure, ses traits, son contour ;
      - « Décor (par-dessus) » (decor) : ce qui passe devant lui, les cristaux et les orbes. Il remplace les cristaux
        et les orbes relevés à la couleur : pas de gravure dessus, pas de contour du personnage dessous, et la
        brillance des arêtes, des éclats et des orbes ne sort pas de ses formes (cristaux)."""
    d = ROOT / 'tools' / '.cache' / 'masques' / 'dessin'
    def lit(nom):
        p = d / f'{CARTE}({RARETE}).{nom}.png'
        if not p.exists():
            return None
        m = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    perso, decor = lit('perso'), lit('decor')
    if perso is None or not perso.any():
        return None, None
    return perso, decor if decor is not None else np.zeros((H, W), np.uint8)


def contour_dessine(perso, debut=1.0, epaisseur=2.5):
    """Le contour du personnage d'après son tracé à la main (calque « Personnage » ; demandé le 2026-12-08 : « fais
    briller mon propre tracé, il est là pour ça »), plus le trait relevé sur la carte : une bande le long du tracé,
    côté intérieur, sur le trait d'encre (le tracé suit son bord extérieur : mesuré sur Noëlle, le trait est le plus
    sombre à 3 px à l'intérieur, de 1 à 5 px) ; plus fine que lui (demandé le 2026-12-08 : 2,5 px, de debut à
    debut + epaisseur px du tracé). Bord adouci (anticrénelage)."""
    d = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5) - .5
    return (np.clip(d - debut + .5, 0, 1) * np.clip(debut + epaisseur + .5 - d, 0, 1) * (perso > 0)).astype(np.float32)


def ronds(m):
    """Les ronds d'un masque : ses morceaux d'un seul tenant qui remplissent leur cercle (les orbes du calque Décor,
    posées à l'outil Cercle ; un triangle remplit 41 % du sien au plus, un carré 64 %)."""
    out = np.zeros_like(m)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 12000:
            continue
        c = cv2.findContours((lbl[y:y + h, x:x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        (cx, cy), r = cv2.minEnclosingCircle(c)
        # (le cercle compté en pixels, dans la carte : un petit rond de 13 px, ou un rond coupé par le bord, en est un)
        yy, xx = np.mgrid[y:y + h, x:x + w]
        if a / max(1, ((xx - x - cx) ** 2 + (yy - y - cy) ** 2 <= (r + .25) ** 2).sum()) > .86:
            out[lbl == i] = 1
    return out


def visage(f, zone):
    """Le visage (peau, yeux, bouche ; demandé le 2026-12-08 : pas de texture dessus) : dans son rectangle (VISAGE),
    la peau (très claire, un peu jaune : ni le lilas des cheveux ni le blanc du col), son plus grand morceau et ceux
    qui le touchent presque (la joue, de l'autre côté d'un œil) ; leur enveloppe convexe prend les yeux, les sourcils
    et la bouche, un peu élargie (les cils)."""
    l = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
    x0, y0, x1, y1 = VISAGE
    peau = np.zeros((H, W), np.uint8)
    peau[y0:y1, x0:x1] = ((l[..., 0] > 200) & (l[..., 2] - 128 > 6.5) & (l[..., 1] - 128 < 10))[y0:y1, x0:x1]
    peau = cv2.morphologyEx(peau, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(peau, 8)
    if n < 2:
        return np.zeros((H, W), np.float32)
    grand = 1 + int(np.argmax(st[1:, 4]))
    pres = cv2.dilate((lbl == grand).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (71, 71)))
    garde_ = [i for i in range(1, n) if i == grand or (st[i, 4] >= 150 and pres[lbl == i].any())]
    pts = cv2.findNonZero(np.isin(lbl, garde_).astype(np.uint8))
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    m &= cv2.dilate(np.isin(lbl, garde_).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57)))  # pas au-delà
    return cv2.GaussianBlur((m & (zone > 0)).astype(np.float32), (0, 0), 2)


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


def cristaux(f, reg, sans_encre=None, texte=None, decor=None):
    """Cristaux et orbes sur la face : remplissage, orbes, arêtes (leur trait clair imprimé). sans_encre : 0 sur
    l'encre du texte, qui assombrit la moyenne des alentours et faisait passer pour un trait clair le bord d'un aplat
    clair le long d'une ligne de texte ; texte : les lignes de texte, où une arête n'est gardée que si le dos (sans
    texte) montre lui aussi un trait clair (le liseré blanc des caractères passait pour une arête).
    decor : le calque « Décor (par-dessus) » dessiné à la main (calques_dessines), s'il existe. Il fait foi et
    remplace toute détection (demandé le 2026-12-08 : le tracé à la main rend la détection obsolète ; plus de calque
    « arêtes, orbes et éclats » cherché sur la carte) : l'effet des cristaux est porté par ses formes mêmes, pas de
    gravure dessus. Sa force seule suit ce qui est imprimé dedans : les traits et les aplats clairs à plein, le corps
    translucide des cristaux en voile léger (plein partout, il effaçait leur dessin sous un aplat de métal) ; ses
    ronds (ronds) sont les orbes, le disque à plein."""
    lum, teinte, chroma = lab(f)
    if decor is not None:
        orbes = ronds(decor)
        cr = decor & (1 - orbes)
        print(f'décor dessiné : {cv2.connectedComponents(cr, connectivity=8)[0] - 1} cristal(aux), '
              f'{cv2.connectedComponents(orbes, connectivity=8)[0] - 1} orbe(s) ; son effet suit ses formes, sans détection')
        lf = lab(f, .8)[0]
        q = np.percentile(lf[cr > 0], [50, 99]) if cr.any() else (0., 255.)
        clair = np.clip((lf - q[0]) / (q[1] - q[0] + 1e-6), 0, 1)
        doux = cv2.GaussianBlur(decor.astype(np.float32), (0, 0), .7)
        return decor.copy(), doux * np.maximum(.22 + .78 * clair ** 1.3, orbes), orbes
    rempli_s, arete_s = cristaux_scan(reg)
    jaune = np.clip((teinte - 60) / 50, 0, 1) * np.clip((chroma - 15) / 20, 0, 1)
    cr = (cv2.medianBlur((jaune * 255).astype(np.uint8), 9) > 105).astype(np.uint8)
    cr = cv2.morphologyEx(cr, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cr = cv2.morphologyEx(cr, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    cr = composantes(cr, lambda st: st[4] > 600)
    # en bas, le sol a leur teinte : seulement les polygones fermés par les arêtes du scan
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
    if sans_encre is not None:
        ar &= cv2.erode(sans_encre, np.ones((7, 7), np.uint8)) > .5
    ar = composantes(ar, lambda st: max(st[2], st[3]) >= 25)
    germes = ar & (cv2.dilate(orbes, np.ones((9, 9), np.uint8)) == 0)  # le bord rond d'une orbe n'est pas une arête
    # le trait clair imprimé lui-même, sur toute son épaisseur (plus clair que ses deux côtés) : pas un trait refait,
    # ni deux bords de part et d'autre (ce que donnait la crête fine sur les traits larges)
    lf = lab(f, .6)[0]
    w = np.ones((H, W), np.float32) if sans_encre is None else sans_encre.astype(np.float32)
    loc = lf - cv2.GaussianBlur(lf * w, (0, 0), 6) / (cv2.GaussianBlur(w, (0, 0), 6) + 1e-3)
    plus = np.zeros_like(ar)
    for a, b in ARETES_EN_PLUS:
        cv2.line(plus, a, b, 1, 7)
    ar = np.maximum(np.clip((loc - 1.5) / 7, 0, 1) * cv2.dilate(ar, np.ones((9, 9), np.uint8)),
                    np.clip((loc - .5) / 4, 0, 1) * plus)  # le long d'un départ, plus sensible (trait peu contrasté)
    if texte is not None:
        ld = lab(reg, 1.0)[0]
        vu = cv2.dilate((ld - cv2.GaussianBlur(ld, (0, 0), 6) > 1.0).astype(np.uint8), np.ones((9, 9), np.uint8))
        germes &= np.where(cv2.dilate(texte, np.ones((13, 13), np.uint8)) > .3, vu, 1).astype(np.uint8)
    # sur le dos, les arêtes sont des traits clairs bien plus marqués que les traits de sa gravure
    ld = lab(reg, 1.0)[0]
    dos_ar = np.maximum(cretes(255 - ld, 1.5), cretes(255 - ld, 2.5)) > 45
    dos_ar = composantes(dos_ar & (carte(reg, 12) > .5), lambda st: max(st[2], st[3]) >= 30)
    larges = bandes_larges(reg, f, orbes, sans_encre)
    ar = aretes_droites(germes, np.clip((loc - 1.5) / 7, 0, 1), dos_ar, ARETES_EN_PLUS, deja=larges,
                        texte=None if texte is None else cv2.dilate(texte, np.ones((25, 25), np.uint8)) > .3,
                        cache=None if sans_encre is None else cv2.dilate(1 - sans_encre, np.ones((5, 5), np.uint8)))
    disque = cv2.GaussianBlur(cv2.erode(orbes, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), .8)
    ar = np.maximum(ar, disque)  # les orbes : le disque lui-même (pas d'arête imprimée)
    ar = np.maximum(ar, eclats(f, texte))
    en = eclat_du_nom(f, cr, sans_encre)
    cr = np.maximum(cr, (en > .5).astype(np.uint8))
    return np.maximum(cr, orbes), np.maximum(ar, en), orbes


def eclats(f, texte=None):
    """Les éclats clairs des cristaux, remplis sur toute leur largeur : ceux du bas à droite, là où le repère de
    l'utilisateur les marque en vert, et ceux d'ECLATS_EN_PLUS ; partout le clair de la carte elle-même (ses bords,
    pas ceux du repère). Pas le liseré blanc du texte, clair lui aussi (texte : les lignes de texte)."""
    guide = poly(ECLATS_EN_PLUS)
    if REPERE.exists():
        ref = cv2.imread(str(REPERE)).astype(np.float32)
        vert = cv2.resize(np.clip((ref[..., 1] - ref[..., 2] - 60) / 80, 0, 1), (W, H), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[:H, :W]
        zone = (xx >= ECLATS_ZONE[0]) & (yy >= ECLATS_ZONE[1])
        guide |= cv2.dilate(((vert > .5) & zone).astype(np.uint8), np.ones((11, 11), np.uint8))
    clair = np.clip((lab(f, .7)[0] - 222) / 14, 0, 1) * guide
    if texte is not None:
        clair = clair * (cv2.dilate(texte, np.ones((17, 17), np.uint8)) < .3)
    clair = cv2.morphologyEx(clair.astype(np.float32), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(clair, (0, 0), .6)


def eclat_du_nom(f, cr_face, sans_encre=None):
    """Le cristal qui passe derrière le bandeau du nom (demandé le 2026-12-08 : il doit briller lui aussi). Un éclat
    plein, sans trait clair à son bord, que la face montre à travers le bandeau : parmi les cristaux qui touchent le
    bandeau, à moins de 60 px de lui, son jaune clair lui-même (ses bords, ceux de la carte), sans l'or du cadre
    (sans_encre : 0 sur les dorures)."""
    nom = (calque('nom') > .5).astype(np.uint8)
    lbl = cv2.connectedComponents(cr_face.astype(np.uint8), connectivity=8)[1]
    touche = np.unique(lbl[cv2.dilate(nom, np.ones((9, 9), np.uint8)) > 0])
    zone = cv2.dilate(np.isin(lbl, touche[touche > 0]).astype(np.uint8), np.ones((7, 7), np.uint8))         & cv2.dilate(nom, np.ones((121, 121), np.uint8))
    lum, teinte, chroma = lab(f, .7)
    m = np.clip((lum - 185) / 20, 0, 1) * np.clip((teinte - 74) / 8, 0, 1) * np.clip((chroma - 22) / 10, 0, 1) * zone
    if sans_encre is not None:
        m = m * cv2.erode(sans_encre, np.ones((3, 3), np.uint8))
    m = m * composantes((m > .5).astype(np.uint8), lambda st: st[4] >= 300)
    print(f'cristal derrière le bandeau du nom : {int((m > .5).sum())} px')
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), .6)


def dorure(f, dos):
    """Ce qui est imprimé en or par-dessus l'illustration (demandé le 2026-12-08 : brillant, doré, sans texture) : le
    cadre du nom et le nom, le chiffre des PV, l'hexagone de la rareté. Rend (tout, la part du bandeau du nom).
    L'or : un jaune vif et clair de la face, que le dos (sans rien d'imprimé par-dessus) n'a pas au même endroit (un
    cristal jaune passe derrière le bandeau) ; le cadre est symétrique : là où le cristal le croise, sa moitié en
    miroir dit où il passe."""
    lum, teinte, chroma = lab(f, .7)
    ld, td, cd = lab(dos, 2.0)
    jaune = (teinte > 55) & (teinte < 102) & (chroma > 40) & (lum > 140)
    jaune_dos = cv2.dilate(((td > 70) & (cd > 28) & (ld > 135)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    nom = calque('nom') > .5
    xs = np.nonzero(nom.any(0))[0]
    axe = (xs.min() + xs.max()) / 2
    cadre = jaune & nom & ~jaune_dos
    miroir = cv2.warpAffine(cadre.astype(np.uint8), np.float32([[-1, 0, 2 * axe], [0, 1, 0]]), (W, H)) > 0
    cadre |= cv2.dilate(miroir.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & jaune & nom
    cadre = composantes(cadre, lambda st: st[4] >= 30)
    # le cadre du nom : le gabarit net des R4 (demandé le 2026-12-09 : il passe par-dessus tout, droit et entier sur
    # toute sa longueur ; relevé sur la carte, le cristal qui le croise le rognait), plus les lettres, prises comme
    # sur les autres R4 (sur celles de la R3)
    import dorures as D
    let, _ = D.lettres_r4(CARTE, D.or_(D.face(CARTE, '4'))[0])
    cadre = np.maximum(D.cadre_r4(D.gabarits()), let.astype(np.float32))
    pv = jaune & (cv2.erode(calque('pv'), np.ones((9, 9), np.uint8)) > .5) & (chroma > 50)
    pv = composantes(cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), lambda st: st[4] >= 400)
    x0, y0, x1, y1 = HEXA_RARETE
    hexa = np.zeros((H, W), np.uint8)
    hexa[y0:y1, x0:x1] = (calque('texte')[y0:y1, x0:x1] > .5) & (lum[y0:y1, x0:x1] > 105)  # sans le chiffre, sombre
    doux_ = lambda m: cv2.GaussianBlur(m.astype(np.float32), (0, 0), .7)
    return np.maximum.reduce([doux_(cadre), doux_(pv), doux_(hexa)]), doux_(cadre)


def polygone(c, eps):
    """Un contour ramené à un polygone aux côtés droits : ses sommets par Douglas-Peucker, puis chaque côté ajusté sur
    ses points (sauf près des sommets) et chaque sommet remis à l'intersection de ses deux côtés."""
    pts = c[:, 0, :].astype(np.float64)
    ap = cv2.approxPolyDP(c, eps, True)[:, 0, :]
    if len(ap) < 3:
        return ap.astype(np.float64)
    idx = [int(np.argmin(np.abs(pts - v).sum(1))) for v in ap]
    cotes = []
    for i in range(len(idx)):
        a, b = idx[i], idx[(i + 1) % len(idx)]
        seg = pts[a:b + 1] if b > a else np.vstack([pts[a:], pts[:b + 1]])
        m = len(seg)
        if m < 12:
            cotes.append(None)
            continue
        coeur = seg[m // 8: m - m // 8]
        centre = coeur.mean(0)
        cotes.append((centre, np.linalg.svd(coeur - centre, full_matrices=False)[2][0]))
    out = []
    for i in range(len(idx)):
        v, g, d = ap[i].astype(np.float64), cotes[i - 1], cotes[i]
        if g is not None and d is not None:
            (c1, u1), (c2, u2) = g, d
            det = u2[0] * u1[1] - u1[0] * u2[1]
            if abs(det) > .12:  # deux côtés presque alignés : leur intersection est mal définie
                x = c1 + ((c2[1] - c1[1]) * u2[0] - (c2[0] - c1[0]) * u2[1]) / det * u1
                if np.hypot(*(x - v)) < 3 * eps:
                    v = x
        elif g is not None or d is not None:
            c1, u1 = g if g is not None else d
            x = c1 + ((v - c1) @ u1) * u1
            if np.hypot(*(x - v)) < 2 * eps:
                v = x
        out.append(v)
    return np.array(out)


def bandes_larges(dos, f, orbes, sans_encre=None, seuil=10.5, z=3, k=4, eps=1.4):
    """Les arêtes larges des cristaux (bandes et rayons clairs du bas, qui s'élargissent), relevées sur le dos : il
    les montre d'un vert net (a* bien plus bas que les alentours), sans texte ni dégradé, là où la face les mêle à
    l'encre et à la lumière. Leur tracé est droit (indiqué le 2026-12-08) : le contour de chaque bande est ramené à un
    polygone (polygone), relevé sur le dos agrandi 3 fois, dessiné 4 fois plus grand (rendu tel quel, pour
    aretes_droites). Seulement les bandes d'au moins 5 px de large, que la face montre claires elles aussi (pas
    l'aplat d'un cristal, ni un volant blanc de la robe, ni une orbe) ; les traits fins viennent de la face."""
    a = cv2.cvtColor(cv2.GaussianBlur(dos, (0, 0), 1.6), cv2.COLOR_BGR2LAB).astype(np.float32)[..., 1] - 128
    p = cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    fond = cv2.resize(cv2.medianBlur(np.clip(p + 128, 0, 255).astype(np.uint8), 31).astype(np.float32) - 128, (W, H),
                      interpolation=cv2.INTER_LINEAR)
    d = (fond - a) * carte(dos, 6)
    m = (d > seuil).astype(np.uint8)
    rond = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    lum, teinte, chroma = lab(f, 1.0)
    clair = ((lum > 222) & (teinte > 76)).astype(np.uint8)
    cache = np.zeros((H, W), np.uint8) if sans_encre is None else cv2.dilate(1 - sans_encre, np.ones((5, 5), np.uint8))
    coeur = cv2.erode(m & (clair | cache), rond(2)) & (1 - cache)  # large, et clair sur la face
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, 8)
    compte = lambda w: np.bincount(lbl.ravel(), weights=w.ravel().astype(np.float32), minlength=n)
    part_coeur, part_orbe = compte(coeur), compte(cv2.dilate(orbes, np.ones((5, 5), np.uint8))) / np.maximum(st[:, 4], 1)
    garde = [i for i in range(1, n) if st[i, 4] >= 200 and part_coeur[i] >= 40 and part_orbe[i] < .6]
    large = cv2.dilate(np.isin(lbl, garde).astype(np.uint8), np.ones((3, 3), np.uint8))
    m3 = ((cv2.resize(d, (W * z, H * z), interpolation=cv2.INTER_CUBIC) > seuil)
          & (cv2.resize(large, (W * z, H * z), interpolation=cv2.INTER_NEAREST) > 0)).astype(np.uint8)
    cont, hier = cv2.findContours(m3, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = np.zeros((H * k, W * k), np.uint8)
    # la face, pour y recaler chaque bande : son clair (+) et ce qui ne l'est pas (−), hors de l'encre
    bilan = (cv2.GaussianBlur(np.clip((lum - 212) / 16, 0, 1) * (teinte > 76), (0, 0), .8) - .45) * (1 - cache)
    R, nb, ecarts = 5, 0, []
    for i, c in enumerate(cont):
        if hier[0][i][3] >= 0 or cv2.contourArea(c) < 60 * z * z:
            continue
        formes = [(polygone(c, eps * z), 255)]
        j = hier[0][i][2]
        while j >= 0:  # ses trous (l'intérieur d'un cristal), pas les piqûres
            if cv2.contourArea(cont[j]) >= 25 * z * z:
                formes.append((polygone(cont[j], eps * z), 0))
            j = hier[0][j][0]
        x, y, w, h = cv2.boundingRect(c)

        def dessin(e, marge, dec=(0., 0.)):
            """La bande à l'échelle e (px de la face × e), décalée de dec (px de la face)."""
            x0, y0 = max(int(x * e / z) - marge, 0), max(int(y * e / z) - marge, 0)
            x1, y1 = min(int((x + w) * e / z) + marge, W * e), min(int((y + h) * e / z) + marge, H * e)
            im = np.zeros((y1 - y0, x1 - x0), np.uint8)
            for q, v in formes:
                q = (q + .5) * (e / z) + np.array(dec) * e - (x0, y0)
                cv2.fillPoly(im, [np.round(q * 16).astype(np.int32)], v, cv2.LINE_AA, shift=4)
            return im, x0, y0

        # le dos n'est pas imprimé exactement comme la face (1 à 2 px d'écart sur les cristaux) : la bande est
        # glissée là où elle couvre le mieux le clair de la face et le moins le reste
        im, x0, y0 = dessin(1, R + 2)
        b = bilan[y0:y0 + im.shape[0], x0:x0 + im.shape[1]]
        mf = im.astype(np.float32) / 255
        sc = np.array([[float((b[R + dy:b.shape[0] - R + dy, R + dx:b.shape[1] - R + dx] * mf[R:-R, R:-R]).sum())
                        for dx in range(-R, R + 1)] for dy in range(-R, R + 1)])
        sc -= .01 * mf.sum() * np.hypot(*np.mgrid[-R:R + 1, -R:R + 1])  # à égalité (le long d'une bande), le plus près
        iy, ix = np.unravel_index(np.argmax(sc), sc.shape)
        fin = lambda v, n: 0. if n in (0, 2 * R) or v[0] + v[2] >= 2 * v[1] else .5 * (v[0] - v[2]) / (v[0] - 2 * v[1] + v[2])
        dec = (ix - R + fin(sc[iy, ix - 1:ix + 2] if 0 < ix < 2 * R else None, ix),
               iy - R + fin(sc[iy - 1:iy + 2, ix] if 0 < iy < 2 * R else None, iy))
        ecarts.append('(%.1f, %.1f)' % dec)
        im, x0, y0 = dessin(k, 8, dec)
        zone = out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]]
        np.maximum(zone, im, out=zone)
        nb += 1
    print(f'arêtes larges : {nb} bande(s) relevée(s) sur le dos, recalée(s) sur la face de {" ".join(ecarts)} px')
    return out


def aretes_droites(germes, plein, dos_ar, plus=(), lmin=22, deja=None, texte=None, cache=None):
    """Les arêtes des cristaux sont des traits droits (indiqué le 2026-12-08) : chaque trait clair est ramené à sa
    droite. Les droites viennent des germes (crêtes fines des traits clairs de la face ; transformée de Hough, puis
    regroupées et ajustées). Le long de chacune, le trait va aussi loin que la face le montre, et le dos (dos_ar : ses
    traits clairs, que rien ne cache ; recalé trait par trait, à ± 4 px en travers) le prolonge là où la face ne le
    montre plus : la pointe qui passe derrière les icônes, le cristal derrière le nom. Ses deux bords, mesurés sur la
    face (plein : le clair sur toute son épaisseur), sont eux aussi ramenés à des droites (un trait peut s'élargir d'un
    bout à l'autre ; par tronçons, une valeur basse : les débords sont des excès) : plus de pixels qui débordent.
    Dessiné 4 fois plus grand, puis réduit."""
    k = 4
    out = np.zeros((H * k, W * k), np.uint8) if deja is None else deja.copy()
    # les bandes larges déjà relevées sur le dos (à quelques px de la face) : pas de trait refait le long d'elles
    pres_larges = np.zeros((H, W), np.uint8) if deja is None else cv2.dilate(
        (cv2.resize(deja, (W, H), interpolation=cv2.INTER_AREA) > 40).astype(np.uint8), np.ones((9, 9), np.uint8))
    lignes = cv2.HoughLinesP(germes.astype(np.uint8) * 255, 1, np.pi / 360, threshold=16, minLineLength=lmin, maxLineGap=6)
    segs = [] if lignes is None else [l for l in lignes.reshape(-1, 4).astype(np.float32)]
    segs += [np.float32([*a, *b]) for a, b in plus]
    segs.sort(key=lambda l: -np.hypot(l[2] - l[0], l[3] - l[1]))
    gy, gx = np.nonzero(germes)
    pts = np.stack([gx, gy], 1).astype(np.float32)
    pris = np.zeros(len(segs), bool)
    face_ok = cv2.dilate(germes.astype(np.uint8), np.ones((3, 3), np.uint8))
    for a, b in plus:
        cv2.line(face_ok, tuple(map(int, a)), tuple(map(int, b)), 1, 3)
    dos_ok = cv2.dilate(dos_ar.astype(np.uint8), np.ones((3, 3), np.uint8))
    offs = np.arange(-30, 30.01, .5).astype(np.float32)
    z = len(offs) // 2
    lit = lambda m, x, y: m[np.clip(np.round(y).astype(int), 0, m.shape[0] - 1), np.clip(np.round(x).astype(int), 0, m.shape[1] - 1)] > 0
    n_traits = 0
    for i, l in enumerate(segs):
        if pris[i]:
            continue
        c, u = (l[:2] + l[2:]) / 2, (l[2:] - l[:2]) / np.hypot(*(l[2:] - l[:2]))
        nrm = np.array([-u[1], u[0]], np.float32)
        for _ in range(2):  # la droite ajustée sur les germes qui la longent
            if len(pts):
                d = (pts - c) @ nrm
                pr = pts[(np.abs(d) < 2.5) & (np.abs((pts - c) @ u) < 1.2 * np.hypot(*(l[2:] - l[:2])) + 40)]
                if len(pr) >= lmin:
                    c = pr.mean(0)
                    u = np.linalg.svd(pr - c, full_matrices=False)[2][0].astype(np.float32)
                    nrm = np.array([-u[1], u[0]], np.float32)
        for j in range(i, len(segs)):  # les segments de la même droite
            a, b = segs[j][:2], segs[j][2:]
            if not pris[j] and abs((a - c) @ nrm) < 3 and abs((b - c) @ nrm) < 3:
                pris[j] = True
        t = np.arange(-2600, 2600, dtype=np.float32)
        px, py = c[0] + t * u[0], c[1] + t * u[1]
        dedans = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1)
        t, px, py = t[dedans], px[dedans], py[dedans]
        sf = lit(face_ok, px, py)
        if sf.sum() < lmin:
            continue
        # le dos, recalé en travers sur ce que la face montre de ce trait
        accords = [(int((sf & lit(dos_ok, px + dl * nrm[0], py + dl * nrm[1])).sum()), -abs(dl), dl) for dl in np.arange(-4, 4.5, .5)]
        accord, _, dl = max(accords)
        sd = lit(dos_ok, px + dl * nrm[0], py + dl * nrm[1]) if accord >= .3 * sf.sum() else np.zeros_like(sf)
        s_ = cv2.morphologyEx((sf | sd).astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
        if cache is not None:
            # un trait qui passe derrière une icône ou le nom reste un seul trait : ce qui le cache ne le coupe pas
            # (la pointe du cristal dépasse au-dessus de l'icône ; le recalage du dos la manquait), ni le clair de
            # la face entre deux de ses bouts
            pont = cv2.morphologyEx(((s_ > 0) | lit(cache, px, py) | lit(plein > .5, px, py)).astype(np.uint8)[None],
                                    cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
            bp = np.flatnonzero(np.diff(np.concatenate([[0], pont, [0]])))
            s2 = np.zeros_like(s_)
            for a, b in zip(bp[::2], bp[1::2]):
                vus = np.flatnonzero(s_[a:b])
                if len(vus):
                    s2[a + vus[0]:a + vus[-1] + 1] = 1
            s_ = s2
        bornes = np.flatnonzero(np.diff(np.concatenate([[0], s_, [0]])))
        prof = cv2.remap(plein, px[:, None] + offs[None] * nrm[0], py[:, None] + offs[None] * nrm[1], cv2.INTER_LINEAR) > .5
        couvert = lit(pres_larges, px, py)
        for a, b in zip(bornes[::2], bornes[1::2]):
            if couvert[a:b].any():  # seulement sa plus longue partie hors des bandes larges
                lb = np.flatnonzero(np.diff(np.concatenate([[0], (~couvert[a:b]).astype(np.int8), [0]])))
                if not len(lb):
                    continue
                j = int(np.argmax(lb[1::2] - lb[::2]))
                a, b = a + lb[2 * j], a + lb[2 * j + 1]
            if b - a < lmin or sf[a:b].sum() < max(lmin, .3 * (b - a)):
                continue
            # un trait large a des germes sur ses deux bords, donc plusieurs droites : il n'est dessiné qu'une fois
            # (par sa plus longue droite, sur toute sa largeur), sinon ses bords sont en dents de scie
            if lit(out, px[a:b] * k, py[a:b] * k).mean() > .6:
                continue
            # le long d'une ligne de texte, le liseré clair des caractères fait des germes alignés : un trait qui
            # reste dans le texte n'est gardé que si la face le montre aussi hors du texte
            if texte is not None:
                dans = lit(texte, px[a:b], py[a:b])
                if dans.mean() > .5 and (sf[a:b] & ~dans).sum() < lmin:
                    continue
            tt, bords = t[a:b], []
            for sens in (-1, 1):
                col = prof[a:b, z::sens]
                deb = np.argmax(col[:, :5], 1)  # la bande commence à moins de 2 px de la droite
                e = np.array([(np.argmin(np.concatenate([r[d0:], [False]])) + d0 - 1) * .5 if r[d0] else np.nan
                              for r, d0 in zip(col, deb)], np.float32)
                ok = sf[a:b] & np.isfinite(e)
                if ok.sum() < 8:
                    bords.append((0., .7))
                    continue
                tr = np.array_split(np.flatnonzero(ok), min(5, max(1, ok.sum() // 12)))
                tm = np.array([tt[q].mean() for q in tr]); em = np.array([np.percentile(e[q], 35) for q in tr])
                pente, base = np.polyfit(tm, em, 1) if len(tr) >= 3 else (0., float(np.median(em)))
                bords.append((float(pente), float(base), float(em.max())))
            ep = lambda sens, tv: float(np.clip(bords[sens][0] * tv + bords[sens][1], .4, bords[sens][-1] + 1 if len(bords[sens]) > 2 else 1.5))
            t0, t1 = tt[0], tt[-1]
            if deja is not None and ep(0, t0) + ep(1, t0) + ep(0, t1) + ep(1, t1) > 16:
                continue  # plus de 8 px de large : pas un trait mais l'aplat d'un éclat (les bandes larges sont déjà là)
            p0, p1 = c + t0 * u, c + t1 * u
            quad = np.array([p0 - ep(0, t0) * nrm, p1 - ep(0, t1) * nrm, p1 + ep(1, t1) * nrm, p0 + ep(1, t0) * nrm])
            cv2.fillPoly(out, [np.round((quad + .5) * k * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
            n_traits += 1
    print(f'arêtes : {n_traits} traits droits')
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def cretes(lum, s):
    """Traits sombres : courbure forte en travers, faible le long."""
    g = cv2.GaussianBlur(lum, (0, 0), s)
    xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    r = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2)
    return np.maximum((xx + yy + r) / 2 - np.abs((xx + yy - r) / 2) * .5, 0) * s * s


def silhouette_calee(f, silhouette, r_in=9, r_out=11):
    """La silhouette calée sur le trait sombre imprimé au bord du personnage et de ses vêtements : la ligne de partage
    des eaux entre l'intérieur et l'extérieur sûrs (à 10 px du bord du détourage), sur un relief dont le trait sombre
    est la crête ; là où la carte n'a pas de trait (ruban flou), une crête douce sur le bord du détourage."""
    from scipy import ndimage
    lf = lab(f, .8)[0]
    sombre = np.clip(cv2.GaussianBlur(lf, (0, 0), 6) - lf, 0, 40) / 40
    s0 = (cv2.GaussianBlur(silhouette.astype(np.float32), (0, 0), 2.5) > .5).astype(np.uint8)
    d = cv2.distanceTransform(s0, cv2.DIST_L2, 5) + cv2.distanceTransform(1 - s0, cv2.DIST_L2, 5)
    relief = sombre + .12 * np.clip(1 - d / 12, 0, 1)
    rond = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    marques = np.zeros((H, W), np.int32)
    marques[cv2.erode(s0, rond(r_in)) > 0] = 2
    marques[cv2.erode(1 - s0, rond(r_out)) > 0] = 1
    m = ndimage.watershed_ift((np.clip(relief, 0, 1.2) / 1.2 * 65535).astype(np.uint16), marques) == 2
    return m.astype(np.uint8), sombre


def contour_fin(f, silhouette, largeur=1.4):
    """Le contour du personnage (demandé le 2026-12-08 : qu'il suive parfaitement le personnage et ses vêtements, plus
    fin, discret et lisse) : une ligne continue de largeur constante (~3 px ici, 1,5 px à 688), anticrénelée, sur le
    bord de la silhouette calée sur le trait imprimé (silhouette_calee) ; plus arrondie là où la carte n'a pas de
    trait (son bord y est flou)."""
    m, sombre = silhouette_calee(f, silhouette)
    mf = m.astype(np.float32)
    g1, g2 = cv2.GaussianBlur(mf, (0, 0), 1.6), cv2.GaussianBlur(mf, (0, 0), 6)
    bord = cv2.dilate(m, np.ones((7, 7), np.uint8)) - cv2.erode(m, np.ones((7, 7), np.uint8))
    trait = cv2.GaussianBlur(cv2.dilate(sombre * bord, np.ones((5, 5), np.uint8)), (0, 0), 8)
    k = np.clip((trait - .04) / .08, 0, 1)
    g = g1 * k + g2 * (1 - k)
    pente = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8
    c = np.clip(largeur + .5 - np.abs(g - .5) / np.maximum(pente, 1e-4), 0, 1)
    c[:4], c[-4:], c[:, :4], c[:, -4:] = 0, 0, 0, 0
    return c


def lisse_ferme(p, s):
    """Une courbe fermée (n × 2) lissée le long de son abscisse (gaussienne d'écart s points)."""
    k = int(4 * s) | 1
    noyau = cv2.getGaussianKernel(2 * k + 1, s)[:, 0]
    q = np.concatenate([p[-k:], p, p[:k]])
    return np.stack([np.convolve(q[:, i], noyau, 'same')[k:-k] for i in (0, 1)], 1).astype(np.float32)


def reechantillonne(p, pas=1.0):
    """Une courbe fermée reprise à pas constant le long de sa longueur."""
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.arange(0, s[-1], pas)
    return np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1).astype(np.float32)


def contour_trace(f, silhouette, rayon=8.0, pas=.5, raideur=.35, rappel=.004, lissage=1.3, largeur=1.5, k=4, autre=None):
    """Le contour du personnage tracé comme une courbe (demandé le 2026-12-08 : pas lisse, il doit correspondre
    parfaitement au contour du modèle) : le bord du détourage n'est qu'un départ ; en chacun de ses points, le long de
    sa normale (± rayon px, au demi-pixel), on cherche le bord imprimé (le trait sombre, et le saut de couleur là où
    il n'y a pas de trait), et la suite de décalages qui suit le mieux ce bord sans à-coups est choisie d'un bloc
    (programmation dynamique sur la courbe fermée) ; puis la courbe est lissée et dessinée d'un trait de largeur
    constante, anticrénelé (dessiné k fois plus grand, puis réduit). Rend le masque et les courbes.
    autre : (image, zone) : dans cette zone, le bord est cherché sur cette autre image (le dos, sous le bandeau du
    nom : l'épée y passe, et le cadre doré de la face attirerait la courbe)."""
    s0 = (silhouette > 0).astype(np.uint8)
    bande = cv2.dilate(s0, np.ones((21, 21), np.uint8)) - cv2.erode(s0, np.ones((21, 21), np.uint8)) > 0

    def relief(im):
        lum = lab(im, .6)[0]
        l3 = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
        saut = np.sqrt(sum(cv2.Sobel(l3[..., i], cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(l3[..., i], cv2.CV_32F, 0, 1, ksize=3) ** 2
                           for i in range(3)))
        trait = cretes(lum, 1.3)
        return np.clip(trait / np.percentile(trait[bande], 97), 0, 1) + .6 * np.clip(saut / np.percentile(saut[bande], 97), 0, 1)
    e = relief(f)
    if autre is not None:
        z = cv2.GaussianBlur(autre[1].astype(np.float32), (0, 0), 2)
        e = e * (1 - z) + relief(autre[0]) * z
    e = cv2.GaussianBlur(e, (0, 0), .7)
    offs = np.arange(-rayon, rayon + pas / 2, pas).astype(np.float32)
    n_o = len(offs)
    cout = raideur * (offs[:, None] - offs[None]) ** 2
    courbes = []
    for c in cv2.findContours(s0, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) < 120:
            continue
        p = reechantillonne(lisse_ferme(c[:, 0, :].astype(np.float32), 1.2))
        n = len(p)
        t = lisse_ferme(np.roll(p, -1, 0) - np.roll(p, 1, 0), 3.0)
        t /= np.maximum(np.hypot(t[:, 0], t[:, 1]), 1e-6)[:, None]
        nor = np.stack([t[:, 1], -t[:, 0]], 1)
        px, py = (p[:, None, i] + offs[None] * nor[:, None, i] for i in (0, 1))
        gain = cv2.remap(e, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        gain -= rappel * offs[None] ** 2
        rec = min(n, 300)  # la courbe est fermée : déroulée avec un recouvrement
        idx = np.concatenate([np.arange(n - rec, n), np.arange(n), np.arange(rec)])
        score, prec = gain[idx[0]].copy(), np.zeros((len(idx), n_o), np.int32)
        for j in range(1, len(idx)):
            m = score[None] - cout
            prec[j] = np.argmax(m, 1)
            score = m[np.arange(n_o), prec[j]] + gain[idx[j]]
        i, chemin = int(np.argmax(score)), np.zeros(len(idx), np.int32)
        for j in range(len(idx) - 1, -1, -1):
            chemin[j] = i
            i = prec[j, i]
        q = p + offs[chemin[rec:rec + n]][:, None] * nor
        # dans un creux serré, les normales se croisent et la courbe revient sur ses pas : ces points sont retirés
        avance = np.sum((np.roll(q, -1, 0) - q) * t, 1) > .1
        avance = np.minimum.reduce([np.roll(avance, d) for d in range(-2, 3)])
        if avance.sum() > 60:
            q = q[avance]
        courbes.append(lisse_ferme(reechantillonne(q), lissage))
    m = np.zeros((H * k, W * k), np.uint8)
    for q in courbes:
        cv2.polylines(m, [np.round(q * k * 16).astype(np.int32)], True, 255, max(1, int(round(largeur * k))), cv2.LINE_AA, shift=4)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0
    return m, courbes


def trait_imprime(f, courbes, demi=3.2, k=4, sans_trait=None):
    """Le trait de contour imprimé lui-même (demandé le 2026-12-08 : le colorer, plutôt que poser un trait par-dessus,
    qui donnait l'impression d'un contour retracé à la main) : à moins de demi px de la courbe tracée, ce qui est un
    trait sombre fin sur la carte (plus sombre que ses deux côtés : chapeau haut-de-forme noir), sur toute son
    épaisseur ; le long d'un aplat sombre (manche, jupe noire), où le trait se fond dans l'aplat, le seul bord de
    l'aplat. Le contour est continu (redemandé le 2026-12-08 : ses traits ne se touchaient pas toujours, et les
    rubans derrière le dos comme l'épée doivent en avoir un) : là où la carte n'a pas de trait sombre (rubans au bord
    flou, garde de l'épée, trait pâle des cheveux), la courbe elle-même, d'un trait fin. sans_trait : là, seulement la
    courbe (sous le bandeau du nom : les bords du cadre doré sont des traits sombres eux aussi)."""
    lum = lab(f, .5)[0]
    rond = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fin = np.clip((cv2.morphologyEx(lum, cv2.MORPH_CLOSE, rond) - lum - 10) / 28, 0, 1)
    if sans_trait is not None:
        fin = fin * (1 - np.clip(sans_trait, 0, 1))

    def bande(largeur):
        m = np.zeros((H * k, W * k), np.uint8)
        for q in courbes:
            cv2.polylines(m, [np.round(q * k * 16).astype(np.int32)], True, 255, max(1, int(round(largeur * k))), cv2.LINE_AA, shift=4)
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    bord = bande(1.2) * np.clip((95 - lum) / 30, 0, 1)
    m = np.maximum.reduce([fin * np.clip(cv2.GaussianBlur(bande(2 * demi), (0, 0), .8) * 1.5, 0, 1), bord, bande(1.3) * .9])
    m[:4], m[-4:], m[:, :4], m[:, -4:] = 0, 0, 0, 0
    return m


def couleur_trait(f, m, s=5.0):
    """La couleur du trait imprimé sous le masque m (demandé le 2026-12-08 : les traits du personnage, contour et
    traits intérieurs, brillent dans la couleur du trait de base, plus en arc-en-ciel) : la moyenne de la carte le long du trait (pondérée par le masque, sur une
    dizaine de px : pas le grain d'un pixel), un peu éclaircie pour qu'un trait presque noir garde sa teinte une fois
    éclairé, et adoucie (saturation × 0,72 ; relevé le 2026-12-08 : ravivée, elle donnait des traits rose vif, jaune
    vif, rouge vif d'une zone à l'autre, qui se lisaient ensemble comme un arc-en-ciel). Rend une image BGR, pleine
    (la couleur du trait le plus proche, à côté de lui)."""
    w = (m ** 2).astype(np.float32)
    c = cv2.GaussianBlur(f.astype(np.float32) * w[..., None], (0, 0), s) / (cv2.GaussianBlur(w, (0, 0), s)[..., None] + 1e-4)
    large = cv2.GaussianBlur(f.astype(np.float32) * w[..., None], (0, 0), 6 * s) / (cv2.GaussianBlur(w, (0, 0), 6 * s)[..., None] + 1e-4)
    k = np.clip(cv2.GaussianBlur(w, (0, 0), s) * 40, 0, 1)[..., None]
    c = c * k + large * (1 - k)
    hsv = cv2.cvtColor(np.clip(c, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * .72, 0, 255)
    hsv[..., 2] = np.clip(64 + hsv[..., 2] * .6, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def traits(f, reg, zone, ct, cr, ar, bloc_texte=BLOC_TEXTE, bloc_plus=None):
    """Traits intérieurs principaux : crêtes sombres, hors aplats sombres et loin du contour. Un peu plus fins (demandé
    le 2026-12-08). Un trait qui arrive sur le contour le rejoint (demandé le 2026-12-08 : ils ne se touchaient pas
    toujours) : seuls les traits qui longent le contour sont écartés. bloc_plus : là aussi, les traits viennent du
    scan du dos (le bandeau du nom, où passe l'épée)."""
    lf, ls = lab(f, .5)[0], lab(reg, .5)[0]
    rf = np.maximum(cretes(lf, 1.6), cretes(lf, 2.6))
    rs = np.maximum(cretes(ls, 2.0), cretes(ls, 3.0))
    bloc = np.zeros((H, W), np.uint8)
    if bloc_texte:  # sous le texte, les traits viennent du scan du dos (sans texte)
        x0, y0, x1, y1 = bloc_texte
        bloc[y0:y1, x0:x1] = 1
    if bloc_plus is not None:
        bloc |= (bloc_plus > 0).astype(np.uint8)
    l_src = np.where(bloc > 0, ls, lf)
    sombre = cv2.GaussianBlur(l_src, (0, 0), 9) < 70  # aplats sombres : les plis de la jupe noire
    rond = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))
    pres_ct = cv2.dilate((ct > .3).astype(np.uint8), rond(11)) > 0
    brut = np.where(bloc > 0, rs > 12, rf > 34) & (zone > 0) & ~sombre \
        & (cv2.dilate(np.maximum(cr, (ar > .3).astype(np.uint8)), rond(17)) == 0)  # pas le long des cristaux
    ln = composantes(brut & ~pres_ct, lambda st: max(st[2], st[3]) >= 50 and st[4] >= 110)
    # le bout d'un trait gardé, jusqu'au contour (pas la crête du contour lui-même, loin de tout trait)
    ln = (ln | (cv2.dilate(ln, rond(15)) & brut & pres_ct)).astype(np.uint8)
    # pas rognés (demandé le 2026-12-09 : des traits coupés, en pointillés, arrêtés avant leur bout) : par hystérésis,
    # un trait gardé se prolonge le long de sa crête là où elle pâlit (seuil au tiers), jusqu’à 40 px, sur l'axe
    # de la crête seulement (le pixel le plus marqué en travers) : pas plus épais
    r_src = np.where(bloc > 0, rs, rf)
    axe = r_src >= .75 * cv2.dilate(r_src, np.ones((3, 3), np.uint8))
    faible = np.where(bloc > 0, rs > 4, rf > 11) & axe & (zone > 0) & ~sombre \
        & (cv2.dilate(np.maximum(cr, (ar > .3).astype(np.uint8)), rond(17)) == 0)
    faible = faible.astype(np.uint8)
    avant = int(ln.sum())
    for _ in range(40):
        ln2 = ln | (cv2.dilate(ln, np.ones((3, 3), np.uint8)) & faible)
        if int(ln2.sum()) == int(ln.sum()):
            break
        ln = ln2
    print(f'traits : {int(ln.sum()) - avant} px prolongés le long des crêtes')
    # fins et d'un seul tenant (demandé le 2026-12-08 : plus fins ; le 2026-12-09 : pas rognés) : l'axe de chaque trait
    # (amincit), ses petits trous refermés dans son prolongement (relie_bouts), redessiné à épaisseur constante,
    # ~2 px. L'érosion d'un px de chaque côté, utilisée avant, coupait le trait là où son épaisseur changeait.
    # Pas de boucles (demandé le 2026-12-09 : dans les endroits serrés, deux traits parallèles fermaient une fine
    # bande) : sans_boucles, avant et après avoir relié les bouts.
    ctb = (ct > .3).astype(np.uint8)
    axe = sans_boucles(relie_bouts(sans_boucles(amincit(ln), ctb)), ctb)
    ln = np.clip(cv2.GaussianBlur(axe.astype(np.float32), (0, 0), .8) / .35, 0, 1)
    return ln * (1 - np.clip(ct * 1.5, 0, 1))


def sans_boucles(sq, ctb=None, aire=600, large=4.5):
    """Referme les boucles du lineart (relevé le 2026-12-09) : sur un trait imprimé épais ou une ombre étroite, ses
    deux bords passaient chacun pour un trait, et les deux traits parallèles fermaient une fine bande. Une telle bande
    (moins de aire px, jamais plus large que 2 × large px) est remplie et ramenée à sa ligne du milieu ; coincée contre
    le contour (ctb), elle est rendue au contour (son trait est retiré : le contour suffit)."""
    sq = (sq > 0).astype(np.uint8)
    u = sq | (ctb if ctb is not None else 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - u).astype(np.uint8), connectivity=4)
    if n <= 1:
        return sq
    dist = cv2.distanceTransform((1 - u).astype(np.uint8), cv2.DIST_L2, 3)
    dmax = np.zeros(n, np.float32)
    np.maximum.at(dmax, lab.ravel(), dist.ravel())
    fines = (st[:, 4] < aire) & ((dmax <= large) | ((st[:, 4] < 200) & (dmax <= large + 1.5)))  # et les coins étroits entre deux traits qui se rejoignent
    fines[0] = False
    fines[lab[0, 0]] = False  # le dehors
    if not fines.any():
        return sq
    bande = fines[lab]
    contre_ct = np.zeros(n, bool)
    if ctb is not None:
        pres = cv2.dilate(ctb, np.ones((3, 3), np.uint8)) > 0
        contre_ct[np.unique(lab[pres & bande])] = True
    # contre le contour : le trait qui la borde est retiré
    a_ct = bande & contre_ct[lab]
    sq = sq & ~(cv2.dilate(a_ct.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) if a_ct.any() else sq
    # entre deux traits : remplie, puis sa ligne du milieu
    entre = bande & ~contre_ct[lab]
    if entre.any():
        zone = cv2.dilate(entre.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        plein = sq | entre.astype(np.uint8)
        mince = amincit(plein)
        sq = np.where(zone, mince, sq).astype(np.uint8)
    print(f'traits : {int(fines.sum())} boucles refermées ({int(contre_ct[fines].sum())} contre le contour)')
    return sq.astype(np.uint8)


def amincit(m):
    """L'axe d'un masque binaire, d'un pixel de large (Zhang-Suen)."""
    ys, xs = np.nonzero(m)
    if not len(ys):
        return m.astype(np.uint8)
    y0, y1, x0, x1 = max(ys.min() - 2, 0), ys.max() + 3, max(xs.min() - 2, 0), xs.max() + 3
    a = np.pad((m[y0:y1, x0:x1] > 0).astype(np.uint8), 1)
    while True:
        change = False
        for etape in (0, 1):
            p2, p3, p4 = a[:-2, 1:-1], a[:-2, 2:], a[1:-1, 2:]
            p5, p6, p7 = a[2:, 2:], a[2:, 1:-1], a[2:, :-2]
            p8, p9 = a[1:-1, :-2], a[:-2, :-2]
            voisins = [p2, p3, p4, p5, p6, p7, p8, p9]
            b = sum(v.astype(np.int32) for v in voisins)
            seq = voisins + [p2]
            t = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.int32) for i in range(8))
            if etape == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            enleve = (a[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (t == 1) & c
            if enleve.any():
                a[1:-1, 1:-1][enleve] = 0
                change = True
        if not change:
            break
    out = np.zeros(m.shape, np.uint8)
    out[y0:y1, x0:x1] = a[1:-1, 1:-1]
    return out


def relie_bouts(sq, portee=9, cone=35):
    """Referme les petits trous d'un trait (squelette d'un pixel) : chaque bout est prolongé tout droit, dans la
    direction de ses 6 derniers pixels, jusqu'au trait le plus proche dans un cône de ± cone degrés, à moins de portee
    px. Un bout sans rien devant reste tel quel."""
    k = np.ones((3, 3), np.float32)
    k[1, 1] = 0
    nb = cv2.filter2D(sq.astype(np.float32), -1, k, borderType=cv2.BORDER_CONSTANT)
    bouts = np.argwhere((sq > 0) & (nb == 1))
    n, lab = cv2.connectedComponents(sq, connectivity=8)
    out = sq.copy()
    h, w = sq.shape
    ys, xs = np.nonzero(sq)
    for y, x in bouts:
        # remonter le trait sur 6 px pour avoir sa direction
        chemin, py, px, prev = [(y, x)], y, x, None
        for _ in range(6):
            suiv = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    q = (py + dy, px + dx)
                    if (dy or dx) and 0 <= q[0] < h and 0 <= q[1] < w and sq[q] and q not in chemin:
                        suiv = q
                        break
                if suiv:
                    break
            if suiv is None:
                break
            chemin.append(suiv)
            py, px = suiv
        if len(chemin) < 4:
            continue
        vy, vx = y - chemin[-1][0], x - chemin[-1][1]
        nv = np.hypot(vy, vx)
        vy, vx = vy / nv, vx / nv
        y0, y1, x0, x1 = max(y - portee, 0), min(y + portee + 1, h), max(x - portee, 0), min(x + portee + 1, w)
        cy, cx = np.nonzero(sq[y0:y1, x0:x1])
        cy, cx = cy + y0, cx + x0
        dy, dx = cy - y, cx - x
        d = np.hypot(dy, dx)
        ok = (d > 1.5) & (d <= portee) & ((dy * vy + dx * vx) > d * np.cos(np.radians(cone)))
        # pas un pixel du trait juste derrière le bout (son propre chemin)
        ok &= ~np.isin(lab[cy, cx], [lab[y, x]]) | (d > 6)
        if not ok.any():
            continue
        i = int(np.argmin(np.where(ok, d, 1e9)))
        cv2.line(out, (int(x), int(y)), (int(cx[i]), int(cy[i])), 1, 1)
    print(f'traits : {len(bouts)} bouts, trous refermés jusqu\'à {portee} px')
    return out


def foil(t, zone=None):
    """Le foil du reverse holo (comme sur poke-holo : les formes du masque, chacune à son propre niveau de gris ; demandé
    le 2026-12-08) d'après notre gravure : le niveau suit la direction locale de ses lignes (tenseur de structure). Les
    secteurs de même direction (ceux des hexagones, les rayures d'un cristal) ont le même aplat, comme sur une vraie
    carte gravée où ils s'allument ensemble ; les trois directions des hexagones (0, 60, 120°) loin de la coupure."""
    gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)

    def tenseur(sig):
        jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
        ligne = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180
        return ((ligne + 30) % 180) / 180, np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    n1, c1 = tenseur(4.0)
    niveau = np.where(c1 > .3, n1, .5)  # sans direction nette : niveau moyen
    n = cv2.medianBlur((niveau * 255).astype(np.uint8), 5)
    if zone is not None:
        # zone de rayures régulières (la jupe noire) : là où une rayure se casse, la direction lue y tourne et laisse
        # un îlot de quelques dizaines de pixels à un autre niveau, qui s'allumait seul, en point doré, quand la lumière
        # passait (relevé le 2026-12-08) : ces îlots prennent le niveau de leur entourage (niveaux circulaires)
        fond = cv2.medianBlur(n, 25)
        d = np.abs(n.astype(np.int16) - fond.astype(np.int16))
        d = np.minimum(d, 255 - d)
        ilots = composantes((d > 30) & zone, lambda st: st[4] < 400)
        ilots = cv2.dilate(ilots, np.ones((3, 3), np.uint8)) & zone
        print(f'foil : {int(ilots.sum())} px en îlots repris dans la zone de rayures')
        n = np.where(ilots > 0, fond, n)
    return n.astype(np.float32) / 255


def garde(m, nom):
    """Le masque gardé sans perte (PNG en niveaux de gris, 1376 × 1920) dans le cache privé des masques, sous le nom
    <carte>(<rareté>).holo.<nom>.png : la source que l'outil des masques (tools/detourage.py) montre, calque par
    calque (demandé le 2026-12-08)."""
    d = ROOT / 'tools' / '.cache' / 'masques'
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)).save(d / f'{CARTE}({RARETE}).holo.{nom}.png', optimize=True)


def petit(p):
    """La copie en demi-taille d'un masque publié, pour les téléphones : img/<série>/holo/petit/ (tools/holo_petits.py)."""
    import holo_petits
    holo_petits.petit(p)


def sauve(m, nom):
    garde(m, nom)
    d = ROOT / 'img' / CARTE.split('-')[0] / 'holo'
    d.mkdir(exist_ok=True)
    p = d / f'{CARTE}({RARETE}).{nom}.webp'
    a = (np.clip(m, 0, 1) * 255 + .5).astype(np.uint8)
    if nom == 'gravure':  # en gris, opaque (masque en luminance)
        Image.fromarray(a).convert('RGB').save(p, quality=86, method=6)
    elif nom == 'gravure-foil':  # niveaux en aplats, en pleine taille : les mailles de la robe sont petites
        Image.fromarray(a).convert('RGB').save(p, quality=86, method=6)
    else:
        a = ((a.astype(np.int32) + 2) // 4 * 4).clip(0, 255).astype(np.uint8)
        Image.fromarray(np.dstack([np.full_like(a, 255)] * 3 + [a]), 'RGBA').save(p, lossless=True, quality=100, method=5)
    petit(p)
    print(p.relative_to(ROOT), f'{p.stat().st_size // 1024} Ko')


def sauve_couleur(im, nom):
    """Une image de couleur (BGR, pleine) pour un calque : img/<série>/holo/<carte>(<rareté>).<nom>.webp."""
    d = ROOT / 'img' / CARTE.split('-')[0] / 'holo'
    d.mkdir(exist_ok=True)
    p = d / f'{CARTE}({RARETE}).{nom}.webp'
    Image.fromarray(im[..., ::-1]).save(p, quality=84, method=6)
    petit(p)
    print(p.relative_to(ROOT), f'{p.stat().st_size // 1024} Ko')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refaire', action='store_true', help='refait le recalage et les détourages')
    args = ap.parse_args()
    doux()
    reg, bp = recale(SCAN, ROGNE, 'face', args.refaire)
    dos, dbp = recale(DOS, ROGNE_DOS, 'dos', args.refaire)
    f = face()
    jv = jambe_vue(f)
    dessine = personnage_dessine()
    calque_p, decor = calques_dessines()
    if calque_p is not None:
        # les calques dessinés à la main dans l'outil des masques font foi (demandé le 2026-12-08) : le personnage
        # entier (ce qui passe derrière le décor compris), et le décor qui passe par-dessus
        print(f"personnage et décor : les calques dessinés dans l'outil des masques ({int(calque_p.sum())} px, {int(decor.sum())} px)")
        ia = perso = silhouette = calque_p
    elif dessine is None:
        ia = doublure(f, personnage(dos, args.refaire))
        # les rubans derrière son dos font partie du personnage (redit le 2026-12-08), pour sa gravure comme pour son
        # contour ; l'épée aussi (les détourages la prennent)
        rub = ruban(f)
        perso = np.maximum.reduce([ia, poly(JAMBES), rub])  # gravure et traits
        silhouette = np.maximum.reduce([ia, jv, rub])
    else:
        # la zone du personnage dessinée à la main dans l'outil des masques fait foi (demandé le 2026-12-08)
        print("personnage : la zone dessinée dans l'outil des masques (tools/detourage.py)")
        ia = perso = silhouette = dessine
    # ce qui est imprimé par-dessus : texte (l'encre seulement : là où la face diffère du scan), goutte, nom, icônes
    lf, ls = lab(f, 1.0)[0], lab(dos, 1.0)[0]
    encre = calque('texte') * (np.abs(lf - ls) > 22)
    encre = cv2.dilate(encre, np.ones((3, 3)))
    # les dorures (cadre du nom, nom, chiffre des PV, hexagone de la rareté) ont leur propre calque, sans gravure ; le
    # fond du bandeau du nom, lui, laisse voir ce qui est derrière (demandé le 2026-12-08) : gravure, cristal, arêtes
    do, do_nom = dorure(f, dos)
    autres = cv2.dilate(np.maximum.reduce([calque('pv'), calque('icones'), (do > .3).astype(np.float32)]), np.ones((5, 5)))
    sans_encre = 1 - np.maximum(encre, autres)
    # le texte est posé par-dessus le holo dans l'appli (.am-tx : son calque, js/app.js) : rien n'est interrompu sous
    # lui, ni la gravure ni les traits (demandé le 2026-12-08) ; seuls la goutte, les icônes et les dorures cachent
    dessus = 1 - autres
    libre = 1 - np.maximum(cv2.dilate(calque('texte'), np.ones((5, 5))), autres)  # pour les mesures sur la face
    # autour du texte, les bords de son encre sur la face (flous, sur une dizaine de px) passaient pour des traits du
    # dessin : la gravure s'arrêtait à ~12 px du texte, un liseré vide (relevé le 2026-12-08 : 0,02 contre 0,17 plus
    # loin). Là, seuls comptent les bords du dos, qui n'a pas de texte : la gravure va jusqu'au texte
    sous_texte = cv2.GaussianBlur(cv2.dilate(calque('texte'), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))), (0, 0), 3)
    dans_nom = cv2.dilate(calque('nom'), np.ones((5, 5))) > .5
    cr, ar, orbes = cristaux(f, dos, (sans_encre > .5).astype(np.uint8), calque('texte'), decor)
    if decor is None:
        # un reflet dans l'œil passe pour une orbe : pas d'orbe à l'intérieur du personnage
        oeil = cv2.dilate(orbes & cv2.erode(ia, np.ones((15, 15), np.uint8)), np.ones((7, 7), np.uint8))
        ar = ar * (1 - oeil)
        orbes, cr = orbes * (1 - oeil), cr * (1 - oeil)
        # pas de contour sur les jambes derrière les cristaux (seulement sur celle qui passe entre deux)
        derriere = cv2.dilate(poly(JAMBES), np.ones((9, 9), np.uint8)) & (cv2.dilate(jv, np.ones((15, 15), np.uint8)) == 0)
    else:
        # pas de contour du personnage là où le décor dessiné passe par-dessus lui
        derriere = cv2.dilate(decor, np.ones((5, 5), np.uint8))
    derriere = cv2.GaussianBlur(derriere.astype(np.float32), (0, 0), 3)

    # ni le long des cristaux ni de leurs arêtes brillantes (demandé le 2026-12-08 : le contour passait pour celui du
    # cristal du bas à droite ; là, c'est l'arête imprimée qui brille, comme sur celui de gauche)
    hors_or = (cv2.dilate((do > .3).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8)  # l'or n'est pas un cristal
    pres_ar = cv2.GaussianBlur(cv2.dilate(np.maximum(cr, (ar > .3).astype(np.uint8)) * hors_or, np.ones((15, 15), np.uint8)).astype(np.float32), (0, 0), 2)
    # sous le bandeau du nom, où passe l'épée (demandé le 2026-12-08 : elle a le contour, comme le personnage), le
    # bord est cherché sur le dos, qui n'a pas de bandeau
    if calque_p is not None:
        # le contour est le tracé « Personnage » lui-même (demandé le 2026-12-08), pas sous le décor dessiné
        ct = contour_dessine(calque_p) * (1 - derriere)
        print(f'contour : le tracé « Personnage », {int((ct > .5).sum())} px')
    else:
        ct, courbes = contour_trace(f, silhouette, autre=(dos, dans_nom))
        print(f'contour : {len(courbes)} courbe(s), {sum(len(q) for q in courbes)} px')
        ct = trait_imprime(f, courbes, sans_trait=dans_nom.astype(np.float32)) * (1 - derriere) * (1 - pres_ar)
    tr = traits(f, dos, cv2.dilate(perso, np.ones((9, 9), np.uint8)), ct, cr, ar, bloc_plus=dans_nom)

    # gravure : celle du dos (nette : hexagones du fond, rayures des cristaux, arcs du tablier, anneaux derrière le
    # personnage, bas de la carte), que la face montre aussi, plus ou moins fort : sa force suit celle de la face. La
    # face n'a ni les points de la jupe ni les rayures des orbes : retirés. Le bord des scans (bord de la carte, fond
    # blanc du scanner) ne compte pas : comblé par les alentours, sans trait ni coupure.
    gf = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    def poids_de(scan, marge, sans=0):
        # sans : là, les bords de la face ne comptent pas (l'encre du texte, que le dos n'a pas)
        bords = np.maximum(grad(gf, 2.0) * (1 - sans), grad(cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32), 2.5))
        return cv2.erode(np.exp(-(bords / 40.0) ** 2), np.ones((5, 5))).astype(np.float32) * carte(scan, marge)
    pd, pf = poids_de(dos, 12, sous_texte), poids_de(reg, 6)
    phase, force = gravure_scan(dbp, pd, PERIODE)
    k2, pd2 = np.zeros((H, W), np.float32), None
    if DOS2.exists():
        # les deux dos se complètent (même dessin : là où les deux sont nets, leurs traits ont la même direction sur
        # 94 % du fond) : en chaque endroit, celui des deux qui montre la gravure le plus nettement
        dos2, dbp2 = recale(DOS2, ROGNE_DOS2, 'dos2', args.refaire, 1)
        pd2 = poids_de(dos2, 12, sous_texte)
        phase2, force2 = gravure_scan(dbp2, pd2, PERIODE)
        commun = (pd > .5) & (pd2 > .5)
        n1, n2 = force / np.median(force[commun]), force2 / np.median(force2[commun])
        a1, a2 = cv2.GaussianBlur(n1, (0, 0), 5), cv2.GaussianBlur(n2, (0, 0), 5)
        # un choix net : mêlés à parts égales, deux relevés décalés d'une fraction de trait s'annulent
        k2 = np.clip(.5 + 12 * (a2 - a1) / (a1 + a2 + 1e-6), 0, 1) * np.clip(cv2.GaussianBlur(pd2, (0, 0), 3) * 2, 0, 1)
        k2 = cv2.GaussianBlur(k2, (0, 0), 1.0)
        print(f'gravure du fond : le dos couché est le plus net sur {(k2 > .5)[commun].mean():.0%} du fond')
        phase = phase * (1 - k2) + phase2 * k2
        force = (n1 * (1 - k2) + n2 * k2) * np.median(force[commun])
    q = np.percentile(force[pd > .5], [10, 90])
    sur = np.clip((force - q[0]) / (q[1] - q[0]), 0, 1) * .6 + .4  # plus net là où la gravure est sûre
    graves = np.clip((phase - .15) / .85, 0, 1) ** 1.4 * sur
    _, ff = gravure_scan(bp, pf, PERIODE)
    fl = cv2.GaussianBlur(ff, (0, 0), 25)
    qf = np.percentile(fl, [15, 85])
    vue = .45 + .55 * np.clip((fl - qf[0]) / (qf[1] - qf[0]), 0, 1)  # la gravure telle que la face la montre
    # la face est scannée debout, comme le premier dos : elle voit mal, elle aussi, les traits verticaux ; là où le dos
    # couché l'emporte, sa faiblesse ne dit rien de la gravure
    vue = vue * (1 - k2) + np.maximum(vue, np.median(vue[(k2 < .3) & (pd > .5)])) * k2
    hors_perso = 1 - cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 1.5)
    # les cristaux sont un calque à part, par-dessus le personnage (demandé le 2026-12-08) : pas de gravure sur eux,
    # seulement la brillance de leurs arêtes et de leurs éclats
    sans_cristaux = 1 - cv2.GaussianBlur(cr.astype(np.float32), (0, 0), 1.5)
    sans_orbes = 1 - cv2.GaussianBlur(cv2.dilate(orbes, np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 2)
    pres = cv2.GaussianBlur(np.clip(cv2.erode(np.maximum(pd, 1 - carte(dos, 12)), np.ones((3, 3))) * 1.6, 0, 1), (0, 0), 1)
    # le personnage (demandé le 2026-12-08 : repartir du scan) : sa propre gravure, relevée sur le dos, avec la force
    # que le scan lui donne (forte sur la manche et la robe, légère sur le visage) ; pas les échos le long des traits du
    # dessin ; la partie noire de la robe plus marquée (demandé le 2026-12-08)
    fondu = lambda zone: cv2.GaussianBlur(cv2.erode(zone, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)
    # même gravure devant et derrière (dit par l'utilisateur le 2026-12-08), à quelques px près (decalage) : en chaque
    # endroit, celui des trois scans qui la montre le plus nettement (repris le 2026-12-08 : des trous noirs dans la
    # texture, jusque dans le blanc du tablier, là où le dos était retenu alors qu'il ne montrait presque rien).
    # Les deux dos se complètent (le scanner ne révèle que les traits en travers de sa course : les plis presque
    # verticaux de la jupe noire ne se voient que sur le dos couché) ; la face, où la gravure est plus faible sous sa
    # toile, l'emporte sur le clair (arcs du tablier, d'un bord à l'autre) ; pas sur la jupe noire, où elle ne voit rien
    zd = texture_personnage(perso, pd, args.refaire)
    zf = texture_personnage(perso, pf * libre, args.refaire, 'face')
    zone_p = cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 6)
    dx, dy, net = decalage(zf, zd, zone_p, zone_p)
    print(f'gravure du personnage : dos à ({dx}, {dy}) px de la face (pic × {net:.1f})')
    zd = cv2.warpAffine(zd, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
    noire = cv2.GaussianBlur(robe_noire(f).astype(np.float32), (0, 0), 6)
    rms = lambda z: np.sqrt(cv2.GaussianBlur(z * z, (0, 0), 15))
    dedans = perso > 0
    force_d, force_f = rms(zd), rms(zf)
    zdn, b_d = zd / (force_d + 1e-3), cv2.GaussianBlur(force_d / np.median(force_d[dedans]), (0, 0), 5)
    if DOS2.exists():
        zd2 = cv2.warpAffine(texture_personnage(perso, pd2, args.refaire, 'dos2'), np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
        force_d2 = rms(zd2)
        b2 = cv2.GaussianBlur(force_d2 / np.median(force_d2[dedans]), (0, 0), 5)
        kp = cv2.GaussianBlur(np.clip(.5 + 12 * (b2 - b_d) / (b_d + b2 + 1e-6), 0, 1), (0, 0), 1.0)
        print(f'  le dos couché est le plus net sur {(kp > .5)[dedans].mean():.0%} du personnage')
        zdn = zdn * (1 - kp) + zd2 / (force_d2 + 1e-3) * kp
        b_d = b_d * (1 - kp) + b2 * kp
    b_f = cv2.GaussianBlur(force_f / np.median(force_f[dedans]), (0, 0), 5)
    kf = cv2.GaussianBlur(np.clip(.5 + 12 * (b_f - 1.15 * b_d) / (b_f + b_d + 1e-6), 0, 1), (0, 0), 1.0) * (1 - noire) * (1 - sous_texte)
    print(f'  la face est la plus nette sur {(kf > .5)[dedans].mean():.0%} du personnage')
    zt = zdn * (1 - kf) + zf / (force_f + 1e-3) * kf
    # présente partout où l'un des scans la montre (pas de taches au gré du grain : par zones)
    presence = np.clip((cv2.GaussianBlur(b_d * (1 - kf) + b_f * kf, (0, 0), 8) - .45) / .45, 0, 1)
    loin_traits = cv2.GaussianBlur(cv2.erode((pd > .5).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2)
    # le blanc (tablier, volants, armure) : plus discret (demandé le 2026-12-08 : trop brillant) ; rien sur le visage
    # (demandé le 2026-12-08)
    lum_f, _, chroma_f = lab(f, 2.0)
    blanc = cv2.GaussianBlur(((lum_f > 205) & (chroma_f < 12) & dedans).astype(np.float32), (0, 0), 4)
    vis = visage(f, perso)
    # la jupe noire : plus marquée (demandé le 2026-12-08, après l'avoir voulue plus discrète : elle ne se voyait plus)
    robe = np.clip(np.clip(.45 + .4 * zt, 0, 1) ** 1.5 * presence * loin_traits * (1 + .45 * noire), 0, 1) * (1 - .4 * blanc) * (1 - vis)
    # la robe rouge (remesuré le 2026-12-08 : le quadrillage relevé par filtre faisait un nuage de points) : en
    # repliant toute la robe sur sa maille, le scan du dos montre une grille parfaitement régulière (12,8 px) : un
    # fond clair d'un seul tenant percé de petits losanges sombres. La face porte la même grille (même pas, même
    # angle, plus faible), mais décalée d'environ une demi-maille par rapport à celle du dos : elle est donc ajustée
    # d'un bloc sur la face (maille_reguliere), qui fait foi pour sa place, et dessinée avec le motif net du dos,
    # discrète ; toutes ses mailles sont identiques : un seul niveau dans le foil, la lumière y glisse d'un seul
    # tenant (pas rangées et colonnes tour à tour). Ce niveau est le noir (relevé le 2026-12-08 : à 0,42, l'écart
    # avec la lumière ne dépassait jamais 0,58, à peine le plancher du calque : la robe ne s'allumait ni ne
    # s'éteignait, pas de reverse comme sur le fond) : la robe suit toute l'amplitude de l'anneau de lumière
    rouge = cv2.GaussianBlur(cv2.erode(robe_rouge(f, perso if calque_p is not None else None, calque('texte')), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
    somme, detail = maille_reguliere(zf, rouge * loin_traits, GRILLE)
    _, detail_d = maille_reguliere(zd, rouge * loin_traits, GRILLE)
    accord_m = float(np.sum(zf * somme * rouge) / np.sqrt(np.sum(zf * zf * rouge) * np.sum(somme * somme * rouge)))
    print('robe rouge, sur la face : rangées %.2f px à %.2f° (× %.0f), colonnes %.2f px à %.2f° (× %.0f), accord %.2f'
          % (*detail[0], *detail[1], accord_m))
    print('  sur le dos : rangées %.2f px à %.2f° (× %.0f), colonnes %.2f px à %.2f° (× %.0f)' % (*detail_d[0], *detail_d[1]))
    maille = np.clip((somme + 1.3) / .8, 0, 1)  # les losanges : un peu plus de la moitié du pas, comme sur le scan
    # l'encre des lettres ne coupe pas la grille (2026-12-09 : le texte est reposé par-dessus), ni le long des plis et des ombres (relevé le 2026-12-09 : « un petit espace sans texture » sur le rebord clair et
    # dans les ombres en coin de la robe) : la grille, redessinée au propre, n'a pas les échos du scan le long des
    # traits ; seul le lineart lui-même la coupe (plus bas, 1 - lineart)
    robe = robe * (1 - rouge) + maille * .85 * rouge
    robe = robe * fondu(perso * (cr == 0)) * (1 - tr)
    fond_g = graves * vue
    if k2.max() > 0:
        # le choix du scan ne doit pas faire ressortir des secteurs plus que d'autres : la gravure venue du dos couché
        # est ramenée à la force moyenne de l'autre
        zone_f = (hors_perso > .9) & (pd > .5) & (sans_orbes > .9) & (cr == 0)
        m1, m2 = fond_g[zone_f & (k2 < .3)].mean(), fond_g[zone_f & (k2 > .7)].mean()
        print(f'  force moyenne de la gravure : {m1:.3f} (dos debout), {m2:.3f} (dos couché), ramenée à la première')
        fond_g = fond_g * (1 - k2 * (1 - min(m1 / m2, 1)))
    # rien sous le lineart (demandé le 2026-12-08 : le foil passait sur le contour du personnage) : ni gravure, ni
    # foil, sur le trait du contour et les traits intérieurs, qui ont leur propre brillance
    lineart = cv2.GaussianBlur(cv2.dilate((np.maximum(ct, tr) > .2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .8)
    gravure = np.maximum(fond_g * hors_perso * pres * sans_orbes, robe) * dessus * sans_cristaux * (1 - lineart)
    # sur le personnage (robe, tablier…), à part : un reflet discret (demandé le 2026-12-08)
    dans_perso = cv2.GaussianBlur((perso * (cr == 0)).astype(np.float32), (0, 0), 1.5)
    # le lineart par la texture (demandé le 2026-12-10 : la méthode de Xingqiu R3, amazing_faces.lineart_texture, sur
    # toutes les R3 et R4) : sur la bande du contour et des traits, des hachures au pas de la gravure, à la couleur de
    # ce qu'ils bordent ; ni gravure ni foil dessous
    sys.modules.setdefault('amazing', sys.modules[__name__])  # (amazing_faces lit ce module-ci)
    import amazing_faces as af
    cc = couleur_trait(f, np.maximum(ct, tr) * dessus)
    ct, tr, cc, bande_l = af.lineart_pose(f, ct * dessus, tr * dessus, perso, vis, PERIODE, libre * dessus, cc, v={})
    gravure = gravure * (1 - bande_l)
    lineart = np.maximum(lineart, bande_l)
    sauve(gravure * (1 - dans_perso), 'gravure')
    # la grille de la robe rouge à part (demandé le 2026-12-09 : dorée partout ; dans le reverse holo de la gravure du
    # personnage, son niveau unique s'éteignait d'un bloc sous l'anneau sombre autour du pointeur) : calque .am-gm
    sauve(gravure * dans_perso * (1 - rouge), 'gravure-perso')
    sauve(gravure * dans_perso * rouge, 'gravure-maille')
    # partout le même principe physique : le niveau suit la direction des lignes ; la grille de la robe rouge, aux
    # mailles toutes identiques, n'en a qu'un (le noir : toute l'amplitude de la lumière)
    sauve(foil(gravure.astype(np.float32), (noire > .5).astype(np.uint8)) * (1 - rouge) * (1 - lineart), 'gravure-foil')
    sauve(ct * dessus, 'contour')
    # la couleur du trait imprimé, le long du contour et des traits intérieurs (les deux calques la prennent)
    sauve_couleur(cc, 'contour-couleur')
    sauve(tr * dessus, 'traits')
    sauve(ar * dessus, 'aretes')
    sauve(do, 'dorure')
    # pour l'outil des masques seulement : le personnage tel que le holo le voit, et les cristaux (sans gravure)
    garde(silhouette, 'silhouette')
    garde(cr, 'cristaux')
    for vieux in ('lignes', 'cristaux'):
        (ROOT / 'img' / CARTE.split('-')[0] / 'holo' / f'{CARTE}(4).{vieux}.webp').unlink(missing_ok=True)
        (ROOT / 'img' / CARTE.split('-')[0] / 'holo' / 'petit' / f'{CARTE}(4).{vieux}.webp').unlink(missing_ok=True)
    # couleurs pour AMAZING (js/app.js) : jaune dominant de la carte, couleur des cristaux
    lum, teinte, chroma = lab(f)
    jaunes = (teinte > 70) & (teinte < 100) & (chroma > 35) & (libre > .5)
    jd = np.median(f[jaunes].reshape(-1, 3), axis=0)[::-1]
    cc = np.median(f[(cr > 0) & (orbes == 0) & (libre > .5)].reshape(-1, 3), axis=0)[::-1]
    hexa = lambda c: '#' + ''.join(f'{int(v):02x}' for v in c)
    print(f"AMAZING : ['{CARTE}#4', '{hexa(jd)},{hexa(cc)},cmt']")


if __name__ == '__main__':
    main()
