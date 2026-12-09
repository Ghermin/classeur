"""Holo « amazing » des autres R3/R4, d'après le scan de leur face (demandé le 2026-12-08, à la suite de Noëlle R4).

Même rendu et mêmes masques que tools/amazing.py (dont il reprend les fonctions), mais sans rien de propre à une carte :
  1. gravure : relevée sur la FACE scannée à 1200 dpi (c'est là que la gravure est bien placée ; sur le dos, la même
     gravure est décalée de plusieurs millimètres : 77 px sur Keqing), en pleine résolution, par le débruitage spectral
     adaptatif d'amazing.py (debruite). Deux passes : le fond (bande serrée autour de sa période, mesurée sur le scan ;
     grandes fenêtres : la gravure y est faible, sous la toile de la face) et le personnage (bande large : chaque
     vêtement a la sienne). Quand le dos de la carte est scanné (l'illustration sans texte, où la gravure est nette),
     sa gravure est recalée sur celle de la face (corrélation, puis affine par blocs) et la remplace là où le recalage
     est sûr ; sinon la face seule. Sa force suit ce que le scan montre : pas de gravure là où il n'en montre pas ;
  2. personnage : le calque « perso » de l'éditeur de calques (tools/.cache/masques/), en attendant les masques
     dessinés à la main ; ce qui est imprimé par-dessus (texte, goutte, nom, icônes) : ses autres calques ;
  3. contour : une ligne fine et lisse sur le trait sombre imprimé au bord du personnage (contour_fin) ;
  4. traits intérieurs : crêtes sombres de la face ; arêtes : les traits clairs imprimés (éclairs, arêtes des cubes,
     méduses… : traits_clairs), à la place de l'arête des cristaux de Noëlle.

Sorties : comme amazing.py (img/<série>/holo/<carte>(4).<nom>.webp) ; affiche la ligne à reporter dans AMAZING
(js/app.js) : la couleur dominante de la carte, et la même, claire. Intermédiaires dans tools/.cache/amazing/.

    python tools/amazing_faces.py [carte…] [--refaire]

Les scans restent dans ~/Pictures/Numérisations (jamais dans un dépôt).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import amazing as am

W, H, N = am.W, am.H, am.NATIF
FACES = 'Numérisation_20261208 (3).png'  # cinq R4 de face
DOS = 'Numérisation_20261205 (7).png'    # trois dos de R4
FACES_R3A = 'Numérisation_20261208 (4).png'  # cinq R3 de face (booster 1)
FACES_R3B = 'Numérisation_20261209.png'      # sept R3 de face (booster 2)
DOS_R3A = 'Numérisation_20261205 (5).png'    # neuf dos des R1 à R3 (booster 1)
DOS_R3B = 'Numérisation_20261205 (6).png'    # neuf autres
DOS_C = 'Numérisation_20261209 (2).png'      # neuf dos debout (2026-12-09)
DOS2_C = 'Numérisation_20261209 (3).png'     # huit dos couchés d'un quart de tour (2026-12-09 : les traits verticaux)
DOS2_D = 'Numérisation_20261209 (4).png'     # huit autres dos couchés (2026-12-09)
MARGE = 60
# la carte dans chaque scan (x0, y0, x1, y1) ; rareté
# par carte : le visage (x0, y0, x1, y1 ; pas de gravure dessus, ses traits allégés) et ses sourcils (leurs traits
# encore plus légers ; demandé le 2026-12-09 sur Xingqiu)
VISAGES = {
    'GCG02B-C022': dict(visage=(740, 390, 920, 610), sourcils=(765, 395, 915, 462)),
}

CARTES = {
    'GCG01B-C008': dict(r=4, face=(FACES, (3488, 5096, 6560, 9336)), dos=(DOS, (4920, 7256, 7960, 11472)), dos2=(DOS2_C, (4983, 6870, 9275, 9956))),
    'GCG01B-C018': dict(r=4, face=(FACES, (3432, 568, 6488, 4800)), dos=(DOS, (4800, 1912, 7896, 6168)), dos2=(DOS2_C, (4894, 10135, 9165, 13206))),
    'GCG02B-C023': dict(r=4, face=(FACES, (3432, 9552, 6544, 13776)), dos=(DOS_C, (0, 827, 3094, 5089)), dos2=(DOS2_C, (393, 3500, 4662, 6586))),
    'GCG02B-C035': dict(r=4, face=(FACES, (192, 9528, 3304, 13720)), dos2=(DOS2_D, (4707, 591, 9058, 3737))),
    # R3 scannées de face (demandé le 2026-12-09 : « le même process que pour Noëlle ») ; avec leur dos (l'illustration
    # des R1 à R3 sans texte) quand il est scanné. Cartes repérées dans les scans et reconnues par SIFT
    'GCG01B-C002': dict(r=3, face=(FACES_R3A, (3575, 4982, 6662, 9236)), dos=(DOS_R3A, (280, 225, 3310, 4417)), dos2=(DOS2_C, (5051, 3540, 9342, 6630))),
    'GCG01B-C006': dict(r=3, face=(FACES_R3A, (288, 5023, 3369, 9269)), dos=(DOS_R3A, (6628, 4714, 9663, 8909)), dos2=(DOS2_C, (4946, 179, 9204, 3246))),
    'GCG01B-C013': dict(r=3, face=(FACES_R3A, (3483, 9431, 6641, 13711)), dos=(DOS_R3B, (3288, 5125, 6325, 9332)), dos2=(DOS2_C, (291, 6791, 4585, 9939))),
    'GCG01B-C015': dict(r=3, face=(FACES_R3A, (3570, 585, 6674, 4828)), dos=(DOS_R3B, (115, 821, 3122, 5002)), dos2=(DOS2_C, (365, 215, 4697, 3327))),
    'GCG01B-C018#3': dict(r=3, face=(FACES_R3A, (210, 9473, 3291, 13705)), dos=(DOS_R3B, (6451, 9462, 9463, 13637)), dos2=(DOS2_D, (299, 10595, 4545, 13636))),
    'GCG02B-C019': dict(r=3, face=(FACES_R3B, (3441, 9363, 6544, 13607)), dos2=(DOS2_D, (4823, 7222, 9110, 10342))),
    'GCG02B-C022': dict(r=3, face=(FACES_R3B, (143, 9448, 3220, 13672)), dos=(DOS_C, (53, 9612, 3141, 13861)), dos2=(DOS2_C, (421, 10219, 4693, 13283))),
    'GCG02B-C023#3': dict(r=3, face=(FACES_R3B, (6447, 4983, 9554, 9245)), dos2=(DOS2_D, (4729, 3827, 9055, 7025))),
    'GCG02B-C024': dict(r=3, face=(FACES_R3B, (3357, 686, 6407, 4891)), dos2=(DOS2_D, (4747, 10566, 9011, 13628))),
    'GCG02B-C025': dict(r=3, face=(FACES_R3B, (3345, 5006, 6410, 9239)), dos2=(DOS2_D, (326, 711, 4586, 3774))),
    'GCG02B-C031': dict(r=3, face=(FACES_R3B, (106, 4961, 3216, 9269)), dos2=(DOS2_D, (263, 7271, 4619, 10414))),
    'GCG02B-C033': dict(r=3, face=(FACES_R3B, (6605, 9311, 9693, 13548)), dos2=(DOS2_D, (351, 4047, 4656, 7175))),
}


CLE = None


def cache(nom):
    # les R3 à part (C018 et C023 ont aussi leur R4 dans la table : même numéro, autre image)
    return am.CACHE / (f'{am.CARTE}.{nom}' if am.RARETE == 4 else f'{am.CARTE}({am.RARETE}).{nom}')


def scan_natif(cote):
    """Un scan recalé sur la face : en 1376 × 1920 (BGR) et son passe-bande en pleine résolution (× NATIF)."""
    nom, (x0, y0, x1, y1) = CARTES[CLE][cote]
    # le dos couché : redressé d'un quart de tour (sa tête vers la droite sur le scan) avant d'être recalé
    scan, hf = am.homographie(am.SCAN.parent / nom, (x0 - MARGE, y0 - MARGE, x1 + MARGE, y1 + MARGE), 1 if cote == 'dos2' else 0)
    g = cv2.cvtColor(scan, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bp = cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 10)
    bn = cv2.warpPerspective(bp, np.diag([N, N, 1.0]) @ hf, (int(W * N), int(H * N)), flags=cv2.INTER_LINEAR)
    reg = cv2.warpPerspective(cv2.GaussianBlur(scan, (0, 0), 1.0), hf, (W, H), flags=cv2.INTER_LINEAR)
    return reg, bn


def poids_de(f, reg, imprime, marge):
    """Ce qui compte pour la gravure : ni les traits du dessin, ni le bord de la carte, ni ce qui est imprimé dessus."""
    gf = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bords = np.maximum(am.grad(gf, 2.0), am.grad(cv2.cvtColor(reg, cv2.COLOR_BGR2GRAY).astype(np.float32), 2.5))
    p = cv2.erode(np.exp(-(bords / 40.0) ** 2), np.ones((5, 5))).astype(np.float32) * am.carte(reg, marge)
    return p * (1 - imprime)


def periode_fond(bn, zone):
    """Période (px, repère 1376) de la gravure du fond et netteté de son pic : le maximum du spectre moyen de ses
    fenêtres, rapporté à son fond lissé, entre 4,5 et 12 px (la trame d'impression et la toile de la face, à 3,2 px,
    sont plus fines ; les harmoniques de la toile, sur les axes, sont écartées)."""
    n = 256
    fen = np.outer(np.hanning(n), np.hanning(n))
    P, k = np.zeros((n, n)), 0
    for y in range(0, bn.shape[0] - n, 128):
        for x in range(0, bn.shape[1] - n, 128):
            if zone[y:y + n, x:x + n].mean() > .9:
                t = bn[y:y + n, x:x + n]
                P += np.abs(np.fft.fft2((t - t.mean()) * fen)) ** 2
                k += 1
    if k < 8:
        return am.PERIODE, 0.
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None]
    r = np.hypot(fx, fy)
    axes = np.minimum(np.abs(fx), np.abs(fy)) < r * .1 + 1e-9
    lisse = np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(P).astype(np.float32), (0, 0), 20))
    per = np.arange(4.5, 12.01, .25)
    prof = [float((P / (lisse + 1e-6))[(r >= 1 / ((p + .25) * N)) & (r < 1 / ((p - .25) * N)) & ~axes].mean()) for p in per]
    print('  spectre du fond :', ' '.join(f'{p:g}:{v:.2f}' for p, v in zip(per[::2], prof[::2])))
    return float(per[int(np.argmax(prof))]), float(max(prof) / np.median(prof))


def periode_de(tex, zone):
    """Période (px) des traits d'une gravure débruitée (bande serrée) : le maximum de son spectre."""
    F = np.abs(np.fft.fft2(tex * zone)) ** 2
    r = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None])
    per = np.arange(4.5, 9.01, .1)
    return float(per[int(np.argmax([F[(r >= 1 / (p + .1)) & (r < 1 / (p - .1))].sum() for p in per]))])


def textures(cote, f, imprime, fond, refaire, bande=None):
    """Gravure d'un scan (repère 1376 × 1920) : passe large (personnage), passe serrée (fond : autour de sa période si
    son pic est net, ou de celle du dos, donnée par bande ; sinon de 4,5 à 9 px), poids, scan recalé, bande."""
    fichiers = [cache(f'{cote}2.png'), cache(f'{cote}2.large.npy'), cache(f'{cote}2.fond.npy')]
    if all(p.exists() for p in fichiers) and not refaire:
        reg = cv2.imread(str(fichiers[0]))
        large, serre = (np.load(p).astype(np.float32) for p in fichiers[1:])
        return reg, large, serre, poids_de(f, reg, imprime, 6), tuple(np.load(cache(f'{cote}2.bande.npy')))
    reg, bn = scan_natif(cote)
    poids = poids_de(f, reg, imprime, 6)
    pn = cv2.resize(poids, bn.shape[::-1], interpolation=cv2.INTER_LINEAR)
    lam, net = periode_fond(bn, cv2.resize(fond * (poids > .5), bn.shape[::-1]))
    if net > 2:
        bande = (lam * .8, lam * 1.3)
    bande = bande or (4.5, 9.0)
    print(f'  {cote} : période du fond {lam:g} px (pic × {net:.1f}) ; bande {bande[0]:.1f} à {bande[1]:.1f} px')
    bas = lambda z: cv2.resize(z, (W, H), interpolation=cv2.INTER_AREA)
    large = bas(am.debruite(bn, pn))
    serre = bas(am.debruite(bn, pn, n=192, pas=48, pmin=bande[0], pmax=bande[1], k=2.5))
    am.CACHE.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(fichiers[0]), reg)
    np.save(fichiers[1], large.astype(np.float16))
    np.save(fichiers[2], serre.astype(np.float16))
    np.save(cache(f'{cote}2.bande.npy'), np.float32(bande))
    return reg, large, serre, poids, bande


def deux_dos(f, fond, refaire, bande, larged, serred, pd):
    """Le dos scanné aussi couché (demandé le 2026-12-09, comme pour Noëlle) : la lumière du scanner ne montre bien que
    les traits gravés en travers de sa course (debout : horizontaux et obliques ; couché : verticaux). En chaque endroit,
    la gravure vient de celui des deux qui la montre le plus nettement (choix net : mêlés, deux relevés décalés d'une
    fraction de trait s'annuleraient), à la force de l'autre."""
    _, larg2, serr2, pd2, _ = textures('dos2', f, np.zeros((H, W), np.float32), fond, refaire, bande)
    zone = (pd > .5) & (pd2 > .5)
    force = lambda t: np.sqrt(cv2.GaussianBlur(t * t, (0, 0), 15))
    def choix(a, b):
        fa, fb = force(a), force(b)
        ka, kb = fa / (np.median(fa[zone]) + 1e-6), fb / (np.median(fb[zone]) + 1e-6)
        k = cv2.GaussianBlur(np.clip(.5 + 12 * (kb - ka) / (ka + kb + 1e-6), 0, 1), (0, 0), 1.0) * (pd2 > .5)
        r = np.median(fa[zone]) / (np.median(fb[zone]) + 1e-6)
        return a * (1 - k) + b * r * k, k
    larged, kl = choix(larged, larg2)
    serred, ks = choix(serred, serr2)
    print(f'  dos couché le plus net sur {(ks > .5)[zone].mean():.0%} du fond et {(kl > .5)[zone].mean():.0%} pour le personnage')
    return larged, serred, np.maximum(pd, pd2 * ks)


def recale_dos(tf, td, pf, pd):
    """La gravure du dos recalée sur celle de la face : la même, décalée (mesuré : 77 px sur Keqing). Décalage global par
    corrélation, puis une transformation affine ajustée sur les décalages de blocs. Rend l'affine (dos → face) et la
    corrélation locale (lissée) entre la face et le dos recalé, ou None si aucun pic net."""
    norme = lambda a: a / (a.std() + 1e-6)
    x = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(norme(tf * pf)) * np.conj(np.fft.fft2(norme(td * pd))))))
    cy, cx = np.unravel_index(np.argmax(x), x.shape)
    dx, dy = int(cx - W // 2), int(cy - H // 2)
    net = float(x.max() / np.sort(x.ravel())[-200])
    print(f'  dos sur face : décalage ({dx}, {dy}) px, pic × {net:.2f}')
    if net < 1.3:
        return None, None
    # par grandes tuiles : le pic de corrélation autour du décalage global (au dixième de px), puis une similitude
    # (la gravure peut être très légèrement tournée : 0,1° font 3 px, une demi-période, d'un bout à l'autre)
    n, r, src, dst = 384, 8, [], []
    fen = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    for y in range(0, H - n + 1, n // 2):
        for x0 in range(0, W - n + 1, n // 2):
            ys, xs = y - dy, x0 - dx  # dans le dos
            if not (0 <= ys <= H - n and 0 <= xs <= W - n) or pf[y:y + n, x0:x0 + n].mean() < .3:
                continue
            a = tf[y:y + n, x0:x0 + n] * pf[y:y + n, x0:x0 + n] * fen
            b = td[ys:ys + n, xs:xs + n] * pd[ys:ys + n, xs:xs + n] * fen
            c = np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b)))))
            v = c[n // 2 - r:n // 2 + r + 1, n // 2 - r:n // 2 + r + 1]
            j, i = np.unravel_index(np.argmax(v), v.shape)
            if v.max() < 5 * c.std() or not (0 < i < 2 * r and 0 < j < 2 * r):
                continue
            sub = lambda m1, m0, p1: .5 * (m1 - p1) / (m1 - 2 * m0 + p1 - 1e-9)
            ex, ey = i - r + sub(v[j, i - 1], v[j, i], v[j, i + 1]), j - r + sub(v[j - 1, i], v[j, i], v[j + 1, i])
            src.append((xs + n / 2, ys + n / 2))
            dst.append((x0 + n / 2 + ex, y + n / 2 + ey))
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    if len(src) >= 6:
        m2, inl = cv2.estimateAffinePartial2D(np.float32(src), np.float32(dst), method=cv2.RANSAC, ransacReprojThreshold=1.2)
        ech = float(np.hypot(m2[0, 0], m2[1, 0])) if m2 is not None else 0
        if m2 is not None and inl.sum() >= max(6, len(src) / 2) and abs(ech - 1) < .004:
            m = m2.astype(np.float32)
            print(f'  similitude sur {int(inl.sum())} tuiles sur {len(src)} : échelle {ech:.4f}, '
                  f'rotation {np.degrees(np.arctan2(m[1, 0], m[0, 0])):.3f}°, décalage ({m[0, 2]:.1f}, {m[1, 2]:.1f})')
        else:
            print(f'  similitude refusée ({len(src)} tuiles) : décalage simple')
    else:
        print(f'  {len(src)} tuiles seulement : décalage simple')
    tda = cv2.warpAffine(td, m, (W, H), flags=cv2.INTER_LINEAR)
    lis = lambda a: cv2.GaussianBlur(a, (0, 0), 30)
    tfp = tf * pf
    corr = lis(tfp * tda) / (np.sqrt(lis(tfp * tfp) * lis(tda * tda * (pf > 0))) + 1e-6)
    return m, corr


def traits_clairs(f, libre):
    """Les traits clairs imprimés (éclairs de Keqing, arêtes des cubes, lames du champignon, méduses et volutes de
    Kokomi ; demandé le 2026-12-08, comme l'arête des cristaux de Noëlle) : le trait lui-même, sur toute son épaisseur,
    pas refait. Une crête claire étroite, nettement plus claire que ses alentours (le bord d'un aplat clair ne compte
    pas : il reste clair une fois flouté), d'au moins 45 px de long ; pas sur la peau (le tour du visage)."""
    lf, teinte, chroma = am.lab(f, .6)
    fin = np.maximum(am.cretes(255 - lf, 1.0), am.cretes(255 - lf, 1.6))
    large = cv2.GaussianBlur(lf, (0, 0), 4)
    peau = ((teinte > 10) & (teinte < 80) & (chroma > 6) & (chroma < 30) & (large > 200)).astype(np.uint8)
    peau = cv2.dilate(am.composantes(cv2.morphologyEx(peau, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)), lambda st: st[4] > 1500),
                      np.ones((25, 25), np.uint8))
    ar = ((fin > 14) & (lf > 205) & (lf - large > 14) & (libre > .5) & (peau == 0)).astype(np.uint8)
    ar = am.composantes(cv2.morphologyEx(ar, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), lambda st: max(st[2], st[3]) >= 45)
    m = np.clip((lf - large - 6) / 12, 0, 1) * cv2.dilate(ar, np.ones((5, 5), np.uint8)) * libre * (peau == 0)
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), .6)


def couleurs(f, libre):
    """Couleur dominante de la carte (la teinte la plus présente parmi ses couleurs vives) et la même, claire."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    chroma, teinte = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    ok = (chroma > 22) & (lab[..., 0] > 70) & (libre > .5)
    h, _ = np.histogram(teinte[ok], bins=36, range=(0, 360), weights=chroma[ok])
    h = h + np.roll(h, 1) + np.roll(h, -1)
    t0 = (np.argmax(h) + .5) * 10
    sel = ok & (np.abs((teinte - t0 + 180) % 360 - 180) < 20)
    j = np.median(f[sel].reshape(-1, 3), axis=0)[::-1]
    c = np.percentile(f[sel].reshape(-1, 3), 85, axis=0)[::-1]
    hexa = lambda v: '#' + ''.join(f'{int(x):02x}' for x in v)
    return hexa(j), hexa(c)


def calques_dessin():
    """Les calques dessinés à la main dans l'outil des masques (tools/.cache/masques/dessin/<carte>(<r>).json et un
    PNG par calque ; demandé le 2026-12-09 sur Xingqiu R3 : « branche mes calques sur le holo »), comme pour Noëlle :
    (personnage, décor rangé au-dessus de lui, décor rangé au-dessous, brillance) en uint8, ou None s'il n'y a pas de
    calque « Personnage ». L'ordre du fichier va du dessous au dessus. Brillance : les calques dont le nom commence par
    « Brillance » (demandé le 2026-12-09 : le nœud de Xingqiu ; plus rien n'est détecté quand la carte a ses calques,
    ce qui doit briller se dessine) ; sans traits : ceux dont le nom commence par « Sans traits » (pas de traits
    intérieurs dessous : le nuage doré du manteau de Xingqiu) ; tous deux hors des décors."""
    d = am.ROOT / 'tools' / '.cache' / 'masques' / 'dessin'
    j = d / f'{am.CARTE}({am.RARETE}).json'
    if not j.exists():
        return None
    calques = json.loads(j.read_text(encoding='utf-8'))['calques']
    nom = lambda c: c.get('nom', '').strip().lower()
    brille = {c['id'] for c in calques if nom(c).startswith('brillance')}
    sans = {c['id'] for c in calques if nom(c).startswith('sans trait')}
    ids = [c['id'] for c in calques if c['id'] not in brille | sans]

    def lit(i):
        q = d / f'{am.CARTE}({am.RARETE}).{i}.png'
        if not q.exists():
            return np.zeros((H, W), np.uint8)
        m = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_GRAYSCALE)
        return (cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8)
    if 'perso' not in ids or not lit('perso').any():
        return None
    k = ids.index('perso')
    perso = lit('perso')
    dessus, dessous = np.zeros_like(perso), np.zeros_like(perso)
    for i in ids[k + 1:]:
        dessus |= lit(i)
    for i in ids[:k]:
        dessous |= lit(i)
    brillance, sans_traits = np.zeros_like(perso), np.zeros_like(perso)
    for i in brille:
        brillance |= lit(i)
    for i in sans:
        sans_traits |= lit(i)
    return perso, dessus, dessous & (perso == 0), brillance, sans_traits


def couleur_contour(f, ct, tr, perso, libre):
    """La couleur du lineart (contour-couleur) quand le personnage est dessiné : celle du trait imprimé, comme Noëlle ;
    mais là où le tracé suit un bord sans trait d'encre (relevé le 2026-12-09 : l'épée et le livre de Xingqiu « pas
    contourés de partout » : le contour y prenait la couleur de l'objet lui-même et s'y fondait), la même teinte
    assombrie, au plus 62 % de la clarté de ce qu'il borde (5 à 10 px dedans)."""
    c_ct = am.couleur_trait(f, ct * libre).astype(np.float32)
    c_tr = am.couleur_trait(f, tr * libre).astype(np.float32)
    g = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    d = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    anneau = ((d >= 5) & (d < 10)).astype(np.float32)
    v_in = cv2.GaussianBlur(g * anneau, (0, 0), 8) / (cv2.GaussianBlur(anneau, (0, 0), 8) + 1e-4)
    v_col = cv2.cvtColor(np.clip(c_ct, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    k = np.clip(.62 * (64 + .6 * v_in) / (v_col + 1e-3), .45, 1)[..., None]
    c_ct = c_ct * k
    wc, wt = cv2.GaussianBlur(ct, (0, 0), 3), cv2.GaussianBlur(tr, (0, 0), 3)
    a = (wc / (wc + wt + 1e-4))[..., None]
    print(f'  contour assombri (sans trait d’encre) sur {(k[..., 0][ct > .5] < .9).mean():.0%} de sa longueur')
    return np.clip(c_ct * a + c_tr * (1 - a), 0, 255).astype(np.uint8)


def filigrane():
    """Le filigrane imprimé en bas à gauche des R3 / R4 (le sceau rond de Shining Soul, au même endroit sur toutes ;
    relevé sur la médiane de 30 R3) : pas de traits dessus (demandé le 2026-12-09 : « le logo watermark ne doit pas
    être contouré »)."""
    m = np.zeros((H, W), np.float32)
    cv2.circle(m, (150, 1760), 220, 1, -1)
    return m


def contour_zone(perso):
    """La bande du contour du personnage dessiné et ses abords (0 à 4,5 px du tracé, des deux côtés), adoucie : rien
    d'autre que le contour n'y brille."""
    a = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    b = cv2.distanceTransform((1 - perso).astype(np.uint8), cv2.DIST_L2, 5)
    return cv2.GaussianBlur(((a < 4.5) & (b < 2)).astype(np.float32), (0, 0), .8)


def sans_traits_au_bord(tr, perso, large=9.0):
    """Les traits intérieurs, jamais sur le contour du personnage dessiné (relevé le 2026-12-09 sur Xingqiu : « des
    lineart d'intérieur se retrouvent sur le contour de mon masque, ça ne doit pas être le cas ») : rien hors du
    personnage ni dans la bande du contour (3,5 px), et, à moins de `large` px du bord, rien de ce qui le longe (sens
    du trait proche de celui du bord) ; un trait qui arrive de l'intérieur sur le contour le rejoint toujours."""
    d = cv2.distanceTransform(perso.astype(np.uint8), cv2.DIST_L2, 5)
    nx, ny = cv2.Sobel(cv2.GaussianBlur(d, (0, 0), 2), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(d, (0, 0), 2), cv2.CV_32F, 0, 1)
    gx, gy = cv2.Sobel(tr, cv2.CV_32F, 1, 0), cv2.Sobel(tr, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 2.5) for a in (gx * gx, gy * gy, gx * gy))
    # normale du trait (le sens de son gradient) et normale du bord : parallèles quand le trait longe le bord
    tn = .5 * np.arctan2(2 * jxy, jxx - jyy)
    cos = np.abs(np.cos(tn - np.arctan2(ny, nx)))
    longe = (d < large) & (cos > .75) & (np.hypot(nx, ny) > 1e-3)
    out = tr * (d > 3.5) * (~longe)
    keep = am.composantes((out > .3).astype(np.uint8), lambda st: st[4] >= 25)
    out = out * cv2.dilate(keep, np.ones((3, 3), np.uint8))
    print(f'  traits : {int(((tr > .5) & ~(out > .5)).sum())} px retirés le long du contour du personnage dessiné')
    return out.astype(np.float32)


def fais(carte, refaire):
    global CLE
    CLE = carte  # la clé de la table (« <carte>#3 » quand la R4 du même numéro y est aussi)
    am.CARTE, am.RARETE = carte.split('#')[0], CARTES[carte]['r']
    print(carte)
    f = am.face()
    dessin = calques_dessin()
    if dessin is not None:
        # les calques dessinés font foi : le personnage, le décor qui passe devant lui et celui de derrière (sans
        # gravure, ses formes brillent comme les cristaux de Noëlle) ; le contour est le tracé « Personnage » lui-même
        perso, dessus, dessous, brillance, sans_traits = dessin
        decor = np.maximum(dessus, dessous)
        print(f'  calques dessinés : personnage {int(perso.sum())} px, décor devant {int(dessus.sum())} px, derrière {int(dessous.sum())} px, brillance {int(brillance.sum())} px')
    else:
        perso = (am.calque('perso') > .5).astype(np.uint8)
        perso = cv2.morphologyEx(perso, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        dessus = decor = np.zeros((H, W), np.uint8)
    autres = cv2.dilate(np.maximum.reduce([am.calque(k) for k in ('pv', 'nom', 'icones')]), np.ones((5, 5)))
    imprime = np.clip(np.maximum(cv2.dilate(am.calque('texte'), np.ones((5, 5))), autres) * 2, 0, 1)
    libre = 1 - imprime
    fond = (1 - cv2.dilate(perso, np.ones((25, 25), np.uint8))).astype(np.float32)

    bande = None
    # un dos, debout ou couché (ou les deux) : la gravure du fond vient de lui
    a_dos = 'dos' in CARTES[carte] or 'dos2' in CARTES[carte]
    if 'dos' in CARTES[carte]:  # le dos d'abord : sa gravure est nette, sa période sûre
        regd, larged, serred, pd, bande = textures('dos', f, np.zeros((H, W), np.float32), fond, refaire)
        if 'dos2' in CARTES[carte]:
            larged, serred, pd = deux_dos(f, fond, refaire, bande, larged, serred, pd)
    elif a_dos:  # le dos couché seul
        regd, larged, serred, pd, bande = textures('dos2', f, np.zeros((H, W), np.float32), fond, refaire)
    reg, large, serre, pf, _ = textures('face', f, imprime, fond, refaire, bande)
    dans = cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 6)
    tf = large * dans + serre * (1 - dans)  # le personnage : bande large ; le fond : bande serrée
    t, source = tf, np.zeros((H, W), np.float32)
    if a_dos:
        # seulement le personnage : sur le dos, sa gravure suit le dessin, comme sur la face (mesuré le 2026-12-08 sur
        # Keqing : même place à 3 px près), mais le nid d'abeilles du fond y est posé autrement (aucun recalage rigide
        # ne le ramène sur celui de la face) : le fond vient donc de la face seule
        for nom, zone, a, b in (('personnage', dans, large, larged),):
            m, corr = recale_dos(a, b, pf * zone, pd * zone)
            if m is None:
                continue
            aff = lambda im: cv2.warpAffine(im, m, (W, H), flags=cv2.INTER_LINEAR)
            # le dos recalé là où il est sûr : il vient de la même zone de sa carte, et la face le confirme autour
            sur = np.clip(aff(pd * zone) * 2, 0, 1) * np.clip((corr - .08) / .12, 0, 1) * zone
            tz = aff(b)
            tz *= np.sqrt((a * a * sur).sum() / ((tz * tz * sur).sum() + 1e-9))
            t = tz * sur + t * (1 - sur)
            source = np.maximum(source, sur)
            print(f'  {nom} : dos repris sur {sur.sum() / zone.sum():.0%} ; corrélation face/dos {(corr * zone).sum() / zone.sum():.2f}')
    np.save(cache('texture2.npy'), t.astype(np.float16))

    # traits de gravure : la texture rapportée à sa force locale ; sa présence suit la force que la face montre
    force = np.sqrt(cv2.GaussianBlur(t * t, (0, 0), 15))
    zt = t / (force + 1e-3)
    force_f = np.sqrt(cv2.GaussianBlur(tf * tf, (0, 0), 25))
    def presence(zone):
        q = np.percentile(force_f[(zone > 0) & (pf > .5)], [20, 90])
        return np.clip((force_f - q[0] * .6) / (q[1] - q[0] * .6 + 1e-6), 0, 1) ** 1.2
    loin_traits = cv2.GaussianBlur(cv2.erode((pf > .5).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 3)
    loin_traits = np.maximum(loin_traits, cv2.GaussianBlur(source, (0, 0), 3) * (1 - imprime))  # le dos n'a pas le texte
    lignes = np.clip(.45 + .4 * zt, 0, 1) ** 1.5 * loin_traits * libre
    dans_perso = cv2.GaussianBlur(perso.astype(np.float32), (0, 0), 1.5)

    silhouette = perso
    vide = np.zeros((H, W), np.uint8)
    bloc = cv2.morphologyEx((am.calque('texte') > .3).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((81, 81), np.uint8))
    hors_bloc = 1 - cv2.GaussianBlur(cv2.dilate(bloc, np.ones((13, 13), np.uint8)).astype(np.float32), (0, 0), 2)
    sans_decor = 1 - cv2.GaussianBlur(decor.astype(np.float32), (0, 0), 1.5)
    if dessin is not None:
        # le tracé « Personnage », sous le texte aussi (le texte est reposé par-dessus), pas sous le décor de devant
        sous_decor = cv2.GaussianBlur(cv2.dilate(dessus, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
        ct = am.contour_dessine(perso) * (1 - sous_decor)
        zone_tr = cv2.dilate(perso, np.ones((9, 9), np.uint8)) * (cv2.dilate(am.calque('texte'), np.ones((9, 9))) < .3) * (dessus == 0)
        zone_tr = zone_tr * (1 - filigrane()) * (1 - sans_traits)
        tr = sans_traits_au_bord(am.traits(f, reg, zone_tr.astype(np.uint8), ct, decor, vide.astype(np.float32), bloc_texte=None), perso)
    vis = np.zeros((H, W), np.float32)
    if am.CARTE in VISAGES:
        v = VISAGES[am.CARTE]
        am.VISAGE = v['visage']
        vis = am.visage(f, perso)
        x0, y0, x1, y1 = v['sourcils']
        sourcils = np.zeros((H, W), np.float32)
        sourcils[y0:y1, x0:x1] = 1
        sourcils = cv2.GaussianBlur(sourcils, (0, 0), 4)
        # le visage : ses traits à 55 %, les sourcils à 25 % (demandé le 2026-12-09 : « diminue les linearts des
        # sourcils surtout »)
        tr = tr * (1 - .45 * np.maximum(vis, sourcils)) * (1 - .55 * sourcils)
        print(f'  visage : {int((vis > .5).sum())} px sans gravure, traits allégés')
        # le décor brille dans ses formes, comme les cristaux de Noëlle (sa force suit la clarté imprimée), et de même
        # les zones « Brillance » ; rien d'autre : plus aucune détection (demandé le 2026-12-09 : « si j'ai setup des
        # layers il faut annuler la détection automatique » ; les traits clairs détectés faisaient briller les yeux,
        # les doigts, le filigrane, le nuage, et doublaient les contours)
        _, ar_decor, _ = am.cristaux(f, reg, decor=decor)
        # le personnage passe devant le décor de derrière : la brillance de ce décor s'arrête au bord du personnage
        # (elle débordait d'un px, sur la bande du contour), celle du décor de devant passe sur lui
        hors_perso = (cv2.distanceTransform((1 - perso).astype(np.uint8), cv2.DIST_L2, 5) >= 1).astype(np.float32)
        ar_decor = ar_decor * np.maximum(hors_perso, dessus)
        ar_br = am.cristaux(f, reg, decor=brillance)[1] if brillance.any() else np.zeros((H, W), np.float32)
        ar = np.maximum(ar_decor, ar_br) * (1 - autres)
    else:
        ct = am.contour_fin(f, silhouette)
        # pas dans le bloc de texte : le calque du personnage y est découpé par les lignes de texte, dont l'encre sombre
        # passerait pour son contour
        ct = ct * hors_bloc
        ar = traits_clairs(f, (1 - autres) * hors_bloc)
        tr = am.traits(f, reg, cv2.dilate(perso, np.ones((9, 9), np.uint8)), ct, vide, vide.astype(np.float32), bloc_texte=None)

    # le fond, comme celui de Noëlle (demandé le 2026-12-08 : le même effet, avec la gravure de chaque carte) : des
    # traits nets à la période de sa gravure (phase du meilleur filtre de Gabor, trous des traits du dessin comblés).
    # Avec le dos scanné : sa gravure, nette, comme pour Noëlle (les grands hexagones concentriques ; leur place est
    # celle du dos), avec la force que la face montre ; sinon la face seule, par secteurs (traits_reguliers) : plus
    # incertain, la face montre peu la gravure du fond
    _, f_face = am.gravure_scan(serre, pf, am.PERIODE if bande is None else float(np.mean(bande)) / 1.05, 1.5)
    if a_dos:
        lam = periode_de(serred, fond * pd)
        phase, f_fond = am.gravure_scan(serred, pd, lam)
        poids_fond = pd
        fl = cv2.GaussianBlur(f_face, (0, 0), 25)
        qf = np.percentile(fl[fond > 0], [15, 85])
        vue = .45 + .55 * np.clip((fl - qf[0]) / (qf[1] - qf[0] + 1e-9), 0, 1)
    else:
        # la face seule : ses secteurs y sont bien (netteté des directions 4 à 5, contre 1,8 à 2 pour une texture témoin
        # de même spectre aux phases tirées au hasard, mesuré le 2026-12-08), une fois écartées les lignes horizontales
        # du scan (traits_reguliers) ; lissage large : des secteurs d'un seul tenant, pas une mosaïque de petites
        # taches (elles faisaient un nuage de points) ; rien là où aucune direction ne ressort
        lam = periode_de(serre, fond * pf)
        phase, f_fond, net = am.traits_reguliers(serre, pf, lam, lissage=24.0)
        poids_fond, vue = pf, np.clip((net - 2.2) / 1.2, 0, 1)
        print(f'  netteté des secteurs : médiane {np.median(net[(fond > 0) & (pf > .5)]):.1f} ; gardé sur {vue[(fond > 0) & (pf > .5)].mean():.0%} du fond')
    q = np.percentile(f_fond[(fond > 0) & (poids_fond > .5)], [10, 90])
    sur_f = np.clip((f_fond - q[0]) / (q[1] - q[0] + 1e-9), 0, 1) * .6 + .4
    pres = cv2.GaussianBlur(np.clip(cv2.erode(pf, np.ones((3, 3))) * 1.6, 0, 1), (0, 0), 1)
    g_fond = np.clip((phase - .15) / .85, 0, 1) ** 1.4 * sur_f * pres * vue * libre * (1 - dans_perso) * sans_decor
    print(f'  fond : traits de {lam:.1f} px, {"du dos" if a_dos else "de la face seule"}')
    g_perso = lignes * presence(perso) * dans_perso * (1 - tr) * (1 - cv2.GaussianBlur(dessus.astype(np.float32), (0, 0), 1.5)) * (1 - vis)
    am.sauve(g_fond, 'gravure')
    am.sauve(g_perso, 'gravure-perso')
    am.sauve(am.foil((g_fond + g_perso).astype(np.float32)), 'gravure-foil')
    am.sauve(ct * libre, 'contour')
    am.sauve(tr * libre, 'traits')
    # le lineart dans la couleur de son trait imprimé, comme Noëlle (« c » dans AMAZING ; pas d'arc-en-ciel sur les
    # traits du personnage, demandé le 2026-12-08)
    am.sauve_couleur(couleur_contour(f, ct, tr, perso, libre) if dessin is not None
                     else am.couleur_trait(f, np.maximum(ct, tr) * libre), 'contour-couleur')
    am.sauve(ar, 'aretes')
    j, c = couleurs(f, libre)
    # fond sombre : « s » (dans l'appli, la gravure du fond en lumière colorée plutôt qu'en éclaircissement)
    clair = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[..., 0][fond > 0].astype(np.float32) * 100 / 255
    print(f"AMAZING : ['{am.CARTE}#{am.RARETE}', '{j},{c},c{'s' if np.median(clair) < 58 else ''}']")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cartes', nargs='*', help='cartes à faire (toutes par défaut)')
    ap.add_argument('--refaire', action='store_true', help='relit les scans (recalage, gravure)')
    args = ap.parse_args()
    am.doux()
    for c in args.cartes or CARTES:
        fais(c, args.refaire)


if __name__ == '__main__':
    main()
