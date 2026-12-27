"""Les hexagones du fond de Noëlle R4, au propre (demandé le 2026-12-27 : « fix aussi sur Noëlle les taches, on doit pas
avoir de taches étranges, juste les formes géométriques correctes », puis « tu pourras toucher à sa gravure au besoin,
mais faut bien retirer les taches, laisser les hexagones corrects »).

La gravure et son foil relevés sur les scans (tools/amazing.py) gardaient, dans le nid d'abeilles, des plages où les
lignes s'effacent et un foil en taches : le niveau de chaque secteur suivait la direction lue sur ces lignes floues. Sa
R3 a déjà la maille redessinée (amazing_r3.maille_nette : des lignes droites dans chaque secteur, un niveau de foil par
sens). Ici, la même maille est posée sur la R4, calée sur ses vrais hexagones (les deux vecteurs de la maille et son
décalage, relevés sur la gravure du scan), dans la seule zone des hexagones : là où le sens des lignes du scan est celui
des secteurs de la maille. Le reste (les côtés, le bas, les cristaux, le personnage) n'est pas touché.

Sources : tools/.cache/masques/GCG01B-C014(4).scan.gravure.png et .scan.gravure-foil.png (la gravure et le foil du scan,
copiés là au premier passage ; amazing_r3.maille_r4 lit aussi cette gravure). Écrit gravure et gravure-foil de la R4
(img/, leur copie réduite, et .holo.* dans le cache). À relancer si tools/amazing.py refait la R4 (après avoir effacé
les deux .scan.*, pour repartir de la nouvelle gravure) : python tools/noelle_hexagones.py [--apercu dossier]"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import amazing as am  # noqa: E402
import amazing_r3 as r3  # noqa: E402

H, W = 1920, 1376
BAS = 1590  # plus bas, rien ne change : les rayures et les triangles du bas de la carte sont un autre motif
AUTRE = (.75, .5, 12000)  # un vrai autre motif : netteté de son sens à 12 px, sa part autour, son étendue en px


def lit(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), 0).astype(np.float32) / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apercu', help="un dossier où écrire l'avant / après, sans rien publier")
    args = ap.parse_args()
    am.CARTE, am.RARETE = 'GCG01B-C014', 4
    d = am.ROOT / 'tools' / '.cache' / 'masques'
    for n in ('gravure', 'gravure-foil'):
        if not (d / f'{am.CARTE}(4).scan.{n}.png').exists():
            shutil.copyfile(d / f'{am.CARTE}(4).holo.{n}.png', d / f'{am.CARTE}(4).scan.{n}.png')
    g, fo = lit(d / f'{am.CARTE}(4).scan.gravure.png'), lit(d / f'{am.CARTE}(4).scan.gravure-foil.png')
    perso, cristaux = lit(d / f'{am.CARTE}(4).holo.silhouette.png') > .5, lit(d / f'{am.CARTE}(4).holo.cristaux.png') > .5

    # la maille propre, et où elle tombe sur la carte
    ok = cv2.erode((cv2.GaussianBlur(g, (0, 0), 5) > .05).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    va, vb = r3._maille(g, ok)
    t, fm = r3.maille_nette(r3.maille_r4())
    th, tw = t.shape
    ai = np.linalg.inv(np.array([[va[0] / tw, vb[0] / th], [va[1] / tw, vb[1] / th]], np.float64))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    u, v = ai[0, 0] * xx + ai[0, 1] * yy, ai[1, 0] * xx + ai[1, 1] * yy
    # (son décalage : la maille moyenne de la carte, repliée, comparée à la maille propre)
    iu, iv = np.floor(u % tw).astype(int), np.floor(v % th).astype(int)
    s, n = np.zeros((th, tw)), np.zeros((th, tw))
    np.add.at(s, (iv, iu), g * ok)
    np.add.at(n, (iv, iu), ok)
    m = s / np.maximum(n, 1)
    c = np.fft.ifft2(np.fft.fft2(m - m.mean()) * np.conj(np.fft.fft2(t - t.mean()))).real
    dv, du = np.unravel_index(np.argmax(c), c.shape)
    print(f'maille {tw} × {th} px, décalée de ({du}, {dv}), accord {c.max() / (m.std() * t.std() * m.size):.2f}')
    mu, mv = ((u - du) % tw + 4).astype(np.float32), ((v - dv) % th + 4).astype(np.float32)
    propre = np.clip(cv2.remap(np.pad(t, 4, mode='wrap'), mu, mv, cv2.INTER_CUBIC), 0, 1)
    niveau = cv2.remap(np.pad(fm, 4, mode='wrap'), mu, mv, cv2.INTER_NEAREST)

    # la zone des hexagones : le sens des lignes du scan y est celui du secteur de la maille
    sens = np.sort(r3.secteurs(t)[1])
    rang = np.clip(np.round(niveau * len(sens) - .5), 0, len(sens) - 1).astype(int)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 4) for a in (gx * gx, gy * gy, gx * gy))
    ligne = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180
    nette = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6) > .35
    la = cv2.GaussianBlur(g, (0, 0), 4) > .05
    accord = ((np.abs((ligne - sens[rang] + 90) % 180 - 90) < 16) & nette & la).astype(np.float32)
    den = cv2.GaussianBlur(la.astype(np.float32), (0, 0), 28)
    part = cv2.GaussianBlur(accord, (0, 0), 28) / np.maximum(den, 1e-3) * (den > .02)
    # (d'un seul tenant, depuis le haut de la carte : pas les rayures du bas, qui s'accordent par hasard)
    _, cc, st, _ = cv2.connectedComponentsWithStats((part > .5).astype(np.uint8), 8)
    haut = [i for i in range(1, len(st)) if st[i, 1] < 200 and st[i, 4] > 20000]
    zone = np.isin(cc, haut)
    # les côtés : sous les tours du château, imprimées en plus foncé, le scan a mal lu le même nid d'abeilles et l'a
    # rendu en petits traits au hasard (un foil en points, au pas des hexagones) : la maille y continue. Seuls restent
    # au scan les vrais autres motifs, des rayures régulières sur une grande étendue (le bas de la carte)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 12) for a in (gx * gx, gy * gy, gx * gy))
    ligne2 = (np.degrees(.5 * np.arctan2(2 * jxy, jxx - jyy)) + 90) % 180
    regulier = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6) > AUTRE[0]
    autre = (regulier & (np.abs((ligne2 - sens[rang] + 90) % 180 - 90) > 20) & la).astype(np.float32)
    autre = cv2.GaussianBlur(autre, (0, 0), 20) / np.maximum(cv2.GaussianBlur(la.astype(np.float32), (0, 0), 20), 1e-3) > AUTRE[1]
    _, cc, st, _ = cv2.connectedComponentsWithStats((autre & ~zone).astype(np.uint8), 8)
    autre = np.isin(cc, [i for i in range(1, len(st)) if st[i, 4] > AUTRE[2]])
    zone = (zone | (~autre & (yy < BAS))) & ~perso & ~cristaux
    fondu = cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 6) * (~perso & ~cristaux)
    print(f'zone des hexagones : {int(zone.sum())} px')

    # la gravure : la maille propre là où le scan en avait une (son découpage est gardé : texte, traits, orbes, bords)
    porte = cv2.morphologyEx((g > .08).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    porte = cv2.GaussianBlur(cv2.erode(porte, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
    gn = g * (1 - fondu) + propre * porte * fondu
    fn = np.where(fondu > .5, niveau, fo)
    if args.apercu:
        o = Path(args.apercu)
        cv2.imwrite(str(o / 'noelle-avant-apres.png'), cv2.resize((np.hstack([g, gn, fo, fn, zone.astype(np.float32)]) * 255).astype(np.uint8), None, fx=.45, fy=.45, interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(o / 'noelle-bas.png'), cv2.resize((np.clip(np.hstack([g[900:], gn[900:], zone[900:].astype(np.float32)]) * 1.5, 0, 1) * 255).astype(np.uint8), None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))
        for k, (x, y) in enumerate(((60, 150), (850, 250), (30, 560), (900, 620), (0, 1000), (950, 1100))):
            cv2.imwrite(str(o / f'noelle-detail{k}.png'), (np.hstack([a[y:y + 420, x:x + 420] for a in (g, gn, fo, fn)]) * 255).astype(np.uint8))
        return
    am.sauve(gn, 'gravure')
    am.sauve(fn, 'gravure-foil')


if __name__ == '__main__':
    main()
