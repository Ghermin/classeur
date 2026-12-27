"""Les textures du bas de Noëlle R4, calées sur la couleur de ses vêtements (demandé le 2026-12-27 : « bien adapter les
textures aux couleurs de vêtements au niveau du bas de Noëlle, surtout au niveau des textes »).

Sous le texte, tools/amazing.py lisait mal la carte (l'encre des lettres coupe les vêtements) : le rouge sombre de la
robe, sous la jupe noire, portait des hachures en zigzag relevées sur le scan au lieu de sa grille de points, la grille
s'arrêtait en plein tissu, et la jupe noire perdait ses lignes à la première ligne de texte. Ici :

- les vêtements sont relus par leur couleur, le texte mis de côté (chaque pixel sous une lettre prend le vêtement le
  plus proche) : le rouge de la robe (clair ou dans l'ombre), le noir de la jupe ;
- **tout le rouge porte la grille** (gravure-maille) : la même grille, prolongée (ses deux périodes, ses angles et sa
  phase sont remesurés sur la grille en place), et rien d'autre (gravure-perso y est effacée, le foil y est à zéro
  comme sur le reste de la robe) ;
- **tout le noir porte les lignes de la jupe** : là où elles manquaient, les mêmes lignes droites, prolongées ;
- le reste (tablier, volants, jambes, bottes) n'est pas touché ; rien sur le lineart ni sous les cristaux de devant.

Sources : les maîtres du cache (tools/.cache/masques/GCG01B-C014(4).holo.*.png) ; gravure-perso et gravure-maille
d'avant sont gardées au premier passage en .avant-vetements.*.png, et l'outil en repart toujours. Écrit gravure-perso,
gravure-maille et gravure-foil (img/, leur copie réduite, les maîtres). À relancer en dernier, après tools/amazing.py,
tools/noelle_hexagones.py et tools/noelle_trous.py :

    python tools/noelle_vetements.py [--apercu dossier]
"""
import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import amazing as am  # noqa: E402

H, W = 1920, 1376
D = am.ROOT / 'tools' / '.cache' / 'masques'
HAUT, BAS = 1040, 1700  # la robe (pas le nœud du haut), comme amazing.robe_rouge
TEXTE = (1410, 1720)    # la hauteur du bloc de texte
NETTE = .6              # des hachures nettes : la part de leur sens dans le dessin, à 6 px


def lit(p):
    a = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    a = a[..., 3] if a.ndim == 3 and a.shape[2] == 4 else (a if a.ndim == 2 else a[..., 0])
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def onde(t, zone, lam, th0):
    """La période, l'angle et la phase de la plus forte onde de `t` dans `zone`, autour de `lam` px et de `th0`° (la
    recherche d'amazing.maille_reguliere)."""
    ys, xs = np.where(zone)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    z = zone[y0:y1:2, x0:x1:2]
    v = (t[y0:y1:2, x0:x1:2] - t[zone].mean()) * z
    yy, xx = np.mgrid[y0:y1:2, x0:x1:2].astype(np.float32)
    compo = lambda per, th: np.sum(v * np.exp(-2j * np.pi / per * (xx * np.cos(np.deg2rad(th)) + yy * np.sin(np.deg2rad(th)))))
    _, per, th = max((abs(compo(p, a)), p, a) for p in np.arange(lam * .94, lam * 1.06, .05) for a in np.arange(th0 - 2, th0 + 2.01, .25))
    _, per, th = max((abs(compo(p, a)), p, a) for p in np.arange(per - .05, per + .051, .01) for a in np.arange(th - .25, th + .251, .05))
    _, per, th = max((abs(compo(p, a)), p, a) for p in np.arange(per - .01, per + .0101, .002) for a in np.arange(th - .05, th + .0501, .01))
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.cos(2 * np.pi / per * (gx * np.cos(np.deg2rad(th)) + gy * np.sin(np.deg2rad(th))) + np.angle(compo(per, th))), per, th


def vetements(f, perso, texte):
    """Le rouge de la robe et le noir de la jupe (masques), lus par la couleur, le texte mis de côté."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 2), cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rouge = ((h > 145) | (h < 10)) & (s > 60) & (v > 30)
    noir = (v < 85) & ~rouge
    classe = np.where(rouge, 1, np.where(noir, 2, 3)).astype(np.uint8)
    # sous les lettres : le vêtement connu le plus proche au-dessus ou au-dessous, dans l'interligne (les lignes de
    # texte sont des bandes couchées : de côté, le plus proche est une autre lettre). Masque large : le liseré sombre
    # des lettres passerait pour du noir, leur halo clair pour un autre vêtement
    tx = cv2.dilate((texte > .15).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0
    lig = np.arange(H)[:, None] * np.ones((1, W), np.int64)
    dessus = np.maximum.accumulate(np.where(tx, -1, lig), axis=0)
    dessous = np.minimum.accumulate(np.where(tx, H, lig)[::-1], axis=0)[::-1]
    pris = np.where((lig - dessus <= dessous - lig) & (dessus >= 0) | (dessous >= H), dessus, dessous).clip(0, H - 1)
    classe = np.where(tx, np.take_along_axis(classe, pris, axis=0), classe)
    yy = np.arange(H)[:, None]
    out = []
    for k, (y0, y1), mini in ((1, (HAUT, BAS), 1500), (2, (am.NOIR_DES, 1600), 8000)):
        m = ((classe == k) & perso & (yy > y0) & (yy < y1)).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
        garde = st[:, 4] > mini
        garde[0] = False
        out.append(garde[cc] & perso)
    return out[0], out[1] & ~out[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apercu', help="un dossier où écrire l'avant / après, sans rien publier")
    args = ap.parse_args()
    am.RARETE = 4
    base = D / f'{am.CARTE}(4)'
    for n in ('gravure-perso', 'gravure-maille'):
        if not Path(f'{base}.avant-vetements.{n}.png').exists():
            shutil.copyfile(f'{base}.holo.{n}.png', f'{base}.avant-vetements.{n}.png')
    gp, gm = lit(f'{base}.avant-vetements.gravure-perso.png'), lit(f'{base}.avant-vetements.gravure-maille.png')
    fo = lit(f'{base}.holo.gravure-foil.png')
    f = cv2.resize(cv2.imdecode(np.fromfile(str(am.ROOT / 'img' / 'GCG01B' / f'{am.CARTE}(4)@2x.webp'), np.uint8), 1), (W, H), interpolation=cv2.INTER_CUBIC)
    perso = lit(D / 'dessin' / f'{am.CARTE}(4).perso.png') > .5
    devant = lit(D / 'dessin' / f'{am.CARTE}(4).decor.png') > .5
    texte = lit(am.ROOT / 'img' / 'GCG01B' / 'holo' / f'{am.CARTE}(4).texte.webp')
    trait = np.maximum(lit(f'{base}.holo.contour.png'), lit(f'{base}.holo.traits.png'))
    lineart = cv2.GaussianBlur(cv2.dilate((trait > .2).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .8)
    libre = perso & ~devant
    dedans = cv2.GaussianBlur(libre.astype(np.float32), (0, 0), 1.5) * (1 - lineart)

    rouge, noir = vetements(f, libre, texte)

    # la grille de la robe rouge, prolongée : ses rangées et ses colonnes remesurées sur la grille en place
    pleine = cv2.erode((cv2.GaussianBlur(gm, (0, 0), 8) > .35).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    r, per_r, th_r = onde(gm, pleine, am.GRILLE, 90)
    c, per_c, th_c = onde(gm, pleine, am.GRILLE, 0)
    maille = np.clip((r + c + 1.3) / .8, 0, 1) * .85
    accord = float(np.corrcoef(maille[pleine], gm[pleine])[0, 1])
    print(f'grille : rangées {per_r:.3f} px à {th_r:.2f}°, colonnes {per_c:.3f} px à {th_c:.2f}°, accord avec la grille en place {accord:.2f}')
    deja = cv2.GaussianBlur(gm, (0, 0), 6) > .2
    r_doux = cv2.GaussianBlur(cv2.erode((rouge | deja).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 3)
    # (au cœur de la grille en place, elle est gardée telle quelle ; vers son bord et au-delà, la grille prolongée)
    coeur = cv2.GaussianBlur(cv2.erode(deja.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(np.float32), (0, 0), 5)
    gm_n = gm * coeur + maille * r_doux * dedans * (1 - coeur)
    print(f'  grille : {int((gm > .2).sum())} px -> {int((gm_n > .2).sum())} px')

    # la jupe noire : ses lignes, prolongées là où elles manquent
    lignes_la = cv2.GaussianBlur((gp > .25).astype(np.float32), (0, 0), 7)
    dense = cv2.erode((noir & (lignes_la > .3)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    o, per_n, th_n = onde(gp, dense, am.PERIODE, 0)
    haut = float(np.percentile(gp[dense], 92))
    part = float((gp[dense] > .5 * haut).mean())
    seuil = np.cos(np.pi * part)
    lignes = np.clip((o - seuil) / .35 + .5, 0, 1) * haut
    print(f'jupe noire : lignes de {per_n:.3f} px à {th_n:.2f}°, niveau {haut:.2f}, part claire {part:.2f}')
    vide = np.clip(1 - lignes_la / .22, 0, 1)
    n_doux = cv2.GaussianBlur(cv2.erode(noir.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.5) * (1 - r_doux)
    pose = cv2.GaussianBlur(n_doux * vide, (0, 0), 2)
    gp_n = np.maximum(gp * (1 - r_doux), lignes * pose * dedans).astype(np.float32)
    print(f'  lignes ajoutées sur {int((pose > .5).sum())} px ; gravure effacée du rouge sur {int(((gp > .2) & (r_doux > .5)).sum())} px')

    # ailleurs, à la hauteur du texte (volants, jambes) : seules les hachures nettes restent. Le scan, lu à travers
    # l'encre des lettres, y laissait aussi des bouts de traits en désordre le long des jambes
    yy = np.arange(H, dtype=np.float32)[:, None]
    bande = np.clip((yy - TEXTE[0]) / 30, 0, 1) * np.clip((TEXTE[1] - yy) / 30, 0, 1) * (1 - r_doux) * (1 - n_doux)
    gx, gy = cv2.Sobel(gp_n, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gp_n, cv2.CV_32F, 0, 1, ksize=3)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 6) for a in (gx * gx, gy * gy, gx * gy))
    nette = (np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6) > NETTE) & (cv2.GaussianBlur((gp_n > .25).astype(np.float32), (0, 0), 6) > .2)
    nette = cv2.morphologyEx(nette.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, cc, st, _ = cv2.connectedComponentsWithStats(nette, 8)
    grand = st[:, 4] > 900
    grand[0] = False
    nette = cv2.GaussianBlur(cv2.dilate(grand[cc].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32), (0, 0), 2)
    avant = int(((gp_n > .25) & (bande > .5)).sum())
    gp_n = gp_n * (1 - bande * (1 - nette))
    print(f'  à la hauteur du texte, hors robe et jupe : {avant} px de traits -> {int(((gp_n > .25) & (bande > .5)).sum())} px')

    # le foil : zéro sur la grille (un seul niveau, le noir), celui des lignes de la jupe là où elles sont ajoutées
    niveau = float(np.median(fo[dense]))
    fo_n = np.where(pose > .5, niveau, fo) * (1 - r_doux)

    if args.apercu:
        v = f.copy()
        v[rouge] = (.45 * v[rouge] + .55 * np.array((60, 60, 230))).astype(np.uint8)
        v[noir] = (.45 * v[noir] + .55 * np.array((220, 140, 40))).astype(np.uint8)

        def sur(a, b):
            w = f.astype(np.float32) * .55
            w[..., 1] = np.maximum(w[..., 1], a * 255)
            w[..., 0] = np.maximum(w[..., 0], b * 255)
            w[..., 2] = np.maximum(w[..., 2], b * 180)
            return w.astype(np.uint8)
        y0, y1, x0, x1 = 1060, 1720, 60, 1320
        img = np.vstack([np.hstack([f[y0:y1, x0:x1], v[y0:y1, x0:x1]]), np.hstack([sur(gp, gm)[y0:y1, x0:x1], sur(gp_n, gm_n)[y0:y1, x0:x1]])])
        cv2.imencode('.png', cv2.resize(img, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA))[1].tofile(str(Path(args.apercu) / 'noelle-vetements.png'))
        g8 = lambda a: cv2.cvtColor((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        cv2.imencode('.png', np.vstack([a[1370:1760, 150:1250] for a in (f, g8(gp), g8(gp_n))]))[1].tofile(str(Path(args.apercu) / 'noelle-vetements-gp.png'))
        y0, y1, x0, x1 = 1370, 1700, 250, 1150
        cv2.imencode('.png', np.vstack([a[y0:y1, x0:x1] for a in (f, sur(gp, gm) * 1.6, sur(gp_n, gm_n) * 1.6)]).clip(0, 255).astype(np.uint8))[1].tofile(str(Path(args.apercu) / 'noelle-vetements-detail.png'))
        return
    am.sauve(gp_n, 'gravure-perso')
    am.sauve(gm_n, 'gravure-maille')
    am.sauve(fo_n, 'gravure-foil')


if __name__ == '__main__':
    main()
