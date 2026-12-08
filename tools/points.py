"""Points du holo des R2 : css/points-fond.webp, points-milieu.webp, points-dessus.webp.

Effet « galaxie » (demandé le 2026-12-08), sur le modèle du holo galaxie / cosmos de poke-holo.simey.me : trois textures
fixes sur la carte, un même arc-en-ciel qui les traverse quand on bouge la carte, une lumière sous la souris. Le
galaxie y met un ciel d'étoiles et de planètes ; ici, seulement des points tout petits et serrés, comme sur les scans de
Ganyu et Chongyun R2 (1200 dpi, `Numérisation_20261208.png` : des grains au hasard d'environ 0,1 × 0,05 mm, un peu
étirés en largeur, pas de vraie trame ; la période de 4 px en hauteur qu'on y voit est celle du scanner). Textures
faites ici : rien n'est repris du site (son code est sous GPL, ses images sont les siennes).

Trois couches, les mêmes points (comme les trois images du galaxie, un seul ciel) :
  fond    opaque : tous les points, clairs, chacun de sa teinte, sur du noir (le noir ne s'allume jamais). En
          color-burn sur l'arc-en-ciel, un point ne laisse passer que les couleurs qu'il a : il s'allume quand la
          bande de sa teinte passe sur lui, et s'éteint à moitié ailleurs. Des points presque blancs (essayé avant)
          prenaient tous la même couleur au même endroit : on voyait une grande bande d'arc-en-ciel défiler (demandé
          le 2026-12-08 : que tous les points s'allument et changent de couleur, chacun à son moment) ;
  milieu  transparent : une partie des points, en couleurs (ils ressortent plus dans l'arc-en-ciel) ;
  dessus  transparent : quelques points, les plus vifs, blancs.
Chacune est un carré de 512 px qui se répète sans raccord, affiché à sa taille (512 px CSS : un point = un pixel, ou
deux côte à côte).

    python tools/points.py [--densite D] [--graine G]

Demande numpy et Pillow.
"""
import argparse
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image

TAILLE = 512
CSS = Path(__file__).resolve().parent.parent / 'css'


def textures(densite, graine):
    rng = np.random.default_rng(graine)
    n = TAILLE
    pos = rng.random((n, n)) < densite
    eclat = np.where(pos, .25 + .75 * rng.random((n, n)) ** 2, 0)  # beaucoup de points discrets, quelques vifs
    # un tiers des points s'étire d'un pixel vers la droite (les grains du scan sont plus larges que hauts)
    large = pos & (rng.random((n, n)) < .35)
    etire = lambda v: np.maximum(v, np.roll(np.where(large, v * .8, 0), 1, axis=1))
    # fond : chaque point de sa teinte, clair (aucune composante sous 0,5 : en color-burn, une composante foncée
    # éteindrait le point pour presque toutes les couleurs de l'arc-en-ciel), sur du noir
    teinte = rng.random((n, n))
    rgb = np.array([colorsys.hls_to_rgb(t, .75, 1) for t in np.linspace(0, 1, 256, endpoint=False)], np.float32)
    c = rgb[(teinte * 256).astype(int) % 256]
    c = np.where(pos[..., None], c, np.roll(c, 1, axis=1))
    fond = c * etire(np.where(pos, .9 + .1 * eclat, 0))[..., None]
    # milieu : six points sur dix, en couleurs vives, plus ou moins opaques
    m = pos & (rng.random((n, n)) < .6)
    vif = np.array([colorsys.hls_to_rgb(t, .6, .85) for t in np.linspace(0, 1, 256, endpoint=False)], np.float32)
    cm = vif[(rng.random((n, n)) * 256).astype(int) % 256]
    cm = np.where(m[..., None], cm, np.roll(cm, 1, axis=1))
    milieu = np.dstack([cm, etire(np.where(m, .5 + .5 * rng.random((n, n)), 0))])
    # dessus : les points les plus vifs, un sur six environ, blancs
    d = pos & (eclat > np.quantile(eclat[pos], .83))
    dessus = np.dstack([np.ones((n, n, 3), np.float32), etire(np.where(d, 1., 0))])
    q = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
    return q(fond), q(milieu), q(dessus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--densite', type=float, default=.14, help='part des pixels qui portent un point')
    ap.add_argument('--graine', type=int, default=8)
    o = ap.parse_args()
    for nom, t in zip(('fond', 'milieu', 'dessus'), textures(o.densite, o.graine)):
        p = CSS / f'points-{nom}.webp'
        Image.fromarray(t, 'RGBA' if t.shape[2] == 4 else 'RGB').save(p, 'WEBP', lossless=True, method=6)
        part = (t[..., 3] > 0).mean() if t.shape[2] == 4 else (t.max(-1) > 0).mean()
        print(f'{p.name} : {part:.0%} des pixels, {p.stat().st_size // 1024} Ko')


if __name__ == '__main__':
    main()
