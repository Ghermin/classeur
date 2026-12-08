"""Ciel du holo des R2 : css/cosmos-fond.webp, cosmos-milieu.webp, cosmos-dessus.webp.

Effet « cosmos » (demandé le 2026-12-08), comme le holo cosmos de poke-holo.simey.me : trois textures fixes sur la
carte (un même ciel), un même arc-en-ciel qui les traverse quand on bouge la carte, le tout allumé en color-dodge.
Textures dessinées ici, au hasard : rien n'est repris du site (son code est sous GPL, ses images sont les siennes) ;
seule leur composition de départ est la même. Ici (demandé le 2026-12-08) : un ciel noir semé seulement de petites
planètes rondes, de 2 à 3 px de diamètre au hasard (bleu acier, rose, crème, lavande, blanc) ; ni étoiles, ni poussière, ni amas
en spirale (essayés le même jour, retirés à la demande).

Trois couches, le même ciel :
  fond    opaque : tout, sur du noir (le noir ne s'allume jamais). En color-burn sur l'arc-en-ciel, chaque élément ne
          laisse passer que ses couleurs : chacun s'allume à son moment, quand la bande de sa teinte passe ;
  milieu  transparent : trois planètes sur quatre, en couleurs plus soutenues (overlay : elles ressortent) ;
  dessus  transparent : une partie des plus grandes, blanches (multiply : l'arc-en-ciel les colore).
Chaque texture a la taille de la carte en grand (688 × 960) et se raccorde à elle-même sur ses bords : le CSS la
décale d'un endroit propre à chaque carte (--cos) et la répète.

    python tools/cosmos.py [--graine G]

Demande numpy et Pillow.
"""
import argparse
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image

L, H = 688, 960
CSS = Path(__file__).resolve().parent.parent / 'css'

# teintes des planètes (h en tours, s, l)
PALETTE = [(.58, .35, .62), (.95, .55, .75), (.13, .60, .82), (.72, .35, .70), (.55, .25, .85), (0, 0, .92)]


def rgb(h, s, l):
    return np.array(colorsys.hls_to_rgb(h % 1, l, s), np.float32)


class Couche:
    def __init__(self, opaque):
        self.c = np.zeros((H, L, 3), np.float32)
        self.a = None if opaque else np.zeros((H, L), np.float32)

    def pose(self, x, y, couleur, alpha):
        """Pose un motif (couleur h×w×3, alpha h×w) centré en (x, y), en se raccordant sur les bords (max)."""
        h, w = alpha.shape
        rows = (int(round(y)) - h // 2 + np.arange(h)) % H
        cols = (int(round(x)) - w // 2 + np.arange(w)) % L
        ix = np.ix_(rows, cols)
        if self.a is None:
            self.c[ix] = np.maximum(self.c[ix], couleur * alpha[..., None])
        else:
            plus = alpha > self.a[ix]
            self.c[ix] = np.where(plus[..., None], couleur, self.c[ix])
            self.a[ix] = np.maximum(self.a[ix], alpha)

    def image(self):
        q = lambda v: (np.clip(v, 0, 1) * 255 + .5).astype(np.uint8)
        return Image.fromarray(q(self.c)) if self.a is None else Image.fromarray(q(np.dstack([self.c, self.a])), 'RGBA')


def disque(r):
    """Planète : disque lissé de rayon r, plus claire en haut à gauche."""
    n = int(np.ceil(r)) * 2 + 3
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    d = np.hypot(xx, yy)
    a = np.clip(r + .5 - d, 0, 1)
    ombre = np.clip(.75 + .35 * (-(xx + yy) / (r * 1.6)) - .25 * (d / r) ** 4, .35, 1.1)
    return a, ombre


def ciel(graine):
    rng = np.random.default_rng(graine)
    fond, milieu, dessus = Couche(True), Couche(False), Couche(False)
    aire = L * H

    # seulement des planètes, de 2 à 3 px de diamètre, au hasard, toutes les tailles autant (demandé le 2026-12-08 :
    # plus d'étoiles, ni poussière ni étoiles à branches). Très nombreuses, pour remplir le ciel sans les étoiles.
    for _ in range(int(aire / 42)):
        r = rng.uniform(2, 3) / 2
        h, s, l = PALETTE[rng.integers(len(PALETTE))]
        x, y = rng.integers(L), rng.integers(H)
        a, ombre = disque(r)
        fond.pose(x, y, rgb(h, s, l) * ombre[..., None], a * rng.uniform(.7, 1))
        if rng.random() < .75:
            milieu.pose(x, y, rgb(h, min(1, s * 1.5), l * .7) * ombre[..., None], a * .95)
        if r > 1.25 and rng.random() < .4:
            dessus.pose(x, y, np.ones(3, np.float32) * np.clip(ombre, 0, 1)[..., None], a)
    return fond, milieu, dessus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--graine', type=int, default=8)
    o = ap.parse_args()
    for nom, couche in zip(('fond', 'milieu', 'dessus'), ciel(o.graine)):
        p = CSS / f'cosmos-{nom}.webp'
        couche.image().save(p, 'WEBP', lossless=True, method=6)
        part = (couche.c.max(-1) > .08).mean() if couche.a is None else (couche.a > .05).mean()
        print(f'{p.name} : {part:.0%} des pixels, {p.stat().st_size // 1024} Ko')


if __name__ == '__main__':
    main()
