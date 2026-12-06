"""Retouches du bord d'un masque du personnage, pour l'outil d'édition (tools/detourage.py) : seul le bord bouge
(jusqu'à BAND px de part et d'autre), l'intérieur et le fond restent tels qu'ils ont été peints.

- coller(m, img) : « Coller au lineart ». Dans la bande le long du bord, ligne de partage des eaux sur l'image entre
  l'intérieur (masque rétréci) et le fond (masque élargi) : le bord se pose sur le contour le plus net ; puis le
  lineart qui touche le personnage dans la bande (traits sombres et fins : tools/zones.py) lui est rattaché, comme
  sur la carte où le trait du contour appartient au personnage ; bord adouci d'un demi-pixel.
- lisser(m) : « Lisser ». Bord arrondi (flou de 2,5 px puis seuil), miettes et petits trous (< 80 px) enlevés,
  bord adouci d'un demi-pixel.
Masques et image à la taille des images de base (1376 × 1920), masque en 0 à 1.
"""
import cv2
import numpy as np

BAND = 10
SPECK = 80  # miettes et trous plus petits que ça (px) : enlevés (un flocon par zone fait plus)


def _soft(hard):
    return cv2.GaussianBlur(hard.astype(np.float32), (0, 0), .7)


def _clean(hard):
    """Sans les miettes ni les petits trous."""
    for v in (1, 0):
        n, cl, st, _ = cv2.connectedComponentsWithStats((hard == v).astype(np.uint8), connectivity=8)
        small = st[:, 4] < SPECK
        small[0] = False
        hard = np.where(small[cl], 1 - v, hard).astype(np.uint8)
    return hard


def _core(b, k):
    """b rétréci de k ; un morceau trop petit pour y survivre (un flocon, un petit trou) est seulement rétréci de 2 px."""
    core = cv2.erode(b, k)
    n, cl = cv2.connectedComponents(b, connectivity=8)
    lost = np.ones(n, bool)
    lost[np.unique(cl[core > 0])] = False
    lost[0] = False
    if lost.any():
        core |= cv2.erode(b, np.ones((5, 5), np.uint8)) & lost[cl].astype(np.uint8)
    return core


def coller(m, img):
    from zones import lineart
    hard = (m > .5).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BAND + 1, 2 * BAND + 1))
    inner, back = _core(hard, k), _core(1 - hard, k)
    band = (inner == 0) & (back == 0)
    markers = np.where(inner > 0, 2, np.where(back > 0, 1, 0)).astype(np.int32)
    cv2.watershed(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), markers)
    res = (markers == 2) | ((markers == -1) & (hard > 0))
    # le lineart de la bande qui touche le personnage lui revient (de proche en proche, sans sortir de la bande)
    lines = lineart(img) & band
    grown = res.copy()
    for _ in range(2 * BAND):
        nxt = grown | (cv2.dilate(grown.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & lines
        if (nxt == grown).all():
            break
        grown = nxt
    out = np.where(band, grown, hard > 0).astype(np.uint8)
    # hors de la bande : l'intérieur et le fond nets (le flou de l'automatique au-delà de la bande s'en va)
    return np.where(band, _soft(_clean(out)), hard).astype(np.float32)


def lisser(m):
    hard = (m > .5).astype(np.float32)
    round_ = (cv2.GaussianBlur(hard, (0, 0), 2.5) > .5).astype(np.uint8)
    return _soft(_clean(round_))
