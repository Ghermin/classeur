"""Le texte reposé par-dessus le holo « amazing » (.am-tx), au tracé des lettres.

Le calque « texte » des cartes (img/<série>/calques/<carte>(<r>).texte.webp) n'est qu'une barre fine au milieu de chaque
ligne : reposée telle quelle par-dessus le holo, elle y découpait une bande de la carte, sans holo (relevé le 2026-12-09 :
une bande sombre au milieu de la grille dorée de la robe de Noëlle R4), et ne couvrait pas les lettres en entier.
Ici, autour de ces barres, seule l'encre de la carte : lettres claires, leur liseré sombre, icônes, chiffres (ce qui
tranche sur le fond tout proche), d'un px de marge. Sortie : img/<série>/holo/<carte>(<r>).texte.webp (alpha).

    python tools/texte_encre.py [carte#rareté…]     (sans argument : toutes les cartes d'AMAZING dans js/app.js)
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
W, H = 1376, 1920


def amazing():
    s = (ROOT / 'js' / 'app.js').read_text(encoding='utf-8')
    bloc = s[s.index('const AMAZING'):]
    bloc = bloc[:bloc.index(']);')]
    return re.findall(r"\['([A-Z0-9-]+)#(\d)'", bloc)


def lire_alpha(p, taille):
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    m = m[..., 3] if m.ndim == 3 and m.shape[2] == 4 else (m if m.ndim == 2 else m[..., 0])
    return cv2.resize(m, taille, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255


def encre(cid, r):
    serie = cid.split('-')[0]
    barres = lire_alpha(ROOT / 'img' / serie / 'calques' / f'{cid}({r}).texte.webp', (W, H))
    carte = cv2.imread(str(ROOT / 'img' / serie / f'{cid}({r})@2x.webp'))
    if barres is None or carte is None:
        return None
    f = cv2.resize(carte, (W, H), interpolation=cv2.INTER_CUBIC)
    # où chercher : la hauteur d'une ligne autour de chaque barre (les lettres font ~44 px, la barre ~16)
    b = (barres > .3).astype(np.uint8)
    zone = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 41)))
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100 / 255
    fond = cv2.medianBlur(lab.astype(np.uint8), 31).astype(np.float32)
    ecart = np.sqrt(((lab - fond) ** 2).sum(2)) * 100 / 255
    # l'encre : ce qui tranche nettement sur son fond tout proche (lettres blanches et leur liseré sombre, icônes),
    # ou le blanc pur des lettres
    m = ((ecart > 14) | ((L > 88) & (np.abs(lab[..., 1] - 128) < 10) & (np.abs(lab[..., 2] - 128) < 14))).astype(np.uint8) & zone
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # seulement les morceaux qui traversent la barre de leur ligne (les lettres la croisent toutes ; pas les bords de
    # cristaux ou de vêtements tout près)
    n, lab_c, st, _ = cv2.connectedComponentsWithStats(m, 8)
    pres = cv2.dilate(b, np.ones((3, 3), np.uint8))
    touche = np.bincount(lab_c[pres > 0], minlength=n)
    garde = (touche >= 4) & (st[:, 4] >= 6)
    garde[0] = False
    m = garde[lab_c].astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), .8)
    out = np.zeros((H, W, 4), np.uint8)
    out[..., :3] = 255
    out[..., 3] = np.clip(a * 255, 0, 255).astype(np.uint8)
    p = ROOT / 'img' / serie / 'holo' / f'{cid}({r}).texte.webp'
    cv2.imwrite(str(p), out, [cv2.IMWRITE_WEBP_QUALITY, 101])
    import holo_petits  # la copie en demi-taille, pour les téléphones
    holo_petits.petit(p)
    print(f'{p.relative_to(ROOT)} {p.stat().st_size // 1024} Ko ; encre sur {m.mean():.1%} de la carte (barres : {b.mean():.1%})')
    return p


if __name__ == '__main__':
    cibles = [tuple(a.split('#')) for a in sys.argv[1:]] or amazing()
    for cid, r in cibles:
        if encre(cid, r) is None:
            print(f'{cid}#{r} : pas de calque texte ou pas d\'image')
