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


# Une carte où le texte passe sur un vêtement ou un décor blanc : le blanc n'est du texte que tout près de l'encre sombre
# (Keqing R3, 2026-12-27 : la cape blanche passait pour le liseré des lettres, et un pan de carte sans holo y était
# reposé) ; `icones` : les icônes du texte, en disques (x, y, rayon).
_KEQING = [(136, 1457, 30), (197, 1457, 30), (136, 1523, 30), (136, 1653, 30), (197, 1653, 32), (803, 1458, 33), (800, 1524, 31), (803, 1653, 32)]
PRES_ENCRE = {'GCG01B-C008#3': _KEQING, 'GCG01B-C008#4': _KEQING}

# Une carte où les mots en couleur du texte (« 岩元素伤害 », dorés) sont de la couleur du fond : seul leur liseré clair
# tranchait, le cœur des lettres et des icônes n'était pas pris, et le holo y passait (Noëlle, 2026-12-27 : « sur Noëlle
# des parties de textes sont holo, ça ne doit pas »). Les lettres y sont remplies : ce que leur liseré enferme, et les
# creux de moins de `MOTS_PLEINS` px entre deux traits. `ICONES` : les icônes du texte (coûts, élément, épée), dorées
# elles aussi, en disques (x, y, rayon).
MOTS_PLEINS = {'GCG01B-C014#3': 9, 'GCG01B-C014#4': 9}
_NOELLE = [(131, 1461, 30), (195, 1461, 30), (131, 1526, 30), (131, 1653, 30), (195, 1653, 31), (943, 1460, 30), (754, 1523, 31), (754, 1651, 31)]
ICONES = {'GCG01B-C014#3': _NOELLE, 'GCG01B-C014#4': _NOELLE}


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
    if f'{cid}#{r}' in MOTS_PLEINS:
        k = MOTS_PLEINS[f'{cid}#{r}']
        plein = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) & zone
        n, lab_c, st, _ = cv2.connectedComponentsWithStats(1 - plein, 4)
        trou = (st[:, 4] < 900) & (st[:, 0] > 0) & (st[:, 1] > 0)
        trou[0] = False
        m = plein | (trou[lab_c].astype(np.uint8) & zone)
    if f'{cid}#{r}' in PRES_ENCRE:
        Lg = cv2.GaussianBlur(L, (0, 0), .7)
        noir = cv2.morphologyEx(Lg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) - Lg
        trait = ((noir > 20) & (zone > 0)).astype(np.uint8)
        n, lab_c, st, _ = cv2.connectedComponentsWithStats(trait, 8)
        ok = (np.bincount(lab_c[pres > 0], minlength=n) >= 4) & (st[:, 4] >= 12)
        ok[0] = False
        trait = ok[lab_c].astype(np.uint8)
        m = trait | (m & cv2.dilate(trait, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))))
        for x, y, rayon in PRES_ENCRE[f'{cid}#{r}']:
            cv2.circle(m, (x, y), rayon, 1, -1)
    for x, y, rayon in ICONES.get(f'{cid}#{r}', ()):
        cv2.circle(m, (x, y), rayon, 1, -1)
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
