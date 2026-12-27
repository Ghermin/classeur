"""Les trous du fond de Noëlle R3 et R4, bouchés (demandé le 2026-12-27 : « sur Noëlle il y a des points noirs dans la
texture de fond, il doit pas y avoir de trous, vérifie R3 et R4 »).

La gravure du fond s'arrêtait sur les petits ronds de lumière de l'illustration (rangés avec les cristaux) et, sur la
R4, sur des grains isolés du relevé du scan : autant de points noirs dans le nid d'abeilles. Ici, chaque trou rond ou
isolé reçoit la maille qui l'entoure : le motif est périodique, on y recopie donc la gravure (et son foil) prise une
maille plus loin, là où elle est entière. Ne sont pas touchés : les vrais cristaux (grands, ou en éclats allongés), le
personnage et son bord, le texte, le nom, les icônes, les points de vie, et le bas de la carte (un autre motif).

Part des maîtres du cache (tools/.cache/masques/GCG01B-C014(<r>).holo.gravure.png et .holo.gravure-foil.png) ; ceux de
la R3 d'avant sont gardés au premier passage en .avant-trous.*.png. Écrit gravure et gravure-foil (img/, leur copie
réduite, les maîtres). À relancer après tools/noelle_hexagones.py (R4) ou tools/amazing_r3.py (R3) :

    python tools/noelle_trous.py [--apercu dossier] [3] [4]
"""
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
BAS = 1590     # plus bas, un autre motif : rien n'est bouché
GRAND = 4500   # un trou plus grand n'est pas un point : un cristal, une fenêtre
D = am.ROOT / 'tools' / '.cache' / 'masques'


def lit(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), 0)


def trous(g, r):
    """Les trous à boucher (masque) et là où la gravure est entière (source possible)."""
    perso, cri = lit(D / f'{am.CARTE}({r}).holo.silhouette.png') > 127, lit(D / f'{am.CARTE}({r}).holo.cristaux.png') > 127
    prot = np.zeros((H, W), np.uint8)
    for n in ('texte', 'nom', 'icones', 'pv'):
        prot |= (cv2.resize(lit(D / f'{am.CARTE}({r}).{n}.png'), (W, H), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
    prot = cv2.dilate(prot, np.ones((13, 13), np.uint8)) > 0
    env = cv2.morphologyEx((g > .08).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    vide = ((env == 0) & ~perso).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(vide, 8)
    pres = cv2.dilate(perso.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    garde = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 12 or a >= GRAND or y + h > BAS:
            continue
        m = cc[y:y + h, x:x + w] == i
        if (m & prot[y:y + h, x:x + w]).sum() > .05 * a or (m & pres[y:y + h, x:x + w]).any():
            continue
        if (m & cri[y:y + h, x:x + w]).sum() > .3 * a:
            # rangé avec les cristaux : seulement un rond de lumière, pas un éclat allongé ni une arête
            if a < .55 * w * h or max(w, h) > 1.8 * min(w, h):
                continue
        garde[i] = True
    t = garde[cc].astype(np.uint8)
    entiere = (cv2.erode(env, np.ones((5, 5), np.uint8)) > 0) & ~perso & ~prot & (cv2.dilate(t, np.ones((9, 9), np.uint8)) == 0)
    return cv2.dilate(t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))), entiere, int(garde.sum())


def bouche(g, fo, t, entiere, va, vb):
    """La gravure et le foil d'une maille plus loin, dans les trous."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    reste = t > 0
    gn, fn = g.copy(), fo.copy()
    pas = [(i, j) for k in (1, 2, 3) for i in range(-k, k + 1) for j in range(-k, k + 1) if max(abs(i), abs(j)) == k]
    for i, j in pas:
        if not reste.any():
            break
        dx, dy = i * va[0] + j * vb[0], i * va[1] + j * vb[1]
        mx, my = xx + np.float32(dx), yy + np.float32(dy)
        ok = cv2.remap(entiere.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderValue=0) > .99
        # (un trou entier d'un coup : pas de raccord au milieu d'un point)
        n, cc = cv2.connectedComponents(reste.astype(np.uint8), connectivity=8)
        bon = np.ones(n, bool)
        bon[np.unique(cc[reste & ~ok])] = False
        bon[0] = False
        pose = bon[cc]
        if pose.any():
            gn[pose] = cv2.remap(g, mx, my, cv2.INTER_CUBIC)[pose]
            fn[pose] = cv2.remap(fo, mx, my, cv2.INTER_NEAREST)[pose]
            reste &= ~pose
    return np.clip(gn, 0, 1), fn, int(cv2.connectedComponents(reste.astype(np.uint8))[0] - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raretes', nargs='*', type=int, default=[3, 4])
    ap.add_argument('--apercu', help="un dossier où écrire l'avant / après, sans rien publier")
    args = ap.parse_args()
    for r in args.raretes:
        am.RARETE = r
        for n in ('gravure', 'gravure-foil'):
            if r == 3 and not (D / f'{am.CARTE}(3).avant-trous.{n}.png').exists():
                shutil.copyfile(D / f'{am.CARTE}(3).holo.{n}.png', D / f'{am.CARTE}(3).avant-trous.{n}.png')
        g = lit(D / f'{am.CARTE}({r}).holo.gravure.png').astype(np.float32) / 255
        fo = lit(D / f'{am.CARTE}({r}).holo.gravure-foil.png').astype(np.float32) / 255
        ok = cv2.erode((cv2.GaussianBlur(g, (0, 0), 5) > .05).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
        va, vb = r3._maille(g, ok)
        t, entiere, nb = trous(g, r)
        gn, fn, restants = bouche(g, fo, t, entiere, va, vb)
        print(f'R{r} : maille ({va[0]:.2f}, {va[1]:.2f}) et ({vb[0]:.2f}, {vb[1]:.2f}), {nb} trous, {restants} pas bouché(s)')
        if args.apercu:
            v = np.hstack([g, gn, fo, fn])[:1650]
            cv2.imencode('.png', cv2.resize((v * 255).astype(np.uint8), None, fx=.42, fy=.42, interpolation=cv2.INTER_AREA))[1].tofile(str(Path(args.apercu) / f'noelle-trous-r{r}.png'))
            ys, xs = np.nonzero(t)
            if len(xs):
                i = len(xs) // 2
                x0, y0 = int(np.clip(xs[i] - 260, 0, W - 520)), int(np.clip(ys[i] - 200, 0, H - 400))
                cv2.imencode('.png', (np.hstack([a[y0:y0 + 400, x0:x0 + 520] for a in (g, gn, fn)]) * 255).astype(np.uint8))[1].tofile(str(Path(args.apercu) / f'noelle-trous-r{r}-detail.png'))
            continue
        am.sauve(gn, 'gravure')
        am.sauve(fn, 'gravure-foil')


if __name__ == '__main__':
    main()
