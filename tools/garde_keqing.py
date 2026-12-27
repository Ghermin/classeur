"""La garde de l'épée de Keqing R4, retouchée à la main sur l'image agrandie (2026-12-27 : « c'est la garde de l'épée
qui est étrange », puis « Retouche-la maintenant »).

L'image d'origine (344 × 480) n'a là qu'une tache beige granuleuse d'une trentaine de pixels ; Real-ESRGAN
(`tools/agrandir.py`) en a fait une forme lisse, d'allure de main. Aucune image plus grande n'existe en ligne (les
boutiques servent le même fichier) et le scan de la face n'est que sur l'autre PC. La même épée est sur l'illustration
de la R3 : sa garde est une pièce beige rosé, gravée de nervures qui coulent et d'une volute. Ici : la silhouette et
les couleurs de l'image sont gardées, les plis qui faisaient des doigts sont effacés, et des nervures, une volute et
un liseré sont redessinés dans ce style. C'est une interprétation, pas la vraie gravure : à refaire d'après le scan.

    python tools/garde_keqing.py              # retouche img/GCG01B/GCG01B-C008(4)@2x.webp
    python tools/garde_keqing.py --apercu D   # écrit seulement D/garde-avant-apres.png et D/tiret-avant-apres.png

L'outil efface aussi le petit trait sombre sous l'épée (`sans_tiret`, plus bas).

À relancer si `agrandir.py` regénère l'image (l'outil repart de l'image telle qu'elle est : il garde une copie de
l'image d'avant la retouche dans `tools/.cache/retouches/` et repart d'elle si elle existe).
"""
import sys
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent.parent
IMAGE = RACINE / 'img' / 'GCG01B' / 'GCG01B-C008(4)@2x.webp'
AVANT = RACINE / 'tools' / '.cache' / 'retouches' / 'GCG01B-C008(4)@2x.avant-garde.webp'
X0, Y0, X1, Y1 = 424, 266, 504, 324   # la zone de travail, en pixels de l'image agrandie
K = 8                                  # suréchantillonnage du dessin


def lit(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def garde(im):
    """Le masque de la pièce beige (0 à 1), dans la zone de travail."""
    z = im[Y0:Y1, X0:X1]
    lab = cv2.cvtColor(z, cv2.COLOR_BGR2LAB).astype(np.int32)
    m = ((lab[..., 0] > 138) & (lab[..., 0] < 215) & (lab[..., 1] > 131) & (lab[..., 1] < 147)
         & (lab[..., 2] > 121) & (lab[..., 2] < 140)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    graine = lab_[294 - Y0, 470 - X0]
    return (lab_ == graine).astype(np.uint8)


def courbe(pts, n=60):
    """Une courbe lisse (Catmull-Rom) par les points donnés."""
    p = np.float32([pts[0]] + list(pts) + [pts[-1]])
    out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(.5 * ((2 * p[i]) + (-p[i - 1] + p[i + 1]) * t + (2 * p[i - 1] - 5 * p[i] + 4 * p[i + 1] - p[i + 2]) * t2
                             + (-p[i - 1] + 3 * p[i] - 3 * p[i + 1] + p[i + 2]) * t3))
    out.append(p[-2])
    return np.float32(out)


def trace(calque, pts, large):
    q = np.round((courbe(pts) - (X0, Y0)) * K * 16).astype(np.int32)
    cv2.polylines(calque, [q], False, 255, max(1, round(large * K)), cv2.LINE_AA, 4)


# Le dessin, en pixels de l'image agrandie : un liseré qui suit le bord de la pièce (relevé sur sa silhouette) et, au
# centre, une volute en S aux deux bouts enroulés, comme les nuages gravés de la garde de la R3. (Essayé puis retiré :
# trois nervures qui coulaient d'un bout à l'autre ; parallèles, elles faisaient des doigts.)
LISERE = 2.7      # distance du liseré au bord, en px
VOLUTE = [(458.6, 291.4), (456.6, 289.6), (457.2, 287.0), (460.2, 286.0), (463.0, 287.6), (464.6, 290.6), (466.8, 294.0),
          (470.6, 296.6), (475.2, 296.8), (478.0, 294.6), (477.6, 291.8), (475.0, 290.8), (473.4, 292.4)]
BOUCLE = [(436.8, 293.4), (434.4, 292.2), (433.8, 290.0), (435.2, 288.6), (436.8, 289.6)]
# le mauve des traits : mesuré sur la garde de la R3 (traits Lab 136, 148, 122 sur un fond 179, 143, 127) et reporté
# sur le fond de la R4 (170, 140, 125) ; c'est aussi la couleur des plis que l'agrandissement y avait mis
TRAIT = cv2.cvtColor(np.uint8([[[126, 145, 120]]]), cv2.COLOR_LAB2BGR)[0, 0].astype(np.float32)


def retouche(im):
    m = garde(im)
    z = im[Y0:Y1, X0:X1].astype(np.float32)
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # 1. les plis qui faisaient des doigts : remplacés par la couleur moyenne de la pièce autour d'eux
    d = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32)
    lisse = cv2.GaussianBlur(z * d[..., None], (0, 0), 4.0) / (cv2.GaussianBlur(d, (0, 0), 4.0)[..., None] + 1e-3)
    # (partout dans la pièce, sauf sous le pli du bas, qui est son épaisseur et garde son trait)
    e = np.clip((300.0 + (xx + X0 - 457) * .25 - (yy + Y0)) / 2.0, 0, 1)
    e = (e * cv2.GaussianBlur(cv2.erode(m, np.ones((4, 4), np.uint8)).astype(np.float32), (0, 0), .7))[..., None]
    base = z * (1 - e) + lisse * e
    # 2. le liseré : la ligne à LISERE px du bord, dans la pièce (suréchantillonnée)
    mg = cv2.resize(m, (w * K, h * K), interpolation=cv2.INTER_LINEAR)
    mg = (cv2.GaussianBlur(mg.astype(np.float32), (0, 0), K * 1.6) > .5).astype(np.uint8)   # (bord lissé : un liseré sans à-coups)
    dist = cv2.distanceTransform(mg, cv2.DIST_L2, 5) / K
    lis = np.clip(1 - (np.abs(dist - LISERE) - .28) / .4, 0, 1)
    # (pas sur le bout enroulé de gauche, ni sous le pli du bas, qui a déjà son trait)
    Y, X = np.mgrid[0:h * K, 0:w * K].astype(np.float32) / K
    lis = lis * (X + X0 > 441.5) * (Y + Y0 < 302.5 + (X + X0 - 457) * .25)
    traits = (lis * 255).astype(np.uint8)
    trace(traits, VOLUTE, .9)
    trace(traits, BOUCLE, .8)
    t = cv2.resize(traits, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    t = (t * cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .6))[..., None]
    out = base * (1 - .92 * t) + TRAIT * (.92 * t)
    res = im.copy()
    res[Y0:Y1, X0:X1] = np.clip(out, 0, 255).astype(np.uint8)
    return res


# Le petit trait sombre sous l'épée (2026-12-27, « petit trou étrange ici on dirait ») : un tiret gris de 6 px, dans
# l'image d'origine elle-même, sur le pan clair à gauche de la pointe de l'éclair ; il fait un trou dans le tissu.
# Effacé : ses pixels sombres, un peu élargis, sont rebouchés d'après ce qui les entoure (un dégradé lavande uni).
TIRET = (192, 541, 211, 558)          # la zone où il est, en pixels de l'image agrandie


def sans_tiret(im):
    x0, y0, x1, y1 = TIRET
    z = im[y0:y1, x0:x1]
    lum = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fond = cv2.medianBlur(cv2.cvtColor(z, cv2.COLOR_BGR2GRAY), 9).astype(np.float32)
    m = (fond - lum > 14).astype(np.uint8)                       # (plus sombre que le tissu autour)
    # (seulement ce qui tient tout entier dans la zone : pas le trait de contour de la lame, qui passe dans son coin)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        x, y, w, h = st[i, :4]
        if x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]:
            m[lab == i] = 0
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=2) * 255
    plein = np.zeros(im.shape[:2], np.uint8)
    plein[y0:y1, x0:x1] = m
    return cv2.inpaint(im, plein, 4, cv2.INPAINT_TELEA), int((m > 0).sum())


def main():
    apercu = sys.argv[sys.argv.index('--apercu') + 1] if '--apercu' in sys.argv else None
    src = lit(AVANT) if AVANT.exists() else lit(IMAGE)
    res = retouche(src)
    res, n_tiret = sans_tiret(res)
    if apercu:
        a, b = (cv2.resize(x[Y0 - 14:Y1 + 10, X0 - 14:X1 + 30], None, fx=10, fy=10, interpolation=cv2.INTER_CUBIC) for x in (src, res))
        p, q = (cv2.resize(x[200:400, 360:580], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC) for x in (src, res))
        cv2.imencode('.png', np.hstack([a, b]))[1].tofile(str(Path(apercu) / 'garde-avant-apres.png'))
        cv2.imencode('.png', np.hstack([p, q]))[1].tofile(str(Path(apercu) / 'garde-ensemble.png'))
        x0, y0, x1, y1 = TIRET
        a, b = (cv2.resize(x[y0 - 20:y1 + 20, x0 - 30:x1 + 30], None, fx=10, fy=10, interpolation=cv2.INTER_CUBIC) for x in (src, res))
        cv2.imencode('.png', np.hstack([a, b]))[1].tofile(str(Path(apercu) / 'tiret-avant-apres.png'))
        print('tiret :', n_tiret, 'px rebouchés')
        return
    if not AVANT.exists():
        AVANT.parent.mkdir(parents=True, exist_ok=True)
        AVANT.write_bytes(IMAGE.read_bytes())
    cv2.imencode('.webp', res, [cv2.IMWRITE_WEBP_QUALITY, 95])[1].tofile(str(IMAGE))
    print('garde retouchée, tiret effacé (%d px) :' % n_tiret, IMAGE.name)


if __name__ == '__main__':
    main()
