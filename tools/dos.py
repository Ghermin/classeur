"""Le dos commun des cartes, img/dos-commun.webp (688 × 960, montré seulement dans la vue en grand, sans effet ni
calque) : le scan d'une vraie carte (1200 dpi), redressé une fois pour toutes dans tools/.cache/dos/dos-scan.png.

    python tools/dos.py --scan "<scan.png>" x0 y0 x1 y1   (la zone autour de la carte dans le scan, avec de la marge)
    python tools/dos.py                                    (refait img/dos-commun.webp depuis dos-scan.png)

(Un dos par personnage, sa carte sans texte, a été essayé puis abandonné le 2026-12-06 / 07.) Demande Pillow.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZE = (688, 960)


SCAN = ROOT / 'tools' / '.cache' / 'dos' / 'dos-scan.png'  # le dos commun d'une vraie carte, redressé (voir from_scan)


def from_scan(scan, box):
    """Découpe une carte dans un scan (fond blanc) : box = (x0, y0, x1, y1), la zone autour de la carte, avec de la
    marge. La carte est trouvée (tout ce qui n'est pas le blanc du fond), redressée et mise aux proportions des cartes,
    à 3 × la taille montrée (2064 × 2880), dans SCAN ; rognée de l'ombre de son bord ; ses coins
    arrondis sont redessinés, de la couleur de son bord."""
    import cv2
    import numpy as np
    Image.MAX_IMAGE_PIXELS = None
    a = np.asarray(Image.open(scan).crop(box).convert('RGB'))
    m = ((255 - a.astype(np.int16)).max(2) > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), (w, h), ang = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if w > h:
        w, h, ang = h, w, ang - 90
    w, h = w - 90, h - 90  # 45 px de scan rognés tout autour : l'ombre du bord de la carte dans le scan
    W, H = SIZE[0] * 3, SIZE[1] * 3
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1)
    M[:, 2] += (W / 2 - cx, H / 2 - cy)
    S = np.array([[W / w, 0, W / 2 * (1 - W / w)], [0, H / h, H / 2 * (1 - H / h)], [0, 0, 1]])
    M = (S @ np.vstack([M, [0, 0, 1]]))[:2]
    out = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    r = round(W * .045)  # coins arrondis redessinés, de la couleur du bord (la vue les arrondit aussi)
    inside = np.zeros((H, W), np.uint8)
    cv2.rectangle(inside, (r, 0), (W - 1 - r, H - 1), 1, -1)
    cv2.rectangle(inside, (0, r), (W - 1, H - 1 - r), 1, -1)
    for x, y in ((r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)):
        cv2.circle(inside, (x, y), r, 1, -1, cv2.LINE_AA)
    border = np.median(out[H // 2 - 200:H // 2 + 200, 30:60].reshape(-1, 3), 0)
    out[inside == 0] = border
    SCAN.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(SCAN, optimize=True)


def generic():
    """Le dos commun img/dos-commun.webp (688 × 960), depuis SCAN."""
    Image.open(SCAN).convert('RGB').resize(SIZE, Image.LANCZOS).save(ROOT / 'img' / 'dos-commun.webp', 'WEBP', quality=88, method=6)


def main():
    generic()
    print('dos commun : img/dos-commun.webp')


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['--scan']:  # python tools/dos.py --scan <scan.png> x0 y0 x1 y1
        from_scan(sys.argv[2], tuple(int(v) for v in sys.argv[3:7]))
    main()
