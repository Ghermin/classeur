"""Masques de brillance des cartes Lv3 / Lv4 : où le holo se pose sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --apercu A B # écrit un aperçu (image | masque) des cartes A, B… dans tools/.cache/

Sur les vraies cartes, le pelliculage métallisé couvre le fond et les zones sombres ou moyennes de
l'illustration ; le personnage (peau, blancs, couleurs claires) reste mat, et le texte du bas l'est en partie.
Le masque suit donc le dessin : opaque = brille, transparent = mat. Sortie : img/<série>/<numéro>(<rareté>).m.webp,
en demi-taille, blanc avec la brillance dans le canal alpha (lu par mask-image).
Demande Pillow et numpy.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
GRADES = ('(3)', '(4)')


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def mask_of(path):
    im = Image.open(path).convert('RGBA')
    w, h = im.size
    small = im.resize((w // 2, h // 2), Image.LANCZOS)
    a = np.asarray(small).astype(np.float32) / 255
    rgb, alpha = a[..., :3], a[..., 3]
    mx, mn = rgb.max(-1), rgb.min(-1)
    lum = rgb @ np.array([.2126, .7152, .0722], np.float32)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    # Clair et peu saturé (peau, blancs, cheveux clairs) = mat ; sombre ou coloré = métallisé.
    matte = smooth(.55, .85, lum) * (1 - smooth(.35, .7, sat))
    m = np.clip(1 - matte, 0, 1)
    # Les grands aplats très clairs (ciel pâle, halos) brillent un peu quand même.
    m = np.maximum(m, .18)
    # Texte du bas : en grande partie mat.
    hh = m.shape[0]
    y = np.arange(hh)[:, None] / hh
    m *= 1 - .6 * smooth(.66, .72, y) * (1 - smooth(.95, .98, y))
    m *= alpha
    out = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8))
    white = Image.new('L', out.size, 255)
    return Image.merge('RGBA', (white, white, white, out)), small


def make(path):
    dst = path.with_name(path.stem + '.m.webp')
    if dst.exists() and dst.stat().st_mtime >= path.stat().st_mtime:
        return 'gardé'
    mask, _ = mask_of(path)
    mask.save(dst, 'WEBP', quality=70, method=6)
    return 'fait'


def apercu(names):
    out = ROOT / 'tools' / '.cache'
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for n in names:
        p = IMG / n.split('-')[0] / f'{n}.webp'
        mask, small = mask_of(p)
        m = mask.split()[3].convert('RGB')
        tiles += [small.convert('RGB'), m]
    W = sum(t.width for t in tiles)
    sheet = Image.new('RGB', (W, max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out / 'apercu-masques.png')
    print(out / 'apercu-masques.png')


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--apercu':
        return apercu(sys.argv[2:])
    files = [p for p in IMG.rglob('*.webp') if not p.stem.endswith('.m') and p.stem.endswith(GRADES)]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(make, files, chunksize=8))
    size = sum(p.stat().st_size for p in IMG.rglob('*.m.webp'))
    print(f"{res.count('fait')} masques faits, {res.count('gardé')} gardés, {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
