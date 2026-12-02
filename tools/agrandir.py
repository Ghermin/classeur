"""Images des cartes en double taille pour la grande carte de la fiche et la vue en grand : img/<série>/<numéro>(<rareté>)@2x.webp.

    python tools/agrandir.py             # celles qui manquent ou sont plus anciennes que l'image
    python tools/agrandir.py --refaire   # toutes

Les images d'origine ne font que 344 px de large. L'illustration est agrandie ×4 par Real-ESRGAN (modèle
realesrgan-x4plus-anime, fait pour les dessins anime) puis ramenée à ×2 : traits nets, sans flou. Ce modèle
déforme les petits caractères chinois (comme les autres modèles essayés : realesrgan-x4plus, realesr-animevideov3) :
le cadre du texte (repéré carte par carte) et les petites étiquettes du coin en haut à droite gardent un
agrandissement classique (Lanczos) un peu renforcé (masque flou), raccordé en fondu : traits plus nets, caractères
exacts.

Outil : realesrgan-ncnn-vulkan (release v0.2.5.0 de github.com/xinntao/Real-ESRGAN, ~45 Mo, carte graphique
Vulkan), dézippé dans tools/.cache/esrgan/ (hors du repo). Ses sorties (×4, en PNG) sont gardées dans
tools/.cache/esrgan-out/ : refaire le raccord ou la compression ne relance pas le modèle. Le raccord tourne sur
plusieurs processus. Demande Pillow et numpy.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
ESRGAN = ROOT / 'tools' / '.cache' / 'esrgan'
EXE = ESRGAN / 'realesrgan-ncnn-vulkan.exe'
MODEL = 'realesrgan-x4plus-anime'
CACHE = ROOT / 'tools' / '.cache' / 'esrgan-out'
SCALE = 2
TEXT_TOP = .655  # repli si le cadre du texte n'est pas trouvé


def sources():
    return sorted(p for p in IMG.glob('*/GCG*.webp') if '.' not in p.stem and not p.stem.endswith('@2x'))


def target(p):
    return p.with_name(f'{p.stem}@2x.webp')


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def text_top(p):
    """Haut du cadre du texte (fraction de la hauteur). Personnages : toujours au même endroit. Cartes action et
    accessoires : il dépend de la longueur du texte ; on cherche la première ligne dense en traits fins sombres sur
    fond clair (les caractères), en partant du milieu de la carte. En cas de doute, plus haut plutôt que plus bas."""
    if '-C' in p.stem:
        return TEXT_TOP
    g = Image.open(p).convert('L')
    a = np.asarray(g, np.float32) / 255
    b = np.asarray(g.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255
    h, w = a.shape
    e = (((b - a) > .15) & (b > .55))[:, int(w * .06):int(w * .9)].mean(1)
    e = np.convolve(e, np.ones(9) / 9, 'same')
    for y in range(int(h * .55), int(h * .8)):
        if e[y] > .07:
            return max(.55, y / h - .02)
    return .6


def protect(size, top):
    """Où garder l'agrandissement classique : le cadre du texte et les étiquettes du coin en haut à droite."""
    w, h = size
    y = (np.arange(h)[:, None] + .5) / h
    x = (np.arange(w)[None, :] + .5) / w
    text = smooth(top - .025, top - .005, y) * np.ones((1, w))
    corner = (1 - smooth(.15, .17, y)) * smooth(.77, .79, x)
    return np.maximum(text, corner)


def upscaled(p):
    return CACHE / f'{p.stem}.png'


def finish(p):
    """Raccord de l'image agrandie par le modèle et de l'agrandissement classique, puis WebP."""
    im = Image.open(p).convert('RGBA')
    size = (im.width * SCALE, im.height * SCALE)
    classic = im.resize(size, Image.LANCZOS)
    ai = Image.open(upscaled(p)).convert('RGB').resize(size, Image.LANCZOS)
    m = protect(size, text_top(p))[..., None]
    sharp = classic.convert('RGB').filter(ImageFilter.UnsharpMask(1.2, 120, 2))
    mix = np.asarray(ai, np.float32) * (1 - m) + np.asarray(sharp, np.float32) * m
    res = Image.fromarray(np.clip(mix + .5, 0, 255).astype(np.uint8)).convert('RGBA')
    res.putalpha(classic.getchannel('A'))
    tmp = target(p).with_suffix('.tmp')
    res.save(tmp, 'WEBP', quality=84, method=6)
    tmp.replace(target(p))
    return p


def main():
    if not EXE.exists():
        sys.exit(f'Real-ESRGAN absent : dézipper realesrgan-ncnn-vulkan (release v0.2.5.0) dans {ESRGAN}')
    force = '--refaire' in sys.argv
    todo = [p for p in sources() if force or not target(p).exists() or target(p).stat().st_mtime < p.stat().st_mtime]
    if not todo:
        print('rien à faire')
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    run = [p for p in todo if not upscaled(p).exists() or upscaled(p).stat().st_mtime < p.stat().st_mtime]
    if run:
        tmp = Path(tempfile.mkdtemp())
        try:
            for p in run:
                Image.open(p).convert('RGB').save(tmp / f'{p.stem}.png')
            print(f'Real-ESRGAN sur {len(run)} images…', flush=True)
            subprocess.run([str(EXE), '-i', str(tmp), '-o', str(CACHE), '-n', MODEL, '-s', '4',
                            '-m', str(ESRGAN / 'models'), '-f', 'png'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as ex:
        for i, _ in enumerate(ex.map(finish, todo, chunksize=4), 1):
            print(f'\r{i}/{len(todo)}', end='', flush=True)
    print()
    total = sum(f.stat().st_size for f in IMG.glob('*/*@2x.webp'))
    print(f'{len(todo)} images agrandies ; @2x en tout : {total / 1e6:.0f} Mo')


if __name__ == '__main__':
    main()
