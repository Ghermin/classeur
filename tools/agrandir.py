"""Images des cartes en double taille pour la grande carte de la fiche et la vue en grand : img/<série>/<numéro>(<rareté>)@2x.webp.

    python tools/agrandir.py             # celles qui manquent ou sont plus anciennes que l'image
    python tools/agrandir.py --refaire   # toutes

Les cartes dont la face avant est scannée (tools/textes.py) : en 4 × (1376 × 1920), leurs textes nets par-dessus.
Pas les R3 / R4 dont l'étape 1 est faite : leur @2x est la face refaite à partir de leurs calques (tools/personnage.py,
1376 × 1920).
Les images d'origine font 344 à 430 px de large. Deux modèles, chacun là où il est bon, raccordés en fondu :
- l'illustration : Real-ESRGAN realesrgan-x4plus-anime (fait pour les dessins anime), ×4 puis ramené à ×2 ;
- les textes (cadre du texte des R1 / R2, lignes de texte des R3 / R4 repérées par le détecteur de tools/masques.py,
  bandeau du nom, goutte des PV, étiquettes du coin en haut à droite, ligne du bas : marques, numéro, rareté) :
  4x_NMKD-Siax_200k, le plus fidèle aux petits caractères chinois des dix modèles comparés (le modèle anime et
  realesrgan-x4plus les déforment, un agrandissement classique les laisse flous).

Outil : realesrgan-ncnn-vulkan (release v0.2.5.0 de github.com/xinntao/Real-ESRGAN, ~45 Mo, carte graphique
Vulkan), dézippé dans tools/.cache/esrgan/ (hors du repo), avec le modèle Siax en ncnn (4x_NMKD-Siax_200k.param et
.bin, du dépôt upscayl/custom-models) dans tools/.cache/esrgan/models/. Les sorties (×4, en PNG, ~10 Go) vont dans
tools/.cache/esrgan-out/ et esrgan-out-texte/ : tant qu'elles y sont, refaire le raccord ne relance pas les modèles
(~1 s par image et par modèle) ; elles peuvent être effacées une fois les @2x faits. Le raccord tourne sur plusieurs
processus. Demande Pillow, numpy et onnxruntime (détecteur de texte).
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
MODELS = {  # modèle, dossier de ses sorties
    'art': ('realesrgan-x4plus-anime', ROOT / 'tools' / '.cache' / 'esrgan-out'),
    'texte': ('4x_NMKD-Siax_200k', ROOT / 'tools' / '.cache' / 'esrgan-out-texte'),
}
SCALE = 2
TEXT_TOP = .655  # repli si le cadre du texte n'est pas trouvé


BASE = ROOT / 'tools' / '.cache' / 'base'  # R3 / R4 dont l'étape 1 est faite : face refaite par tools/personnage.py


def sources():
    return sorted(p for p in IMG.glob('*/GCG*.webp') if '.' not in p.stem and not p.stem.endswith('@2x')
                  and not (BASE / f'{p.stem}.png').exists())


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


def protect(p, size):
    """Où prendre le modèle des textes (0 à 1) : bandeau du nom et goutte des PV, étiquettes du coin en haut à droite,
    ligne du bas, et le texte : tout le cadre sur les R1 / R2 (opaque) ; sur les R3 / R4, où le texte est posé sur
    l'illustration, seulement ses lignes (détecteur de texte), pour laisser l'illustration au modèle anime."""
    w, h = size
    y = (np.arange(h)[:, None] + .5) / h
    x = (np.arange(w)[None, :] + .5) / w
    top = (1 - smooth(.115, .13, y)) * np.ones((1, w))
    corner = (1 - smooth(.22, .24, y)) * smooth(.79, .81, x)
    bottom = smooth(.925, .935, y) * np.ones((1, w))
    if p.stem[-2] in '34':
        from masques import TEXT_TOP, text_lines
        lines = text_lines(Image.open(p)) > .25
        lines = lines & (np.arange(lines.shape[0])[:, None] / lines.shape[0] >= TEXT_TOP - .04)
        img = Image.fromarray((lines * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
        text = np.asarray(img.resize(size, Image.BILINEAR), np.float32) / 255
    else:
        top_t = text_top(p)
        text = smooth(top_t - .025, top_t - .005, y) * np.ones((1, w))
    return np.clip(np.maximum.reduce([top, corner, bottom, text]), 0, 1)


def upscaled(p, kind='art'):
    return MODELS[kind][1] / f'{p.stem}.png'


def finish(p):
    """Raccord de l'image agrandie par le modèle et de l'agrandissement classique, puis WebP."""
    import textes
    sharp = textes.layer_path(p.stem).exists()  # textes nets du scan de la face avant : en 4 × (les sorties des modèles)
    im = Image.open(p).convert('RGBA')
    size = (im.width * (4 if sharp else SCALE), im.height * (4 if sharp else SCALE))
    classic = im.resize(size, Image.LANCZOS)
    art = Image.open(upscaled(p)).convert('RGB').resize(size, Image.LANCZOS)
    text = Image.open(upscaled(p, 'texte')).convert('RGB').resize(size, Image.LANCZOS)
    m = protect(p, size)[..., None]
    mix = np.asarray(art, np.float32) * (1 - m) + np.asarray(text, np.float32) * m
    res = Image.fromarray(np.clip(mix + .5, 0, 255).astype(np.uint8)).convert('RGBA')
    res = textes.apply(res, p.stem)
    res.putalpha(classic.getchannel('A'))
    tmp = target(p).with_suffix('.tmp')
    res.save(tmp, 'WEBP', quality=84, method=6)
    tmp.replace(target(p))
    return p


def run_models(todo):
    """Les deux modèles sur les images dont la sortie manque ou est plus ancienne que l'image."""
    for kind, (model, cache) in MODELS.items():
        cache.mkdir(parents=True, exist_ok=True)
        run = [p for p in todo if not upscaled(p, kind).exists() or upscaled(p, kind).stat().st_mtime < p.stat().st_mtime]
        if not run:
            continue
        tmp = Path(tempfile.mkdtemp())
        try:
            for p in run:
                Image.open(p).convert('RGB').save(tmp / f'{p.stem}.png')
            print(f'{model} sur {len(run)} images…', flush=True)
            subprocess.run([str(EXE), '-i', str(tmp), '-o', str(cache), '-n', model, '-s', '4',
                            '-m', str(ESRGAN / 'models'), '-f', 'png'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def main():
    if not EXE.exists():
        sys.exit(f'Real-ESRGAN absent : dézipper realesrgan-ncnn-vulkan (release v0.2.5.0) dans {ESRGAN}')
    force = '--refaire' in sys.argv
    todo = [p for p in sources() if force or not target(p).exists() or target(p).stat().st_mtime < p.stat().st_mtime]
    if not todo:
        print('rien à faire')
        return
    run_models(todo)
    # Le détecteur de texte (onnxruntime) prend plusieurs fils par processus : moins de processus.
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) // 3)) as ex:
        for i, _ in enumerate(ex.map(finish, todo, chunksize=4), 1):
            print(f'\r{i}/{len(todo)}', end='', flush=True)
    print()
    total = sum(f.stat().st_size for f in IMG.glob('*/*@2x.webp'))
    print(f'{len(todo)} images agrandies ; @2x en tout : {total / 1e6:.0f} Mo')


if __name__ == '__main__':
    main()
