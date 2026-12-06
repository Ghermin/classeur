"""Dernière tâche de l'étape 1 : l'image de base, super propre, de chaque carte, qui sert à tout le reste (étapes 2 à
4, dos des cartes…), et son calque des textes à la même taille.

    python tools/base.py             # celles qui manquent ou sont plus anciennes que leur source
    python tools/base.py --refaire   # toutes

Source : la version choisie à la revue (1-sans-texte/choix/<carte>.png, tools/choix.py ; déjà à 1376 × 1920 : le
scan complet, gardé tel quel), sinon la carte sans texte de l'étape 1 complétée par le scan de la vraie carte quand on
l'a (tools/.cache/etapes/1-sans-texte/<carte>.scan.png, voir tools/scans.py), sinon la carte sans texte d'ezremove
(<carte>.png). Elle a perdu en netteté au retrait des textes : agrandie ×4 par Real-ESRGAN realesrgan-x4plus-anime
(le modèle des @2x, tools/agrandir.py ; comparé à realesr-animevideov3, realesrgan-x4plus et 4x_NMKD-Siax, c'est lui
qui rend les traits les plus nets), puis ramenée à 1376 × 1920 (2 × la carte sans texte), ses couleurs vues de loin
calées sur celles de la source (le modèle les déplace un peu).
Le calque des textes (<carte>.texte.png : les pixels de la carte, opacité = textes, icônes, goutte, bandeau, rareté)
est agrandi pareil mais avec 4x_NMKD-Siax_200k, le plus fidèle aux petits caractères chinois (comme les textes des
@2x), son opacité agrandie à part.
Sorties : tools/.cache/base/<carte>.png, <carte>.texte.png, et base.tsv (la source de chaque carte : scan ou ezremove).
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STEP1 = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
OUT = ROOT / 'tools' / '.cache' / 'base'
ESRGAN = ROOT / 'tools' / '.cache' / 'esrgan'
EXE = ESRGAN / 'realesrgan-ncnn-vulkan.exe'
ART, TEXT = 'realesrgan-x4plus-anime', '4x_NMKD-Siax_200k'
SIZE = (1376, 1920)


def lock_colors(big, src):
    """Le modèle déplace un peu les couleurs (~1/255 en moyenne, jusqu'à 10 par endroits) : les couleurs de l'image
    agrandie, vues de loin (flou de 4 px de la source), sont ramenées à celles de la source ; le détail reste."""
    b = np.asarray(big).astype(np.float32)
    small = cv2.resize(b, src.shape[1::-1], interpolation=cv2.INTER_AREA)
    delta = cv2.GaussianBlur(src.astype(np.float32), (0, 0), 4) - cv2.GaussianBlur(small, (0, 0), 4)
    return np.clip(b + cv2.resize(delta, SIZE, interpolation=cv2.INTER_CUBIC) + .5, 0, 255).astype(np.uint8)


def source(stem):
    choisie = STEP1 / 'choix' / f'{stem}.png'  # la version choisie à la revue (tools/choix.py), avant toute autre
    if choisie.exists():
        return choisie, 'choix'
    scan = STEP1 / f'{stem}.scan.png'
    return (scan, 'scan') if scan.exists() else (STEP1 / f'{stem}.png', 'ezremove')


def ready(src):
    """Une version choisie déjà à la taille de la base (scan complet) est gardée telle quelle."""
    return Image.open(src).size == SIZE


def stale(out, src):
    return not out.exists() or out.stat().st_mtime < src.stat().st_mtime


def upscale(model, images):
    """Agrandit ×4 (Real-ESRGAN, carte graphique) les images RGB données, rend les tableaux ramenés à SIZE."""
    with tempfile.TemporaryDirectory() as tmp:
        tin, tout = Path(tmp) / 'in', Path(tmp) / 'out'
        tin.mkdir(), tout.mkdir()
        for i, a in enumerate(images):
            Image.fromarray(a).save(tin / f'{i}.png')  # (noms simples : l'outil n'aime pas les parenthèses)
        subprocess.run([str(EXE), '-i', str(tin), '-o', str(tout), '-n', model, '-s', '4', '-m', str(ESRGAN / 'models')],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return [np.asarray(Image.open(tout / f'{i}.png').convert('RGB').resize(SIZE, Image.LANCZOS)) for i in range(len(images))]


def main(redo=False):
    OUT.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in STEP1.glob('*-C*(*).png') if '.' not in p.stem)
    art = [s for s in stems if redo or stale(OUT / f'{s}.png', source(s)[0])]
    for s in [s for s in art if ready(source(s)[0])]:
        shutil.copyfile(source(s)[0], OUT / f'{s}.png')
        print(f'{s} ({source(s)[1]}, gardée telle quelle)')
    grow = [s for s in art if not ready(source(s)[0])]
    if grow:
        srcs = [np.asarray(Image.open(source(s)[0]).convert('RGB')) for s in grow]
        for s, src, big in zip(grow, srcs, upscale(ART, srcs)):
            Image.fromarray(lock_colors(big, src)).save(OUT / f'{s}.png', optimize=True)
            print(f'{s} ({source(s)[1]})')
    text = [s for s in stems if redo or stale(OUT / f'{s}.texte.png', STEP1 / f'{s}.texte.png')]
    if text:
        layers = [np.asarray(Image.open(STEP1 / f'{s}.texte.png').convert('RGBA')) for s in text]
        for s, lay, big in zip(text, layers, upscale(TEXT, [np.ascontiguousarray(l[..., :3]) for l in layers])):
            alpha = cv2.resize(lay[..., 3], SIZE, interpolation=cv2.INTER_CUBIC)
            Image.fromarray(np.dstack([lock_colors(big, lay[..., :3]), alpha])).save(OUT / f'{s}.texte.png', optimize=True)
        print(f'{len(text)} calques des textes')
    (OUT / 'base.tsv').write_text('carte\tsource\n' + ''.join(f'{s}\t{source(s)[1]}\n' for s in stems), encoding='utf-8')
    kinds = [source(s)[1] for s in stems]
    print(f'image de base : {len(art)} faites, {len(stems)} en tout (' +
          ', '.join(f'{k} : {kinds.count(k)}' for k in ('choix', 'scan', 'ezremove') if k in kinds) + ')')
    return art


if __name__ == '__main__':
    main('--refaire' in sys.argv)
