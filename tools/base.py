"""Dernière tâche de l'étape 1 : l'image de base, super propre, de chaque carte, qui sert à tout le reste (étapes 2 à
4, dos des cartes…).

    python tools/base.py             # celles qui manquent ou sont plus anciennes que leur source
    python tools/base.py --refaire   # toutes

Source : la carte sans texte de l'étape 1 complétée par le scan de la vraie carte quand on l'a
(tools/.cache/etapes/1-sans-texte/<carte>.scan.png, voir tools/scans.py), sinon la carte sans texte d'ezremove
(<carte>.png). Elle a perdu en netteté au retrait des textes : agrandie ×4 par Real-ESRGAN realesrgan-x4plus-anime
(le modèle des @2x, tools/agrandir.py ; comparé à realesr-animevideov3, realesrgan-x4plus et 4x_NMKD-Siax, c'est lui
qui rend les traits les plus nets), puis ramenée à 1376 × 1920 (2 × la carte sans texte), ses couleurs vues de loin calées sur celles de la
source (le modèle les déplace un peu).
Sortie : tools/.cache/base/<carte>.png, et tools/.cache/base/base.tsv (la source de chaque carte : scan ou ezremove).
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STEP1 = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
OUT = ROOT / 'tools' / '.cache' / 'base'
ESRGAN = ROOT / 'tools' / '.cache' / 'esrgan'
EXE = ESRGAN / 'realesrgan-ncnn-vulkan.exe'
MODEL = 'realesrgan-x4plus-anime'
SIZE = (1376, 1920)


def lock_colors(big, src):
    """Le modèle déplace un peu les couleurs (~1/255 en moyenne, jusqu'à 10 par endroits) : les couleurs de l'image
    agrandie, vues de loin (flou de 4 px de la source), sont ramenées à celles de la source ; le détail reste."""
    import cv2
    import numpy as np
    b = np.asarray(big).astype(np.float32)
    small = cv2.resize(b, src.size, interpolation=cv2.INTER_AREA)
    delta = cv2.GaussianBlur(np.asarray(src).astype(np.float32), (0, 0), 4) - cv2.GaussianBlur(small, (0, 0), 4)
    return np.clip(b + cv2.resize(delta, SIZE, interpolation=cv2.INTER_CUBIC) + .5, 0, 255).astype(np.uint8)


def source(stem):
    scan = STEP1 / f'{stem}.scan.png'
    return (scan, 'scan') if scan.exists() else (STEP1 / f'{stem}.png', 'ezremove')


def main():
    redo = '--refaire' in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in STEP1.glob('*-C*(*).png') if '.' not in p.stem)
    todo = [s for s in stems if redo or not (OUT / f'{s}.png').exists()
            or (OUT / f'{s}.png').stat().st_mtime < source(s)[0].stat().st_mtime]
    if todo:
        with tempfile.TemporaryDirectory() as tmp:
            tin, tout = Path(tmp) / 'in', Path(tmp) / 'out'
            tin.mkdir(), tout.mkdir()
            for i, s in enumerate(todo):
                shutil.copy(source(s)[0], tin / f'{i}.png')  # (noms simples : l'outil n'aime pas les parenthèses)
            subprocess.run([str(EXE), '-i', str(tin), '-o', str(tout), '-n', MODEL, '-s', '4', '-m', str(ESRGAN / 'models')],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for i, s in enumerate(todo):
                big = Image.open(tout / f'{i}.png').convert('RGB').resize(SIZE, Image.LANCZOS)
                Image.fromarray(lock_colors(big, Image.open(source(s)[0]).convert('RGB'))).save(OUT / f'{s}.png', optimize=True)
                print(f'{s} ({source(s)[1]})')
    (OUT / 'base.tsv').write_text('carte\tsource\n' + ''.join(f'{s}\t{source(s)[1]}\n' for s in stems), encoding='utf-8')
    print(f'{len(todo)} faites, {len(stems)} en tout ({sum(source(s)[1] == "scan" for s in stems)} complétées par un scan)')


if __name__ == '__main__':
    main()
