"""Masques du holo en demi-taille, pour les téléphones (demandé le 2026-12-11 : alléger le chargement sur téléphone).

    python tools/holo_petits.py [--refaire] [--procs N]

Chaque masque de img/<série>/holo/ (1376 × 1920) a sa copie réduite de moitié, 688 × 960 (la taille de la photo de
la carte en grand), dans img/<série>/holo/petit/, sous le même nom : c'est elle que la page prend sur téléphone
(`holoUrl` dans js/app.js). Une carte R3 / R4 passe ainsi d'environ 1,5 Mo de masques à 0,55 Mo, et quatre fois
moins de mémoire une fois décodés ; la gravure fine y est un peu moins nette (mesuré sur un Pixel 8a : 78 % du
contraste fin du fond de Keqing R4, la gravure la plus serrée ; 97 % ailleurs). La fluidité n'en dépend pas.

Les masques déjà en 688 × 960 (phases `rayons` et `vague-phase`, sans perte : un lissage y mêlerait 0,99 et 0,01) sont
recopiés tels quels. Les masques en transparence sont en blanc, sans perte, alpha au pas de 4 comme les grands ; les
masques en gris ou en couleurs (gravure, gravure-foil, contour-couleur) en WebP avec perte, qualité 86.

Sans option : seulement ceux qui manquent ou dont le grand a changé depuis, et les petits dont le grand n'existe plus
sont retirés. Les outils qui écrivent un masque (amazing.py, amazing_faces.py, dorures.py, texte_encre.py) appellent
`petit()` aussitôt : ce script ne sert qu'à tout refaire, ou à rattraper.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOSSIER = 'petit'
LARGE = 688  # largeur des petits masques : celle de la photo de la carte en grand (@2x)


def chemin(p):
    """Où va le petit du masque p (img/<série>/holo/<nom>.webp)."""
    p = Path(p)
    return p.parent / DOSSIER / p.name


def petit(p, force=True):
    """Écrit le petit du masque p ; rend son chemin (None si rien n'a été fait)."""
    import numpy as np
    from PIL import Image
    p = Path(p)
    q = chemin(p)
    if not force and q.exists() and q.stat().st_mtime >= p.stat().st_mtime:
        return None
    q.parent.mkdir(exist_ok=True)
    # à côté puis mis en place : un passage interrompu ne laisse pas de fichier à moitié écrit
    tmp = q.with_name(f'{q.name}.{os.getpid()}.tmp')
    with Image.open(p) as im:
        im.load()
        if im.width <= LARGE:
            shutil.copyfile(p, tmp)
        else:
            t = (LARGE, round(im.height * LARGE / im.width))
            if im.mode == 'RGBA':
                a = np.asarray(im.getchannel('A').resize(t, Image.LANCZOS))
                a = ((a.astype(np.int32) + 2) // 4 * 4).clip(0, 255).astype(np.uint8)
                Image.fromarray(np.dstack([np.full_like(a, 255)] * 3 + [a]), 'RGBA').save(tmp, 'WEBP', lossless=True, quality=100, method=5)
            else:
                im.convert('RGB').resize(t, Image.LANCZOS).save(tmp, 'WEBP', quality=86, method=6)
    os.replace(tmp, q)
    return q


def _un(job):
    p, force = job
    try:
        return p, petit(p, force), None
    except Exception as e:  # une image illisible n'arrête pas les autres
        return p, None, repr(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--refaire', action='store_true', help='tout refaire, même ce qui est à jour')
    ap.add_argument('--procs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    grands = sorted(p for p in (ROOT / 'img').glob('*/holo/*.webp'))
    # les petits dont le grand n'existe plus
    retires = 0
    for q in (ROOT / 'img').glob(f'*/holo/{DOSSIER}/*'):
        if not (q.parent.parent / q.name).exists():
            q.unlink()
            retires += 1
    from concurrent.futures import ProcessPoolExecutor
    faits, erreurs = 0, []
    with ProcessPoolExecutor(a.procs) as ex:
        for i, (p, q, err) in enumerate(ex.map(_un, [(p, a.refaire) for p in grands], chunksize=8), 1):
            if err:
                erreurs.append((p, err))
            elif q:
                faits += 1
            if i % 300 == 0:
                print(f'{i} / {len(grands)}', flush=True)
    g = sum(p.stat().st_size for p in grands)
    pt = sum(chemin(p).stat().st_size for p in grands if chemin(p).exists())
    print(f'{len(grands)} masques, {faits} petits écrits, {retires} retirés ; {g / 1048576:.0f} Mo en grand, {pt / 1048576:.0f} Mo en petit')
    for p, err in erreurs:
        print('ERREUR', p.relative_to(ROOT), err)
    return 1 if erreurs else 0


if __name__ == '__main__':
    sys.exit(main())
