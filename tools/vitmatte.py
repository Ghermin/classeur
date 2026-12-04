"""ViTMatte (hustvl/vitmatte-small-composition-1k, Apache 2.0, poids .safetensors dans tools/.cache/vitmatte/, sans
code tiers : l'architecture est celle de transformers) : un détourage précis à partir d'une carte trois zones (sûr
dedans, sûr dehors, à décider). Tourne avec torch, dans l'environnement tools/.cache/venv-dml (le reste du projet
tourne avec onnxruntime ; l'export ONNX de ce modèle ne redonne pas ses résultats).

    tools/.cache/venv-dml/Scripts/python tools/vitmatte.py image.png zones.png sortie.png
    tools/.cache/venv-dml/Scripts/python tools/vitmatte.py --service
zones : 0 dehors, 128 à décider, 255 dedans ; sortie : opacité 0 à 255. --service (servait au pinceau qui suivait
les contours de tools/detourage.py, retiré) : le modèle reste chargé ; une ligne « image zones sortie » (séparés par des
tabulations) par demande sur l'entrée, « ok » ou « erreur … » en réponse.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

MODELE = Path(__file__).resolve().parent / '.cache' / 'vitmatte'
_m = None


def matte(rgb, tri):
    """rgb : H × W × 3 (0 à 255), tri : H × W (0, 128, 255) ; renvoie l'opacité (0 à 1)."""
    global _m
    if _m is None:
        from transformers import VitMatteForImageMatting
        _m = VitMatteForImageMatting.from_pretrained(MODELE, local_files_only=True).eval()
    h, w = tri.shape
    x = np.concatenate([(rgb.astype(np.float32) / 255 - .5) / .5, tri[..., None].astype(np.float32) / 255], -1)
    ph, pw = -h % 32, -w % 32
    x = np.pad(x, ((0, ph), (0, pw), (0, 0)), mode='reflect')
    with torch.no_grad():
        a = _m(pixel_values=torch.from_numpy(x.transpose(2, 0, 1)[None].copy())).alphas[0, 0].numpy()
    return a[:h, :w]


def one(src, zones, out):
    rgb = np.asarray(Image.open(src).convert('RGB'))
    tri = np.asarray(Image.open(zones).convert('L'))
    a = matte(rgb, tri)
    Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(out)


if __name__ == '__main__':
    if sys.argv[1:] == ['--service']:
        torch.set_num_threads(4)
        for line in sys.stdin:
            try:
                one(*line.rstrip('\r\n').split('\t'))
                print('ok', flush=True)
            except Exception as e:  # noqa: BLE001
                print(f'erreur {type(e).__name__}: {e}'.replace('\n', ' '), flush=True)
    else:
        one(*sys.argv[1:4])
