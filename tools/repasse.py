"""Étape 1, repasse : chaque R3 / R4 (la norme depuis le 2026-12-06, même base pour toutes) passée dans l'AI Photo
Editor d'ezremove.ai (GPT Image 2.6 Flare, prompt 9, 5 crédits), puis le montage (tools/sans_texte.py).

    python tools/repasse.py etat [GCG01B]          # pour chaque R3 / R4 : goutte et bandeau gardés ?, repasse, scan
    python tools/repasse.py suivantes [GCG01B]     # celles à repasser : inscrites dans le registre, lignes à lancer
    python tools/repasse.py recup <fichier.json>   # {carte: lien du résultat} (ezRepEtat()) : télécharge, montage

Registre : tools/.cache/etapes/1-sans-texte/sources/repasse.tsv. Une carte y est inscrite AVANT d'être envoyée et n'est
jamais renvoyée sans l'accord de l'utilisateur (chaque envoi coûte des crédits).
Une carte est à repasser tant qu'elle n'a pas sa repasse GPT (sources/<carte>.repasse-gpt26.png), scannée ou non ;
etat montre aussi, par source, si la goutte et le bandeau sont restés (contour plus marqué que 3 fois ce qui
l'entoure, voir sans_texte.edge_ratio).
L'envoi se fait dans la page https://ezremove.ai/ai-photo-editor/ connectée, par tools/repasse.js (coller une fois,
puis une ligne par carte : await ezRepasse({...}) puis await ezAttendre("<carte>")). Les PV et les légendes des 3
icônes du coin sont à lire sur la carte (sinon le prompt dit seulement « le nombre », « trois légendes »).
Si la modération du site refuse le prompt (« restricted content », rien n'est dépensé ; le nom 纯水精灵・洛蒂娅 l'a fait) :
relancer avec nom: null.
"""
import datetime
import json
import re
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sans_texte as st  # noqa: E402

ROOT = st.ROOT
SRC = st.OUT / 'sources'
REG = SRC / 'repasse.tsv'
SCANS = ROOT / 'tools' / '.cache' / 'scans'
REPASSES = ('repasse-gpt26', 'repasse')


def registre():
    if not REG.exists():
        return set()
    return {l.split('\t')[0] for l in REG.read_text(encoding='utf-8').splitlines()[1:] if l.strip()}


def inscrire(stem, note):
    if not REG.exists():
        REG.write_text('carte\tdate\toutil\tnote\n', encoding='utf-8')
    with REG.open('a', encoding='utf-8') as f:
        f.write(f'{stem}\t{datetime.date.today()}\tAI Photo Editor, GPT Image 2.6 Flare (Low), 5 crédits\t{note}\n')


def noms():
    """{numéro: nom chinois} lus dans js/catalog.js."""
    txt = (ROOT / 'js' / 'catalog.js').read_text(encoding='utf-8')
    return {m[0]: m[2] for m in re.findall(r'\["([A-Z0-9]+-[A-Z]\d+)","([^"]*)","([^"]*)"', txt)}


def formes_gardees(stem):
    """{source: (rapport goutte, rapport bandeau)} pour les images sans texte de la carte."""
    o = st.f32(ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp')
    H, W = o.shape[:2]
    txt, frm = st.text_masks(stem, o)
    X = np.ones((H, 1)) * np.arange(W)[None, :] / W
    drop, banner = st.shapes(frm, X)
    avoid = cv2.dilate((((txt > .3) | (frm > .5))).astype(np.uint8), st.disk(41))
    out = {}
    for k, p in st.sources(stem).items():
        g = st.grad(st.register(o, st.f32(p), avoid))
        out[k] = tuple(st.edge_ratio(g, s) if s.any() else 0. for s in (drop, banner))
    return out


def a_repasser(stem):
    return not (SRC / f'{stem}.repasse-gpt26.png').exists()


def cartes(serie):
    ps = sorted((ROOT / 'img' / serie).glob(f'{serie}-C*@2x.webp'))
    return [p.name[:-len('@2x.webp')] for p in ps if p.name.endswith(('(3)@2x.webp', '(4)@2x.webp'))]


def etat(serie):
    for stem in cartes(serie):
        if not (SRC / f'{stem}.ezremove.png').exists():
            print(f'{stem}\tpas encore passée au Text Remover')
            continue
        r = formes_gardees(stem)
        desc = ' ; '.join(f'{k} goutte {a:.1f} bandeau {b:.1f}' for k, (a, b) in r.items())
        scan = 'scan' if (SCANS / f'{stem}.png').exists() else ''
        print(f'{stem}\t{desc}\t{scan}\t{"À REPASSER" if a_repasser(stem) else ""}')


def suivantes(serie):
    reg, nm = registre(), noms()
    todo = [s for s in cartes(serie) if s not in reg and a_repasser(s)]
    for s in todo:
        inscrire(s, 'repasse, prompt 9 (tools/repasse.js) : goutte, bandeau, textes, icônes, numéro')
        args = {'carte': s, 'pv': None, 'nom': nm.get(s[:-3]), 'legendes': None}
        print(f'await ezRepasse({json.dumps(args, ensure_ascii=False)})  // pv et légendes : lire la carte')
    if not todo:
        print('aucune carte à repasser')


def recup(path):
    import scans
    for stem, url in json.loads(Path(path).read_text(encoding='utf-8')).items():
        if not url.startswith('https://'):
            print(f'{stem} : pas de résultat ({url})')
            continue
        dst = SRC / f'{stem}.repasse-gpt26.png'
        if not dst.exists():  # (le CDN refuse le client Python par défaut)
            req = urllib.request.Request(url, headers={'User-Agent': 'curl/8.0'})
            tmp = dst.with_suffix('.tmp')
            tmp.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            tmp.replace(dst)
        st.main(stem)
        if (SCANS / f'{stem}.png').exists():
            scans.complete(stem)
    print('ensuite : python tools/base.py puis python tools/dos.py')


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['etat']:
        etat(a[1] if len(a) > 1 else 'GCG01B')
    elif a[:1] == ['suivantes']:
        suivantes(a[1] if len(a) > 1 else 'GCG01B')
    elif a[:1] == ['recup'] and len(a) == 2:
        recup(a[1])
    else:
        sys.exit(__doc__)
