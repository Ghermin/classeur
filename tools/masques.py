"""Masques de brillance des cartes : où chaque effet se pose sur la vraie carte.

    python tools/masques.py              # tous les masques, à partir des images de img/
    python tools/masques.py --refaire    # les refait tous, même ceux qui sont à jour
    python tools/masques.py --detourer   # refait aussi les détourages des personnages (tools/.cache/personnages/)
    python tools/masques.py --doux       # en douceur (on joue à côté) : priorité basse, 1 processus, 4 cœurs
    python tools/masques.py --apercu A B # écrit un aperçu (image puis masque) des cartes A, B… dans tools/.cache/
                                         # (A = numéro et rareté, ex. GCG01B-C003(4))

Calé sur des photos de vraies cartes. À lancer après tools/images.py puis tools/agrandir.py.
Le personnage est détouré par un modèle de segmentation anime (isnetis.onnx, projet skytnt/anime-seg sur Hugging Face,
~170 Mo, lu par onnxruntime), à mettre dans tools/.cache/modele/ ; il tourne sur plusieurs processus, chaque carte
passe aussi en miroir (moyenne des deux), et les détourages sont gardés dans tools/.cache/personnages/ (refaits
seulement si l'image change). R3 / R4 (le texte y est posé sur l'illustration) : détourage sur la carte @2x dont les
textes sont bouchés (printed, puis un simple remplissage d'OpenCV, sans IA : l'image bouchée ne sert qu'à la détection,
elle n'est jamais montrée), union d'isnetis et de BiRefNet (qui prend mieux ce qui est au premier plan : arc, lanterne,
livre) : le personnage est repris en entier, derrière le texte aussi (tools/.cache/personnages/textes-bouches/).
- .m.webp (toutes les raretés) : où se pose le holo, toujours hors du personnage (R2 sans calques : et hors de presque
  tout le texte). R3 / R4 : pour le moment comme les R1 (leurs effets propres et leurs calques sont en pause : tag git
  calques-en-pause) ; celles dont le masque a été édité (tools/detourage.py, tools/personnage.py, tools/.cache/
  masques/<carte>.perso.png) prennent ce masque, à la taille des @2x (688 × 960).
  Les autres R3 prennent le personnage commun aux R1, R2 et R3 (tools/calques_r1.py, commun : personnages/commun/).
- R3 et R4 dont les calques sont faits (tools/calques_r3.py, calques_r4.py : fond, perso, texte, pv, nom, icones) :
  comme les R1, le holo sur le fond là où rien n'est posé dessus.
- R1 et R2 dont les calques sont faits (tools/calques_r1.py, tools/calques_r2.py : fond, perso, texte, contour, pv,
  nom, icones) : R1, le holo va sur le fond, là où rien n'est posé dessus ; R2, le grain aussi, plus le liseré visible
  (pas sous les calques), et .c.webp : le liseré visible seul (calques_r2.EXTRAS), pour son reflet ; chaque calque
  publié aussi dans img/<série>/calques/<carte>(<rareté>).<calque>.webp pour la vue « Masques » de la page, et la
  liste des cartes qui les ont dans js/calques.js.
- img/cadre-2.webp : le trait doré du cadre des R2 et les étoiles des coins (relevé sur la moyenne des contours de
  toutes les R2), sans la goutte des PV ni le bandeau du nom qui passent dessus ; seulement pour les R2 sans calques.
Le détecteur de texte (text_lines) sert à tools/agrandir.py.
Masques blancs avec l'effet dans le canal alpha (lu par mask-image). Demande Pillow, numpy et onnxruntime.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
GRADES = ('(1)', '(2)', '(3)', '(4)')
MODEL = ROOT / 'tools' / '.cache' / 'modele' / 'isnetis.onnx'
PERSONS = ROOT / 'tools' / '.cache' / 'personnages'
PERSONS_34 = PERSONS / 'textes-bouches'  # R3 / R4 : détourés sur la carte aux textes bouchés (seg_34)
MASQUES = ROOT / 'tools' / '.cache' / 'masques'  # calques des R1, masques édités (tools/calques_r1.py, tools/personnage.py)
COMMUN = ROOT / 'tools' / '.cache' / 'personnages' / 'commun'  # le personnage commun aux R1, R2, R3 (calques_r1.commun)
CARD = (688, 960)
FRAME = IMG / 'cadre-2.webp'
TEXT_TOP = .655  # haut du cadre du texte (fraction de la hauteur)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def alpha_png(m):
    white = Image.new('L', (m.shape[1], m.shape[0]), 255)
    a = Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8))
    return Image.merge('RGBA', (white, white, white, a))


def grade_of(path):
    return path.stem[-2]


TEXT_MODEL = ROOT / 'tools' / '.cache' / 'texte' / 'ch_PP-OCRv4_det_infer.onnx'
_txt = None


def text_lines(im):
    """Probabilité « ligne de texte » de chaque pixel (détecteur PP-OCRv4, carte agrandie ~×3 : le texte est petit)."""
    global _txt
    if _txt is None:
        if not TEXT_MODEL.exists():
            sys.exit(f'Détecteur de texte absent : télécharger ch_PP-OCRv4_det_infer.onnx (huggingface.co/SWHL/RapidOCR, PP-OCRv4) dans {TEXT_MODEL}')
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        _txt = ort.InferenceSession(str(TEXT_MODEL), so, providers=['CPUExecutionProvider'])
    x = np.asarray(im.convert('RGB').resize((1024, 1440), Image.BICUBIC), np.float32)[..., ::-1] / 255
    x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    prob = _txt.run(None, {'x': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    return np.asarray(Image.fromarray((prob * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR), np.float32) / 255


def person_file(path):
    return (PERSONS_34 if grade_of(path) in '34' else PERSONS) / f'{path.stem}.png'


def seg_source(path):
    """(image à détourer, fichier du détourage) : la carte elle-même ; R3 / R4 : sa version @2x si elle existe."""
    if grade_of(path) in '34':
        big = path.with_name(f'{path.stem}@2x.webp')
        return (big if big.exists() else path), person_file(path)
    return path, person_file(path)


def printed(im):
    """R3 / R4 : ce qui est imprimé par-dessus l'illustration (0 / 1, à la taille de im) : les lignes de texte
    (détecteur ; aussi les légendes des icônes et le nom), la goutte des PV et le bandeau du nom (gabarit). Élargi de
    2 px ; dans la ligne du bas (marques, numéro, rareté : sous BAS), les caractères en blocs pleins, élargis de 6 px.
    Pas toute la bande du bas (jusqu'au 2026-12-07) : bouchée d'un bord à l'autre, le modèle y perdait les jambes."""
    import cv2
    w, h = im.size
    lines = text_lines(im) > .25
    shapes = cv2.resize(common_shapes(), (w, h)) > .3
    out = cv2.dilate((lines | shapes).astype(np.uint8), np.ones((5, 5), np.uint8))
    y = int(h * BAS)
    bas = cv2.morphologyEx(lines[y:].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 25), np.uint8))
    out[y:] |= cv2.dilate(bas, np.ones((13, 13), np.uint8))
    return out


BAS = .935  # où commence la ligne du bas des R3 / R4, en part de la hauteur


def keep_from_above(m, y):
    """Sous la ligne y, seulement ce qui prolonge le personnage d'au-dessus (les jambes), pas les restes des marques
    bouchées pris pour un objet."""
    import cv2
    n, lab = cv2.connectedComponents((m > .5).astype(np.uint8))
    haut = np.unique(lab[max(0, y - 3):y])
    garde = np.isin(lab[y:], haut[haut > 0])
    garde = cv2.dilate(garde.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    m = m.copy()
    m[y:] *= garde
    return m


def seg_34(src, dst):
    """Détourage d'une R3 / R4 : sur la carte aux textes bouchés (remplissage d'OpenCV, pour la détection seulement),
    union d'isnetis et de BiRefNet."""
    import cv2
    import personnage
    im = Image.open(src).convert('RGB')
    filled = Image.fromarray(cv2.inpaint(np.asarray(im), printed(im), 5, cv2.INPAINT_TELEA))
    m = np.maximum(personnage.isnetis(filled), personnage.birefnet(filled))
    m = keep_from_above(m, int(m.shape[0] * BAS))
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(dst)


_sess = None


def _seg_init(threads):
    global _sess
    import personnage
    personnage.THREADS = threads
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _sess = ort.InferenceSession(str(MODEL), so, providers=['CPUExecutionProvider'])


def _seg_one(p):
    s = 1024
    src, dst = seg_source(p)
    if grade_of(p) in '34':
        seg_34(src, dst)
        return p
    im = Image.open(src).convert('RGB')
    w0, h0 = im.size
    h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
    ph, pw = (s - h) // 2, (s - w) // 2
    inp = np.zeros((s, s, 3), np.float32)
    inp[ph:ph + h, pw:pw + w] = np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255
    run = lambda x: _sess.run(None, {'img': np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    m = (run(inp) + run(inp[:, ::-1])[:, ::-1]) / 2  # l'image et son miroir : moins de trous et de bavures
    m = m[ph:ph + h, pw:pw + w]
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).resize((w0, h0), Image.BICUBIC).save(dst)
    return p


def segment(paths):
    """Détoure le personnage de chaque carte (modèle anime-seg), gardé en PNG dans tools/.cache/personnages/."""
    if not paths:
        return
    if not MODEL.exists():
        sys.exit(f'Modèle de détourage absent : télécharger isnetis.onnx (huggingface.co/skytnt/anime-seg) dans {MODEL}')
    import os
    PERSONS.mkdir(parents=True, exist_ok=True)
    cpus = os.cpu_count() or 4
    # R3 / R4 : BiRefNet prend plusieurs Go par processus : 2 à la fois au plus (à 4, la mémoire manque)
    for group, most in (([p for p in paths if grade_of(p) not in '34'], 4), ([p for p in paths if grade_of(p) in '34'], 2)):
        if not group:
            continue
        workers = 1 if DOUX else max(1, min(most, cpus // 4, len(group)))
        threads = 4 if DOUX else max(1, cpus // workers)
        with ProcessPoolExecutor(workers, initializer=_seg_init, initargs=(threads,)) as ex:
            for i, _ in enumerate(ex.map(_seg_one, group), 1):
                print(f'\rdétourage {i}/{len(group)}', end='', flush=True)
        print()


def needs_segment(p):
    src, f = seg_source(p)
    return not f.exists() or f.stat().st_mtime < src.stat().st_mtime


def person(path, size):
    m = np.asarray(Image.open(person_file(path)).resize(size, Image.BILINEAR), np.float32) / 255
    return smooth(.25, .6, m)


def frame(files):
    """Trait doré du cadre des R2 et étoiles des coins : le même sur toutes les R2 (seule sa couleur change, selon
    l'élément). Moyenne des contours de toutes les R2, ramenées à la même taille : le trait ressort net, le reste
    (illustrations, textes) se dilue. On ne garde que le trait (à 29,5 px du bord sur 688) et les coins."""
    W, H = 688, 960
    acc = np.zeros((H, W), np.float32)
    ps = [p for p in files if grade_of(p) == '2']
    for p in ps:
        im = Image.open(p).convert('RGB').resize((W, H), Image.BICUBIC)
        a = np.asarray(im, np.float32) / 255
        acc += np.abs(a - np.asarray(im.filter(ImageFilter.GaussianBlur(3)), np.float32) / 255).sum(-1)
    acc /= max(1, len(ps))
    yy, xx = np.arange(H)[:, None], np.arange(W)[None, :]
    dx = np.minimum(xx, W - 1 - xx).astype(np.float32)
    dy = np.minimum(yy, H - 1 - yy).astype(np.float32)
    line = 29.5
    band = ((np.abs(dx - line) < 6) & (dy >= line - 6)) | ((np.abs(dy - line) < 6) & (dx >= line - 6))
    region = (band | ((dx < 48) & (dy < 48))).astype(np.float32)
    m = np.clip((acc / np.percentile(acc[region > 0], 99.3) - .45) / .3, 0, 1) * region
    m *= 1 - common_shapes()  # la goutte des PV passe sur le trait du cadre : pas d'effet sur elle
    img = Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(.6))
    alpha_png(np.asarray(img, np.float32) / 255).save(FRAME, 'WEBP', quality=80, method=6)


FORMES = MASQUES / 'gabarit-formes.png'  # goutte des PV et bandeau du nom (relevés sur 227 R3, 2026-12-05)


def common_shapes():
    """Goutte des PV et bandeau du nom, là où ils sont sur au moins 30 % des cartes (gabarit FORMES), élargis de 3 px,
    adoucis (688 × 960, 0 à 1)."""
    if not FORMES.exists():
        return np.zeros(CARD[::-1], np.float32)
    acc = np.asarray(Image.open(FORMES).convert('L').resize(CARD, Image.BILINEAR), np.float32) / 255
    img = Image.fromarray(((acc > .5) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(1))
    return np.asarray(img, np.float32) / 255


def layered(path):
    """Le module des calques de la carte (tools/calques_r1.py à calques_r4.py) s'ils sont faits, sinon None."""
    g = grade_of(path)
    if g not in '1234':
        return None
    import importlib
    mod = importlib.import_module(f'calques_r{g}')
    return mod if mod.has_layers(path.stem[:-3]) else None


def step1_files(path):
    """Les calques (R1, R2) ou le masque du personnage édité (R3, R4), s'ils existent."""
    mod = layered(path)
    if mod:
        return [mod.out_path(path.stem[:-3], k) for k in mod.CALQUES]
    f = MASQUES / f'{path.stem}.perso.png'
    if f.exists():
        return [f]
    # R3 : le personnage commun aux R1, R2 et R3 (calques_r1.commun, gardé dans son repère), s'il est fait
    c = COMMUN / f'{path.stem[:-3]}.png'
    return [c] if grade_of(path) == '3' and c.exists() else []


def masks(path):
    """Masque d'une carte, {sorte: image}, et l'image réduite (pour l'aperçu). Le reflet ou le grain couvre toute la
    carte, sauf le personnage (et, en R2, presque tout le texte) ; R3 / R4 comme R1 pour le moment."""
    grade = grade_of(path)
    im = Image.open(path).convert('RGBA')
    step1 = step1_files(path)
    if step1:  # étape 1 faite : son masque, à la taille des @2x
        load = lambda f: np.asarray(Image.open(f).convert('L').resize(CARD, Image.BILINEAR), np.float32) / 255
        alpha = np.asarray(im.resize(CARD, Image.BILINEAR), np.float32)[..., 3] / 255
        mod = layered(path)
        if mod:
            ls = mod.load(path.stem[:-3])
            out = {'m': alpha_png(mod.holo(ls) * alpha)}
            out.update({k: alpha_png(fn(ls) * alpha) for k, fn in getattr(mod, 'EXTRAS', {}).items()})
            out.update({k: alpha_png(v) for k, v in ls.items()})
            return out, im.resize(CARD, Image.LANCZOS)
        m = (1 - load(step1[0])) * alpha
        return {'m': alpha_png(m)}, im.resize(CARD, Image.LANCZOS)
    w, h = im.size
    small = im.resize((w // 2, h // 2), Image.LANCZOS)
    alpha = np.asarray(small, np.float32)[..., 3] / 255
    hh, ww = alpha.shape
    y = np.arange(hh)[:, None] / hh
    per = person(path, (ww, hh))
    text = 1 - .6 * smooth(.66, .72, y) * (1 - smooth(.95, .98, y))
    m = alpha_png((1 - per) * (text if grade == '2' else 1) * alpha).filter(ImageFilter.GaussianBlur(.8))
    return {'m': m}, small


PAS_ALPHA = 4  # alpha arrondi au pas de 4 (64 niveaux) : au plus 2/255 d'écart, invisible sur un effet, ~30 % plus léger
METHODE = 5    # effort de compression WebP : 6 prenait ~15 fois plus de temps pour ~4 % de moins (alpha sans perte)


def save_mask(img, f):
    a = np.asarray(img.convert('RGBA')).copy()
    a[..., 3] = np.clip(np.round(a[..., 3] / PAS_ALPHA) * PAS_ALPHA, 0, 255)
    Image.fromarray(a).save(f, 'WEBP', quality=70, method=METHODE)


def make(job):
    path, force = job
    if not force and up_to_date(path):
        return 'gardé'
    import os
    for kind, img in masks(path)[0].items():
        # Écrit à côté puis mis en place : un calcul interrompu ne laisse pas de fichier vide.
        out = outputs(path)[kind]
        out.parent.mkdir(exist_ok=True)
        tmp = out.with_name(out.name + '.tmp')
        save_mask(img, tmp)
        os.replace(tmp, out)
    return 'fait'


def outputs(path):
    out = {'m': path.with_name(f'{path.stem}.m.webp')}
    mod = layered(path)
    if mod:
        out.update({k: path.with_name(f'{path.stem}.{k}.webp') for k in getattr(mod, 'EXTRAS', {})})
        out.update({k: path.parent / 'calques' / f'{path.stem}.{k}.webp' for k in mod.CALQUES})
    return out


def write_list():
    """js/calques.js : les cartes dont les calques sont publiés (vue « Masques »)."""
    import json
    import calques_r1
    import calques_r2
    import calques_r34
    keys = sorted(f"{p.name.split('(')[0]}#{g}" for g in '1234' for p in IMG.glob(f'*/calques/*({g}).fond.webp'))
    head = ('// Généré par tools/masques.py : les cartes (« numéro#rareté ») dont les calques sont publiés dans',
            '// img/<série>/calques/<numéro>(<rareté>).<calque>.webp (tools/calques_r1.py à calques_r4.py), et les calques',
            '// dans l' + "'" + 'ordre, du fond au-dessus (R2 : le personnage et la goutte passent par-dessus le liseré).',
            "'use strict';", '',
            f'const CALQUES = new Set({json.dumps(keys)});',
            f'const CALQUES_NOMS = {json.dumps(list(calques_r1.CALQUES))};',
            f'const CALQUES_NOMS_R2 = {json.dumps(list(calques_r2.CALQUES))};',
            f'const CALQUES_NOMS_R34 = {json.dumps(list(calques_r34.CALQUES))};', '')
    (ROOT / 'js' / 'calques.js').write_text(chr(10).join(head), encoding='utf-8')


def up_to_date(path):
    if needs_segment(path):
        return False
    t = max(f.stat().st_mtime for f in (path, person_file(path), *step1_files(path)) if f.exists())
    return all(o.exists() and o.stat().st_mtime >= t for o in outputs(path).values())


def sources():
    return [p for p in IMG.rglob('*.webp') if p.stem.endswith(GRADES)]


def apercu(names):
    out = ROOT / 'tools' / '.cache'
    tiles = []
    for n in names:
        p = IMG / ('GCG' if n.startswith('GCG-') else n.split('-')[0]) / f'{n}.webp'
        if needs_segment(p):
            segment([p])
        ms, small = masks(p)
        base = small.convert('RGB')
        dim = base.point(lambda v: v // 3)
        tiles.append(base)
        for m in ms.values():
            m = m.split()[3].resize(base.size, Image.BILINEAR)
            tiles.append(Image.composite(Image.new('RGB', base.size, 'white'), dim, m))
    sheet = Image.new('RGB', (sum(t.width for t in tiles), max(t.height for t in tiles)), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 0))
        x += t.width
    sheet.save(out / 'apercu-masques.png')
    print(out / 'apercu-masques.png')


DOUX = '--doux' in sys.argv


def gentle():
    """--doux : ce processus et ceux qu'il lance en priorité basse (Windows), pour ne pas gêner un jeu à côté."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE  # sans ça, la poignée -1 est tronquée en 32 bits et l'appel échoue
        k.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x40):  # IDLE_PRIORITY_CLASS
            print('priorité basse refusée :', ctypes.get_last_error())
    else:
        import os
        os.nice(19)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--apercu':
        return apercu(sys.argv[2:])
    if DOUX:
        gentle()
    force = '--refaire' in sys.argv
    files = sources()
    segment([p for p in files if needs_segment(p) or '--detourer' in sys.argv])
    if force or not FRAME.exists():
        frame(files)
    with ProcessPoolExecutor(2 if DOUX else None) as ex:
        res = list(ex.map(make, [(p, force) for p in files], chunksize=8))
    write_list()
    size = sum(p.stat().st_size for p in IMG.rglob('*.m.webp'))
    print(f"{res.count('fait')} cartes faites, {res.count('gardé')} gardées, masques : {size / 1e6:.1f} Mo")


if __name__ == '__main__':
    main()
