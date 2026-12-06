"""Étape 1 du nouveau process R3 / R4 : la carte agrandie (@2x) sans ses textes, et ses textes à part.

    python tools/sans_texte.py "GCG01B-C014(4)"            # images d'ezremove.ai rangées dans sources/ (voir plus bas)
    python tools/sans_texte.py "GCG01B-C014(4)" <image>    # une autre image sans texte, seule

L'image sans texte vient d'ezremove.ai (en ligne, à crédits), la carte @2x qu'on lui donne, rangée dans
tools/.cache/etapes/1-sans-texte/sources/ :
- <stem>.repasse-gpt26.png : la norme, pour toutes les R3 / R4 : l'AI Photo Editor (GPT Image 2.6 Flare, prompt 9,
  voir tools/repasse.js et tools/repasse.py), qui retire en un passage textes, icônes, goutte des PV et bandeau du nom ;
- <stem>.ezremove.png : Text Remover (modèle V2), le premier passage de toutes les cartes. Il retire toujours les
  textes et les icônes, mais garde souvent la goutte et le bandeau ; repli là où GPT a laissé ou mal redessiné ;
- <stem>.repasse.png : les repasses des premiers essais (Nano Banana), pour quelques cartes.
Montage : chaque morceau pris sur la première image (dans cet ordre : GPT, Nano Banana, Text Remover) qui l'a
effacé : les textes du bas et les icônes du coin (traits encore marqués à plus de 0,5 fois ceux de la carte : restés ;
pas Nano Banana), la goutte et le bandeau (contour plus marqué que 3 fois ce qui l'entoure : restés) ; choix imposés
après revue dans CHOIX, choix notés dans 1-sans-texte/montage.tsv. Les outils redessinent toute l'image : bouche, contours et
couleurs bougent un peu partout. On ne garde d'eux que ce qui était sous les textes :
1. son image est recalée sur la carte (SIFT, transformation affine, hors des textes) ;
2. ses couleurs sont raccordées à celles de la carte (écart lissé, mesuré hors des textes, prolongé dessous) ;
3. elle n'est posée que dans la zone des textes (fondu de 2,5 px) : le cadre du texte en bas (lignes réunies en un
   bloc, ligne du bas et rareté comprises), les icônes du coin en haut à droite, l'intérieur du bandeau (le nom). Le sceau
   (filigrane) est gardé : l'effacer emportait le nœud de la chaussure. Partout ailleurs, les pixels de la carte, inchangés.
La goutte des PV et le bandeau du nom sont toujours retirés de l'image propre (ils vont avec les textes) : là où
l'outil les a effacés, son image ; là où il les a gardés, même pâlis (contour encore visible), rebouchés par LaMa (lama_fp32.onnx du
dépôt Carve/LaMa-ONNX, dans tools/.cache/lama/), à la taille de la carte, sur une fenêtre de 512 px. Sur les cartes
scannées (tools/scans.py), le scan de la vraie carte remplace ensuite toujours la goutte et le bandeau.

Masques de départ (dans tools/.cache/calques/, faits par l'ancien pipeline, tag git calques-en-pause) :
<stem>.textes.png (textes et icônes au pixel près) et <stem>.formes.png (goutte des PV et bandeau du nom) ;
une R3 prend ceux de sa R4, recalés.

Sorties dans tools/.cache/etapes/1-sans-texte/ :
- <stem>.png        la carte sans texte (688 × 960) ;
- <stem>.texte.png  les textes à remettre (RGBA : pixels de la carte, opacité = textes, icônes, goutte des PV,
                    bandeau et nom, rareté ; pas le sceau, resté sur la carte) ;
- <stem>.zone.png   où l'image générée a été posée ;
- <stem>.planche.jpg  carte, carte sans texte, zone, recomposition.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CALQUES = ROOT / 'tools' / '.cache' / 'calques'
OUT = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'


def f32(path, mode='RGB'):
    return np.asarray(Image.open(path).convert(mode), np.float32) / 255


def disk(w, h=None):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, h or w))


def register(o, e, avoid):
    """L'image générée e recalée sur la carte o (affine, points SIFT hors de la zone avoid)."""
    gray = lambda a: (cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) * 255).astype(np.uint8)
    sift = cv2.SIFT_create(8000)
    ko, do = sift.detectAndCompute(gray(o), (1 - avoid) * 255)
    ea = cv2.resize(avoid, (e.shape[1], e.shape[0]), interpolation=cv2.INTER_NEAREST)
    ke, de = sift.detectAndCompute(gray(e), (1 - ea) * 255)
    good = [a for a, b in cv2.BFMatcher().knnMatch(de, do, k=2) if a.distance < .75 * b.distance]
    src = np.float32([ke[a.queryIdx].pt for a in good])
    dst = np.float32([ko[a.trainIdx].pt for a in good])
    A, inl = cv2.estimateAffine2D(src, dst, ransacReprojThreshold=1.5, maxIters=20000, confidence=.999)
    res = np.linalg.norm(src @ A[:, :2].T + A[:, 2] - dst, axis=1)[inl[:, 0] > 0]
    print(f'recalage : {int(inl.sum())} points, écart médian {np.median(res):.2f} px')
    H, W = o.shape[:2]
    return cv2.warpAffine(e, A, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


_lama = None


def _lama_run(rgb, mask):
    """LaMa sur une fenêtre de 512 × 512 px autour du masque (> .5), l'image complétée (pixels hors fenêtre inchangés)."""
    global _lama
    if _lama is None:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        _lama = ort.InferenceSession(str(ROOT / 'tools' / '.cache' / 'lama' / 'lama_fp32.onnx'), so, providers=['CPUExecutionProvider'])
    ph, pw = max(0, 512 - rgb.shape[0]), max(0, 512 - rgb.shape[1])
    if ph or pw:  # image plus petite que la fenêtre : prolongée en miroir
        r = _lama_run(np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode='reflect'), np.pad(mask, ((0, ph), (0, pw))))
        return r[:rgb.shape[0], :rgb.shape[1]]
    H, W = mask.shape
    ys, xs = np.nonzero(mask > .5)
    if ys.max() - ys.min() >= 512 or xs.max() - xs.min() >= 512:
        sys.exit('zone à reboucher plus grande que 512 px')
    y0 = int(np.clip((ys.min() + ys.max()) // 2 - 256, 0, H - 512))
    x0 = int(np.clip((xs.min() + xs.max()) // 2 - 256, 0, W - 512))
    win = (slice(y0, y0 + 512), slice(x0, x0 + 512))
    m = (mask[win] > .5).astype(np.float32)
    im = rgb[win] * (1 - m[..., None])  # LaMa ne doit rien voir de ce qu'il rebouche
    r = _lama.run(None, {'image': np.ascontiguousarray(im.transpose(2, 0, 1)[None], np.float32),
                         'mask': m[None, None]})[0][0].transpose(1, 2, 0)
    out = rgb.copy()
    out[win] = np.clip(r / 255 if r.max() > 2 else r, 0, 1)
    return out


def near_diff(o, e, skip, r=2):
    """Écart de e à o, au pixel de o le plus proche à r px près, hors de skip : un trait présent dans les deux (recalés
    à ~1 px) ne compte pas, un trait qui n'est que dans l'un compte (dont le fantôme d'une forme de skip)."""
    oo = np.pad(np.where(skip[..., None] > 0, 9, o), ((r, r), (r, r), (0, 0)), mode='edge')
    H, W = o.shape[:2]
    best = np.full((H, W), np.inf, np.float32)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            best = np.minimum(best, np.abs(oo[dy:dy + H, dx:dx + W] - e).max(-1))
    return cv2.GaussianBlur(best, (0, 0), 1)


def lama(rgb, mask):
    """Rebouche le masque par LaMa ; ne change l'image que dans le masque. À demi-taille : à pleine taille, LaMa invente
    des taches et redessine le contour des formes au bord des trous."""
    H, W = mask.shape
    sm = lambda a: cv2.resize(a, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    half = cv2.resize(_lama_run(sm(rgb), (sm(mask) > .01).astype(np.float32)), (W, H), interpolation=cv2.INTER_CUBIC)
    return rgb * (1 - mask[..., None]) + np.clip(half, 0, 1) * mask[..., None]


def match_colors(o, e, valid):
    """Couleurs de e ramenées à celles de o : l'écart, lissé, mesuré là où valid, prolongé ailleurs."""
    def nconv(x, w, s):
        return cv2.GaussianBlur(x * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s)[..., None], 1e-4)
    d = nconv(o - e, valid, 25)
    for s in (60, 150):
        d = np.where(cv2.GaussianBlur(valid, (0, 0), 25)[..., None] > .05, d, nconv(o - e, valid, s))
    return np.clip(e + d, 0, 1)


def text_masks(stem, o):
    """(textes, formes) de la carte. Une R3 prend ceux de sa R4 s'il y en a une (plus précis : relevés sur la R1 et
    la R3), recalés sur elle : mêmes textes, au même endroit à quelques pixels près (décalage mesuré sur les textes)."""
    own = lambda s, k: f32(CALQUES / f'{s}.{k}.png', 'L')
    r4 = stem[:-3] + '(4)'
    if not stem.endswith('(3)') or not (CALQUES / f'{r4}.textes.png').exists():
        return own(stem, 'textes'), own(stem, 'formes')
    txt, frm = own(r4, 'textes'), own(r4, 'formes')
    o4 = f32(ROOT / 'img' / r4.split('-')[0] / f'{r4}@2x.webp')
    if o4.shape != o.shape:  # (quelques R4 sont plus grandes que leur R3 : ramenées à sa taille)
        size = o.shape[1::-1]
        txt, frm, o4 = (cv2.resize(a, size, interpolation=cv2.INTER_AREA) for a in (txt, frm, o4))
    g = lambda a: cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    w = cv2.GaussianBlur(cv2.dilate((txt > .3).astype(np.uint8), disk(5)).astype(np.float32), (0, 0), 2)
    (dx, dy), _ = cv2.phaseCorrelate(g(o4) * w, g(o) * w)
    print(f'textes de la R4, décalés de ({dx:+.1f}, {dy:+.1f}) px')
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    shift = lambda a: cv2.warpAffine(a, M, a.shape[::-1], flags=cv2.INTER_LINEAR)
    return shift(txt), shift(frm)


def shapes(frm, X):
    """La goutte des PV et le bandeau du nom (masques), séparés (la goutte est à gauche)."""
    f = (frm > .5).astype(np.uint8)
    return f * (X < .2), f * (X >= .2)


def grad(a):
    return np.hypot(*(cv2.Sobel(cv2.GaussianBlur(a.mean(-1), (0, 0), 1), cv2.CV_32F, *k) for k in ((1, 0), (0, 1))))


def edge_ratio(g, shape):
    """Contour de la forme dans l'image (gradient g) par rapport à ce qui l'entoure : ~1 ou moins si elle est effacée,
    bien plus (5 à 90) si elle est restée ; entre 1 et 3, souvent un fantôme pâli ou un trait qui la traverse."""
    ring = (cv2.dilate(shape, disk(4)) - cv2.erode(shape, disk(4))) > 0
    around = (cv2.dilate(shape, disk(30)) - cv2.dilate(shape, disk(12))) > 0
    return g[ring].mean() / max(g[around].mean(), 1e-6)


KEPT = 3  # au-delà, la forme est restée dans l'image générée (mesuré sur les 36 R3 / R4 du booster 1)
# Choix imposés, après revue (sinon la première repasse qui a effacé la forme) : {carte: {forme: source}}
CHOIX = {
    'GCG01B-C011(4)': {'goutte': 'ezremove'},  # sous la goutte, GPT dessine une main nue : le gant blanc du Text Remover
    # (Mona R4 : sous la goutte, GPT ajoute une étoile scintillante)
    # dans le coin des icônes, GPT abîme ce qui passe derrière : la fleur (Chongyun), le pompon de la lance (Xiangling),
    # l'oiseau (Jean), la feuille d'or (Ningguang)
    # et sous les textes du bas il tache (genou de Xiangling, jambes de Collei, pièce d'or de Chongyun...) : sur les
    # R3 le scan corrige, sur ces R4 sans scan le Text Remover est plus propre
    'GCG01B-C002(4)': {'icônes': 'ezremove', 'textes': 'ezremove'},
    'GCG01B-C004(4)': {'textes': 'ezremove'},
    'GCG01B-C005(4)': {'goutte': 'ezremove', 'textes': 'ezremove'},
    'GCG01B-C007(4)': {'icônes': 'ezremove', 'textes': 'ezremove'},
    'GCG01B-C012(4)': {'icônes': 'ezremove'},
    'GCG01B-C013(4)': {'icônes': 'ezremove', 'textes': 'ezremove'},
    'GCG01B-C015(4)': {'textes': 'ezremove'},
}


TEXT_LEFT = .5  # restes de texte : contour des traits dans l'image / dans la carte (0,01 à 0,33 quand ils sont effacés)


def text_left(g, go, strokes):
    """Contour des traits du texte dans l'image (gradient g) rapporté à celui de la carte (go) : ~0,1 s'ils sont
    effacés, ~1 s'ils sont restés."""
    on = cv2.dilate(strokes, disk(1)) > 0
    around = (cv2.dilate(strokes, disk(30)) > 0) & ~(cv2.dilate(strokes, disk(6)) > 0)
    r = lambda a: a[on].mean() / max(a[around].mean(), 1e-6)
    return r(g) / max(r(go), 1e-6)


def sources(stem):
    """Les images sans texte de la carte rangées dans sources/, dans l'ordre de préférence : la repasse GPT Image 2.6
    Flare (tools/repasse.js, la norme : toutes les R3 / R4 y passent), la repasse Nano Banana des premiers essais, le
    Text Remover (ezremove_lot.js)."""
    return {k: p for k in ('repasse-gpt26', 'repasse', 'ezremove') if (p := OUT / 'sources' / f'{stem}.{k}.png').exists()}


def main(stem, generated=None):
    """generated : une image sans texte ; à défaut, celles de sources/ (le montage, voir sources)."""
    card = ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp'
    o = f32(card)
    H, W = o.shape[:2]
    txt, frm = text_masks(stem, o)
    Y = np.arange(H)[:, None] / H * np.ones((1, W))
    X = np.ones((H, 1)) * np.arange(W)[None, :] / W
    t = (txt > .3).astype(np.uint8)
    f = (frm > .5).astype(np.uint8)
    drop, banner = shapes(frm, X)

    avoid = cv2.dilate(((t > 0) | (f > 0)).astype(np.uint8), disk(41))
    srcs = {'image': Path(generated)} if generated else sources(stem)
    if not srcs:
        sys.exit(f'aucune image sans texte pour {stem}')
    base_valid = (1 - cv2.dilate(avoid, disk(9))) * (Y <= .64)

    def prepare(path):
        e = register(o, f32(path), avoid)
        valid = (base_valid * (np.abs(cv2.GaussianBlur(o, (0, 0), 2) - cv2.GaussianBlur(e, (0, 0), 2)).max(-1) < .08)).astype(np.float32)
        return match_colors(o, e, valid)

    imgs = {k: prepare(p) for k, p in srcs.items()}
    grads = {k: grad(a) for k, a in imgs.items()}
    go = grad(o)
    # Le montage : chaque morceau vient de la première image (dans l'ordre de sources) qui l'a effacé. Les textes du bas
    # et les icônes du coin : la repasse GPT (la norme), le Text Remover si elle en a laissé ; la goutte et le bandeau,
    # posés par-dessus sur la forme élargie : la première image où la forme est effacée ; si aucune, LaMa (plus bas).
    main_src = next(iter(imgs))
    e = imgs[main_src]
    used, ratios = {}, {}
    for region, label in (((Y > .64), 'textes'), (((X > .82) & (Y < .3)), 'icônes')):
        strokes = (t * region).astype(np.uint8)
        if not strokes.any():
            continue
        left = {k: text_left(g, go, strokes) for k, g in grads.items() if k != 'repasse'}  # (NB : pas pour les textes)
        forced = CHOIX.get(stem, {}).get(label) if not generated else None
        used[label] = forced if forced in imgs else next((k for k in left if left[k] < TEXT_LEFT), min(left, key=left.get))
        print(label, ' '.join(f'{k} {r:.2f}' for k, r in left.items()), '->', used[label])
        if used[label] != main_src:
            m = cv2.GaussianBlur(cv2.dilate(strokes, disk(45)).astype(np.float32), (0, 0), 6)[..., None]
            e = e * (1 - m) + imgs[used[label]] * m
    for shape, grow, label in ((drop, 26, 'goutte'), (banner, 17, 'bandeau')):
        if not shape.any():
            continue
        ratios[label] = {k: edge_ratio(g, shape) for k, g in grads.items()}
        forced = CHOIX.get(stem, {}).get(label) if not generated else None
        used[label] = forced if forced in imgs else next((k for k in imgs if ratios[label][k] < KEPT), main_src)
        print(label, ' '.join(f'{k} {r:.1f}' for k, r in ratios[label].items()), '->', used[label])
        if used[label] != main_src:
            m = cv2.GaussianBlur(cv2.dilate(shape, disk(grow + 6)).astype(np.float32), (0, 0), 3)[..., None]
            e = e * (1 - m) + imgs[used[label]] * m
    if not generated:
        cols = ('textes', 'icônes', 'goutte', 'bandeau')
        log = OUT / 'montage.tsv'
        old = log.read_text(encoding='utf-8').splitlines() if log.exists() else []
        rows = {l.split('\t', 1)[0]: l for l in old[1:]} if old[:1] == ['carte\t' + '\t'.join(cols)] else {}
        rows[stem] = '\t'.join([stem] + [used.get(c, '') for c in cols])
        log.write_text('carte\t' + '\t'.join(cols) + '\n' + ''.join(f'{v}\n' for k, v in sorted(rows.items())), encoding='utf-8')

    # Où poser l'image générée : sous les textes seulement.
    block = cv2.dilate(cv2.morphologyEx(t * (Y > .64).astype(np.uint8), cv2.MORPH_CLOSE, disk(45, 29)), disk(9))
    corner = cv2.dilate(t * ((X > .82) & (Y < .3)).astype(np.uint8), disk(9))
    inner = cv2.erode(banner.astype(np.uint8), disk(15))
    name = inner  # tout l'intérieur du bandeau (translucide) : le liseré clair des lettres déborde de leur masque
    # La goutte des PV et le bandeau : toujours retirés (leur liseré clair déborde de la forme relevée). Là où l'outil
    # les a gardés, même pâlis (l'outil en laisse parfois le fantôme : la goutte en aplat, le contour du bandeau), LaMa
    # les rebouche : leur contour se voit encore dans l'image générée (plus marqué que ce qui l'entoure).
    # (Pas pour une forme prise sur une repasse qui l'a effacée : ce qui la traverse - l'aile de l'aigle de Diluc -
    # passerait pour son contour.)
    ge = grad(e)
    kept = []
    for shape in (drop, banner):
        if not shape.any():
            continue
        grown = cv2.dilate(shape, disk(26 if shape is drop else 17))
        name = np.maximum(name, grown)
        label = 'goutte' if shape is drop else 'bandeau'
        if used[label].startswith('repasse') and ratios[label][used[label]] < KEPT:
            continue
        if edge_ratio(ge, shape) > .75:
            print('goutte des PV' if shape is drop else 'bandeau du nom', "encore là dans l'image générée : rebouché par LaMa")
            # Le trou : la forme, et autour (jusqu'à 25 px : le liseré clair, son fantôme qui déborde un peu)
            # seulement là où l'image générée diffère encore de la carte : une mèche qui touche le bandeau reste.
            nd = near_diff(o, e, cv2.dilate(shape, disk(3)))
            far = cv2.dilate((nd > .04).astype(np.uint8), disk(8))  # (+ son halo)
            base = cv2.dilate(shape, disk(26 if shape is drop else 6))  # (le liseré argenté de la goutte et son halo débordent de sa forme)
            hole = base | (cv2.dilate(shape, disk(25)) & far)
            # Mais pas les traits de la carte que l'image générée reproduit, à l'écart de la forme (la mèche).
            lines = (nd < .04) & (go > .15) & (cv2.dilate(shape, disk(26 if shape is drop else 8)) == 0)
            hole = hole & (1 - cv2.dilate(lines.astype(np.uint8), disk(2)))
            kept.append(cv2.dilate(cv2.morphologyEx(hole, cv2.MORPH_OPEN, disk(3)), disk(2)).astype(np.float32))
            name = np.maximum(name, kept[-1].astype(np.uint8))
    zone = np.clip(block + corner + name, 0, 1).astype(np.float32)
    soft = cv2.GaussianBlur(zone, (0, 0), 2.5)[..., None]
    clean = o * (1 - soft) + e * soft
    for k in kept:  # l'un après l'autre : un seul grand trou, LaMa y invente des taches
        clean = lama(clean, cv2.GaussianBlur(k, (0, 0), 2))

    # Les textes à remettre : textes, icônes, rareté, goutte des PV, bandeau et nom (le sceau reste sur la carte).
    ta = np.maximum(cv2.GaussianBlur(txt, (0, 0), .6), frm)
    rec = clean * (1 - ta[..., None]) + o * ta[..., None]
    outside = cv2.dilate(zone.astype(np.uint8), disk(17)) == 0
    print(f'hors de la zone, écart max à la carte : {np.abs(clean - o).max(-1)[outside].max():.4f}')

    OUT.mkdir(parents=True, exist_ok=True)
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(u8(clean)).save(OUT / f'{stem}.png')
    Image.fromarray(np.dstack([u8(o), u8(ta)]), 'RGBA').save(OUT / f'{stem}.texte.png')
    Image.fromarray(u8(zone)).save(OUT / f'{stem}.zone.png')
    vis = o * (1 - .45 * zone[..., None]) + .45 * zone[..., None] * np.array([1, .2, .5])
    sheet = np.concatenate([o, clean, vis, rec], 1)
    Image.fromarray(u8(sheet)).save(OUT / f'{stem}.planche.jpg', quality=90)
    print(OUT / f'{stem}.png')


if __name__ == '__main__':
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    src = Path(sys.argv[2]) if len(sys.argv) == 3 else None
    if src and not src.exists():
        sys.exit(f'image sans texte absente : {src}')
    main(sys.argv[1], src)
