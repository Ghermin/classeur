"""Calques des cartes R4 (effet 3D) : fond, personnage, textes. Lancé par tools/calques.py (via tools/masques.py).

Une R4 existe toujours aussi en R1 et en R3 : même texte, mêmes icônes, au même endroit, mais une autre illustration
(R3) ou un cadre clair et uni sous le texte (R1). Sur l'image agrandie ×2 (tools/agrandir.py) :
1. les textes (calque du dessus, immobile) : effets et leurs icônes, étiquettes et icônes du coin en haut à droite,
   numéro, marques et rareté en bas : pixels identiques sur la R3 et la R4, autour des lignes de texte repérées par le
   détecteur (PP-OCRv4), à partir du liseré blanc des caractères et de leur encre relevée sur la R1 ; un morceau n'est
   gardé que s'il contient des caractères de la R1 ou si c'est une icône. La goutte des PV ; le bandeau du nom, lui,
   est translucide : seuls son cadre doré et le nom sont imprimés (formes relevées sur toutes les R4), moins ce qui
   passe devant (ce qui change sur la R4 par rapport aux autres R4 sans changer sur la R3 par rapport aux autres R3) ;
2. le sceau translucide « 闪魂 SHINING SOUL » de certaines cartes, en bas à gauche : estimé une fois pour toutes sur
   toutes les cartes qui l'ont (même forme, même place), retiré de l'illustration et reposé avec les textes ;
3. l'illustration sans les textes : effacés (avec une marge, pour ne laisser aucun liseré) et rebouchés par LaMa ;
4. le personnage (avec son arme, ses vêtements) détouré sur cette illustration : le tracé à la main s'il y en a un
   (tools/detourage.py ; rien n'est ajouté hors de lui, sauf dans les zones « l'IA décide »), sinon BiRefNet léger,
   étendu là où le modèle anime (isnetis) est sûr de lui ; trous intérieurs bouchés ;
5. le fond : l'illustration sans le personnage (grossi, pour qu'aucun bord ne reste) ni les textes, rebouchée par LaMa
   en une fois.
Tout tourne sur le processeur (onnxruntime), avec les modèles de tools/masques.py et tools/calques.py.
"""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / 'img'
CACHE = ROOT / 'tools' / '.cache' / 'calques'
BIREFNET = ROOT / 'tools' / '.cache' / 'modele' / 'BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx'  # comme calques.py
TPL = (688, 960)  # taille commune des gabarits
REST = 3 / 255  # écart toléré au repos entre les trois calques et l'image


def f32(img):
    return np.asarray(img, np.float32) / 255


def L8(m):
    return Image.fromarray((np.clip(m, 0, 1) * 255 + .5).astype(np.uint8))


def rgb8(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8))


def big(p):
    return p.with_name(f'{p.stem}@2x.webp')


def card_id(p):
    return p.stem.rsplit('(', 1)[0]


def r3_of(p):
    return p.with_name(f'{card_id(p)}(3).webp')


def disk(r):
    import cv2
    r = max(1, int(round(r)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dil(m, r):
    import cv2
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.astype(bool)


def ero(m, r):
    import cv2
    return cv2.erode(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.astype(bool)


def drop_small(m, area):
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, 4] >= area
    return keep[lab]


def fill_holes(m, area):
    """Bouche les trous (zones non reliées au bord) plus petits que area."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
    h, w = m.shape
    small = np.zeros(n, bool)
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < area and x > 0 and y > 0 and x + bw < w and y + bh < h:
            small[i] = True
    return m | small[lab]


# ------------------------------------------------------------------ gabarits (toutes les cartes personnage R3 / R4)

def templates():
    """Médiane de toutes les R3 et de toutes les R4 personnage (taille TPL), et les formes de la goutte et du bandeau
    (relevées sur les R4 : pixels qui ne changent pas d'une carte à l'autre, formes pleines)."""
    f = CACHE / 'gabarit-r4.npz'
    srcs = sorted(IMG.glob('GCG0*/*-C*(4)@2x.webp')) + sorted(IMG.glob('GCG0*/*-C*(3)@2x.webp'))
    if f.exists() and f.stat().st_mtime >= max(s.stat().st_mtime for s in srcs):
        z = np.load(f)
        return {k: z[k] for k in z.files}
    out = {}
    for g in '34':
        stack = np.stack([np.asarray(Image.open(q).convert('RGB').resize(TPL, Image.BICUBIC))
                          for q in sorted(IMG.glob(f'GCG0*/*-C*({g})@2x.webp'))])
        out[f'm{g}'] = np.median(stack, 0).astype(np.uint8)
        if g == '4':
            st = (stack.astype(np.float32) / 255).std(0).mean(-1)
            out['std4'] = (st * 255).astype(np.uint8)
    # Formes : goutte et bandeau (haut de la carte, à gauche du coin), pleines.
    import cv2
    W, H = TPL
    same = out['std4'] < .07 * 255
    top = same.copy()
    top[int(H * .16):] = False
    top[:, int(W * .82):] = False
    top[:8], top[:, :8] = False, False
    top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_CLOSE, disk(2)) > 0
    top = drop_small(top, 400)
    shape = fill_holes(top, W * H)
    shape = ero(dil(shape, 1), 1)
    out['shape'] = shape.astype(np.uint8)
    # Ligne du bas : marques et rareté (fixes) ; le numéro, lui, change.
    bottom = same.copy()
    bottom[:int(H * .93)] = False
    out['bottom'] = bottom.astype(np.uint8)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


# ------------------------------------------------------------------ recalage R3 → R4

def register(src, dst, zone):
    """Recale src sur dst sur les pixels de zone : décalage, puis affine ; renvoie la matrice (cv2.warpAffine,
    WARP_INVERSE_MAP). Un recalage n'est gardé que s'il reste proche de l'identité et rapproche vraiment les images."""
    import cv2
    g1 = cv2.cvtColor((src * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor((dst * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    h, w = g2.shape
    z = zone.astype(np.uint8)

    def err(m):
        r = cv2.warpAffine(g1, m, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        return np.abs(r.astype(np.float32) - g2)[z > 0].mean()

    best = np.eye(2, 3, dtype=np.float32)
    best_e = err(best)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    for motion in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
        m = best.copy()
        try:
            _, m = cv2.findTransformECC(g2, g1, m, motion, crit, z, 5)
        except cv2.error:
            continue
        ok = np.abs(m[:, :2] - np.eye(2)).max() < .03 and np.abs(m[:, 2]).max() < .03 * w
        e = err(m)
        if ok and e < best_e:
            best, best_e = m, e
    return best


def warp(a, w, size):
    import cv2
    return cv2.warpAffine(a, w, size, flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def near_diff(a, b, r=1):
    """Écart entre a et b, en tolérant un décalage de r pixels (le plus petit écart sur les voisins de b)."""
    h, w = a.shape[:2]
    pb = np.pad(b, ((r, r), (r, r), (0, 0)), mode='edge')
    best = None
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = np.abs(a - pb[r + dy:r + dy + h, r + dx:r + dx + w]).max(-1)
            best = d if best is None else np.minimum(best, d)
    return best


# ------------------------------------------------------------------ modèles

_sess = {}


def session(path, gpu=True):
    import onnxruntime as ort
    if path not in _sess:
        if not Path(path).exists():
            raise SystemExit(f'Modèle absent : {path} (voir l\'en-tête de tools/r4.py et tools/calques.py)')
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(os.environ.get('R4_THREADS', 0))  # plusieurs cartes à la fois : moins chacune
        so.enable_cpu_mem_arena = False  # (sinon plusieurs dizaines de Go réservés par processus)
        prov = [p for p in ('DmlExecutionProvider', 'CPUExecutionProvider')[0 if gpu else 1:] if p in ort.get_available_providers()]
        if prov[0] == 'DmlExecutionProvider':
            so.enable_mem_pattern = False
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # les nœuds fusionnés plantent
        _sess[path] = ort.InferenceSession(str(path), so, providers=prov)
    return _sess[path]


def _run(path, rgb, norm):
    """Un modèle de détourage sur l'image (1024 × 1024) et son miroir, moyennés ; probabilité 0 à 1, même taille."""
    sess = session(path, gpu=False)
    h, w = rgb.shape[:2]
    x = f32(rgb8(rgb).resize((1024, 1024), Image.BICUBIC))
    if norm:
        x = (x - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    name = sess.get_inputs()[0].name
    f = lambda x: sess.run(None, {name: np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0][0, 0]
    y = (f(x) + f(x[:, ::-1])[:, ::-1]) / 2 if not norm else (
        1 / (1 + np.exp(-f(x))) + (1 / (1 + np.exp(-f(x[:, ::-1]))))[:, ::-1]) / 2
    return f32(L8(y).resize((w, h), Image.BILINEAR))


def subject(rgb):
    """Probabilité « personnage » (avec son arme, ses vêtements). BiRefNet (léger) est le plus juste sur ces
    illustrations pleine page, mais rate parfois un morceau (le bas d'un monstre, le bout d'une épée) ; le modèle anime
    (isnetis, tools/masques.py), lui, prend tout le personnage mais aussi du décor. On part donc de BiRefNet, et on
    l'étend de proche en proche là où le modèle anime est sûr de lui, sans aller loin (8 % de la largeur)."""
    import cv2
    h, w = rgb.shape[:2]
    bir = _run(BIREFNET, rgb, True)
    isn = _run(ROOT / 'tools' / '.cache' / 'modele' / 'isnetis.onnx', rgb, False)
    seed = bir > .5
    allow = (isn > .85) | seed
    reach = dil(seed, .08 * w)
    grown = seed
    k = np.ones((3, 3), np.uint8)
    for _ in range(round(.08 * w) + 2):
        nxt = (cv2.dilate(grown.astype(np.uint8), k) > 0) & allow & reach
        if (nxt == grown).all():
            break
        grown = nxt
    return np.maximum(bir, grown * isn)


RETOUCHES = ROOT / 'tools' / 'r4-retouches.json'
SAM = ROOT / 'tools' / '.cache' / 'sam'


def retouches():
    """Indices posés à la main, carte par carte (fractions de la largeur et de la hauteur) : « plus » (points) ou
    « boite » sur un morceau du personnage que les détoureurs ont raté (épée, fourrure, jambes), « moins » sur du décor
    pris à tort."""
    import json
    return json.loads(RETOUCHES.read_text(encoding='utf-8')) if RETOUCHES.exists() else {}


def sam_hints(rgb, per, hints):
    """SAM (Segment Anything ViT-B, ONNX d'AnyLabeling) : l'objet sous chaque point, ajouté au personnage ou retiré.
    Son encodeur prend l'image dans un cadre de 684 × 1024 (paysage) : la carte y entre tournée d'un quart de tour."""
    import cv2
    enc = session(SAM / 'sam_vit_b_01ec64.encoder.onnx', gpu=False)
    dec = session(SAM / 'sam_vit_b_01ec64.decoder.onnx', gpu=False)
    H, W = rgb.shape[:2]
    IH, IW = 684, 1024
    r = np.ascontiguousarray(np.rot90(rgb))
    k = min(IW / H, IH / W)
    canvas = np.zeros((IH, IW, 3), np.float32)
    small = np.asarray(rgb8(r).resize((round(H * k), round(W * k)), Image.BILINEAR), np.float32)
    canvas[:small.shape[0], :small.shape[1]] = small
    e = enc.run(None, {'input_image': canvas})[0]

    def obj(pts, box=None):
        # un point [x, y], ou plusieurs [[x, y], …] pour un seul objet (SAM le découpe mieux avec plusieurs points) ;
        # ou une boîte [x0, y0, x1, y1] autour du morceau (le plus sûr pour un bas de manteau, des jambes)
        rot = lambda x, y: [y * H * k, (W - 1 - x * W) * k]  # coordonnées dans la carte tournée
        if box is not None:
            x0, y0, x1, y1 = box
            pt = np.array([[rot(x1, y0), rot(x0, y1)]], np.float32)
            lab = np.array([[2, 3]], np.float32)
        else:
            pts = [pts] if np.ndim(pts) == 1 else pts
            pt = np.array([[rot(x, y) for x, y in pts] + [[0, 0]]], np.float32)
            lab = np.array([[1] * len(pts) + [-1]], np.float32)
        m = dec.run(None, {'image_embeddings': e, 'point_coords': pt, 'point_labels': lab,
                           'mask_input': np.zeros((1, 1, 256, 256), np.float32), 'has_mask_input': np.zeros(1, np.float32),
                           'orig_im_size': np.array((IH, IW), np.float32)})[0][0, 0]
        m = m[:round(W * k), :round(H * k)]
        m = np.rot90(cv2.resize(m, (H, W)), -1)
        return 1 / (1 + np.exp(-np.clip(m * 2, -30, 30)))

    per = per.copy()
    for pts in hints.get('plus', []):
        per = np.maximum(per, obj(pts))
    for box in hints.get('boite', []):
        per = np.maximum(per, obj(None, box))
    for pts in hints.get('moins', []):
        per = np.minimum(per, 1 - obj(pts))
    return per.astype(np.float32)


def inpaint(rgb, mask):
    """LaMa (voir tools/calques.py), sur la carte ramenée à 512 de large, par fenêtres ; ne remplace que le masque."""
    import calques
    calques._lama = calques._lama or session(calques.LAMA, gpu=False)  # LaMa (FFT) : pas sur DirectML
    return calques.inpaint(rgb, mask.astype(np.float32))


# ------------------------------------------------------------------ une carte

def text_lines(im):
    import masques
    return masques.text_lines(im)


def decompose(p, tpl, debug=None):
    """Calques d'une R4 (taille @2x) : {'t': textes RGBA, 'p': personnage RGBA, 'b': fond RGB, 'per': 0 à 1, 'txt': 0 à 1}."""
    import cv2
    im4 = Image.open(big(p)).convert('RGB')
    W, H = im4.size
    s = W / 688
    a4 = f32(im4)
    a3 = f32(Image.open(big(r3_of(p))).convert('RGB').resize((W, H), Image.BICUBIC))
    yf = (np.arange(H)[:, None] + .5) / H * np.ones((1, W))
    xf = (np.arange(W)[None, :] + .5) / W * np.ones((H, 1))
    corner = ((xf > .8) & (yf < .32)) | ((xf > .86) & (yf < .52))  # (jusqu'à cinq icônes en colonne)
    bottom = yf > .925
    import cv2
    lines = f32(L8(text_lines(im4)).resize((W, H), Image.BILINEAR))
    # Le détecteur coupe les lignes autour des icônes (dégâts, éléments) : on referme les trous le long de chaque ligne.
    hk = lambda m, n: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, round(n * s) | 1), np.uint8)) > 0
    found = hk(lines > .25, 70)
    # ... et ses boîtes s'arrêtent parfois avant la ponctuation du bout de la ligne : on les prolonge un peu.
    ext = cv2.dilate(found.astype(np.uint8), np.ones((1, round(60 * s) | 1), np.uint8)) > 0

    # Recalage de la R3 sur la R4, sur les textes.
    zone = dil(found, 2 * s) | corner | bottom
    a3r = warp(a3, register(a3, a4, zone), (W, H))
    # Identique sur la R3 et la R4 : comparé sur l'image agrandie (précis) et sur l'image d'origine (l'agrandissement
    # invente des détails différents sur les deux, surtout sur les icônes et le texte en couleur).
    i4, i3 = Image.open(p).convert('RGB'), Image.open(r3_of(p)).convert('RGB')
    b4 = f32(i4)
    b3 = f32(i3.resize(i4.size, Image.BICUBIC))
    small = lambda m: cv2.resize(m.astype(np.uint8), i4.size, interpolation=cv2.INTER_AREA) > 0
    b3 = warp(b3, register(b3, b4, small(zone)), i4.size)
    d1 = f32(L8(near_diff(b4, b3, 1)).resize((W, H), Image.BILINEAR))
    same = (near_diff(a4, a3r, 1) < .1) | (d1 < .08)
    gray = a4 @ np.array([.299, .587, .114], np.float32)
    mu = cv2.blur(gray, (5, 5))
    textured = dil(np.sqrt(np.maximum(cv2.blur(gray * gray, (5, 5)) - mu * mu, 0)) > .035, 2 * s)

    # Goutte des PV (opaque) et bandeau du nom (translucide : seuls son cadre doré et le nom sont imprimés, le dessin se
    # voit au travers). Formes du gabarit recalées ; moins ce qui passe devant sur la R4 : ce qui change sur la R4 par
    # rapport aux autres R4 sans changer sur la R3 par rapport aux autres R3 (le nom et les PV changent sur les deux).
    rs = lambda m: cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    m4 = f32(Image.fromarray(tpl['m4']).resize((W, H), Image.BICUBIC))
    m3 = f32(Image.fromarray(tpl['m3']).resize((W, H), Image.BICUBIC))
    shape0 = rs(tpl['shape'])
    stable0 = rs(tpl['std4'] < .15 * 255) & shape0
    sz = dil(shape0, 6 * s)
    w4 = register(m4, a4, sz)
    wp = lambda m: warp(m.astype(np.float32), w4, (W, H)) > .5
    shape, stable = wp(shape0), wp(stable0)
    m4 = warp(m4, w4, (W, H))
    m3 = warp(m3, register(m3, a3r, sz), (W, H))
    nd4 = near_diff(a4, m4, 2)
    dev4 = nd4 > .18
    dev3 = near_diff(a3r, m3, 1) > .12
    drop = shape & (xf < .2)
    banner = shape & ~drop
    frame = dil(stable & banner & (nd4 < .18), 1)  # le cadre doré du bandeau, là où il se voit
    # Le nom : sa forme relevée sur la R3 (fond uni), et dedans seulement l'or des lettres et leur contour sombre.
    mx, mn = a4.max(-1), a4.min(-1)
    sat4 = (mx - mn) / np.maximum(mx, 1e-6)
    hue = np.degrees(np.arctan2(np.sqrt(3) * (a4[..., 1] - a4[..., 2]), 2 * a4[..., 0] - a4[..., 1] - a4[..., 2])) % 360
    goldish = (hue > 20) & (hue < 62) & (sat4 > .3) & (mx > .35)
    name = dil(dev3 & ero(banner, 3 * s) & ~frame, 1.5 * s) & banner & (goldish | (mx < .3))
    name = fill_holes(cv2.morphologyEx(name.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)) > 0, 20 * s * s)
    occ = dev4 & ~dil(dev3, 2 * s) & (drop | (stable & banner))
    occ = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_OPEN, disk(1.5 * s)) > 0
    occ = drop_small(occ, 40 * s * s)
    occ = fill_holes(dil(occ, 1), 60 * s * s) & (drop | dil(stable & banner, 1))
    fixed = wp(rs(tpl['bottom']))

    # Textes : identiques sur la R3 et la R4 (pas les aplats où les deux dessins se ressemblent par hasard), sur les
    # lignes de texte repérées (toute leur largeur : les coûts ronds en tête de ligne en sont), dans le coin, en bas.
    rows = np.repeat((found & (yf > .5)).any(1, keepdims=True), W, 1)
    rows = cv2.dilate(rows.astype(np.uint8), np.ones((round(9 * s) | 1, 1), np.uint8)) > 0
    inline = dil(ext, 4 * s)                              # sur une ligne de texte repérée
    cand = (dil(ext, 6 * s) & (yf > .5)) | (rows & (xf < .22) & (yf > .5)) | corner
    # Le texte a un liseré blanc (les icônes du coin sont blanches), ou c'est une icône colorée sur une ligne de texte :
    # on part de là, et on prend autour ce qui est identique, jusqu'à l'encre au milieu des caractères.
    lum = a4.max(-1)
    sat = (a4.max(-1) - a4.min(-1)) / np.maximum(a4.max(-1), 1e-6)
    ink = same & ((lum < .5) | ((sat > .3) & (lum < .9)))
    white = same & (lum > .8) & (sat < .25)
    # Les caractères eux-mêmes, relevés sur la R1 : même texte au même endroit, mais sur un cadre clair et uni (pas de
    # dessin pour tromper) ; l'encre (traits sombres ou colorés plus foncés que le cadre), recalée sur la R4.
    a1 = f32(Image.open(p.with_name(f'{card_id(p)}(1)@2x.webp')).convert('RGB').resize((W, H), Image.BICUBIC))
    k6 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(6 * s) + 1,) * 2)
    bhat = lambda a: cv2.morphologyEx(a @ np.array([.299, .587, .114], np.float32), cv2.MORPH_BLACKHAT, k6)
    bh4, bh1 = bhat(a4), bhat(a1)
    w1 = np.eye(2, 3, dtype=np.float32)
    zt = dil(found & (yf > .5), 6 * s).astype(np.uint8)
    for mo in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
        try:
            _, m = cv2.findTransformECC(cv2.GaussianBlur(np.clip(bh4 * 3, 0, 1), (0, 0), 1.5),
                                        cv2.GaussianBlur(np.clip(bh1 * 3, 0, 1), (0, 0), 1.5), w1.copy(), mo,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), zt, 5)
            if np.abs(m[:, :2] - np.eye(2)).max() < .02 and np.abs(m[:, 2]).max() < .02 * W:
                w1 = m
        except cv2.error:
            pass
    seal = seal_on(a4, tpl['seal'])[0] if tpl.get('seal') is not None else None
    # Seulement sur le cadre clair de la R1 (fermeture : les traits fins s'effacent, le dessin qui déborde reste sombre).
    g1 = warp(a1, w1, (W, H)) @ np.array([.299, .587, .114], np.float32)
    k8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(8 * s) + 1,) * 2)
    panel1 = cv2.morphologyEx(g1, cv2.MORPH_CLOSE, k8) > .66
    # Et la même encre sur la R4 (sombre, identique sur la R3) : le cadre de la R1 laisse parfois voir son dessin.
    ink1 = (warp(bh1, w1, (W, H)) > .18) & dil(ext, 4 * s) & (yf > .5) & panel1 & dil(same & (bh4 > .1), 1)
    ink1 &= (xf > .06) & (xf < .97)  # (le liseré du cadre de la R1, sur les bords)
    if seal is not None:  # entre les traits blancs du sceau, le creux passe pour de l'encre
        ink1 &= ~dil(seal > .03, 2 * s)
    ink1 = drop_small(ink1, 3 * s * s)
    # Le sceau translucide est imprimé pareil sur la R3 et la R4, blanc, parfois sur une ligne de texte : ce n'est pas
    # du texte (il est reposé à part), sauf autour des caractères qui passent dessus.
    notseal = ~(dil(seal > .04, s) & ~dil(ink1, 3 * s)) if seal is not None else np.ones((H, W), bool)
    white &= notseal  # (pour reconnaître une icône à son liseré blanc : pas celui du sceau)

    # Germes : le liseré blanc, l'encre de la R1, la couleur vive des icônes ; pas les ombres sombres du dessin.
    core = same & notseal & cand & (((lum > .72) & (sat < .35)) | (inline & (sat > .45) & (lum > .35))) & ~shape
    core = drop_small(core, 4 * s * s) | ink1
    txt = ((same & notseal & textured) | ink1) & cand & ~shape & dil(core, 2.5 * s)
    # Chaque morceau doit être du texte : des caractères de la R1 dedans, ou une icône (forme ramassée, liseré blanc)
    # sur une ligne de texte ou dans la colonne des coûts ; dans le coin, les icônes blanches ; en bas, la ligne du bas.
    # Les traits du dessin identiques par hasard sur la R3 (reflets, pointes) n'ont rien de tout ça.
    n, lab, st, _ = cv2.connectedComponentsWithStats(txt.astype(np.uint8), connectivity=8)
    area = np.maximum(st[:, 4], 1)
    frac = lambda m: np.bincount(lab.ravel(), (m & txt).ravel(), n) / area
    bw, bh = st[:, 2], st[:, 3]
    compact = (area / np.maximum(bw * bh, 1) > .3) & (np.maximum(bw, bh) < 2.2 * np.minimum(bw, bh))
    white_r, ink_r = frac(white), frac(ink)
    lined = frac(inline | ((xf < .22) & rows)) > .5
    glyph = frac(dil(ink1, 2 * s)) > .12
    icon = compact & (white_r > .15) & (ink_r > .25) & (area >= 40 * s * s) & (area < 3000 * s * s)
    inner = frac(corner) > .5
    keep = (lined & (glyph | icon)) | (inner & (ink_r > .04) & (white_r > .04)) | (inner & glyph)
    keep &= (area >= 25 * s * s) | (glyph & (area >= 6 * s * s))
    keep[0] = False
    rejected = txt & ~keep[lab]
    if debug is not None:
        debug['comps'] = (lab, st, white_r, ink_r, compact, glyph, icon, lined, inner, keep)
    txt = keep[lab]
    # Les icônes (coûts, éléments), relevées sur la R1 : sur son cadre clair et uni, une forme ramassée, colorée ou
    # sombre ; la même au même endroit sur la R4 (le dessin autour peut avoir sa couleur, et le germe y échouer).
    a1w = warp(a1, w1, (W, H))
    l1 = a1w.max(-1)
    s1 = (l1 - a1w.min(-1)) / np.maximum(l1, 1e-6)
    plain1 = cv2.medianBlur(np.asarray(rgb8(a1w)), 2 * round(15 * s) + 1).astype(np.float32) / 255
    fg1 = ((s1 > .4) | (l1 < .45) | (np.abs(a1w - plain1).max(-1) > .2)) & panel1
    fg1 &= (((rows & (xf < .22)) | inline) & (yf > .5)) & ~shape
    fg1 = fill_holes(cv2.morphologyEx(fg1.astype(np.uint8), cv2.MORPH_OPEN, disk(1)) > 0, 200 * s * s)
    n1, lab1, st1, _ = cv2.connectedComponentsWithStats(fg1.astype(np.uint8))
    ar1, bw1, bh1_ = st1[:, 4], st1[:, 2], st1[:, 3]
    nd1 = near_diff(a4, a1w, 2)
    like = np.bincount(lab1.ravel(), (nd1 < .2).ravel(), n1) / np.maximum(ar1, 1)
    same_r = np.bincount(lab1.ravel(), same.ravel(), n1) / np.maximum(ar1, 1)  # imprimée aussi sur la R3
    # (pas le liseré doré du cadre de la R1, sur le bord, ni ses coins)
    # Certaines R4 ont des pastilles de coût d'une autre couleur (même dessin) : alors, même forme (contours) que la R1.
    hp = lambda a: (lambda g: g - cv2.GaussianBlur(g, (0, 0), 3 * s))(a @ np.array([.299, .587, .114], np.float32))
    h4, h1 = hp(a4), hp(a1w)
    shape_ok = np.zeros(n1, bool)
    for i in range(1, n1):
        x, y, w, h, ar = st1[i]
        if ar < 60 * s * s or ar >= 3000 * s * s:
            continue
        sl = np.s_[y:y + h, x:x + w]
        u, v = h4[sl].ravel(), h1[sl].ravel()
        shape_ok[i] = (u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9) > .6
    ic1 = ((ar1 >= 60 * s * s) & (ar1 < 3000 * s * s) & (ar1 / np.maximum(bw1 * bh1_, 1) > .45)
           & (np.maximum(bw1, bh1_) < 1.6 * np.minimum(bw1, bh1_)) & (((like > .6) & (same_r > .5)) | shape_ok)
           & (st1[:, 0] > .05 * W) & (st1[:, 1] + bh1_ < .935 * H))
    ic1[0] = False
    icons1 = dil(ic1[lab1], 1.5 * s)
    txt &= ~(corner & (sat > .28) & (lum > .45))  # les icônes du coin sont blanches (et leur contour sombre)
    txt |= icons1
    if seal is not None:  # sur le sceau : seulement l'encre des caractères (et leur liseré), les icônes, la ligne du bas
        txt &= ~(dil(seal > .03, 10 * s) & ~(dil(ink1, 3 * s) | icons1))
    t = txt | (fixed & notseal)
    t = cv2.morphologyEx(t.astype(np.uint8), cv2.MORPH_CLOSE, disk(1)) > 0
    t = fill_holes(t, 60 * s * s)
    t |= fill_holes(t & corner, 900 * s * s)  # le centre sombre des icônes du coin (cercle de l'icône d'élément…)
    t = dil(t, 1) | (((drop | frame) & ~occ) | (name & ~occ))
    t &= ~occ
    talpha = f32(L8(t).filter(ImageFilter.GaussianBlur(.6 * s)))
    talpha = np.where(occ, 0, talpha)
    if debug is not None:
        debug.update(white=white, fg1=fg1, panel1=panel1, ink1=ink1, icons1=icons1, fixed=fixed, notseal=notseal, same=same, occ=occ, found=found, frame=frame, name=name, drop=drop, t=t, rejected=rejected, core=core, cand=cand, textured=textured, d1=d1)
    if debug is not None and debug.get('only_text'):
        return {'t': np.dstack([a4, talpha])}

    # Le sceau translucide : retiré de l'illustration (calques du dessous), reposé avec les textes.
    art = a4
    if seal is not None:
        art = np.clip((a4 - seal[..., None]) / np.maximum(1 - seal[..., None], .2), 0, 1)

    # L'illustration sans les textes (marge : aucun liseré ne doit rester), puis le personnage.
    hide = dil(t, 4 * s)
    clean = inpaint(art, hide)
    # Retouche de couleur à la main (tools/.cache/r4-mains/<numéro>.repeint.png) : un morceau du personnage que l'image
    # ne montre pas tel qu'il est (une jambe voilée par le cadre du texte), repeint d'après le dos de la carte.
    rp = repaint(p, clean.shape[1::-1])
    if rp is not None:
        clean = clean * (1 - rp[..., 3:]) + rp[..., :3] * rp[..., 3:]
    per = person(p, clean, occ)

    # Calque du dessus : les textes, et le sceau (blanc translucide).
    ta = talpha + (1 - talpha) * seal if seal is not None else talpha
    out = finish(a4, art, clean, per, hide, ta, None if rp is None else rp[..., 3] > .02)
    out.update(per=per, txt=talpha, forms=((drop | banner) & ~occ).astype(np.float32), clean=clean)
    if debug is not None:
        debug.update(hide=hide, seal=seal)
    return out


def person(p, clean, occ=None):
    """Le personnage (0 à 1) sur l'illustration sans texte : le tracé à la main s'il y en a un (tools/.cache/r4-mains/, fait
    avec tools/detourage.py), son bord recollé aux contours (refine) ; sinon les détoureurs et les indices SAM ; trous
    intérieurs bouchés (avec un tracé, seulement ceux dans le tracé ou dans une zone « l'IA décide »)."""
    H, W = clean.shape[:2]
    main = hand(p, (W, H))
    if main is not None:
        ia = decide(p, (W, H))
        per = refine(main, clean, ia=ia)
        # rien n'est ajouté hors du tracé (un morceau retiré reste retiré), sauf dans les zones « l'IA décide »
        allow = (main > .5) | (ia if ia is not None else False)
    else:
        per, allow = auto_person(p, clean), True
    if occ is not None:
        per = np.maximum(per, (occ & allow).astype(np.float32))
    holes = fill_holes(per > .5, .002 * W * H) & (per <= .5) & allow
    solid = (per > .5) | holes
    # le trou bouché et son pourtour à demi transparent (sinon un trait fin reste autour, visible en inclinant)
    return np.where(holes | (dil(holes, 2) & solid), 1, per).astype(np.float32)


def auto_person(p, clean):
    """Le personnage d'après les détoureurs seuls, et les indices SAM de tools/r4-retouches.json."""
    per = subject(clean)
    hints = retouches().get(card_id(p))
    return sam_hints(clean, per, hints) if hints else per


def finish(a4, art, clean, per, hide, ta, repainted=None):
    """Les trois calques à partir du personnage (per, 0 à 1) et de l'opacité du calque texte (ta). repainted : là où
    l'illustration a été repeinte à la main (repaint) : le calque texte n'y reprend pas l'original, seulement ses lettres."""
    W = a4.shape[1]
    # Le fond : sans le personnage (grossi : son bord flou part avec lui) ni les textes, rebouché en une fois.
    behind = dil(per > .08, .014 * W) | hide
    bg = inpaint(art, behind)
    pa = np.clip((per - .35) / .3, 0, 1)
    pa = pa * pa * (3 - 2 * pa)
    # Là où le personnage est translucide (traînée de flammes, voile), le fond rebouché dessous n'a plus ce qu'il
    # laissait voir : si aucune couleur ne suffit à redonner l'image à cette opacité, il devient juste assez opaque.
    reach = np.where(clean > bg, (clean - bg) / np.maximum(1 - bg, 1e-3), (bg - clean) / np.maximum(bg, 1e-3)).max(-1)
    pa = np.where(pa > .02, np.maximum(pa, np.clip(reach, 0, 1)), pa)
    # Couleurs des bords flous (personnage, textes) : au repos, les trois calques l'un sur l'autre redonnent l'image.
    a = pa[..., None]
    pc = np.where(a > .15, np.clip((clean - (1 - a) * bg) / np.maximum(a, .15), 0, 1), clean)
    under = pc * a + bg * (1 - a)
    # Au repos, rien ne doit manquer : là où le fond a été rebouché sans que le personnage le recouvre (la marge autour
    # des textes, la bande autour du personnage), le calque du dessus, qui pose l'image elle-même, reprend juste ce
    # qu'il faut d'opacité pour redonner l'original (sur le personnage, seulement autour des textes : son contour
    # gravé passe sur son bord).
    gap = np.abs(a4 - under).max(-1)
    redo = hide | (behind & (pa < .02))
    if repainted is not None:
        redo &= ~dil(repainted, 2)
    ta = np.maximum(ta, np.where(redo, np.clip(1 - REST / np.maximum(gap, 1e-6), 0, 1), 0))
    t_ = ta[..., None]
    trgb = np.where(t_ > .03, np.clip((a4 - (1 - t_) * under) / np.maximum(t_, .03), 0, 1), a4)
    return {'t': np.dstack([trgb, ta]), 'p': np.dstack([pc, pa]), 'b': bg}


# ------------------------------------------------------------------ détourage à la main (tools/detourage.py)

MAINS = ROOT / 'tools' / '.cache' / 'r4-mains'  # un tracé grossier par carte : <numéro>.png, blanc = personnage
R3_MAINS = ROOT / 'tools' / '.cache' / 'r3-mains'  # les mêmes pour les R3 (seulement le calque du personnage)


def hand_file(p, suffix=''):
    """Le tracé à la main d'une carte (suffix '' : le tracé, '.ia' : les zones « l'IA décide ») : tools/.cache/r4-mains/ pour
    une R4, tools/.cache/r3-mains/ pour une R3."""
    return (R3_MAINS if p.stem.endswith('(3)') else MAINS) / f'{card_id(p)}{suffix}.png'


def repaint(p, size):
    """La retouche de couleur à la main d'une R4 (RGBA, 0 à 1, à la taille donnée), ou None."""
    f = hand_file(p, '.repeint')
    if p.stem.endswith('(3)') or not f.exists():
        return None
    return f32(Image.open(f).convert('RGBA').resize(size, Image.BILINEAR))


def hand(p, size):
    f = hand_file(p)
    if not f.exists():
        return None
    return f32(Image.open(f).convert('L').resize(size, Image.BILINEAR))


def decide(p, size):
    """Les zones peintes au pinceau « l'IA décide » (tools/.cache/r4-mains/<numéro>.ia.png) : ViTMatte y tranche tout seul,
    aussi large que soit la zone (un rond grossier autour d'un flocon), dedans comme dehors du tracé."""
    f = hand_file(p, '.ia')
    if not f.exists():
        return None
    return f32(Image.open(f).convert('L').resize(size, Image.BILINEAR)) > .5


BAND = .012  # demi-largeur de la bande d'incertitude autour du tracé, en fraction de la largeur de la carte (~10 px)
VENV = ROOT / 'tools' / '.cache' / 'venv-dml' / 'Scripts' / 'python.exe'  # torch et transformers, pour ViTMatte


SEED = .2  # écart de couleur (sur le relief, 0 à 1) au pourtour d'une zone « l'IA décide » au-delà duquel c'est l'objet
RELIEF_L, RELIEF_C = 4., 6.  # gain du relief sur la luminosité et sur la teinte (a*, b*)


def relief(clean):
    """L'illustration en relief : chaque pixel moins la couleur du fond tout autour (médiane sur ~6 % de la carte, en
    Lab), l'écart amplifié (la teinte plus que la luminosité) autour d'un gris neutre. Un fond uni devient gris ; ce qui
    s'en distingue, même à peine (traînée de glace un peu rosée sur un ciel vert-gris, à 3 % de lui), ressort net."""
    import cv2
    W = clean.shape[1]
    sm = cv2.bilateralFilter(np.asarray(rgb8(clean)), 7, 20, 5)  # calme les blocs du webp sans fondre les traits
    lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = round(.06 * W) | 1
    bg = np.dstack([cv2.medianBlur(lab[..., i].astype(np.uint8), k) for i in range(3)]).astype(np.float32)
    out = 128 + (lab - bg) * np.float32([RELIEF_L, RELIEF_C, RELIEF_C])
    rgb = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return cv2.GaussianBlur(rgb.astype(np.float32) / 255, (0, 0), 1)


def relief_dev(rel):
    """Combien chaque pixel du relief s'écarte du gris neutre (le fond) : 0 sur un fond uni."""
    import cv2
    grey = cv2.cvtColor(np.full((1, 1, 3), 128, np.uint8), cv2.COLOR_LAB2RGB)[0, 0].astype(np.float32) / 255
    return np.linalg.norm(rel - grey, axis=-1)


def ia_seeds(clean, ia, m, rel=None):
    """Dans une zone « l'IA décide », ViTMatte n'a aucun point de départ et penche pour le fond (un petit flocon peint en
    jaune restait dans le décor). Le pourtour de la zone, hors du tracé, c'est le fond qu'on a entouré : ce qui, dedans,
    s'en écarte nettement par la couleur est l'objet (sûr), et ViTMatte n'en affine que le bord. Les couleurs sont lues
    sur le relief (relief) : sur l'image, une traînée pâle n'avait que son contour de sûr (16 %), sur le relief 73 %."""
    import cv2
    clean = relief(clean) if rel is None else rel
    H, W = ia.shape
    strong = np.zeros((H, W), bool)
    weak = np.zeros((H, W), bool)
    n, lab = cv2.connectedComponents(ia.astype(np.uint8), connectivity=8)
    near = dil(m, 2)
    med = cv2.medianBlur((clean * 255 + .5).astype(np.uint8), (round(.036 * W) | 1)).astype(np.float32) / 255
    local = np.linalg.norm(clean - med, axis=-1)  # écart à la couleur du fond tout autour (~30 px)
    for k in range(1, n):
        comp = lab == k
        ring = dil(comp, .008 * W) & ~ia & ~near
        if ring.sum() < 50:
            continue
        cols = clean[ring].astype(np.float32)
        if len(cols) > 4000:
            cols = cols[np.random.default_rng(0).choice(len(cols), 4000, replace=False)]
        K = min(4, len(cols))
        _, _, centers = cv2.kmeans(cols, K, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-3), 3,
                                   cv2.KMEANS_PP_CENTERS)
        ys, xs = np.nonzero(comp)
        d = np.sqrt(((clean[ys, xs][:, None, :] - centers[None]) ** 2).sum(-1)).min(1)
        # ... ou du fond juste autour (un petit flocon blanc sur un ciel clair, dans une grande zone au pourtour varié)
        lo = local[ys, xs]
        strong[ys, xs] = (d > SEED) | (lo > SEED)
        weak[ys, xs] = (d > SEED / 2) | (lo > SEED / 2)
    # par hystérésis : ce qui s'écarte un peu, d'un seul tenant avec ce qui s'écarte nettement (le flocon pâle entier,
    # pas seulement le bout de ses branches)
    n, lab = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[lab[strong]] = True
    hit[0] = False
    out = hit[lab]
    return ero(drop_small(out, (.004 * W) ** 2), 1)


THIN = .6  # sur une forme fine, la bande n'en prend que cette part de la demi-largeur (le reste, au milieu, est sûr)
THIN_DEV = .08  # ... et seulement là où le relief s'écarte du fond d'au moins ça (sinon c'est du ciel peint en trop)


def sure_core(m, r, dev=None):
    """Le cœur sûr du tracé : à plus de r px de son bord ; mais là où le tracé est plus fin que 2 r / THIN (traînée de
    glace, filet de vent), à plus de THIN × sa demi-largeur. Sinon la bande couvre toute la largeur d'une forme fine,
    ViTMatte y décide seul et la rend à demi transparente quand elle est pâle sur un fond proche (traînées de Ganyu).
    Ce milieu d'une forme fine n'est sûr que là où le relief (dev, relief_dev) montre quelque chose : un trait peint
    trop large sur du ciel (la lueur autour d'une traînée) reste à ViTMatte, qui peut le rogner."""
    import cv2
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    # demi-largeur locale : la plus grande distance au bord à moins de 2 r (un bord de grande forme y voit plus de r / THIN)
    half = cv2.dilate(d, disk(2 * r)) * m
    thin = d > np.minimum(r, THIN * half)
    if dev is None:
        return thin
    return (d > r) | (thin & (dev > THIN_DEV))


def thin_parts(m, r):
    """Les parties du tracé plus fines que 2 r / THIN (là où sure_core resserre la bande)."""
    import cv2
    d = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    return m & (cv2.dilate(d, disk(2 * r)) * THIN < r)


DEV_LO, DEV_HI = .05, .17  # relief : en dessous, le fond (opacité 0) ; au-dessus, l'objet (opacité 1)


def relief_alpha(dev):
    """L'opacité que montre le relief, ses creux bouchés : l'intérieur uni d'une traînée, où le relief retombe par
    endroits, reste plein (sinon des rayures s'y creusaient)."""
    import cv2
    a = np.clip((dev - DEV_LO) / (DEV_HI - DEV_LO), 0, 1).astype(np.float32)
    # creux de quelques pixels (fermeture, rayon ~0,6 % de la carte) et trous bouchés : pleins
    on = cv2.morphologyEx((a > .5).astype(np.uint8), cv2.MORPH_CLOSE, disk(.006 * dev.shape[1])) > 0
    return np.maximum(a, fill_holes(on, (.02 * dev.shape[1]) ** 2).astype(np.float32))


def refine(main, clean, band=BAND, ia=None):
    """Le tracé fait foi : hors de lui, c'est le décor (un morceau retiré n'est jamais rajouté) ; bien à l'intérieur,
    c'est le personnage ; dans une bande le long de son bord, à l'intérieur, ViTMatte (tools/vitmatte.py) recolle le
    bord sur les vrais contours de l'image (il peut rogner un coup de pinceau qui déborde, pas l'agrandir). Les
    détoureurs n'y ont plus leur mot (ToonOut, essayé, y ajoutait le halo des flammes). Là où il faut que l'IA
    tranche, dedans comme dehors (un rond grossier autour d'un flocon), la zone est peinte à la main (ia, pinceau
    « l'IA décide »)."""
    import subprocess
    import tempfile
    W = main.shape[1]
    m = main > .5
    rel = relief(clean)
    dev = relief_dev(rel)
    tri = np.where(sure_core(m, band * W, dev), 255, np.where(m, 128, 0)).astype(np.uint8)
    if ia is not None:
        tri[ia] = 128
        tri[ia_seeds(clean, ia, m, rel)] = 255
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rgb8(clean).save(d / 'image.png')
        Image.fromarray(tri).save(d / 'zones.png')
        subprocess.run([str(VENV), str(ROOT / 'tools' / 'vitmatte.py'), str(d / 'image.png'), str(d / 'zones.png'),
                        str(d / 'alpha.png')], check=True, capture_output=True)
        a = f32(Image.open(d / 'alpha.png'))
    # Sur une forme fine, ViTMatte prend la lueur autour d'un trait pâle (un rond de ciel peint autour de filets de vent
    # devenait une tache pleine) : il n'y dépasse pas ce que montre le relief, qui suit le trait lui-même.
    thin = thin_parts(m, band * W) & (tri == 128)
    a = np.where(thin, np.minimum(a, relief_alpha(dev)), a)
    return np.where(tri == 255, 1, np.where(tri == 0, 0, a)).astype(np.float32)


def composite(lay, dx=0., dy=0.):
    """La carte rendue comme dans la page, inclinée : dx, dy entre -1 et 1 (le personnage glisse de 1 %, le fond de
    0,5 % dans l'autre sens)."""
    import cv2
    H, W = lay['b'].shape[:2]
    sh = lambda a, k: cv2.warpAffine(a, np.float32([[1, 0, dx * k * W], [0, 1, dy * k * W]]), (W, H),
                                     borderMode=cv2.BORDER_REPLICATE)
    b = sh(lay['b'], -.005)
    p = sh(lay['p'], .01)
    c = b * (1 - p[..., 3:]) + p[..., :3] * p[..., 3:]
    t = lay['t']
    return c * (1 - t[..., 3:]) + t[..., :3] * t[..., 3:]


# ------------------------------------------------------------------ le sceau translucide (en bas à gauche)

SEAL_BOX = (0, 760, 230, 960)  # x0, y0, x1, y1 en taille TPL
SEAL_R = 104  # rayon du sceau autour de (75, 902)


def _hp(g, r=4):
    import cv2
    return g - cv2.GaussianBlur(g, (0, 0), r)


def seal_template(tpl):
    """Opacité du sceau blanc translucide « 闪魂 SHINING SOUL » (taille TPL, 0 à 1). Même forme, même place sur toutes
    les cartes qui l'ont : sur chacune, le dessin sous le sceau est reconstitué (LaMa), l'opacité en est déduite
    (I = A (1 - α) + α, sceau blanc), puis médiane pondérée sur toutes les cartes, sans le texte de chacune (lignes du
    détecteur, larges : le texte blanc, aux mêmes lignes d'une carte à l'autre, passerait sinon dans la médiane)."""
    import cv2
    f = CACHE / 'sceau.npz'
    if f.exists():
        return np.load(f)['alpha']
    x0, y0, x1, y1 = SEAL_BOX
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disc = np.hypot(xx - 75, (yy - 902) * 1.0) < SEAL_R
    fc = CACHE / 'sceau-cartes.npz'
    if fc.exists():
        z = np.load(fc)
        Is, As, Ts = z['I'], z['A'], z['T']
    else:
        med = (tpl['m4'].astype(np.float32) + tpl['m3'].astype(np.float32)) / 510
        s0 = _hp(med.mean(-1))[y0:y1, x0:x1]
        strokes = (s0 > .012) & disc
        imgs = sorted(IMG.glob('GCG0*/*-C*(4)@2x.webp')) + sorted(IMG.glob('GCG0*/*-C*(3)@2x.webp'))
        Is, As, Ts = [], [], []
        for q in imgs:
            a = f32(Image.open(q).convert('RGB').resize(TPL, Image.BICUBIC))
            h = _hp(a.mean(-1))[y0:y1, x0:x1]
            score = (h * strokes).sum() / np.sqrt((h * h * disc).sum() * (s0 * s0 * strokes).sum() + 1e-9)
            if score < .25:
                continue
            m = np.zeros(a.shape[:2], np.float32)
            m[y0:y1, x0:x1] = dil(strokes, 3)
            rec = inpaint(a, m)
            Is.append(a[y0:y1, x0:x1]); As.append(rec[y0:y1, x0:x1])
            Ts.append(text_lines(rgb8(a))[y0:y1, x0:x1])
            print(f'\rsceau : {len(Is)} cartes', end='', flush=True)
        print()
        Is, As, Ts = np.stack(Is), np.stack(As), np.stack(Ts)
        np.savez_compressed(fc, I=Is, A=As, T=Ts)
    al = np.clip(((Is - As) / np.maximum(1 - As, .05)).mean(-1), -.2, 1)
    # Sans le texte de la carte, au pixel près : dans ses lignes (détecteur), l'encre sombre et le liseré blanc presque
    # opaque des caractères, grossis ; entre les caractères, le sceau reste visible et compte.
    inl = np.stack([dil(t > .1, 3) for t in Ts])
    ink = np.stack([dil((x < -.08) | (x > .75), 4) for x in al])
    wt = np.clip(1 - As.max(-1), 0, 1) ** 2 * ~(inl & ink)
    order = np.argsort(al, 0)
    sa = np.take_along_axis(al, order, 0)
    sw = np.take_along_axis(wt, order, 0)
    cw = np.cumsum(sw, 0)
    idx = (cw < cw[-1:] / 2).sum(0)
    alpha = np.take_along_axis(sa, np.minimum(idx, len(al) - 1)[None], 0)[0]
    alpha = np.where(cw[-1] > .5, alpha, 0)  # partout du texte (marques du bas) : rien à estimer, le texte le couvre
    # Ce qui reste du texte toujours au même endroit (crochets 【 des compétences, pastilles de coût) : bien plus opaque
    # que le sceau (.2 à .5), enlevé avec son liseré ; le sceau sous ces lignes reste dans le dessin.
    alpha = np.where(dil(alpha > .55, 3), 0, np.clip(alpha, 0, 1)) * disc
    alpha = np.where(drop_small(alpha > .06, 6), alpha, 0)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), .6)
    out = np.zeros(TPL[::-1], np.float32)
    out[y0:y1, x0:x1] = alpha
    np.savez_compressed(f, alpha=out, n=len(al))
    return out


def seal_on(a4, alpha_tpl):
    """Le sceau sur cette carte (taille de a4) si elle l'a, recalé ; sinon None."""
    import cv2
    H, W = a4.shape[:2]
    al = cv2.resize(alpha_tpl, (W, H), interpolation=cv2.INTER_LINEAR)
    sx, sy = W / TPL[0], H / TPL[1]
    x0, y0, x1, y1 = (round(v * k) for v, k in zip(SEAL_BOX, (sx, sy, sx, sy)))
    g = _hp(a4.mean(-1), 4 * sx)[y0:y1, x0:x1].astype(np.float32)
    t = _hp(al, 4 * sx)[y0:y1, x0:x1].astype(np.float32)
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(t, g, win)
    if abs(dx) > 8 * sx or abs(dy) > 8 * sy:
        dx = dy = 0
    al = cv2.warpAffine(al, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H))
    m = al > .03
    score = (g * _hp(al, 4 * sx)[y0:y1, x0:x1] * m[y0:y1, x0:x1]).sum() / np.sqrt(
        (g * g * m[y0:y1, x0:x1]).sum() * ((_hp(al, 4 * sx)[y0:y1, x0:x1] ** 2) * m[y0:y1, x0:x1]).sum() + 1e-9)
    return (al, score) if score > .3 else (None, score)
