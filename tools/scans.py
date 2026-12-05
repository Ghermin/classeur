"""Scans de vraies cartes, pour compléter l'étape 1 (carte sans texte) avec ce qui est vraiment sous les textes.

Le dos d'une carte de personnage est son illustration sans aucun texte, bord à bord : là où l'utilisateur a la carte,
son scan montre ce qu'ezremove a dû inventer sous les textes, la goutte des PV et le bandeau du nom.

    python tools/scans.py decoupe "<scan.png>"   # trouve les cartes du scan, les redresse, les reconnaît
    python tools/scans.py complete [<carte>...]  # remplit la zone des textes de l'étape 1 avec le scan
    python tools/scans.py greffe [<carte>...]    # les greffes (GREFFES) : une carte sans scan prend un morceau du scan
                                                 # d'une autre rareté du même personnage
    python tools/scans.py etat
    python tools/scans.py tout [<dossier>]     # tout d'un coup (dossier par défaut : Images/Numérisations) : les scans
                                               # pas encore vus, compléter, tools/base.py, tools/dos.py, planches revue-*.jpg

decoupe : les cartes (fond blanc du scanner) sont trouvées sur une copie réduite, puis découpées à pleine
résolution, débarrassées de la trame d'impression, redressées, rognées de l'ombre de leur bord et mises à 1376 × 1920 (2 × la carte de l'étape 1). Chacune
est reconnue (points SIFT) parmi les cartes sans texte de l'étape 1 ; écrite dans tools/.cache/scans/<carte>.png
(si un scan de meilleure résolution de la même carte n'y est pas déjà), et notée dans tools/.cache/scans/scans.tsv.
Les autres (dos commun, cartes pas encore passées à l'étape 1) : tools/.cache/scans/inconnues/.

complete : le scan est recalé sur la carte sans texte (homographie, points SIFT hors de la zone des textes), ses
couleurs ramenées à celles de la carte (polynôme du 2e degré appris autour de la zone, puis l'écart lent qui reste,
lissé) et débruité. Dans la zone des textes (<carte>.zone.png de l'étape 1) il ne remplace l'image d'ezremove que là
où elle s'est trompée (les deux diffèrent encore une fois lissées) ; partout ailleurs rien ne change. Sorties dans
tools/.cache/etapes/1-sans-texte/ : <carte>.scan.png (688 × 960) et <carte>.scan.jpg (planche : carte d'ezremove,
scan recalé, carte complétée, en rose ce que le scan a corrigé). L'agrandissement final : tools/base.py.
greffe : quand une carte n'a pas de scan, mais qu'un objet caché par les textes est le même dessin sur une autre rareté
scannée (le chapeau de Mona, R3 et R4), ce morceau est repris de la carte complétée par le scan : recalé sur les
points de l'objet (similitude), couleurs décalées sur la partie visible des deux, posé seulement dans la zone des
textes, là où il n'est pas le fond (sa couleur). Même sorties que complete.
Demande Pillow, numpy et opencv.
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
STEP1 = ROOT / 'tools' / '.cache' / 'etapes' / '1-sans-texte'
SCANS = ROOT / 'tools' / '.cache' / 'scans'
TSV = SCANS / 'scans.tsv'
SIZE = (688, 960)
BIG = (SIZE[0] * 2, SIZE[1] * 2)
DENOISE = 5  # force du débruitage du scan (fastNlMeans ; à 9, les détails pâles fondaient : le lotus de Ganyu)
GAP = .07  # écart (couleurs de 0 à 1, après lissage) au-delà duquel le scan corrige l'image d'ezremove
GROW = .04  # écart moindre, gardé s'il touche une zone corrigée (voir complete)
FINE = .09  # pareil pour les traits fins, vus de près
Image.MAX_IMAGE_PIXELS = None
# carte sans scan : (carte complétée par un scan, zone où se trouvent les points de l'objet, zone à reprendre,
# un coin de fond), en pixels de la carte sans texte (688 × 960)
GREFFES = {
    'GCG01B-C005(4)': ('GCG01B-C005(3)', (100, 100, 450, 330), (215, 30, 330, 160), (330, 40, 420, 100)),  # la pointe du chapeau de Mona
}


def sift():
    return cv2.SIFT_create(nfeatures=4000)


def gray(a, width):
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA)


def matches(da, db, ratio=.75):
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return []
    m = cv2.BFMatcher().knnMatch(da, db, k=2)
    return [p[0] for p in m if len(p) == 2 and p[0].distance < ratio * p[1].distance]


def homography(ka, da, kb, db):
    good = matches(da, db)
    if len(good) < 12:
        return None, 0
    a = np.float32([ka[g.queryIdx].pt for g in good])
    b = np.float32([kb[g.trainIdx].pt for g in good])
    H, inl = cv2.findHomography(a, b, cv2.RANSAC, 3.0)
    return H, int(inl.sum()) if inl is not None else 0


# ------------------------------------------------------------------ découpe

def find_cards(a, dpi):
    """Les cartes d'un scan (tableau RGB) : liste de (centre, (w, h), angle) en pixels du scan."""
    f = 8
    small = cv2.resize(a, (a.shape[1] // f, a.shape[0] // f), interpolation=cv2.INTER_AREA)
    dist = (255 - small.astype(np.int16)).max(2)
    m = (dist > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))  # (pas de fermeture : elle collait les cartes)
    card_px = (63 / 25.4 * dpi / f) * (88 / 25.4 * dpi / f)  # aire d'une carte sur la copie réduite
    out = []
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    for i in range(1, n):
        for piece in split(lab == i, card_px, dist):
            x, y, w, h = cv2.boundingRect(piece)
            pad = 12
            x0, y0 = max(0, (x - pad) * f), max(0, (y - pad) * f)
            x1, y1 = min(a.shape[1], (x + w + pad) * f), min(a.shape[0], (y + h + pad) * f)
            keep = cv2.dilate(piece, np.ones((5, 5), np.uint8))  # la carte seule, sans sa voisine collée
            keep = cv2.resize(keep, (a.shape[1] // f * f, a.shape[0] // f * f), interpolation=cv2.INTER_NEAREST)
            keep = np.pad(keep, ((0, a.shape[0] - keep.shape[0]), (0, a.shape[1] - keep.shape[1])))
            out.append(((x0, y0, x1, y1), card_rect(a[y0:y1, x0:x1], keep[y0:y1, x0:x1])))
    return out


def split(mask, card_px, dist):
    """Les cartes d'une tache (copie réduite) : une seule, ou plusieurs cartes qui se touchent (à éviter au scan :
    laisser un peu de blanc entre elles). Celles-ci se coupent le long de leur grand côté, là où la tache est la plus
    claire (la ligne où elles se touchent, souvent une ombre grise qui ne les sépare pas du fond : dist, l'écart au
    blanc ; dans le tiers du milieu) ; recommencé tant qu'il reste une tache de plus
    d'une carte."""
    mask = mask.astype(np.uint8)
    todo, pieces = [mask], []
    while todo:
        m = todo.pop()
        area = int(m.sum())
        if area < .6 * card_px:
            continue
        if area < 1.4 * card_px:
            pieces.append(m)
            continue
        x, y, w, h = cv2.boundingRect(m)
        axis = 0 if w >= h else 1  # 0 : côte à côte (coupe verticale), 1 : l'une sur l'autre
        prof = (dist[y:y + h, x:x + w] * m[y:y + h, x:x + w]).sum(axis)
        n = len(prof)
        lo, hi = n // 3, n - n // 3
        cut = lo + int(np.argmin(prof[lo:hi]))
        a, b = m.copy(), m.copy()
        if axis == 0:
            a[:, x + cut:] = 0
            b[:, :x + cut] = 0
        else:
            a[y + cut:] = 0
            b[:y + cut] = 0
        todo += [a, b]
    return pieces


def card_rect(a, keep=None):
    m = ((255 - a.astype(np.int16)).max(2) > 45).astype(np.uint8)
    if keep is not None:
        m &= keep
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (cx, cy), (w, h), ang = cv2.minAreaRect(max(cs, key=cv2.contourArea))
    if w > h:
        w, h, ang = h, w, ang - 90
    return (cx, cy), (w, h), ang


def straighten(a, rect, dpi):
    """La carte redressée, rognée de l'ombre de son bord (45 px à 1200 dpi), à 1376 × 1920. Avant d'être réduite, la
    trame d'impression (points de ~5 px à 1200 dpi) est lissée : réduite telle quelle, elle fait du moiré."""
    sigma = 2.2 * dpi / 1200
    a = cv2.GaussianBlur(a, (0, 0), sigma)
    (cx, cy), (w, h), ang = rect
    trim = 45 * dpi / 1200
    w, h = w - 2 * trim, h - 2 * trim
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1)
    M[:, 2] += (w / 2 - cx, h / 2 - cy)
    card = cv2.warpAffine(a, M, (round(w), round(h)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(card, BIG, interpolation=cv2.INTER_AREA)


def references():
    """Les cartes sans texte de l'étape 1 : points SIFT sur leur copie à 344 px."""
    s, refs = sift(), {}
    for p in sorted(STEP1.glob('*-C*(*).png')):
        k, d = s.detectAndCompute(gray(np.asarray(Image.open(p).convert('RGB')), 344), None)
        refs[p.stem] = (k, d)
    return refs


def identify(card, refs):
    k, d = sift().detectAndCompute(gray(card, 344), None)
    best = (None, 0)
    for stem, (kr, dr) in refs.items():
        _, n = homography(k, d, kr, dr)
        if n > best[1]:
            best = (stem, n)
    return best if best[1] >= 40 else (None, best[1])


def registry():
    if not TSV.exists():
        return {}
    with TSV.open(encoding='utf-8') as f:
        return {r['carte']: r for r in csv.DictReader(f, delimiter='\t')}


def save_registry(reg):
    with TSV.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, ['carte', 'dpi', 'scan', 'points'], delimiter='\t')
        w.writeheader()
        for k in sorted(reg):
            w.writerow(reg[k])


def decoupe(scan):
    scan = Path(scan)
    im = Image.open(scan)
    dpi = round(im.info.get('dpi', (300,))[0])
    a = np.asarray(im.convert('RGB'))
    refs, reg = references(), registry()
    (SCANS / 'inconnues').mkdir(parents=True, exist_ok=True)
    for i, (box, rect) in enumerate(find_cards(a, dpi)):
        x0, y0, x1, y1 = box
        card = straighten(a[y0:y1, x0:x1], rect, dpi)
        stem, n = identify(card, refs)
        if stem is None:
            out = SCANS / 'inconnues' / f'{scan.stem}-{i}.png'
            print(f'carte {i} : pas reconnue ({n} points), {out.relative_to(ROOT)}')
        elif stem in reg and int(reg[stem]['dpi']) > dpi:
            print(f'carte {i} : {stem} ({n} points), déjà là à {reg[stem]["dpi"]} dpi')
            continue
        else:
            out = SCANS / f'{stem}.png'
            reg[stem] = {'carte': stem, 'dpi': dpi, 'scan': scan.name, 'points': n}
            print(f'carte {i} : {stem} ({n} points, {dpi} dpi)')
        Image.fromarray(card).save(out, optimize=True)
    save_registry(reg)


# ------------------------------------------------------------------ remplissage

def poly(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return np.stack([np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, r * b, g * b], -1)


def refine(o, zone, warped, valid):
    """Le recalage d'ensemble dérive un peu aux bords de la carte (la lune de Sara : 20 px trop bas) : chaque morceau
    de la zone (bandeau, goutte, bloc du bas…) est recalé à part (ECC, déplacement puis affine) sur ce qui l'entoure."""
    go = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gw = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY).astype(np.float32)
    n, lab = cv2.connectedComponents(cv2.dilate(zone.astype(np.uint8), np.ones((15, 15), np.uint8)))
    out, ok = warped.copy(), valid.copy()
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    for i in range(1, n):
        part = (lab == i).astype(np.uint8)
        ring = (cv2.dilate(part, np.ones((61, 61), np.uint8)) > 0) & (part == 0) & valid
        if ring.sum() < 2000:
            continue
        W = np.eye(2, 3, dtype=np.float32)
        try:
            for motion in (cv2.MOTION_TRANSLATION, cv2.MOTION_AFFINE):
                _, W = cv2.findTransformECC(go, gw, W, motion, crit, ring.astype(np.uint8), 5)
        except cv2.error:
            continue
        if np.abs(W[:, 2]).max() > 40 or np.abs(W[:, :2] - np.eye(2)).max() > .1:
            continue
        flags = cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP
        here = cv2.dilate(part, np.ones((31, 31), np.uint8)) > 0
        out[here] = cv2.warpAffine(warped, W, SIZE, flags=flags, borderMode=cv2.BORDER_REPLICATE)[here]
        v = cv2.warpAffine(valid.astype(np.uint8) * 255, W, SIZE, flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP) > 127
        ok[here] = v[here]
    return out, ok


def complete(stem):
    o = np.asarray(Image.open(STEP1 / f'{stem}.png').convert('RGB'))
    zone = np.asarray(Image.open(STEP1 / f'{stem}.zone.png')) > 127
    sc = np.asarray(Image.open(SCANS / f'{stem}.png').convert('RGB'))
    s = sift()
    avoid = (cv2.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8) * 255
    ko, do = s.detectAndCompute(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), avoid)
    small = cv2.resize(sc, SIZE, interpolation=cv2.INTER_AREA)
    ks, ds = s.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), None)
    H, n = homography(ks, ds, ko, do)
    if H is None or n < 40:
        print(f'{stem} : scan pas recalé ({n} points), carte laissée telle quelle')
        return False
    warped = cv2.warpPerspective(small, H, SIZE, flags=cv2.INTER_CUBIC)
    valid = cv2.warpPerspective(np.full(small.shape[:2], 255, np.uint8), H, SIZE) > 250
    valid = cv2.erode(valid.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    warped, valid = refine(o, zone, warped, valid)

    # Couleurs : polynôme appris dans un anneau autour de la zone (hors de la zone, où carte et scan se voient tous deux).
    of, wf = o.astype(np.float32) / 255, warped.astype(np.float32) / 255
    ring = (cv2.dilate(zone.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & ~zone & valid
    X, Y = poly(wf[ring]), of[ring]
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)
    mapped = np.clip(poly(wf) @ coef, 0, 1)
    # Ce qui reste d'écart (lent : lumière du scanner, vernis) : lissé hors de la zone, prolongé dedans.
    known = (~zone & valid).astype(np.float32)
    diff = (of - mapped) * known[..., None]
    sig = 18
    num = cv2.GaussianBlur(diff, (0, 0), sig)
    den = cv2.GaussianBlur(known, (0, 0), sig)[..., None]
    mapped = np.clip(mapped + num / np.maximum(den, 1e-3) * (den > .02), 0, 1)

    # Le grain du papier et du vernis, que les couleurs ramenées accentuent : débruité (les aplats restent nets).
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    mapped = cv2.fastNlMeansDenoisingColored(u8(mapped), None, DENOISE, DENOISE, 7, 21).astype(np.float32) / 255

    # Le scan ne remplace l'image d'ezremove que là où elle s'est trompée : où, en lissant le grain, les deux diffèrent
    # encore (une forme inventée, un trait absent ou ailleurs). Ailleurs, l'image d'ezremove, plus propre, reste.
    lo = lambda x: cv2.GaussianBlur(x, (0, 0), 2.5)
    gap = np.abs(lo(mapped) - lo(of)).max(-1)
    wrong = ((gap > GAP) & zone & valid).astype(np.uint8)
    wrong = cv2.morphologyEx(wrong, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Et ce qui y touche avec un écart moindre (> GROW) : une forme sombre proche du fond, dont ezremove n'a laissé
    # qu'un morceau (la pointe du chapeau de Mona sous le bandeau, bleu nuit sur ciel violet).
    near = ((gap > GROW) & zone & valid).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(near | wrong)
    wrong = np.isin(lab, np.unique(lab[wrong > 0])).astype(np.uint8) & (lab > 0)
    # Les traits fins (un reste du liseré du bandeau) : le lissage les efface, on les cherche aussi de près.
    fine = ((np.abs(cv2.GaussianBlur(mapped, (0, 0), .8) - cv2.GaussianBlur(of, (0, 0), .8)).max(-1) > FINE)
            & zone & valid).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(fine)
    wrong |= np.isin(lab, 1 + np.nonzero(st[1:, 4] >= 25)[0]).astype(np.uint8)
    wrong = cv2.dilate(wrong, np.ones((9, 9), np.uint8)) & zone & valid
    soft = cv2.GaussianBlur(wrong.astype(np.float32), (0, 0), 2)[..., None] * zone[..., None]
    # Au bord de ce que le scan couvre (le dos est un peu décalé : il manque souvent une bande en haut), fondu sur
    # 12 px plutôt qu'une coupure nette (elle se voyait en travers de la lune de Sara).
    soft *= np.clip(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5) / 12, 0, 1)[..., None]
    out = of * (1 - soft) + mapped * soft
    err = np.abs(of - mapped).mean(-1)[ring]
    print(f'{stem} : {n} points, écart moyen autour de la zone {err.mean():.3f} ; zone couverte par le scan '
          f'{(zone & valid).sum() / max(zone.sum(), 1):.0%}, corrigée par le scan {wrong.sum() / max(zone.sum(), 1):.0%}')
    Image.fromarray(u8(out)).save(STEP1 / f'{stem}.scan.png', optimize=True)
    vis = of * (1 - .5 * soft) + .5 * soft * np.array([1, .2, .5])
    sheet = np.concatenate([of, mapped, out, vis], 1)
    Image.fromarray(u8(sheet)).save(STEP1 / f'{stem}.scan.jpg', quality=88)
    return True


def greffe(stem):
    src, obj, take, bg = GREFFES[stem]
    o = np.asarray(Image.open(STEP1 / f'{stem}.png').convert('RGB'))
    zone = np.asarray(Image.open(STEP1 / f'{stem}.zone.png')) > 127
    a = np.asarray(Image.open(STEP1 / f'{src}.scan.png').convert('RGB'))
    s = sift()
    region = np.zeros(zone.shape, np.uint8)
    region[obj[1]:obj[3], obj[0]:obj[2]] = 255
    ka, da = s.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), region)
    ko, do = s.detectAndCompute(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), region)
    m = matches(da, do, .8)
    A, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in m]),
                                         np.float32([ko[x.trainIdx].pt for x in m]), ransacReprojThreshold=3)
    n = int(inl.sum()) if A is not None else 0
    if n < 15:
        print(f'{stem} : greffe pas recalée ({n} points)')
        return False
    of = o.astype(np.float32)
    w = cv2.warpAffine(a, A, SIZE, flags=cv2.INTER_CUBIC).astype(np.float32)
    sky = np.median(of[bg[1]:bg[3], bg[0]:bg[2]].reshape(-1, 3), 0)
    box = np.zeros(zone.shape, bool)
    box[take[1]:take[3], take[0]:take[2]] = True
    # Couleurs : décalage moyen sur l'objet visible des deux côtés (sous la zone).
    seen = box & ~zone & (np.abs(of - sky).max(-1) > 14) & (np.abs(w - sky).max(-1) > 14)
    keep = ((np.abs(cv2.GaussianBlur(w, (0, 0), 1.5) - sky).max(-1) > 14) & zone & box).astype(np.uint8)
    w += (of[seen] - w[seen]).mean(0)
    k, lab, st, _ = cv2.connectedComponentsWithStats(keep)
    keep = cv2.morphologyEx(np.isin(lab, 1 + np.nonzero(st[1:, 4] > 30)[0]).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8))
    soft = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.2)[..., None]
    out = np.clip(of * (1 - soft) + w * soft, 0, 255) / 255
    print(f'{stem} : greffe de {src} ({n} points), {keep.sum()} px repris')
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    Image.fromarray(u8(out)).save(STEP1 / f'{stem}.scan.png', optimize=True)
    of, w = of / 255, np.clip(w / 255, 0, 1)
    vis = of * (1 - .5 * soft) + .5 * soft * np.array([1, .2, .5])
    Image.fromarray(u8(np.concatenate([of, w, out, vis], 1))).save(STEP1 / f'{stem}.scan.jpg', quality=88)
    return True


def revue(stems):
    """Planches de contrôle tools/.cache/scans/revue-<n>.jpg, 4 cartes par planche : carte d'ezremove, carte complétée,
    en rose ce que le scan a corrigé (tirées des planches <carte>.scan.jpg)."""
    for old in SCANS.glob('revue-*.jpg'):
        old.unlink()
    rows = []
    for stem in stems:
        p = STEP1 / f'{stem}.scan.jpg'
        if not p.exists():
            continue
        a = np.asarray(Image.open(p))
        w = SIZE[0]
        row = np.concatenate([a[:, :w], a[:, 2 * w:3 * w], a[:, 3 * w:]], 1)
        row = cv2.resize(row, (row.shape[1] // 2, row.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.putText(row, stem, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2, cv2.LINE_AA)
        rows.append(row)
    for i in range(0, len(rows), 4):
        Image.fromarray(np.concatenate(rows[i:i + 4], 0)).save(SCANS / f'revue-{i // 4 + 1}.jpg', quality=85)
    return (len(rows) + 3) // 4


def tout(folder):
    """Tout d'un coup : les scans pas encore vus du dossier, puis les cartes à compléter, leur image de base, les dos."""
    seen_file = SCANS / 'vus.tsv'
    seen = set(seen_file.read_text(encoding='utf-8').splitlines()) if seen_file.exists() else set()
    for p in sorted(Path(folder).glob('*.png')):
        key = f'{p.name}\t{p.stat().st_size}'
        if p.stat().st_size and key not in seen:
            print(f'== {p.name}')
            decoupe(p)
            seen.add(key)
            seen_file.write_text(''.join(f'{k}\n' for k in sorted(seen)), encoding='utf-8')
    todo = [s for s in sorted(registry()) if not (STEP1 / f'{s}.scan.png').exists()
            or (STEP1 / f'{s}.scan.png').stat().st_mtime < (SCANS / f'{s}.png').stat().st_mtime]
    done = [s for s in todo if complete(s)]
    done += [s for s, g in GREFFES.items() if (not (STEP1 / f'{s}.scan.png').exists() or g[0] in done) and greffe(s)]
    import base
    import dos
    base.main()
    dos.main()
    n = revue(done)
    print(f'{len(done)} cartes complétées ; planches de contrôle : tools/.cache/scans/revue-1..{n}.jpg' if n else 'rien de nouveau')


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'decoupe':
        for a in args:
            decoupe(a)
    elif cmd == 'complete':
        for stem in args or sorted(registry()):
            complete(stem)
    elif cmd == 'greffe':
        for stem in args or GREFFES:
            greffe(stem)
    elif cmd == 'tout':
        tout(args[0] if args else Path.home() / 'Pictures' / 'Numérisations')
    elif cmd == 'etat':
        for stem, r in sorted(registry().items()):
            done = (STEP1 / f'{stem}.scan.png').exists()
            print(f'{stem}\t{r["dpi"]} dpi\t{r["scan"]}\t{"complétée" if done else "à compléter"}')


if __name__ == '__main__':
    main()
