"""Scans de vraies cartes, pour compléter l'étape 1 (carte sans texte) avec ce qui est vraiment sous les textes.

Le dos d'une carte de personnage est son illustration sans aucun texte, bord à bord : là où l'utilisateur a la carte,
son scan montre ce qu'ezremove a dû inventer sous les textes, la goutte des PV et le bandeau du nom.

    python tools/scans.py decoupe "<scan.png>"   # trouve les cartes du scan, les redresse, les reconnaît
    python tools/scans.py complete [<carte>...]  # remplit la zone des textes de l'étape 1 avec le scan
    python tools/scans.py sous-textes <carte>... # la vraie carte sous toute la zone des textes, texture de la carte
                                                 # (voir sous_textes ; à choisir à la revue : tools/choix.py)
    python tools/scans.py greffe [<carte>...]    # les greffes (GREFFES) : une carte sans scan prend un morceau du scan
                                                 # d'une autre rareté du même personnage
    python tools/scans.py retouche [<carte>...]  # RETOUCHES (objet ajouté : couleurs et contour de la carte) et LUNES
                                                 # (astre rond derrière la zone, redessiné rond)
    python tools/scans.py etat
    python tools/scans.py tout [<dossier>]     # tout d'un coup (dossier par défaut : Images/Numérisations) : les scans
                                               # pas encore vus, compléter, tools/base.py, tools/dos.py, planches revue-*.jpg

decoupe : les cartes (fond blanc du scanner) sont trouvées sur une copie réduite, puis découpées à pleine
résolution, débarrassées de la trame d'impression, redressées, rognées de l'ombre de leur bord et mises à 1376 × 1920 (2 × la carte de l'étape 1). Chacune
est reconnue (points SIFT) parmi les cartes sans texte de l'étape 1 ; écrite dans tools/.cache/scans/<carte>.png
(si un scan de meilleure résolution de la même carte n'y est pas déjà), et notée dans tools/.cache/scans/scans.tsv.
Les autres (dos commun, cartes pas encore passées à l'étape 1) : tools/.cache/scans/inconnues/.
Une face avant (l'utilisateur a les R1 : leur face montre les mêmes textes que les R3 / R4, au même endroit) est
reconnue à son cadre et à son bloc de texte (plus ressemblants à la R1 qu'au dos), remise à l'endroit : gardée à part, seulement pour les
textes, dans tools/.cache/scans/faces/<numéro>(1).png (2752 × 3840, trame à peine lissée), registre faces.tsv ; le
scan du dos de la carte n'est pas touché.

complete : le scan est recalé sur la carte sans texte (homographie, points SIFT hors de la zone des textes), ses
couleurs ramenées à celles de la carte (polynôme du 2e degré appris autour de la zone, puis l'écart lent qui reste,
lissé) et débruité. Dans la zone des textes (<carte>.zone.png de l'étape 1) il remplace toujours la goutte des PV et
le bandeau du nom (élargis), et ailleurs l'image d'ezremove seulement là où elle s'est trompée (les deux diffèrent
encore une fois lissées) ; partout ailleurs rien ne change. Sorties dans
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
FACES = SCANS / 'faces'  # faces avant (des R1 : l'utilisateur a les R1), seulement pour les textes ; les dos restent les dos
FACES_TSV = FACES / 'faces.tsv'
FACE_SIZE = (2752, 3840)  # 4 × la carte de l'étape 1 : les petits caractères gardent leur détail
SIZE = (688, 960)
BIG = (SIZE[0] * 2, SIZE[1] * 2)
DENOISE = 5  # force du débruitage du scan (fastNlMeans ; à 9, les détails pâles fondaient : le lotus de Ganyu)
GAP = .07  # écart (couleurs de 0 à 1, après lissage) au-delà duquel le scan corrige l'image d'ezremove
GROW = .04  # écart moindre, gardé s'il touche une zone corrigée (voir complete)
FINE = .09  # pareil pour les traits fins, vus de près
SHARP = .8  # netteté rendue au scan (masque flou, 1,2 px)
Image.MAX_IMAGE_PIXELS = None
# carte sans scan : (carte complétée par un scan, zone où se trouvent les points de l'objet, zone à reprendre,
# un coin de fond), en pixels de la carte sans texte (688 × 960)
GREFFES = {
    'GCG01B-C005(4)': ('GCG01B-C005(3)', (100, 100, 450, 330), (215, 30, 330, 160), (330, 40, 420, 100)),  # la pointe du chapeau de Mona
}
# cartes où le scan ne remplace la goutte et le bandeau que là où l'image sans texte s'est trompée (comme les autres
# zones), si imposé il y laisse leur contour en plus clair (Keqing R4 partant du Text Remover : réglé par sa repasse GPT)
SANS_FORCER = set()
# un astre rond derrière la zone (un point dedans) : son bord y est redessiné rond, voir lune
LUNES = {
    'GCG01B-C009(3)': (380, 160),  # la lune derrière Sara : celle du dos n'est pas tout à fait au même endroit
}
# retouche d'un objet ajouté dans la zone (par le scan ou une greffe) pour qu'il ait l'air de la carte : (zone de
# l'objet, un coin de fond, carte dont prendre la couleur de ses petits morceaux - le losange -, prise telle quelle si
# elle les montre, sinon ses couleurs). Voir retouche.
RETOUCHES = {
    'GCG01B-C005(3)': ((215, 20, 330, 160), (330, 40, 420, 100), 'GCG01B-C005(4)'),  # la pointe du chapeau de Mona
    'GCG01B-C005(4)': ((215, 30, 330, 160), (330, 40, 420, 100), 'GCG01B-C005(4)'),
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


def is_front(card, stem):
    """Face avant ou dos ? La carte redressée est recalée sur la R1 (cadre, rectangle du texte, textes) et sur
    l'illustration sans texte (le dos : bord à bord, sans texte) ; sur la bande du bord et le bloc de texte, la
    ressemblance à chacune (corrélation normalisée : insensible aux tons du scan, plus ternes) et le nombre de points
    SIFT en commun. Rend (face avant ?, score, retournée ?) ; score > 0 : face avant (marge mesurée sur les 9 faces et
    les 21 dos du booster 1 : faces ≥ 0,19, dos ≤ -0,23)."""
    cid = stem.split('(')[0]
    r1p = ROOT / 'img' / cid.split('-')[0] / f'{cid}(1).webp'
    if not r1p.exists():
        return False, None, False
    g = gray(card, 344)
    s = sift()
    k, d = s.detectAndCompute(g, None)
    res = []
    for ref in (np.asarray(Image.open(r1p).convert('RGB')), np.asarray(Image.open(STEP1 / f'{stem}.png').convert('RGB'))):
        gr = gray(ref, 344)
        kr, dr = s.detectAndCompute(gr, None)
        H, n = homography(k, d, kr, dr)
        if H is None:
            res.append((-1., 1, False))
            continue
        w = cv2.warpPerspective(g, H, gr.shape[::-1], flags=cv2.INTER_AREA).astype(np.float32)
        b = round(.06 * gr.shape[1])
        band = np.zeros(gr.shape, bool)
        band[:b], band[-b:], band[:, :b], band[:, -b:] = True, True, True, True
        band[round(.66 * gr.shape[0]):round(.93 * gr.shape[0]), b:-b] = True  # le bloc de texte
        m = band & (cv2.warpPerspective(np.full(g.shape, 255, np.uint8), H, gr.shape[::-1]) > 250)
        x, y = w[m] - w[m].mean(), gr[m].astype(np.float32) - gr[m].mean()
        ncc = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-6))
        res.append((ncc, max(n, 1), H[0, 0] < 0))  # (une carte à l'envers : H tourne d'un demi-tour)
    score = res[0][0] - res[1][0] + .5 * np.log(res[0][1] / res[1][1])
    return score > 0, float(score), res[0][2]


def straighten_face(a, rect, dpi):
    """La face avant redressée, à FACE_SIZE, la trame à peine lissée (les textes noirs sont imprimés pleins)."""
    a = cv2.GaussianBlur(a, (0, 0), .9 * dpi / 1200)
    (cx, cy), (w, h), ang = rect
    trim = 45 * dpi / 1200
    w, h = w - 2 * trim, h - 2 * trim
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1)
    M[:, 2] += (w / 2 - cx, h / 2 - cy)
    card = cv2.warpAffine(a, M, (round(w), round(h)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(card, FACE_SIZE, interpolation=cv2.INTER_AREA if card.shape[1] > FACE_SIZE[0] else cv2.INTER_CUBIC)


def faces():
    if not FACES_TSV.exists():
        return {}
    with FACES_TSV.open(encoding='utf-8') as f:
        return {r['carte']: r for r in csv.DictReader(f, delimiter='	')}


def save_faces(reg):
    FACES.mkdir(parents=True, exist_ok=True)
    with FACES_TSV.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, ['carte', 'dpi', 'scan', 'score'], delimiter='	')
        w.writeheader()
        for k in sorted(reg):
            w.writerow(reg[k])


def decoupe(scan):
    scan = Path(scan)
    im = Image.open(scan)
    dpi = round(im.info.get('dpi', (300,))[0])
    a = np.asarray(im.convert('RGB'))
    refs, reg, freg = references(), registry(), faces()
    (SCANS / 'inconnues').mkdir(parents=True, exist_ok=True)
    for i, (box, rect) in enumerate(find_cards(a, dpi)):
        x0, y0, x1, y1 = box
        card = straighten(a[y0:y1, x0:x1], rect, dpi)
        stem, n = identify(card, refs)
        front, score, flipped = is_front(card, stem) if stem else (False, None, False)
        if front:
            # une face avant (R1) : seulement pour les textes, à part ; le scan du dos de la carte n'est pas touché
            fid = stem.split('(')[0] + '(1)'
            if fid in freg and int(freg[fid]['dpi']) > dpi:
                print(f'carte {i} : face avant de {fid}, déjà là à {freg[fid]["dpi"]} dpi')
                continue
            FACES.mkdir(parents=True, exist_ok=True)
            face = straighten_face(a[y0:y1, x0:x1], rect, dpi)
            if flipped:
                face = np.ascontiguousarray(face[::-1, ::-1])
            Image.fromarray(face).save(FACES / f'{fid}.png', optimize=True)
            freg[fid] = {'carte': fid, 'dpi': dpi, 'scan': scan.name, 'score': f'{score:.2f}'}
            save_faces(freg)
            print(f'carte {i} : face avant de {fid} ({n} points, score {score:.2f}{", retournée" if flipped else ""}, {dpi} dpi)')
            continue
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
    # Ce qui reste d'écart (lent : lumière du scanner, vernis) : lissé hors de la zone, prolongé dedans, chaque couleur
    # depuis les pixels voisins de la même couleur (sinon le ciel, autour en majorité, assombrissait la pointe bleue
    # du chapeau de Mona) ; à défaut de voisins de sa couleur, depuis tous.
    known = (~zone & valid).astype(np.float32)
    diff = (of - mapped) * known[..., None]
    sig = 18
    num = cv2.GaussianBlur(diff, (0, 0), sig)
    den = cv2.GaussianBlur(known, (0, 0), sig)[..., None]
    slow = num / np.maximum(den, 1e-3) * (den > .02)
    sample = mapped[ring][::max(1, int(ring.sum()) // 20000)].astype(np.float32)
    _, _, centers = cv2.kmeans(sample, 10, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3), 3,
                               cv2.KMEANS_PP_CENTERS)
    w = np.exp(-((mapped[..., None, :] - centers) ** 2).sum(-1) / (2 * .05 ** 2))  # (h, w, k) : proche de chaque couleur
    w /= w.sum(-1, keepdims=True) + 1e-6
    cnum, cden = np.zeros_like(mapped), np.zeros(zone.shape, np.float32)
    for k in range(len(centers)):
        wk = w[..., k]
        cnum += wk[..., None] * cv2.GaussianBlur(diff * wk[..., None], (0, 0), 30)
        cden += wk * cv2.GaussianBlur(known * wk, (0, 0), 30)
    trust = np.clip(cden / .02, 0, 1)[..., None]
    mapped = np.clip(mapped + trust * cnum / np.maximum(cden, 1e-6)[..., None] + (1 - trust) * slow, 0, 1)

    # Le grain du papier et du vernis, que les couleurs ramenées accentuent : débruité (les aplats restent nets).
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    mapped = cv2.fastNlMeansDenoisingColored(u8(mapped), None, DENOISE, DENOISE, 7, 21).astype(np.float32) / 255
    # Les traits redevenus nets (le lissage de la trame les a adoucis : le contour sombre du chapeau de Mona).
    mapped = np.clip(mapped + SHARP * (mapped - cv2.GaussianBlur(mapped, (0, 0), 1.2)), 0, 1)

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
    # La goutte des PV et le bandeau du nom (élargis comme dans sans_texte) : toujours le scan, le vrai dessin de ce
    # qu'ils cachaient (l'image générée y invente le plus : la main de Sucrose, l'aile de l'aigle de Diluc).
    import sans_texte
    card = sans_texte.f32(ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp')
    _, frm = sans_texte.text_masks(stem, card)
    X = np.ones((SIZE[1], 1)) * np.arange(SIZE[0])[None, :] / SIZE[0]
    drop, banner = sans_texte.shapes(cv2.resize(frm, SIZE, interpolation=cv2.INTER_LINEAR), X)
    forms = cv2.dilate(drop, sans_texte.disk(26)) | cv2.dilate(banner, sans_texte.disk(17))
    if stem in SANS_FORCER:
        forms[:] = 0
    wrong = cv2.dilate(wrong, np.ones((9, 9), np.uint8)) | forms
    wrong = wrong & zone & valid
    # Le ton du scan raccordé à ce qui entoure ce qu'il remplace (sinon le contour de la goutte et du bandeau se
    # devine, plus clair ou plus sombre : Keqing R4) : l'écart lent, mesuré sur un anneau de 12 px autour, prolongé
    # dedans et fondu vers le centre.
    ring_w = ((cv2.dilate(wrong, np.ones((25, 25), np.uint8)) > 0) & (wrong == 0) & valid).astype(np.float32)
    dw = cv2.GaussianBlur((of - mapped) * ring_w[..., None], (0, 0), 6)
    nw = cv2.GaussianBlur(ring_w, (0, 0), 6)
    corr = np.zeros_like(mapped)
    for s_ in (60, 20):  # (de loin, puis de près là où l'anneau est proche)
        n_ = cv2.GaussianBlur(nw, (0, 0), s_)[..., None]
        corr = np.where(n_ > .01, cv2.GaussianBlur(dw, (0, 0), s_) / np.maximum(n_, 1e-4), corr)
    mapped = np.clip(mapped + corr * (wrong > 0)[..., None], 0, 1)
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


def sous_textes(stem):
    """La vraie carte sous toute la zone des textes (pas seulement là où l'image sans texte s'est trompée), avec la
    texture de la carte : le scan débruité est ramené à la résolution d'origine des cartes (344 px) puis agrandi par le
    même modèle que les @2x (tools/base.py, realesrgan-x4plus-anime), recalé (comme complete), ses couleurs calées sur
    toute la carte hors des textes (polynôme, puis l'écart lent couleur par couleur) ; posé dans la zone des textes
    élargie de 2 px, fondu de 1,5 px (12 px au bord de ce que le scan couvre). Hors des textes, la carte telle quelle.
    Validé sur Ganyu R3 (2026-12-06). Sorties : <carte>.sous-textes.png (688 × 960) et .sous-textes.jpg (planche :
    carte, scan recalé, résultat), dans tools/.cache/etapes/1-sans-texte/."""
    import base
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8)
    o = np.asarray(Image.open(STEP1 / f'{stem}.png').convert('RGB'))
    zone = np.asarray(Image.open(STEP1 / f'{stem}.zone.png')) > 127
    sc = np.asarray(Image.open(SCANS / f'{stem}.png').convert('RGB'))
    den = cv2.fastNlMeansDenoisingColored(sc, None, 4, 4, 7, 21)
    s344 = cv2.resize(den, (SIZE[0] // 2, SIZE[1] // 2), interpolation=cv2.INTER_AREA)
    small = np.asarray(Image.fromarray(base.upscale(base.ART, [s344])[0]).resize(SIZE, Image.LANCZOS))
    s = sift()
    avoid = (cv2.dilate(zone.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.uint8) * 255
    ko, do = s.detectAndCompute(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), avoid)
    ks, ds = s.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), None)
    H, n = homography(ks, ds, ko, do)
    if H is None or n < 40:
        print(f'{stem} : scan pas recalé ({n} points)')
        return False
    warped = cv2.warpPerspective(small, H, SIZE, flags=cv2.INTER_CUBIC)
    valid = cv2.warpPerspective(np.full(small.shape[:2], 255, np.uint8), H, SIZE) > 250
    valid = cv2.erode(valid.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool)
    warped, valid = refine(o, zone, warped, valid)
    of, wf = o.astype(np.float32) / 255, warped.astype(np.float32) / 255
    known_m = ~cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & valid
    coef, *_ = np.linalg.lstsq(poly(wf[known_m]), of[known_m], rcond=None)
    mapped = np.clip(poly(wf) @ coef, 0, 1)
    known = known_m.astype(np.float32)
    diff = (of - mapped) * known[..., None]
    slow = cv2.GaussianBlur(diff, (0, 0), 18) / np.maximum(cv2.GaussianBlur(known, (0, 0), 18), 1e-3)[..., None]
    ring = (cv2.dilate(zone.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) & known_m
    sample = mapped[ring][::max(1, int(ring.sum()) // 20000)].astype(np.float32)
    _, _, centers = cv2.kmeans(sample, 10, None, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3), 3,
                               cv2.KMEANS_PP_CENTERS)
    w = np.exp(-((mapped[..., None, :] - centers) ** 2).sum(-1) / (2 * .05 ** 2))
    w /= w.sum(-1, keepdims=True) + 1e-6
    cnum, cden = np.zeros_like(mapped), np.zeros(zone.shape, np.float32)
    for k in range(len(centers)):
        wk = w[..., k]
        cnum += wk[..., None] * cv2.GaussianBlur(diff * wk[..., None], (0, 0), 30)
        cden += wk * cv2.GaussianBlur(known * wk, (0, 0), 30)
    trust = np.clip(cden / .02, 0, 1)[..., None]
    mapped = np.clip(mapped + trust * cnum / np.maximum(cden, 1e-6)[..., None] + (1 - trust) * slow, 0, 1)
    soft = cv2.GaussianBlur(cv2.dilate(zone.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)
    soft = (soft * np.clip(cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5) / 12, 0, 1))[..., None]
    out = of * (1 - soft) + mapped * soft
    err = np.abs(of - mapped).mean(-1)
    print(f'{stem} : {n} points, écart hors textes {err[known_m].mean():.3f}, autour {err[ring].mean():.3f} ; '
          f'zone couverte par le scan {(zone & valid).sum() / max(zone.sum(), 1):.0%}')
    Image.fromarray(u8(out)).save(STEP1 / f'{stem}.sous-textes.png', optimize=True)
    Image.fromarray(u8(np.concatenate([of, mapped, out], 1))).save(STEP1 / f'{stem}.sous-textes.jpg', quality=88)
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
    seen &= cv2.dilate(zone.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0  # juste sous la zone, au raccord
    keep = ((np.abs(cv2.GaussianBlur(w, (0, 0), 1.5) - sky).max(-1) > 14) & zone & box).astype(np.uint8)
    # Couleurs : l'écart au raccord, prolongé vers le haut (lissé, 10 px) ; plus loin, l'écart moyen.
    sf = seen.astype(np.float32)
    num = cv2.GaussianBlur((of - w) * sf[..., None], (0, 0), 10)
    den = cv2.GaussianBlur(sf, (0, 0), 10)[..., None]
    t = np.clip(den / .05, 0, 1)
    w += t * num / np.maximum(den, 1e-6) + (1 - t) * (of[seen] - w[seen]).mean(0)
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


def lune(stem):
    """Un astre rond derrière la zone (la lune de Sara) : le scan du dos l'a un peu ailleurs, son bord y faisait des
    crans. Le cercle est ajusté (RANSAC) sur son bord visible sur la carte, hors de la zone ; dans la zone, le long de
    ce cercle (±40 px), le fond (lune ou ciel, pas les cheveux ni les éclairs) reprend la couleur de la carte à la même
    distance du bord (médiane prise hors de la zone)."""
    hint = LUNES[stem]
    o = np.asarray(Image.open(STEP1 / f'{stem}.png').convert('RGB')).astype(np.float32)
    a = np.asarray(Image.open(STEP1 / f'{stem}.scan.png').convert('RGB')).astype(np.float32)
    zone = np.asarray(Image.open(STEP1 / f'{stem}.zone.png')) > 127
    _, lab = cv2.connectedComponents((o.mean(-1) > 170).astype(np.uint8))
    cs, _ = cv2.findContours((lab == lab[hint[1], hint[0]]).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    near = cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    pts = np.array([q for q in c if not near[q[1], q[0]] and 1 < q[0] < SIZE[0] - 2 and q[1] > 0]).astype(float)

    def fit(P):
        A = np.c_[2 * P[:, 0], 2 * P[:, 1], np.ones(len(P))]
        cx, cy, k = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        return cx, cy, np.sqrt(k + cx * cx + cy * cy)
    rng, best = np.random.default_rng(0), None
    for _ in range(500):
        cx, cy, r = fit(pts[rng.choice(len(pts), 3, replace=False)])
        inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < 1.5
        if best is None or inl.sum() > best.sum():
            best = inl
    cx, cy, r = fit(pts[best])
    yy, xx = np.mgrid[:SIZE[1], :SIZE[0]]
    d = np.hypot(xx - cx, yy - cy) - r  # < 0 dans l'astre
    W = 40
    band = (np.abs(d) < W) & zone
    # Gardés : les éclairs (violet vif), les cheveux (plus sombres que le ciel), les étoiles hors de l'astre.
    def fore(im):
        L = im.mean(-1)
        f = ((im[..., 2] - im[..., 1] > 70) & (L > 90) & (L < 215)) | (L < 35) | ((d > 3) & (L > 110))
        return cv2.dilate(f.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    keep = fore(a)
    # Couleur de la carte à la même distance du bord (pas de 1 px), prise sur ses pixels voisins (≈ 25 px) hors de
    # la zone : la lune n'est pas de la même couleur partout (blanche en haut, lavande en bas).
    bins = np.round(d).astype(int)
    known = ~near & ~fore(o)
    model = a.copy()
    for b in range(-W, W + 1):
        tgt = band & (bins == b)
        if not tgt.any():
            continue
        sel = (known & (np.abs(d - b) < 1.5)).astype(np.float32)
        num = cv2.GaussianBlur(o * sel[..., None], (0, 0), 25)
        den = cv2.GaussianBlur(sel, (0, 0), 25)
        ok = tgt & (den > 1e-3)
        model[ok] = num[ok] / den[ok][:, None]
    back = (band & ~keep).astype(np.float32)
    k = cv2.GaussianBlur(back, (0, 0), 1) * np.clip((W - np.abs(d)) / 10, 0, 1) * zone
    k = k[..., None]
    out = a * (1 - k) + model * k
    print(f'{stem} : lune, cercle ({cx:.0f}, {cy:.0f}) r {r:.0f} ({int(best.sum())} points du bord), {int(back.sum())} px redessinés')
    Image.fromarray(np.clip(out + .5, 0, 255).astype(np.uint8)).save(STEP1 / f'{stem}.scan.png', optimize=True)
    return True


def retouche(stem):
    """Un objet ajouté dans la zone, sur un fond uni (la pointe du chapeau de Mona) : le scan, adouci par le lissage de
    la trame, n'a ni le bord net ni le contour sombre des traits de la carte. Dans la zone de l'objet, son bord est
    redessiné net (à 4 × la taille, puis réduit), avec le contour de la carte (sa couleur prise sur le bord de l'objet
    hors de la zone, ex. (11, 15, 48)) ; ses petits morceaux (le losange) prennent la couleur de ceux de la carte de
    référence, ou ses pixels mêmes si elle les montre (le losange de la R4 passe devant le bandeau)."""
    box, bg, ref = RETOUCHES[stem]
    x0, y0, x1, y1 = box
    a = np.asarray(Image.open(STEP1 / f'{stem}.scan.png').convert('RGB')).astype(np.float32)
    zone = np.asarray(Image.open(STEP1 / f'{stem}.zone.png')) > 127
    front = np.asarray(Image.open(ROOT / 'img' / stem.split('-')[0] / f'{stem}@2x.webp').convert('RGB')
                       .resize(SIZE, Image.LANCZOS)).astype(np.float32)
    sky = np.median(a[bg[1]:bg[3], bg[0]:bg[2]].reshape(-1, 3), 0)
    dist = lambda im: np.abs(cv2.GaussianBlur(im, (0, 0), 1) - sky).max(-1)
    inbox = np.zeros(zone.shape, bool)
    inbox[y0:y1, x0:x1] = True
    warm = lambda im: (im[..., 0] > im[..., 2] + 15) & (dist(im) > 40)  # beige, doré : le losange
    bits = (warm(a) & inbox & zone).astype(np.uint8)
    bits = cv2.morphologyEx(bits, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    obj = ((dist(a) > 20) & inbox & (cv2.dilate(bits.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(obj)
    if n < 2:
        return False
    cone = lab == 1 + int(np.argmax(st[1:, 4]))

    # Couleur du contour : les pixels les plus sombres du bord de l'objet sur la carte, hors de la zone.
    seen = (dist(front) > 20) & inbox & ~zone
    edge = (cv2.dilate(seen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~seen & inbox & ~zone
    edge |= seen & (cv2.erode(seen.astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    px = front[edge]
    line = px[px.sum(1) <= np.percentile(px.sum(1), 10)].mean(0) if len(px) else sky * .3

    # Bord net, à 4 × : forme de l'objet lissée, couleurs du dedans et du dehors prolongées jusqu'au bord.
    F = 4
    pad = 6
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(SIZE[0], x1 + pad), min(SIZE[1], y1 + pad)
    crop = cv2.resize(a[Y0:Y1, X0:X1], None, fx=F, fy=F, interpolation=cv2.INTER_CUBIC)
    m = cv2.resize(cone[Y0:Y1, X0:X1].astype(np.float32), None, fx=F, fy=F, interpolation=cv2.INTER_LINEAR)
    m = (cv2.GaussianBlur(m, (0, 0), 2 * F) > .5).astype(np.uint8)  # bord lissé (celui du scan ondule)
    def extend(region):
        r = region.astype(np.float32)
        num = cv2.GaussianBlur(crop * r[..., None], (0, 0), 6)
        den = cv2.GaussianBlur(r, (0, 0), 6)[..., None]
        return np.where(den > 1e-3, num / np.maximum(den, 1e-3), crop)
    inner = cv2.erode(m, np.ones((4 * F + 1, 4 * F + 1), np.uint8))
    outer = cv2.dilate(m, np.ones((4 * F + 1, 4 * F + 1), np.uint8)) == 0
    fin = np.where(inner[..., None] > 0, crop, extend(inner))
    # Ses couleurs : celles de l'objet visible sur la carte, sous la zone (moyenne et écart, par canal) ; le scan
    # l'avait plus sombre (le dos imprimé n'a pas tout à fait les couleurs de la face).
    vis = seen & (front[..., 2] - front[..., 0] > 25) & (cv2.dilate(zone.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0)
    mine = cone & zone & (a[..., 2] - a[..., 0] > 25)
    if vis.sum() > 50 and mine.sum() > 50:
        mu, sd = a[mine].mean(0), a[mine].std(0) + 1
        mr, sr = front[vis].mean(0), front[vis].std(0)
        fin = (fin - mu) / sd * np.minimum(sr, sd * 1.5) + mr
    fout = np.where(outer[..., None], crop, extend(outer))
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), F * .35)[..., None]
    res = fout * (1 - alpha) + fin * alpha
    # Le contour : un trait de ~1 px de la carte, le long du bord, dedans.
    ring = m - cv2.erode(m, np.ones((F + 1, F + 1), np.uint8))
    ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), F * .3)[..., None]
    res = res * (1 - ring) + line * ring
    small = cv2.resize(res, (X1 - X0, Y1 - Y0), interpolation=cv2.INTER_AREA)
    # Posé dans la zone seulement (fondu de 2 px vers la carte) ; pas là où l'objet touche le bord de la zone (le
    # raccord avec la partie visible reste celui du scan).
    put = (zone & inbox & (cv2.dilate(bits.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)).astype(np.float32)
    put = cv2.GaussianBlur(cv2.erode(put, np.ones((5, 5), np.uint8)), (0, 0), 1)[Y0:Y1, X0:X1, None]
    out = a.copy()
    out[Y0:Y1, X0:X1] = a[Y0:Y1, X0:X1] * (1 - put) + small * put

    # Les petits morceaux (le losange) : pris sur la carte de référence s'ils y sont, sinon leurs couleurs.
    if bits.any():
        rf = np.asarray(Image.open(ROOT / 'img' / ref.split('-')[0] / f'{ref}@2x.webp').convert('RGB')
                        .resize(SIZE, Image.LANCZOS)).astype(np.float32)
        near = cv2.dilate(bits.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
        rbits = (dist(rf) > 80) & near & zone  # le losange de la carte : clair (blanc, pêche, orangé) sur le fond
        rbits = cv2.morphologyEx(rbits.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
        n_, lab, st, _ = cv2.connectedComponentsWithStats(rbits.astype(np.uint8))
        rbits = lab == 1 + int(np.argmax(st[1:, 4])) if n_ > 1 else rbits
        k = cv2.GaussianBlur(cv2.dilate(bits.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32),
                             (0, 0), .8)[..., None]
        if ref == stem and abs(int(rbits.sum()) - int(bits.sum())) < .5 * bits.sum():
            # La carte les montre (devant le bandeau) : ses pixels mêmes, sur leur forme à elle.
            gone = (cv2.dilate(bits.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) | rbits  # tout rebouché, puis le losange de la carte
            out = cv2.inpaint((out + .5).astype(np.uint8), gone.astype(np.uint8), 4, cv2.INPAINT_TELEA).astype(np.float32)
            k = cv2.GaussianBlur(rbits.astype(np.float32), (0, 0), .6)[..., None]  # (sans le fond sombre autour)
            out = out * (1 - k) + rf * k
        elif rbits.sum() > 20:
            mu, sd = a[bits].mean(0), a[bits].std(0) + 1
            out = out * (1 - k) + ((out - mu) / sd * rf[rbits].std(0) + rf[rbits].mean(0)) * k
    out = np.clip(out, 0, 255)
    print(f'{stem} : retouche, contour {tuple(int(v) for v in line)}, {int(cone.sum())} px d\'objet, {int(bits.sum())} px de petits morceaux')
    Image.fromarray((out + .5).astype(np.uint8)).save(STEP1 / f'{stem}.scan.png', optimize=True)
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
    for s in RETOUCHES:
        if s in done:
            retouche(s)
    for s in LUNES:
        if s in done:
            lune(s)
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
    elif cmd == 'sous-textes':
        for stem in args:
            sous_textes(stem)
    elif cmd == 'greffe':
        for stem in args or GREFFES:
            greffe(stem)
    elif cmd == 'retouche':
        for stem in args or RETOUCHES:
            retouche(stem)
        for stem in args or LUNES:
            if stem in LUNES:
                lune(stem)
    elif cmd == 'tout':
        tout(args[0] if args else Path.home() / 'Pictures' / 'Numérisations')
    elif cmd == 'etat':
        for stem, r in sorted(registry().items()):
            done = (STEP1 / f'{stem}.scan.png').exists()
            print(f'{stem}\t{r["dpi"]} dpi\t{r["scan"]}\t{"complétée" if done else "à compléter"}')


if __name__ == '__main__':
    main()
