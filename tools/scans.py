"""Scans de vraies cartes, pour compléter l'étape 1 (carte sans texte) avec ce qui est vraiment sous les textes.

Le dos d'une carte de personnage est son illustration sans aucun texte, bord à bord : là où l'utilisateur a la carte,
son scan montre ce qu'ezremove a dû inventer sous les textes, la goutte des PV et le bandeau du nom.

    python tools/scans.py decoupe "<scan.png>"   # trouve les cartes du scan, les redresse, les reconnaît
    python tools/scans.py complete [<carte>...]  # remplit la zone des textes de l'étape 1 avec le scan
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
DENOISE = 9  # force du débruitage du scan (fastNlMeans)
FINE = .09  # pareil pour les traits fins, vus de près
GAP = .07  # écart (couleurs de 0 à 1, après lissage) au-delà duquel le scan corrige l'image d'ezremove
Image.MAX_IMAGE_PIXELS = None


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
    m = ((255 - small.astype(np.int16)).max(2) > 45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    card_px = (63 / 25.4 * dpi / f) * (88 / 25.4 * dpi / f)  # aire d'une carte sur la copie réduite
    out = []
    for c in cs:
        if not .6 * card_px < cv2.contourArea(c) < 1.4 * card_px:
            continue
        x, y, w, h = cv2.boundingRect(c)
        pad = 12
        x0, y0 = max(0, (x - pad) * f), max(0, (y - pad) * f)
        x1, y1 = min(a.shape[1], (x + w + pad) * f), min(a.shape[0], (y + h + pad) * f)
        out.append(((x0, y0, x1, y1), card_rect(a[y0:y1, x0:x1])))
    return out


def card_rect(a):
    m = ((255 - a.astype(np.int16)).max(2) > 45).astype(np.uint8)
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
    # Les traits fins (un reste du liseré du bandeau) : le lissage les efface, on les cherche aussi de près.
    fine = ((np.abs(cv2.GaussianBlur(mapped, (0, 0), .8) - cv2.GaussianBlur(of, (0, 0), .8)).max(-1) > FINE)
            & zone & valid).astype(np.uint8)
    n_, lab, st, _ = cv2.connectedComponentsWithStats(fine)
    wrong |= np.isin(lab, 1 + np.nonzero(st[1:, 4] >= 25)[0]).astype(np.uint8)
    wrong = cv2.dilate(wrong, np.ones((9, 9), np.uint8)) & zone & valid
    soft = cv2.GaussianBlur(wrong.astype(np.float32), (0, 0), 2)[..., None] * zone[..., None]
    out = of * (1 - soft) + mapped * soft
    err = np.abs(of - mapped).mean(-1)[ring]
    print(f'{stem} : {n} points, écart moyen autour de la zone {err.mean():.3f} ; zone couverte par le scan '
          f'{(zone & valid).sum() / max(zone.sum(), 1):.0%}, corrigée par le scan {wrong.sum() / max(zone.sum(), 1):.0%}')
    Image.fromarray(u8(out)).save(STEP1 / f'{stem}.scan.png', optimize=True)
    vis = of * (1 - .5 * soft) + .5 * soft * np.array([1, .2, .5])
    sheet = np.concatenate([of, mapped, out, vis], 1)
    Image.fromarray(u8(sheet)).save(STEP1 / f'{stem}.scan.jpg', quality=88)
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
    elif cmd == 'tout':
        tout(args[0] if args else Path.home() / 'Pictures' / 'Numérisations')
    elif cmd == 'etat':
        for stem, r in sorted(registry().items()):
            done = (STEP1 / f'{stem}.scan.png').exists()
            print(f'{stem}\t{r["dpi"]} dpi\t{r["scan"]}\t{"complétée" if done else "à compléter"}')


if __name__ == '__main__':
    main()
