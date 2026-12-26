"""Les traits intérieurs du lineart, propres (demandé le 2026-12-26 : « corriger tous les linearts pour qu'ils soient
bien clean sans boule boucles / superpositions et coupures »).

Avant, amazing.traits() relevait les traits au pixel : des mèches en tirets, les deux bords d'un même trait, de petites
boucles. Ici chaque trait est une courbe : une ligne longue et mince de l'illustration (filtres orientés allongés, qui
passent par-dessus une petite coupure), son axe découpé en brins aux croisements, puis
- les brins trop courts et les barbes sont retirés ;
- de deux brins qui se longent à moins de ECART px, le plus marqué reste ;
- une petite boucle est ouverte : son brin le plus faible part ;
- deux bouts qui se font face sont reliés d'un seul trait ;
- chaque brin est lissé, et dessiné anticrénelé, à l'épaisseur du trait imprimé, en pointe à ses bouts libres.
"""
import cv2
import numpy as np

LONG = 9.0      # l'allongement des filtres (px, écart type le long du trait)
HAUT, BAS = 17.0, 7.5  # contraste d'un trait gardé, et de sa suite (hystérésis)
COURT = 46      # un trait isolé plus court que ça est retiré
BARBE = 16      # une barbe (un brin à bout libre qui part d'un croisement)
ECART = 9.0     # deux brins parallèles plus proches : un seul reste
PONT = 26       # la plus longue coupure refermée


def _filtres(img, sx, sy, n):
    """La réponse maximale de filtres « trait sombre » allongés, et leur sens (l'angle du trait)."""
    r = int(np.ceil(2.6 * sy))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    best, ang = np.full(img.shape, -1e9, np.float32), np.zeros(img.shape, np.float32)
    for i in range(n):
        t = np.pi * i / n
        u, w = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)  # u le long, w en travers
        k = (w * w / sx ** 2 - 1) * np.exp(-w * w / (2 * sx ** 2) - u * u / (2 * sy ** 2))
        k -= k.mean()
        k /= np.abs(k[k < 0]).sum()  # un trait de contraste c, large de ~2 sx, répond ~c
        v = cv2.filter2D(img, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
        m = v > best
        best[m], ang[m] = v[m], t
    return best, ang


def energie(f):
    """Ce qui est trait : la ligne sombre imprimée, et (moins fort) la frontière nette de deux aplats."""
    lab = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), .8), cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    e1, a1 = _filtres(L, 1.7, LONG, 16)
    e2, a2 = _filtres(L, 3.0, LONG, 16)
    e, a = np.maximum(e1, .85 * e2), np.where(e1 >= .85 * e2, a1, a2)
    # une ligne : plus sombre que ses deux côtés (pas le bord d'un aplat, qui répond aussi, à côté de lui)
    h, w = L.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    lis = cv2.GaussianBlur(L, (0, 0), 1.0)
    nx, ny = -np.sin(a), np.cos(a)
    cote = [np.maximum(cv2.remap(lis, xx + s * 5 * nx, yy + s * 5 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                       cv2.remap(lis, xx + s * 7 * nx, yy + s * 7 * ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)) for s in (-1, 1)]
    creux = np.minimum(*cote) - lis
    ligne = np.clip(e, 0, None) * np.clip(creux / 9, 0, 1)
    # la frontière de deux aplats de couleurs bien différentes (le revers d'un manteau) : le gradient, le long du sens
    g = cv2.GaussianBlur(lab, (0, 0), 1.6)
    mag = np.sqrt(sum(cv2.Sobel(g[..., i], cv2.CV_32F, 1, 0, scale=1 / 4) ** 2 + cv2.Sobel(g[..., i], cv2.CV_32F, 0, 1, scale=1 / 4) ** 2 for i in range(3)))
    b, ab = _filtres(-mag, 1.9, LONG, 16)
    bord = np.clip(b, 0, None)
    m = bord > ligne * 1.0
    return np.where(m, bord, ligne).astype(np.float32), np.where(m, ab, a).astype(np.float32)


def _crete(e, ang):
    """Le sommet de l'énergie en travers du trait."""
    h, w = e.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = -np.sin(ang), np.cos(ang)
    v = [cv2.remap(e, xx + s * nx, yy + s * ny, cv2.INTER_LINEAR) for s in (-1.2, 1.2)]
    return (e >= v[0]) & (e >= v[1])


def bord_lisse(m, s=2.2, trou=500, morceau=900):
    """Le calque « Personnage » pour son contour : bord lissé (pas les facettes du tracé), sans petits trous ni miettes,
    qui faisaient des boucles."""
    m = (m > 0).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    pt = st[:, 4] < trou
    pt[0] = False
    m = m | pt[lb].astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    ok = st[:, 4] >= morceau
    ok[0] = False
    m = ok[lb].astype(np.uint8)
    return (cv2.GaussianBlur(m.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REPLICATE) > .5).astype(np.uint8)


V8 = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1)]


def brins(sq):
    """Le squelette découpé en brins (listes de points y, x), et les nœuds (croisements) qu'ils touchent."""
    pts = set(map(tuple, np.argwhere(sq > 0)))
    vois = {p: [(p[0] + a, p[1] + b) for a, b in V8 if (p[0] + a, p[1] + b) in pts] for p in pts}
    # une diagonale doublée par un coin ne compte pas
    for p, v in vois.items():
        s = set(v)
        vois[p] = [q for q in v if (q[0] == p[0] or q[1] == p[1]) or not ((p[0], q[1]) in s or (q[0], p[1]) in s)]
    noeuds = {p for p, v in vois.items() if len(v) != 2}
    vus, out = set(), []
    for n in noeuds:
        for q in vois[n]:
            if (n, q) in vus:
                continue
            ch = [n, q]
            vus.add((n, q))
            while ch[-1] not in noeuds:
                s = [r for r in vois[ch[-1]] if r != ch[-2]]
                if not s:
                    break
                ch.append(s[0])
            vus.add((ch[-1], ch[-2]))
            out.append(ch)
    dans = {p for c in out for p in c}
    for p in pts - dans:  # les anneaux
        if p in dans or not vois[p]:
            continue
        ch = [p, vois[p][0]]
        while ch[-1] != p:
            s = [r for r in vois[ch[-1]] if r != ch[-2]]
            if not s:
                break
            ch.append(s[0])
            if len(ch) > 20000:
                break
        dans |= set(ch)
        out.append(ch)
    return [np.array(c, np.float32) for c in out]


def longueur(c):
    return float(np.hypot(*np.diff(c, axis=0).T).sum()) if len(c) > 1 else 0.0


class Proches:
    """Les points à moins de r px d'un autre (cases de r px ; pas de scipy sur les PC du projet)."""

    def __init__(self, r):
        self.r, self.cases, self.p = r, {}, []

    def ajoute(self, pts):
        for q in pts:
            self.cases.setdefault((int(q[0] // self.r), int(q[1] // self.r)), []).append(len(self.p))
            self.p.append((float(q[0]), float(q[1])))
        return self

    def autour(self, q, r=None):
        r = self.r if r is None else r
        y, x = float(q[0]), float(q[1])
        a, b = int(y // self.r), int(x // self.r)
        r2 = r * r
        return [i for da in (-1, 0, 1) for db in (-1, 0, 1) for i in self.cases.get((a + da, b + db), ())
                if (self.p[i][0] - y) ** 2 + (self.p[i][1] - x) ** 2 <= r2]


def _regroupe(cs, r=3.5):
    """Les bouts à moins de r px les uns des autres : un même nœud. Rend, par brin, ses deux nœuds, et le degré."""
    b = np.array([p for c in cs for p in (c[0], c[-1])], np.float32).reshape(-1, 2)
    if not len(b):
        return np.zeros((0, 2), int), np.zeros(0, int), b
    pere = list(range(len(b)))

    def tete(i):
        while pere[i] != i:
            pere[i] = pere[pere[i]]
            i = pere[i]
        return i
    g = Proches(r).ajoute(b)
    for i, q in enumerate(b):
        for j in g.autour(q):
            if j < i:
                pere[tete(i)] = tete(j)
    n, lb = np.unique([tete(i) for i in range(len(b))], return_inverse=True)
    n = len(n)
    return lb.reshape(-1, 2), np.bincount(lb, minlength=n), b


def _sens(c, bout, k=12):
    """La direction dans laquelle un brin sort par son bout (0 ou 1)."""
    p = c[:k] if bout == 0 else c[::-1][:k]
    d = p[0] - p[-1]
    return d / (np.hypot(*d) + 1e-6)


def _fusionne(cs):
    """Recolle deux brins qui se prolongent : à un nœud de deux, ou, à un croisement, la paire la mieux alignée."""
    change = True
    while change:
        change = False
        nd, deg, b = _regroupe(cs)
        par = {}
        for i, (p, q) in enumerate(nd):
            par.setdefault(p, []).append((i, 0))
            par.setdefault(q, []).append((i, 1))
        pris, neuf = set(), []
        for n, l in par.items():
            if len(l) < 2:
                continue
            best = None
            for i in range(len(l)):
                for j in range(i + 1, len(l)):
                    if l[i][0] == l[j][0]:
                        continue
                    c = -float(_sens(cs[l[i][0]], l[i][1]) @ _sens(cs[l[j][0]], l[j][1]))
                    if best is None or c > best[0]:
                        best = (c, l[i], l[j])
            if best is None or best[0] < (.2 if len(l) == 2 else .8) or best[1][0] in pris or best[2][0] in pris:
                continue
            (i, a), (j, d) = best[1:]
            ci = cs[i][::-1] if a == 0 else cs[i]
            cj = cs[j] if d == 0 else cs[j][::-1]
            neuf.append(np.vstack([ci, cj]))
            pris |= {i, j}
            change = True
        cs = [c for k, c in enumerate(cs) if k not in pris] + neuf
    return cs


def _lisse(c, s=5.0, pas=1.5):
    """Un brin repris à pas constant et lissé, ses bouts tenus."""
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    ok = np.concatenate([[True], np.diff(d) > 1e-6])
    c, d = c[ok], d[ok]
    if len(c) < 3:
        return c
    t = np.linspace(0, d[-1], max(int(d[-1] / pas), 3))
    q = np.stack([np.interp(t, d, c[:, i]) for i in (0, 1)], 1)
    s = min(s / pas, len(q) / 6)
    k = int(3 * s) + 1
    if np.hypot(*(c[0] - c[-1])) < 3 and len(q) > 20:  # fermé
        e = np.vstack([q[-k - 1:-1], q, q[1:k + 1]])
    else:  # prolongé en miroir : les bouts ne rentrent pas
        e = np.vstack([2 * q[0] - q[1:k + 1][::-1], q, 2 * q[-1] - q[-k - 1:-1][::-1]]) if len(q) > k + 1 else q
    if len(e) == len(q):
        return q
    g = np.exp(-.5 * (np.arange(-k, k + 1) / s) ** 2)
    g /= g.sum()
    return np.stack([np.convolve(e[:, i], g, 'valid') for i in (0, 1)], 1).astype(np.float32)


def _pose(m, c, v=1, e=1):
    cv2.polylines(m, [np.round(c[:, ::-1]).astype(np.int32).reshape(-1, 1, 2)], False, v, e)


def _echantillon(im, c):
    y, x = np.clip(np.round(c).astype(int), 0, np.array(im.shape[:2]) - 1).T
    return im[y, x]


def nettoie(cs, e, ct=None):
    """Trie les brins : barbes, doublons, boucles, miettes."""
    # les barbes
    for _ in range(2):
        nd, deg, _b = _regroupe(cs)
        garde = []
        for c, (p, q) in zip(cs, nd):
            l = longueur(c)
            libre = (deg[p] == 1) + (deg[q] == 1)
            garde.append(not ((libre == 1 and l < BARBE) or (libre == 2 and l < 12)))
        cs = _fusionne([c for c, g in zip(cs, garde) if g])
    # les doublons : du plus marqué au moins marqué, ce qui longe un brin déjà gardé part
    force = [float(np.median(_echantillon(e, c))) * min(longueur(c), 260) ** .6 for c in cs]
    pts, dirs = Proches(ECART), []
    for q, d in ct or ():
        pts.ajoute(q)
        dirs += d.tolist()
    out = []
    for i in np.argsort(force)[::-1]:
        c = _lisse(cs[i], 3.0)
        if len(c) < 4:
            continue
        d = np.gradient(c, axis=0)
        d /= np.hypot(*d.T)[:, None] + 1e-6
        libre = np.ones(len(c), bool)
        for k, q in enumerate(c):
            if any(abs(dirs[v][0] * d[k, 0] + dirs[v][1] * d[k, 1]) > .8 for v in pts.autour(q)):
                libre[k] = False
        # les morceaux encore libres, d'au moins 24 px (un doublon d'un instant, à un croisement, ne coupe pas)
        k = 9
        libre = cv2.morphologyEx(libre.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, k), np.uint8))[0] > 0
        lim = np.flatnonzero(np.diff(np.concatenate([[0], libre.astype(int), [0]])))
        for a, b in zip(lim[::2], lim[1::2]):
            m = c[a:b]
            if longueur(m) >= (BARBE if (b - a) == len(c) else 28):
                out.append(m)
                pts.ajoute(m)
                dirs += d[a:b].tolist()
    return out


def ouvre_boucles(cs, e, forme, ct=None, aire=900, rayon=8.0):
    """Une petite boucle (ou une fine bande fermée) est ouverte : le plus faible des brins qui la bordent part."""
    for _ in range(4):
        m = np.zeros(forme, np.uint8)
        qui = np.zeros(forme, np.int32)
        for i, c in enumerate(cs):
            _pose(m, c)
            y, x = np.clip(np.round(c).astype(int), 0, np.array(forme) - 1).T
            qui[y, x] = i + 1
        if ct is not None:
            m |= ct
        n, lb, st, _c = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
        dist = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
        dm = np.zeros(n, np.float32)
        np.maximum.at(dm, lb.ravel(), dist.ravel())
        mauvais = [k for k in range(1, n) if st[k, 4] < aire and st[k, 4] >= 6 or (dm[k] < rayon * .6 and st[k, 4] < 6000)]
        part = set()
        for k in mauvais:
            if st[k, 4] >= 6000 or k == lb[0, 0] or dm[k] > 40:
                continue
            x0, y0, w, h = st[k, :4]
            z = (slice(max(y0 - 3, 0), y0 + h + 3), slice(max(x0 - 3, 0), x0 + w + 3))
            pres = cv2.dilate((lb[z] == k).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            q = np.unique(qui[z][pres])
            q = [int(i) - 1 for i in q if i > 0]
            if not q or part & set(q):
                continue
            part.add(min(q, key=lambda i: float(np.median(_echantillon(e, cs[i]))) * longueur(cs[i]) ** .6))
        if not part:
            break
        # le brin fautif : seulement son morceau au bord de la boucle
        gros = np.zeros(forme, np.uint8)
        for k in mauvais:
            gros[lb == k] = 1
        gros = cv2.dilate(gros, np.ones((7, 7), np.uint8))
        neuf = []
        for i, c in enumerate(cs):
            if i not in part:
                neuf.append(c)
                continue
            lib = _echantillon(gros, c) == 0
            lim = np.flatnonzero(np.diff(np.concatenate([[0], lib.astype(int), [0]])))
            neuf += [c[a:b] for a, b in zip(lim[::2], lim[1::2]) if longueur(c[a:b]) >= 24]
        cs = neuf
    return cs


def relie(cs, e, zone, texte=None, ct=None):
    """Referme les coupures : un bout libre va au bout, au trait ou au contour qui lui fait face."""
    for tour in range(2):
        if not cs:
            return cs
        nd, deg, b = _regroupe(cs, 2.5)
        tous = np.vstack(cs)
        de = np.concatenate([np.full(len(c), i) for i, c in enumerate(cs)])
        if ct is not None and len(ct):
            tous = np.vstack([tous] + [q for q, _ in ct])
            de = np.concatenate([de, np.full(len(tous) - len(de), -1)])
        t = Proches(PONT).ajoute(tous)
        ponts = []
        for i, c in enumerate(cs):
            for bout in (0, 1):
                if deg[nd[i, bout]] != 1:
                    continue
                p, s = (c[0] if bout == 0 else c[-1]), _sens(c, bout)
                portee = PONT
                best = None
                for k in t.autour(p, portee):
                    if de[k] == i:
                        continue
                    v = tous[k] - p
                    d = float(np.hypot(*v))
                    if d < 1:
                        continue
                    cos = float(v @ s) / d
                    if cos < (.86 if d > 8 else .5):
                        continue
                    x = np.linspace(0, 1, max(int(d), 2))[:, None] * v + p
                    eg = float(_echantillon(e, x).mean())
                    if portee == PONT and d > 10 and eg < BAS * .55:
                        continue  # rien d'imprimé entre les deux : une vraie fin de trait
                    co = d * (1.6 - cos)
                    if best is None or co < best[0]:
                        best = (co, tous[k])
                if best is not None:
                    ponts.append((i, bout, best[1]))
        if not ponts:
            break
        for i, bout, q in ponts:
            cs[i] = np.vstack([q[None], cs[i]]) if bout == 0 else np.vstack([cs[i], q[None]])
        cs = _fusionne(cs)
    return cs


def traits(f, zone, contour=None, texte=None, plus=None, moins=None, amincit=None):
    """Les traits intérieurs : liste de courbes (y, x), et leur énergie. zone : où en chercher (0/1) ; contour : le
    masque du contour (0/1) ; texte : l'encre imprimée par-dessus (0/1), que les traits évitent."""
    e, ang = energie(f)
    if texte is not None:
        # rien d'horizontal le long d'une ligne de texte : c'est le bord de son liseré
        pres_t = cv2.dilate(texte, np.ones((25, 13), np.uint8)) > 0
        e = np.where(pres_t & (np.abs(np.sin(ang)) < .3), 0, e * (1 - texte)).astype(np.float32)
    zone = zone > 0
    cret = _crete(e, ang) & zone
    fort, faible = (e > HAUT) & cret, (e > BAS) & cret
    faible = cv2.morphologyEx(faible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(faible, connectivity=8)
    nf = np.bincount(lb[fort], minlength=n)
    ok = (nf >= 12) & (np.maximum(st[:, 2], st[:, 3]) >= 14)
    ok[0] = False
    sq = amincit(ok[lb].astype(np.uint8))
    cs = _fusionne(brins(sq))
    # le contour, en points orientés : un trait qui le longe est son doublon
    ctp = None
    if contour is not None:
        ctp = []
        for c in cv2.findContours(contour.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 40:
                continue
            q = _lisse(c[:, 0, ::-1].astype(np.float32), 3.0)
            d = np.gradient(q, axis=0)
            ctp.append((q, d / (np.hypot(*d.T)[:, None] + 1e-6)))
    cs = nettoie(cs, e, ctp)
    cs = relie(cs, e, zone, texte, ctp)
    cs = nettoie(cs, e, ctp)
    cs = ouvre_boucles(cs, e, e.shape, contour)
    cs = _fusionne(cs)
    # les miettes : un trait qui ne touche rien doit être long
    nd, deg, _b = _regroupe(cs, 4)
    pres = cv2.dilate(contour.astype(np.uint8), np.ones((13, 13), np.uint8)) if contour is not None else None
    out = []
    for i, c in enumerate(cs):
        l = longueur(c)
        att = any(deg[nd[i, b]] > 1 or (pres is not None and _echantillon(pres, c[-b][None])[0]) for b in (0, 1))
        if l >= COURT or (att and l >= 30):
            out.append(_lisse(c, 6.0))
    return out, e


def dessine(cs, f, forme, contour=None, k=4, fin=.9, gros=1.9):
    """Les courbes dessinées à l'épaisseur imprimée (lissée le long de chacune), en pointe aux bouts libres.
    Rend la bande (0 à 1) et l'axe (0/1)."""
    h, w = forme
    L = cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1.0), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    encre = (cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) - L > 14).astype(np.uint8)
    dist = cv2.distanceTransform(encre, cv2.DIST_L2, 5)
    dist = cv2.dilate(dist, np.ones((5, 5), np.uint8))
    nd, deg, _b = _regroupe(cs, 4)
    pres = cv2.dilate(contour.astype(np.uint8), np.ones((11, 11), np.uint8)) if contour is not None else np.zeros(forme, np.uint8)
    # un bout qui arrive sur un autre trait (pas sur son bout) n'est pas libre non plus
    corps = np.zeros(forme, np.int32)
    for i, c in enumerate(cs):
        y, x = np.clip(np.round(c).astype(int), 0, np.array(forme) - 1).T
        corps[y, x] = i + 1
    grand = np.zeros((h * k, w * k), np.uint8)
    axe = np.zeros(forme, np.uint8)
    for i, c in enumerate(cs):
        _pose(axe, c)
        r = np.clip(_echantillon(dist, c) * .8, fin, gros)
        n = min(25, max(len(r) // 2 * 2 - 1, 1))
        r = np.convolve(np.pad(r, n // 2, mode='edge'), np.ones(n) / n, 'valid')[:len(c)]
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
        for bout in (0, 1):
            p = np.round(c[0] if bout == 0 else c[-1]).astype(int)
            z = corps[max(p[0] - 5, 0):p[0] + 6, max(p[1] - 5, 0):p[1] + 6]
            if deg[nd[i, bout]] > 1 or _echantillon(pres, p[None])[0] or np.any((z > 0) & (z != i + 1)):
                continue
            d = s if bout == 0 else s[-1] - s
            r = r * np.clip(.25 + .75 * d / min(26, s[-1] / 2 + 1), .25, 1)
        for a, b, ra in zip(c[:-1], c[1:], r):
            cv2.line(grand, tuple(np.round(a[::-1] * k * 16 + k * 8).astype(int).tolist()), tuple(np.round(b[::-1] * k * 16 + k * 8).astype(int).tolist()), 255,
                     max(1, int(round(2 * ra * k))), cv2.LINE_AA, shift=4)
    return cv2.resize(grand, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, axe
