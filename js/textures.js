// Texture du pelliculage des cartes R3 et R4 (逆向纹) : elle change d'une carte à l'autre.
// Relevée sur des photos de vraies cartes (annonces eBay, Mercari, Google Images, en lumière directe, décembre 2026),
// carte par carte :
//   grille     petits carrés en damier                    (Sucrose)
//   lignes     fines lignes parallèles ; angle = direction du dégradé CSS (45deg = lignes « \ », 135deg = « / », 0deg = horizontales)
//   losanges   losanges concentriques                    (Albedo)
//   ondes      lignes courbes concentriques, autour d'un centre (x y en %)
//   paillettes points prismatiques
//   chevrons   petits zigzags serrés, en arêtes de poisson
// Deuxième valeur facultative pour grille, losanges, paillettes et chevrons : la taille du motif (1 = normale).
// Une carte a la même texture en R3 et en R4 (la R4 ajoute la profondeur : le personnage ressort) : une seule liste.
// Les cartes qui n'y sont pas (pas de photo assez nette trouvée) en reçoivent une choisie pour elles : la sorte qui va
// avec leur élément (ondes pour l'Hydro, losanges pour le Cryo…) ou leur type de carte, réglée d'après leur numéro.
// Deux cartes n'ont jamais la même texture : à sorte égale, le pas, l'angle, le centre ou le motif changent.
// Pour fixer la vraie : une ligne ici, rien d'autre.
'use strict';

const TEXTURES = {
  'GCG01B-C001': ['ondes', '40% 25%'],    // Ganyu
  'GCG01B-C002': ['ondes', '35% 30%'],    // Chongyun
  'GCG01B-C003': ['lignes', '45deg'],     // Kamisato Ayaka
  'GCG01B-C004': ['ondes', '60% 30%'],    // Barbara
  'GCG01B-C005': ['ondes', '55% 25%'],    // Mona
  'GCG01B-C006': ['lignes', '45deg'],     // Diluc
  'GCG01B-C007': ['ondes', '40% 55%'],    // Xiangling
  'GCG01B-C008': ['grille', '.7'],        // Keqing
  'GCG01B-C009': ['lignes', '50deg'],     // Kujou Sara
  'GCG01B-C010': ['paillettes'],          // Lisa
  'GCG01B-C011': ['grille'],              // Sucrose
  'GCG01B-C012': ['ondes', '30% 40%'],    // Jean
  'GCG01B-C013': ['paillettes'],          // Ningguang
  'GCG01B-C014': ['chevrons'],            // Noelle (photo de la R3 ; de loin, des lignes horizontales)
  'GCG01B-C015': ['lignes', '150deg'],    // Collei
  'GCG01B-C016': ['lignes', '120deg'],    // Rhodeia of Loch
  'GCG01B-C017': ['paillettes'],          // Abyss Lector: Fathomless Flames (photo de la R3)
  'GCG02B-C019': ['lignes', '0deg'],      // Diona
  'GCG02B-C021': ['lignes', '45deg'],     // Eula
  'GCG02B-C023': ['ondes', '50% 45%'],    // Sangonomiya Kokomi
  'GCG02B-C026': ['ondes', '45% 30%'],    // Hu Tao
  'GCG02B-C028': ['paillettes'],          // Venti
  'GCG02B-C031': ['losanges'],            // Albedo
  'GCG02B-C032': ['ondes', '35% 25%'],    // Yaoyao
  'GCG02B-C033': ['lignes', '10deg'],     // Baizhu
  'GCG03B-C038': ['ondes', '70% 35%'],    // Tartaglia
  'GCG04B-C056': ['lignes', '135deg'],    // Layla
};

// Sorte qui va avec la carte : son élément (personnages, résonances), sinon son type.
const TEXTURE_OF_ELEMENT = { hydro: 'ondes', anemo: 'ondes', cryo: 'losanges', pyro: 'chevrons', electro: 'lignes', geo: 'grille', dendro: 'paillettes' };
const TEXTURE_OF_SUB = { evenement: 'ondes', invocation: 'paillettes', compagnon: 'grille', legende: 'losanges', technique: 'lignes', arme: 'lignes', artefact: 'losanges', lieu: 'grille', nourriture: 'chevrons', objet: 'grille' };
const TEXTURE_KINDS = ['lignes', 'ondes', 'paillettes', 'losanges', 'grille', 'chevrons'];
const TEXTURE_SIZES = [1, .85, 1.15, .75, 1.3, .9, 1.1, .8, 1.2];

// Réglages possibles d'une sorte, dans l'ordre où on les essaie : a = angle ou centre, z = taille, v = variante du motif.
function textureChoices(kind) {
  const out = [];
  const each = (as, vs) => { for (const z of TEXTURE_SIZES) for (const a of as) for (const v of vs) out.push({ kind, a, z, v }); };
  if (kind === 'lignes') each([15, 30, 45, 60, 75, 105, 120, 135, 150, 165, 0, 90].map((d) => `${d}deg`), [0]);
  else if (kind === 'ondes') each([25, 35, 45, 55, 65, 75].flatMap((x) => [20, 30, 40, 50].map((y) => `${x}% ${y}%`)), [0]);
  else if (kind === 'grille') each([''], [0, 1, 2, 3, 4, 5]);
  else if (kind === 'losanges') each([''], [0, 1, 2, 3]);
  else if (kind === 'chevrons') each([''], [0, 1, 2, 3]);
  else each([''], [0, 1, 2, 3, 4, 5, 6, 7]); // paillettes
  return out;
}

function textureHash(id) {
  let h = 2166136261;
  for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619) >>> 0;
  return h;
}

// Toutes les textures, calculées une fois : d'abord les relevées, puis les autres, chacune sur un réglage libre.
const TEXTURE_TABLE = (() => {
  const table = new Map();
  const used = new Set();
  const key = (t) => `${t.kind}|${t.a}|${t.z}|${t.v}`;
  const take = (id, list) => {
    const t = list.find((c) => !used.has(key(c)));
    used.add(key(t));
    table.set(id, t);
  };
  const cards = CATALOG.cards.filter((c) => c.grades.includes('3') || c.grades.includes('4')).sort((x, y) => (x.id < y.id ? -1 : 1));
  for (const c of cards) {
    const r = TEXTURES[c.id];
    if (!r) continue;
    const [kind, arg] = r;
    const angled = kind === 'lignes' || kind === 'ondes';
    const z0 = angled || !arg ? 1 : Number(arg);
    const sizes = [z0, ...TEXTURE_SIZES.filter((z) => z !== z0)];
    take(c.id, sizes.flatMap((z) => [0, 1, 2, 3, 4, 5, 6, 7].map((v) => ({ kind, a: angled ? arg : '', z, v: angled ? 0 : v }))));
  }
  for (const c of cards) {
    if (table.has(c.id)) continue;
    const h = textureHash(c.id);
    const first = TEXTURE_OF_ELEMENT[c.element] || TEXTURE_OF_SUB[c.sub] || TEXTURE_KINDS[h % TEXTURE_KINDS.length];
    const kinds = [first, ...TEXTURE_KINDS.filter((k) => k !== first)];
    // Chaque sorte : ses réglages en commençant à un endroit tiré du numéro (stable, différent d'une carte à l'autre).
    take(c.id, kinds.flatMap((k) => { const l = textureChoices(k); const s = h % l.length; return [...l.slice(s), ...l.slice(0, s)]; }));
  }
  return table;
})();

const svgUrl = (svg) => `url('data:image/svg+xml,${encodeURIComponent(svg)}')`;

// Texture d'une carte, en CSS : --tx (le motif, traits clairs sur fond sombre) et --txs (sa taille).
function textureCss(id) {
  const t = TEXTURE_TABLE.get(id) || { kind: 'lignes', a: '45deg', z: 1, v: 0 };
  const { kind, a, z, v } = t;
  const n = (x) => +x.toFixed(3);
  if (kind === 'lignes') return { kind, tx: `repeating-linear-gradient(${a}, #fff 0 ${n(.3 * z)}cqi, #1c1c1c ${n(.3 * z)}cqi ${n(.85 * z)}cqi)`, txs: 'auto' };
  if (kind === 'ondes') return { kind, tx: `repeating-radial-gradient(circle at ${a}, #fff 0 ${n(.3 * z)}cqi, #1c1c1c ${n(.3 * z)}cqi ${n(.85 * z)}cqi)`, txs: 'auto' };
  if (kind === 'grille') return { kind, tx: `repeating-conic-gradient(from ${v * 15}deg, #fff 0 25%, #1c1c1c 0 50%)`, txs: `${n(1.5 * z)}cqi ${n(1.5 * z)}cqi` };
  if (kind === 'chevrons') {
    const lo = 4.5 - v * .4, hi = 1.5 + v * .4; // zigzag plus ou moins aplati
    const d = [-3, 0, 3, 6, 9, 12, 15].map((x, i) => `${i ? 'L' : 'M'}${x} ${i % 2 ? hi : lo}`).join('');
    return { kind, tx: svgUrl(`<svg xmlns="http://www.w3.org/2000/svg" width="12" height="6"><rect width="12" height="6" fill="#1c1c1c"/><path d="${d}" fill="none" stroke="#fff" stroke-width="1.1"/></svg>`), txs: `${n(2.4 * z)}cqi ${n(1.2 * z)}cqi` };
  }
  if (kind === 'losanges') {
    const step = [5, 6, 4, 7][v];
    let d = '';
    for (let r = 23; r > 1; r -= step) d += `M24 ${24 - r}L${24 + r} 24 24 ${24 + r} ${24 - r} 24z`;
    return { kind, tx: svgUrl(`<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48"><rect width="48" height="48" fill="#1c1c1c"/><path d="${d}" fill="none" stroke="#fff" stroke-width="1.3"/></svg>`), txs: `${n(14 * z)}cqi ${n(14 * z)}cqi` };
  }
  // paillettes : bruit seuillé, une graine par variante
  return {
    kind,
    tx: svgUrl(`<svg xmlns="http://www.w3.org/2000/svg" width="60" height="60"><filter id="n" x="0" y="0" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency="${.7 + (v % 4) * .05}" numOctaves="1" seed="${31 + v * 7}" stitchTiles="stitch"/><feColorMatrix values="20 0 0 0 -10.4 20 0 0 0 -10.4 20 0 0 0 -10.4 0 0 0 0 1"/></filter><rect width="60" height="60" filter="url(#n)"/></svg>`),
    txs: `${n(60 * z)}px ${n(60 * z)}px`,
  };
}
