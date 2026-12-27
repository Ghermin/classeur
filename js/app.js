// Classeur TCG : la collection de cartes physiques Genius Invokation.
// Le catalogue (js/catalog.js) est la seule source des cartes : on ne fait que cocher celles qu'on a.
// Tout reste sur l'appareil (localStorage) ; export / import en JSON pour sauvegarder ou changer d'appareil.
'use strict';

const KEY = 'classeur-tcg:v1';
const KEY_UI = 'classeur-tcg:ui';

// Raretés : R1 à R4 sur la carte.
const GRADES = { '1': { label: 'R1' }, '2': { label: 'R2' }, '3': { label: 'R3' }, '4': { label: 'R4' } };
const GRADE_ORDER = ['1', '2', '3', '4'];

const TYPES = { personnage: 'Personnage', action: 'Action', jeton: 'Accessoire' };
const SUBS = {
  personnage: { personnage: 'Personnage' },
  action: {
    talent: 'Talent', arme: 'Arme', artefact: 'Artéfact', technique: 'Technique', lieu: 'Lieu', compagnon: 'Compagnon',
    objet: 'Objet', resonance: 'Résonance élémentaire', evenement: 'Événement', legende: 'Légende arcane', nourriture: 'Nourriture',
  },
  jeton: { invocation: 'Invocation et statut', reaction: 'Réaction élémentaire' },
};
const SET_BY_ID = new Map(CATALOG.sets.map((s) => [s.id, s]));
const waveOf = (setId) => SET_BY_ID.get(setId)?.wave ?? null;
const ELEMENTS = {
  pyro: 'Pyro', hydro: 'Hydro', anemo: 'Anémo', electro: 'Électro', dendro: 'Dendro', cryo: 'Cryo', geo: 'Géo',
};

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const norm = (s) => String(s).normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
const collator = new Intl.Collator('fr', { numeric: true, sensitivity: 'base' });

// ------------------------------------------------------------------ état

/** owned : { "GCG01B-C003#2": 1 } : les cartes cochées, par rareté. */
let store = load();
let cards = [];       // catalogue fusionné
let byId = new Map();
const UI_DEFAULT = { q: '', status: 'all', set: '', type: '', char: '', elem: '', region: '', grade: '', sort: 'num' };
const ui = Object.assign({}, UI_DEFAULT, loadUi());

// La racine de l'appli (/classeur/). L'adresse affichée, elle, change : filtres dans la requête, carte ouverte dans le
// chemin (carte/…). Les adresses relatives partent toujours de la racine, grâce au <base> de index.html ; pour une
// adresse absolue, partir de document.baseURI, jamais de location.href.
const ROOT = new URL('.', document.baseURI).pathname;

// Les filtres sont dans l'adresse (?serie=GCG01B&element=pyro…) : copier l'adresse partage la vue qu'on regarde.
const URL_KEYS = { q: 'q', status: 'etat', set: 'serie', type: 'type', char: 'perso', elem: 'element', region: 'region', grade: 'rarete', sort: 'tri' };
const URL_WORDS = { status: { owned: 'possedees', missing: 'manquantes' }, sort: { name: 'nom', grade: 'rarete' } };
function filterQuery() {
  const p = new URLSearchParams();
  for (const [k, name] of Object.entries(URL_KEYS)) {
    if (ui[k] && ui[k] !== UI_DEFAULT[k]) p.set(name, URL_WORDS[k]?.[ui[k]] ?? ui[k]);
  }
  const q = p.toString();
  return q ? `?${q}` : '';
}
// Un lien avec des filtres montre cette vue-là, à la place de celle gardée sur l'appareil.
{
  const p = new URLSearchParams(location.search);
  if (Object.values(URL_KEYS).some((name) => p.has(name))) {
    Object.assign(ui, UI_DEFAULT);
    for (const [k, name] of Object.entries(URL_KEYS)) {
      if (!p.has(name)) continue;
      const v = p.get(name).slice(0, 80);
      const words = URL_WORDS[k];
      if (!words) ui[k] = v; // (série, personnage… : render() écarte une valeur qui n'existe pas)
      else ui[k] = Object.keys(words).find((w) => words[w] === v) ?? UI_DEFAULT[k];
    }
  }
}

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY));
    if (s && typeof s === 'object') return clean(s);
  } catch { /* stockage illisible : on repart de zéro */ }
  return clean({});
}
function loadUi() { try { return JSON.parse(localStorage.getItem(KEY_UI)) || {}; } catch { return {}; } }
function clean(s) {
  const out = { owned: {}, updated: s.updated || null, exported: s.exported || null };
  // Anciennes sauvegardes : une quantité par carte ; on ne garde que « je l'ai ».
  for (const [k, v] of Object.entries(s.owned || {})) {
    if (Number(v) > 0 && /^[\w-]+#[1-4]$/.test(k)) out.owned[k] = 1;
  }
  return out;
}
function cleanCard(c) {
  if (!c || typeof c !== 'object') return null;
  const id = String(c.id || '').trim().toUpperCase();
  if (!/^[A-Z0-9-]{3,40}$/.test(id)) return null;
  const type = TYPES[c.type] ? c.type : 'action';
  const sub = SUBS[type][c.sub] ? c.sub : Object.keys(SUBS[type])[0];
  const grades = GRADE_ORDER.filter((g) => (c.grades || []).map(String).includes(g));
  return {
    id,
    name: String(c.name || id).trim().slice(0, 80) || id,
    cn: String(c.cn || '').trim().slice(0, 80),
    type, sub,
    set: String(c.set || id.split('-')[0]).trim().toUpperCase().slice(0, 20),
    element: ELEMENTS[c.element] ? c.element : '',
    character: String(c.character || '').trim().slice(0, 60),
    grades: grades.length ? grades : ['1'],
  };
}
function save() {
  store.updated = new Date().toISOString();
  try { localStorage.setItem(KEY, JSON.stringify(store)); } catch { toast('Impossible d\'enregistrer sur cet appareil (stockage plein ou bloqué).'); }
}
function saveUi() {
  try { localStorage.setItem(KEY_UI, JSON.stringify(ui)); } catch { /* sans gravité */ }
  if (!cardInUrl()) history.replaceState(history.state, '', baseUrl()); // l'adresse suit les filtres
}

function rebuild() {
  const map = new Map();
  for (const c of CATALOG.cards) {
    const card = cleanCard({ ...c, set: c.set || c.id.split('-')[0] });
    if (card) map.set(card.id, card);
  }
  byId = map;
  cards = [...map.values()];
}

const key = (id, g) => `${id}#${g}`;
const count = (id, g) => store.owned[key(id, g)] || 0;
function setOwned(id, g, yes) {
  if (yes) store.owned[key(id, g)] = 1; else delete store.owned[key(id, g)];
  save();
}

// ------------------------------------------------------------------ face des cartes

function initials(name) {
  const w = name.replace(/[^\p{L}\p{N} ]/gu, ' ').split(/\s+/).filter(Boolean);
  if (!w.length) return '?';
  return (w.length === 1 ? w[0].slice(0, 2) : w[0][0] + w[w.length - 1][0]).toUpperCase();
}

// Image d'une carte : celle de cette rareté (img/), sinon celle d'une autre rareté de la même carte.
const bundled = (id, g) => (IMAGES.has(`${id}#${g}`) ? `img/${id.split('-')[0]}/${encodeURIComponent(`${id}(${g})`)}.webp` : null);
// Masque (tools/masques.py) : --fm, où se pose le holo (jamais sur le personnage), à toutes les raretés.
// R2 : --fc, le liseré et les étoiles des coins, là où ils se voient (.c.webp : sans ce qui est posé dessus,
// personnage, texte, goutte… ; sans calques : img/cadre-2.webp, commun), et (js/couleurs.js) --c1 à --c3, la couleur du
// liseré imprimé et deux nuances, pour son reflet ; --lum, la clarté du fond (force du holo « cosmos ») ; --cos, où
// commence son ciel (css/cosmos-*.webp), propre à chaque carte et toujours le même ; --aox, --aoy, où part son arc-en-ciel.
// R3 / R4 : pour le moment le même effet que les R1 (holo « verre irisé » hors du personnage), sur l'image @2x, sauf
// les cartes d'AMAZING (ci-dessous).
const maskUrl = (id, g, kind) => new URL(`img/${id.split('-')[0]}/${encodeURIComponent(`${id}(${g})`)}.${kind}.webp`, document.baseURI).href;
const FRAME_R2 = new URL('img/cadre-2.webp', document.baseURI).href;
// Holo « amazing » (demandé le 2026-12-08 ; d'après le scan de la vraie carte : tools/amazing.py pour Noëlle R4,
// tools/amazing_faces.py pour les autres R4 scannées de face) : à la place du holo des R1, la gravure du scan
// dans la couleur dominante de la carte (pas d'arc-en-ciel), le contour et les traits du personnage, et
// les traits clairs imprimés, brillants (arête des cristaux de Noëlle ; éclairs, arêtes des cubes, méduses… sur les
// autres). Masques dans img/<série>/holo/ (--am-gr gravure, --am-gp gravure sur le personnage, --am-gf son foil,
// --am-ct contour, --am-tr traits, --am-ar traits clairs, --am-do dorures) ; valeurs : couleur dominante de la carte,
// puis couleur de ses cristaux ou la même en clair, puis des lettres : « s » si son fond est sombre (classe .am-s : la
// gravure du fond en lumière colorée, l'éclaircissement ne ressortant que sur un fond clair), « c » si son contour brille dans la couleur du
// trait imprimé (image contour-couleur, --am-cc ; classe .am-cc) plutôt qu'en arc-en-ciel ; « m » si la grille de sa robe
// rouge est à part (gravure-maille, --am-gm : calque .am-gm, dorée partout) ; « p » si la gravure du fond part en
// rayons d'un point de fuite (le ciel de Xingqiu R3), donné en 4e champ (« x% y% » de la carte) : calque .am-pl, une
// lumière qui descend chaque rayon de la gravure quand la carte bouge ; « t » si son lineart est fait de texture, à la
// couleur de ce qu'il borde (classe .am-lt : son reflet blanc adouci, pris dans la couleur du trait ; toutes les cartes
// depuis le 2026-12-10) ; « b » si un décor est texturé dans sa couleur (les épées d'eau de Xingqiu R4, 2026-12-10 :
// masque decor-texture, calque .am-db), cette couleur en 5e champ (le 4e, vide sans « p ») ; « v » si une lumière parcourt
// une partie de son décor selon l'orientation de la carte, comme celle des rayons (les talismans de Chongyun R3,
// 2026-12-11 : masques vague et vague-phase, calque .am-vg) ; « n » si la carte n'a pas de gravure (les R3 d'action et
// d'accessoire, demandé le 2026-12-12 : ni gravure du fond, ni gravure sur le sujet ; classe .am-ng : pas de calques
// .am-gr ni .am-gp, et le fond garde le reflet des R1). Si ses calques sont publiés, son
// texte est reposé par-dessus le holo (.am-tx : l'image de la carte, découpée par le calque du texte, --am-tx) : la
// gravure et les traits passent dessous sans s'interrompre ; affichées par les deux outils. Carte en grand seulement ; dans la grille, la carte n'a plus que la lumière du curseur.
const AMAZING = new Map([
  // premier jet de toutes les R3 et R4 de personnage (2026-12-11) : calques relevés d'office (tools/calques_auto.py),
  // textures et fond au thème de l'élément ; liste js/amazing.js, écrite par tools/amazing_faces.py. Les cartes
  // faites à la main, ci-dessous, passent avant.
  ...AMAZING_AUTO,
  ['GCG01B-C014#4', '#b7894f,#e7c885,cmt'],
  // R3 sans scan, d'après la R4 du même personnage (tools/amazing_r3.py ; demandé le 2026-12-09) : à la place du holo de
  // base des R3
  ['GCG01B-C014#3', '#d6b86d,#e6cc7e,cmt'],
  // Keqing R4 et R3 (2026-12-11) : sur des calques relevés d'office, au thème de la foudre (éclairs et arcs
  // d'énergie texturés, parcourus par le courant ; fond en maille d'éclairs)
  ['GCG01B-C008#4', '#8881c0,#bdade5,cstbv,,#ab9ee7'],
  ['GCG01B-C008#3', '#877ebb,#c5b0e8,cstbv,,#ad9de9'],
  // sans scan (2026-12-10) : textures de sa R3, épées d'eau en décor texturé bleu
  ['GCG02B-C022#4', '#98d8b6,#aadcc0,cptb,100.3% -53.1%,#7bdafb'],
  ['GCG01B-C002#3', '#87bdeb,#9dd1f8,cstbv,,#96c7f1'],
  // sans scan ni calques de l'utilisateur (2026-12-11) : les effets de sa R3, sur des calques relevés d'office (premier jet)
  ['GCG01B-C002#4', '#91b9ef,#a9ccfa,cstbv,,#abd5fa'],
  // Ganyu R3 et R4 (2026-12-11) : de même, calques relevés d'office (premier jet)
  ['GCG01B-C001#3', '#6ecddb,#8edee3,ctbv,,#93d8d6'],
  ['GCG01B-C001#4', '#899edc,#b2c0f1,ctbv,,#90c8e9'],
  // Ayaka R3 et R4 (2026-12-12) : de même, calques repris par Claude (premier jet) ; pétales brillants, arcs de glace
  // texturés sur la R4
  ['GCG01B-C003#3', '#6271aa,#9cb0e4,cst'],
  ['GCG01B-C003#4', '#6374aa,#9db8e7,ctbv,,#aab9e0'],
  ['GCG02B-C022#3', '#90d4af,#abd7b1,cpt,100.3% -53.1%'],
]);
// Dorures (demandé le 2026-12-08 : l'or validé sur Noëlle R4, décliné sur toutes les R3 et R4) : un masque par carte
// (img/<série>/holo/<carte>(<rareté>).dorure.webp ; tools/dorures.py, tools/amazing.py pour Noëlle R4), --am-do, pour
// le calque .am-do de la carte en grand (classe .dor) : en R4 le cadre du nom, ses lettres, le chiffre des PV et
// l'hexagone de la rareté ; en R3 les lettres du nom (pas la bordure), le chiffre des PV (ou du coût) et l'hexagone.
const hasDorure = (id, g) => (g === '3' || g === '4') && IMAGES.has(`${id}#${g}`);
// Sur téléphone (la mise en page mobile, ou l'économiseur de données), les masques du holo en demi-taille, 688 × 960,
// la taille de la photo de la carte (img/<série>/holo/petit/, tools/holo_petits.py ; demandé le 2026-12-11) : ~0,55 Mo
// par carte au lieu de ~1,5 Mo, quatre fois moins de mémoire, la gravure fine un peu moins nette.
const TEL = matchMedia('(max-width: 640px)');
const holoPetit = () => TEL.matches || !!(navigator.connection && navigator.connection.saveData);
const holoUrl = (id, g, k) => new URL(`img/${id.split('-')[0]}/holo/${holoPetit() ? 'petit/' : ''}${encodeURIComponent(`${id}(${g})`)}.${k}.webp`, document.baseURI).href;
// Vignettes de la grille (lazy) : hors R2 (leur ciel reste un peu visible au repos), leurs effets sont nuls au repos et elles ne s'inclinent qu'à la souris ; leur
// masque n'est donc chargé qu'au premier survol (data-fm, posé par le survol de la grille) : rien au doigt.
function shineAttrs(id, g, { lazy = false } = {}) {
  const vars = [];
  let data = '';
  if (IMAGES.has(`${id}#${g}`)) {
    if (lazy && g !== '2') data = ` data-fm="${maskUrl(id, g, 'm')}"`;
    else vars.push(`--fm:url('${maskUrl(id, g, 'm')}')`);
  }
  if (g === '2') {
    vars.push(`--fc:url('${CALQUES.has(`${id}#2`) ? maskUrl(id, g, 'c') : FRAME_R2}')`);
    const [lis = '', , lum = ''] = (COULEURS_R2.get(id) || '').split(';');
    lis.split(',').filter(Boolean).forEach((c, i) => vars.push(`--c${i + 1}:${c}`));
    if (lum) vars.push(`--lum:${lum}`);
    // --cos en cqi (largeur de la carte) : le même endroit du ciel quelle que soit la taille de la carte
    let h = 2166136261;
    for (const ch of id) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
    vars.push(`--cos:${((h >>> 0) % 1000) / 10}cqi ${(((h >>> 0) >>> 10) % 1397) / 10}cqi`);
    // --aox, --aoy : où part l'arc-en-ciel du holo, propre à chaque carte (sinon le même partout au même endroit)
    const h2 = Math.imul(h ^ 0x9e3779b9, 16777619) >>> 0;
    vars.push(`--aox:${h2 % 100}%`, `--aoy:${(h2 >>> 8) % 100}%`);
  }
  if (!lazy && AMAZING.has(`${id}#${g}`)) {
    const [j, c, plus = '', vp = '', b = ''] = AMAZING.get(`${id}#${g}`).split(',');
    // (« n » : une carte sans gravure, ses trois masques de gravure n'existent pas)
    const masques = [...(plus.includes('n') ? [] : [['gr', 'gravure'], ['gp', 'gravure-perso'], ['gf', 'gravure-foil']]), ['ct', 'contour'], ['tr', 'traits'], ['ar', 'aretes']];
    if (plus.includes('c')) masques.push(['cc', 'contour-couleur']);
    if (plus.includes('m')) masques.push(['gm', 'gravure-maille']);
    // la gravure du ciel seule et la phase de chaque rayon : la lumière qui descend les rayons
    if (plus.includes('p')) masques.push(['gc', 'gravure-ciel'], ['rp', 'rayons']);
    // le décor texturé, dans sa couleur
    if (plus.includes('b')) masques.push(['db', 'decor-texture']);
    // là où passe la vague (les talismans)
    if (plus.includes('v')) masques.push(['vg', 'vague'], ['vh', 'vague-phase']);
    // le texte reposé au tracé de ses lettres (tools/texte_encre.py ; le calque « texte » n'est qu'une barre au milieu
    // de chaque ligne : elle découpait une bande sans holo, relevé le 2026-12-09)
    if (CALQUES.has(`${id}#${g}`)) vars.push(`--am-tx:url('${holoUrl(id, g, 'texte')}')`);
    for (const [v, k] of masques) vars.push(`--am-${v}:url('${holoUrl(id, g, k)}')`);
    vars.push(`--am-j:${j}`, `--am-c:${c}`);
    // le point de fuite des rayons du ciel (« p »), en % de la carte : fixe
    if (vp) vars.push(`--am-vp:${vp}`);
    if (b) vars.push(`--am-b:${b}`);
  }
  if (!lazy && hasDorure(id, g)) vars.push(`--am-do:url('${holoUrl(id, g, 'dorure')}')`);
  return { style: (vars.length ? ` style="${vars.join(';')}"` : '') + data };
}
function imageUrl(id, g) {
  const own = bundled(id, g);
  if (own) return own;
  const c = byId.get(id);
  for (const o of c?.grades || []) { const u = bundled(id, o); if (u) return u; }
  return null;
}

// Boosters dont les images sont validées ; les cartes des autres boosters portent un petit filigrane « Work in progress ».
// Les cartes terminées (« carte#rareté », validées par l'utilisateur) n'en ont pas non plus, quel que soit leur booster
// (demandé le 2026-12-09) : Noëlle R4 et R3, Xingqiu R3.
const VALIDES = new Set(['GCG01B']);
const TERMINEES = new Set(['GCG01B-C014#4', 'GCG01B-C014#3', 'GCG02B-C022#3', 'GCG02B-C022#4', 'GCG01B-C008#3', 'GCG01B-C008#4', 'GCG01B-C002#3', 'GCG01B-C002#4']);
const wipHtml = (card, g) => SET_BY_ID.get(card.set)?.kind === 'booster' && !VALIDES.has(card.set) && !TERMINEES.has(`${card.id}#${g}`)
  ? '<span class="wip" aria-hidden="true">Work in progress</span>' : '';

// Vue « Masques » de la carte en grand : le holo seul, sans l'illustration (toutes les cartes) et, pour les cartes dont les calques sont
// publiés (js/calques.js, tools/calques_r1.py à calques_r4.py), chaque calque dans sa couleur ; les cases cochées
// dans #z-mlist. Ordre d'empilement par rareté : en R2, le personnage et la goutte passent par-dessus le liseré.
const calquesNoms = (g) => ({ 2: CALQUES_NOMS_R2, 3: CALQUES_NOMS_R34, 4: CALQUES_NOMS_R34 }[g] || CALQUES_NOMS);
const calqueUrl = (id, g, k) => new URL(`img/${id.split('-')[0]}/calques/${encodeURIComponent(`${id}(${g})`)}.${k}.webp`, document.baseURI).href;
const hasCalques = (id, g) => CALQUES.has(`${id}#${g}`);
function masksHtml(id, g) {
  const layers = hasCalques(id, g)
    ? calquesNoms(g).map((k) => `<i class="mv k-${k}" data-k="${k}" data-url="${calqueUrl(id, g, k)}" style="--mk:url('${calqueUrl(id, g, k)}')"></i>`).join('') : '';
  return layers;
}

function faceHtml(card, g, { big = false } = {}) {
  const icon = card.type === 'personnage' ? (card.element || 'neutre') : card.sub === 'resonance' && card.element ? card.element : card.sub;
  const meta = card.type === 'personnage' ? (ELEMENTS[card.element] || 'Personnage') : SUBS[card.type][card.sub];
  // Carte en grand : l'image en double taille, agrandie par tools/agrandir.py (cf-hd), par-dessus l'image du classeur,
  // déjà chargée en général : la carte s'affiche tout de suite, la @2x arrive en fondu dès qu'elle est là.
  const photo = imageUrl(card.id, g);
  if (photo) {
    const shine = shineAttrs(card.id, g, { lazy: !big });
    const imgs = big
      ? `<img class="cf-photo" src="${photo}" alt="" draggable="false" decoding="async">
      <img class="cf-photo cf-hd" src="${photo.replace(/\.webp$/, '@2x.webp')}" alt="" draggable="false" decoding="async">`
      : `<img class="cf-photo" src="${photo}" alt="" draggable="false" decoding="async" loading="lazy">`;
    const am = AMAZING.has(`${card.id}#${g}`);
    const amPlus = am ? AMAZING.get(`${card.id}#${g}`).split(',')[2] || '' : '';
    const amS = amPlus.includes('s');
    // le texte de la carte par-dessus le holo (les dorures, elles, par-dessus le texte : l'hexagone de la rareté)
    const amTx = am && big && hasCalques(card.id, g) ? `<i class="am-tx" style="background-image:url('${photo.replace(/\.webp$/, '@2x.webp')}'),url('${photo}')"></i>` : '';
    const amGm = amPlus.includes('m') ? '<i class="am-gm"></i>' : '';
    const amPl = amPlus.includes('p') ? '<i class="am-pl"><i></i></i>' : '';
    const amDb = amPlus.includes('b') ? '<i class="am-db"></i>' : '';
    const amVg = amPlus.includes('v') ? '<i class="am-vg"><i></i></i>' : '';
    const amNg = amPlus.includes('n');
    const amHtml = am && big ? `${amNg ? '' : '<i class="am-gr"></i>'}${amPl}${amNg ? '' : '<i class="am-gp"></i>'}${amGm}<i class="am-ar"></i>${amDb}${amVg}<i class="am-tr"></i><i class="am-ct"></i>${amTx}` : '';
    const dor = big && hasDorure(card.id, g);
    return `
    <div class="cf g${g} t-${card.type} has-photo${big ? ' big' : ''}${am ? ' am' : ''}${amS ? ' am-s' : ''}${amPlus.includes('c') ? ' am-cc' : ''}${amPlus.includes('t') ? ' am-lt' : ''}${am && amNg ? ' am-ng' : ''}${dor ? ' dor' : ''}"${shine.style}>
      ${imgs}
      <i class="lisere"></i><i class="holo"></i><i class="tint"></i><i class="rim"></i><i class="foil"></i>${amHtml}${dor ? '<i class="am-no"></i><i class="am-do"></i>' : ''}<i class="sheen"></i><i class="glare"></i>${big ? masksHtml(card.id, g) : ''}${wipHtml(card, g)}
    </div>`;
  }
  return `
    <div class="cf g${g} t-${card.type}${big ? ' big' : ''}">
      <div class="cf-frame">
        <div class="cf-art">
          ${glyph(icon, 'cf-glyph')}
          <span class="cf-ini">${esc(initials(card.name))}</span>
        </div>
        <div class="cf-txt">
          <span class="cf-name">${esc(card.name)}</span>
          <span class="cf-meta">${esc(meta)}</span>
        </div>
        <div class="cf-foot"><span>${esc(card.id)}</span><b>${GRADES[g].label}</b></div>
      </div>
      <i class="holo"></i><i class="glare"></i>${wipHtml(card, g)}
    </div>`;
}

// Dos des cartes (tools/dos.py), montré seulement dans la vue en grand, sans holo ni calque : le dos commun, scanné
// sur une vraie carte.
const backHtml = () => `
    <div class="cf dos big">
      <img class="cf-photo" src="img/dos-commun.webp" alt="Dos de la carte" draggable="false" decoding="async">
    </div>`;

// ------------------------------------------------------------------ filtres

function variants() {
  const out = [];
  for (const c of cards) for (const g of c.grades) out.push({ c, g });
  return out;
}

function matches({ c, g }, f, skip = '') {
  if (f.q && skip !== 'q') {
    const q = norm(f.q);
    if (!norm(`${c.name} ${c.cn} ${c.id} ${c.character}`).includes(q)) return false;
  }
  if (f.set && skip !== 'set') {
    if (f.set.startsWith('wave:') ? String(waveOf(c.set)) !== f.set.slice(5) : c.set !== f.set) return false;
  }
  if (f.type && skip !== 'type') {
    const [t, s] = f.type.split(':');
    if (c.type !== t || (s && c.sub !== s)) return false;
  }
  if (f.char && skip !== 'char' && c.character !== f.char) return false;
  if (f.elem && skip !== 'elem' && c.element !== f.elem) return false;
  if (f.region && skip !== 'region' && !(PERSOS[c.character] || []).includes(f.region)) return false;
  if (f.grade && skip !== 'grade' && g !== f.grade) return false;
  if (f.status !== 'all' && skip !== 'status') {
    const has = count(c.id, g) > 0;
    if ((f.status === 'owned') !== has) return false;
  }
  return true;
}

function fillSelect(sel, first, options, value) {
  sel.innerHTML = `<option value="">${esc(first)}</option>` +
    options.map((o) => o.group != null
      ? `<optgroup label="${esc(o.group)}">${o.items.map((i) => `<option value="${esc(i.v)}">${esc(i.t)}</option>`).join('')}</optgroup>`
      : `<option value="${esc(o.v)}">${esc(o.t)}</option>`).join('');
  sel.value = options.some((o) => o.v === value || (o.items || []).some((i) => i.v === value)) ? value : '';
  return sel.value;
}

// Filtres en icônes (élément, région) ou en avatars (personnage) : un bouton par valeur, un appui l'active ou
// l'enlève. Seules les valeurs encore possibles avec les autres filtres sont proposées.
const ICONS = new URL('img/icones/', document.baseURI).href; // URL absolue : dans une variable CSS, une URL relative partirait de css/
const icon = (name) => `<i class="ico" style="--ico:url('${ICONS}${name}.webp')" aria-hidden="true"></i>`;
function fillPick(box, key, options, value) {
  const v = options.some((o) => o.v === value) ? value : '';
  box.innerHTML = options.map((o) => `<button type="button" class="pick-b" data-k="${key}" data-v="${esc(o.v)}" aria-pressed="${o.v === v}" title="${esc(o.t)}" aria-label="${esc(o.t)}">${
    o.img ? `<img src="${esc(o.img)}" alt="" loading="lazy" decoding="async" width="40" height="40">` : icon(o.ico)}</button>`).join('');
  return v;
}

// Image @2x de la carte en grand : montrée en fondu une fois chargée et décodée ; absente (pas encore agrandie par
// tools/agrandir.py) : l'image du classeur, en dessous, reste seule.
function fallback1x(root) {
  for (const img of root.querySelectorAll('img.cf-hd')) {
    // (decode borné : il ne répond pas toujours, page en arrière-plan par exemple)
    const show = () => Promise.race([img.decode().catch(() => {}), new Promise((r) => setTimeout(r, 300))])
      .then(() => img.classList.add('ready'));
    if (img.complete && img.naturalWidth) show();
    else img.addEventListener('load', show, { once: true });
    img.addEventListener('error', () => img.remove(), { once: true });
  }
}

// Précharge (en priorité basse, une fois la carte affichée) les images et le masque des cartes voisines : passer à la
// suivante ou à la précédente ne fait pas attendre.
const prefetched = new Set();
function prefetchNeighbours() {
  for (const step of [1, -1]) {
    const v = nextCard(step);
    const url = v && imageUrl(v.c.id, v.g);
    if (!url || prefetched.has(url)) continue;
    prefetched.add(url);
    const extra = v.g === '2' && hasCalques(v.c.id, v.g) ? [url.replace(/\.webp$/, '.c.webp')] : [];
    for (const u of [url, url.replace(/\.webp$/, '@2x.webp'), url.replace(/\.webp$/, '.m.webp'), ...extra]) {
      const im = new Image();
      im.fetchPriority = 'low';
      im.src = u;
    }
  }
}

function buildFilters() {
  const all = variants();
  // Chaque liste ne propose que les valeurs encore possibles avec les autres filtres.
  const pool = (skip) => all.filter((v) => matches(v, ui, skip));

  // Un booster par vague ; puis promos et séries ajoutées à la main.
  const sets = new Set(pool('set').map((v) => v.c.set));
  const setOpts = [];
  const boosters = CATALOG.sets.filter((s) => s.wave && sets.has(s.id)).map((s) => ({ v: s.id, t: `${s.name} (${s.id})` }));
  if (boosters.length) setOpts.push({ group: 'Boosters', items: boosters });
  const others = [...sets].filter((id) => !waveOf(id)).sort(collator.compare)
    .map((id) => ({ v: id, t: SET_BY_ID.get(id)?.name || id }));
  if (others.length) setOpts.push({ group: 'Autres', items: others });
  ui.set = fillSelect($('#f-set'), 'Toutes les séries', setOpts, ui.set);

  const tp = pool('type');
  const typeOpts = [];
  for (const t of Object.keys(TYPES)) {
    const subs = [...new Set(tp.filter((v) => v.c.type === t).map((v) => v.c.sub))];
    if (!subs.length) continue;
    if (t === 'action') {
      typeOpts.push({ group: 'Actions', items: [{ v: 'action', t: 'Toutes les actions' },
        ...Object.keys(SUBS.action).filter((s) => subs.includes(s)).map((s) => ({ v: `action:${s}`, t: SUBS.action[s] }))] });
    } else typeOpts.push({ v: t, t: TYPES[t] + 's' });
  }
  ui.type = fillSelect($('#f-type'), 'Tous les types', typeOpts, ui.type);

  const chars = [...new Set(pool('char').map((v) => v.c.character).filter(Boolean))].sort(collator.compare);
  ui.char = fillPick($('#f-char'), 'char', chars.map((c) => ({ v: c, t: c, img: avatarUrl(c) })), ui.char);
  $('#f-char-name').textContent = ui.char ? `· ${ui.char}` : '';

  const elems = new Set(pool('elem').map((v) => v.c.element).filter(Boolean));
  ui.elem = fillPick($('#f-elem'), 'elem',
    Object.keys(ELEMENTS).filter((e) => elems.has(e)).map((e) => ({ v: e, t: ELEMENTS[e], ico: e })), ui.elem);

  const regions = new Set(pool('region').flatMap((v) => PERSOS[v.c.character] || []));
  ui.region = fillPick($('#f-region'), 'region',
    Object.keys(REGIONS).filter((r) => regions.has(r)).map((r) => ({ v: r, t: REGIONS[r], ico: r })), ui.region);

  const grades = new Set(pool('grade').map((v) => v.g));
  ui.grade = fillSelect($('#f-grade'), 'Toutes les raretés',
    GRADE_ORDER.filter((g) => grades.has(g)).map((g) => ({ v: g, t: GRADES[g].label })), ui.grade);

  $('#f-sort').value = ui.sort;
  $('#f-q').value = ui.q;
  for (const b of document.querySelectorAll('.seg [data-status]')) b.setAttribute('aria-checked', String(b.dataset.status === ui.status));

  const n = ['set', 'type', 'char', 'elem', 'region', 'grade'].filter((k) => ui[k]).length;
  $('#f-count').hidden = !n;
  $('#f-count').textContent = n;
}

// ------------------------------------------------------------------ grille

function sortVariants(list) {
  const gi = (g) => GRADE_ORDER.indexOf(g);
  const byNum = (a, b) => collator.compare(a.c.id, b.c.id) || gi(a.g) - gi(b.g);
  if (ui.sort === 'name') return list.sort((a, b) => collator.compare(a.c.name, b.c.name) || byNum(a, b));
  if (ui.sort === 'grade') return list.sort((a, b) => gi(b.g) - gi(a.g) || byNum(a, b));
  return list.sort(byNum);
}

function render() {
  buildFilters();
  const all = variants();
  const list = sortVariants(all.filter((v) => matches(v, ui)));

  // Progression : sur les filtres choisis, quel que soit le statut.
  const scope = all.filter((v) => matches(v, ui, 'status'));
  const owned = scope.filter((v) => count(v.c.id, v.g) > 0).length;
  const pct = scope.length ? Math.round((owned / scope.length) * 1000) / 10 : 0;
  $('#p-owned').textContent = owned;
  $('#p-total').textContent = scope.length;
  $('#p-pct').textContent = `${String(pct).replace('.', ',')} %`;
  $('#p-bar').style.width = `${pct}%`;
  const filtered = ui.q || ui.set || ui.type || ui.char || ui.elem || ui.region || ui.grade;
  $('#p-scope').textContent = filtered ? 'avec ces filtres' : 'toute la collection, chaque rareté compte';

  $('#empty').hidden = list.length > 0;
  // Près de 1 500 cartes : on les affiche par paquets, le suivant arrive quand on approche du bas.
  shown = list;
  drawn = 0;
  $('#grid').innerHTML = '';
  drawMore();
}

const CHUNK = 96;
let shown = [];
let drawn = 0;
function tileHtml({ c, g }) {
  const n = count(c.id, g);
  return `
      <li class="tile${n ? ' owned' : ''}" data-id="${esc(c.id)}" data-g="${g}">
        <button class="tile-open" type="button" aria-label="${esc(c.name)}, ${GRADES[g].label}${n ? ', possédée' : ''}">${faceHtml(c, g)}</button>
        <button class="tile-check" type="button" role="checkbox" aria-checked="${n > 0}" aria-label="Je l'ai : ${esc(c.name)} ${GRADES[g].label}">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>
        </button>
      </li>`;
}
function drawMore() {
  if (drawn >= shown.length) return;
  const next = shown.slice(drawn, drawn + CHUNK);
  $('#grid').insertAdjacentHTML('beforeend', next.map(tileHtml).join(''));
  drawn += next.length;
  $('#more').hidden = drawn >= shown.length;
}
// (arrêté pendant que la carte en grand est ouverte : sinon il est recalculé à chaque image de son balancement)
const moreIO = new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) drawMore(); }, { rootMargin: '1200px 0px' });
moreIO.observe($('#more'));

function refreshTile(li) {
  const { id, g } = li.dataset;
  const n = count(id, g);
  li.classList.toggle('owned', n > 0);
  li.querySelector('.tile-check').setAttribute('aria-checked', String(n > 0));
}

// Mise à jour sans tout redessiner quand on coche (la carte reste en place, même si le filtre « manquantes » est actif).
function refreshProgress() {
  const scope = variants().filter((v) => matches(v, ui, 'status'));
  const owned = scope.filter((v) => count(v.c.id, v.g) > 0).length;
  const pct = scope.length ? Math.round((owned / scope.length) * 1000) / 10 : 0;
  $('#p-owned').textContent = owned;
  $('#p-pct').textContent = `${String(pct).replace('.', ',')} %`;
  $('#p-bar').style.width = `${pct}%`;
}

// ------------------------------------------------------------------ effet holo

function tilt(el, x, y, gain = 1) {
  // x, y entre 0 et 1 ; gain : force de l'effet (un peu plus au gyroscope, où le téléphone bouge peu)
  el.style.setProperty('--mx', `${(x * 100).toFixed(1)}%`);
  el.style.setProperty('--my', `${(y * 100).toFixed(1)}%`);
  el.style.setProperty('--rx', `${((0.5 - y) * 22).toFixed(2)}deg`);
  el.style.setProperty('--ry', `${((x - 0.5) * 26).toFixed(2)}deg`);
  el.style.setProperty('--hyp', Math.min(1, Math.hypot(x - 0.5, y - 0.5) * 2 * gain).toFixed(3));
  el.style.setProperty('--bgx', `${(30 + x * 40).toFixed(1)}%`);
  el.style.setProperty('--bgy', `${(30 + y * 40).toFixed(1)}%`);
}
function untilt(el) {
  pointerAt.delete(el);
  for (const p of ['--mx', '--my', '--rx', '--ry', '--hyp', '--bgx', '--bgy']) el.style.removeProperty(p);
  el.classList.remove('active', 'gyro', 'swaying');
  delete el.dataset.swayT; delete el.dataset.pose;  // (le balancement, ou la pose, reprend en douceur)
}
// La position du pointeur se lit sur le cadre qui porte la carte, jamais sur la carte inclinée : ses bords bougent avec
// l'inclinaison, et au bord la carte échapperait au pointeur puis reviendrait dessous (effet saccadé). Une seule mise à
// jour par image affichée (la souris envoie souvent plusieurs mouvements par image) : la dernière position.
const pointerAt = new Map();
function tiltAt(el, e) {
  const first = !pointerAt.has(el);
  pointerAt.set(el, [e.clientX, e.clientY]);
  if (!first) return;
  // (effets allégés : 30 mises à jour par seconde au plus)
  (leger ? (f) => setTimeout(f, 33) : requestAnimationFrame)(() => {
    const p = pointerAt.get(el);
    if (!p) return;  // (relâchée entre-temps : untilt)
    pointerAt.delete(el);
    const r = el.parentElement.getBoundingClientRect();
    const c = (v) => Math.max(0, Math.min(1, v));
    tilt(el, c((p[0] - r.left) / r.width), c((p[1] - r.top) / r.height));
    el.classList.add('active');
  });
}
// Souris ou stylet seulement : au doigt, la carte ne bouge pas (le doigt sert à changer de rareté en glissant).
function bindTilt(el) {
  const box = el.parentElement;
  const move = (e) => { if (e.pointerType !== 'touch') tiltAt(el, e); };
  box.onpointermove = move;
  box.onpointerdown = move;
  box.onpointerleave = (e) => { if (e.pointerType !== 'touch') untilt(el); };
}

// Survol des cartes de la grille (souris seulement : au doigt, l'effet est dans la carte en grand).
const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
$('#grid').addEventListener('pointermove', (e) => {
  if (!finePointer.matches || e.pointerType !== 'mouse') return;
  const cf = e.target.closest('.tile.owned .tile-open')?.querySelector('.cf');
  if (!cf) return;
  if (cf.dataset.fm) { cf.style.setProperty('--fm', `url('${cf.dataset.fm}')`); delete cf.dataset.fm; }
  tiltAt(cf, e);
});
$('#grid').addEventListener('pointerout', (e) => {
  const box = e.target.closest('.tile-open');
  const cf = box?.querySelector('.cf');
  if (cf && !box.contains(e.relatedTarget)) untilt(cf);
});

// Gyroscope dans la carte en grand : la carte suit le téléphone, et l'effet un peu plus fort qu'à la souris. Les
// mouvements se lisent par rapport à la façon dont on tient le téléphone (`rest`, qui la rattrape en ~4 s) : quel que
// soit l'angle, un petit mouvement allume l'effet (30° pour aller au bout). Au repos, la lumière vient d'un peu au-dessus
// à gauche (`REST_X`, `REST_Y`) : un reflet léger reste, comme une carte tenue sous une lampe.
// Fluidité (2026-12-11, « ça freeze quand je bouge mon gyro sur mon tel ») : le capteur envoie 60 mesures par seconde
// ou plus, et chacune relançait une transition de 0,12 s sur les sept variables de lumière : tous les calques de la
// carte recalculés et repeints à chaque image de l'écran, sans arrêt, même téléphone posé (le bruit du capteur
// suffit). Les mesures ne font donc plus que noter où aller (`gyroTo`) ; la carte y va par `gyroTick`, 30 fois par
// seconde au plus (20 en effets allégés), sans transition (.gyro, css/style.css), adoucie ici (elle fait à chaque pas
// une partie du chemin), et plus du tout quand elle y est : téléphone immobile, rien n'est repeint.
let gyroEl = null;
let gyroTo = null, gyroAt = null, gyroRaf = 0, gyroLast = 0;
let rest = null;
const REST_X = 0.4, REST_Y = 0.37;
function onOrient(e) {
  if (!gyroEl || !gyroEl.isConnected || gyroEl.matches(':hover') || e.beta == null) return;
  const b = e.beta, gm = e.gamma || 0, t = e.timeStamp;
  // (après une pause, ou si le téléphone a fait un grand tour : on repart de la position actuelle)
  if (!rest || t - rest.t > 1000 || Math.abs(b - rest.b) > 60 || Math.abs(gm - rest.g) > 60) rest = { b, g: gm, t };
  const k = Math.min(1, (t - rest.t) / 4000);
  rest.b += (b - rest.b) * k;
  rest.g += (gm - rest.g) * k;
  rest.t = t;
  const c = (v) => Math.max(0, Math.min(1, v));
  gyroTo = [c(REST_X + (gm - rest.g) / 60), c(REST_Y + (b - rest.b) / 60)];
  if (!gyroRaf) gyroRaf = requestAnimationFrame(gyroTick);
}
function gyroTick(t) {
  gyroRaf = 0;
  const el = gyroEl;
  if (!el || !el.isConnected || !gyroTo || document.hidden) return;
  if (t - gyroLast < (leger ? 50 : 33)) { gyroRaf = requestAnimationFrame(gyroTick); return; }
  if (!el.classList.contains('gyro')) {
    // (première mesure sur cette carte : on part d'où est sa lumière, celle du balancement)
    const de = (p, v) => { const n = parseFloat(el.style.getPropertyValue(p)); return isNaN(n) ? v : n / 100; };
    gyroAt = [de('--mx', gyroTo[0]), de('--my', gyroTo[1])];
  }
  const dx = gyroTo[0] - gyroAt[0], dy = gyroTo[1] - gyroAt[1];
  // (arrivée, à moins de 0,3° : rien à faire jusqu'à la prochaine mesure qui s'en écarte)
  if (Math.hypot(dx, dy) < .005 && el.classList.contains('gyro')) return;
  gyroAt = [gyroAt[0] + dx * .5, gyroAt[1] + dy * .5];
  gyroLast = t;
  tilt(el, gyroAt[0], gyroAt[1], 1.2);
  el.classList.add('active', 'gyro');  // (.gyro : sans transition ; le holo des R2 plus fort, css/style.css)
  if (mesure) mesure.at = t;  // (la durée de cette image compte pour choisir les effets allégés : swayTick)
  gyroRaf = requestAnimationFrame(gyroTick);
}
// iOS (et les Chrome récents) demandent l'autorisation, à demander pendant un appui : à l'ouverture d'une carte, ou au
// premier appui dans la carte en grand si elle a été ouverte par un lien. Ailleurs, on écoute directement.
let gyroOn = false;
function startGyro() {
  if (gyroOn || !('DeviceOrientationEvent' in window) || finePointer.matches) return;
  gyroOn = true;
  const ask = DeviceOrientationEvent.requestPermission;
  if (typeof ask !== 'function') { addEventListener('deviceorientation', onOrient); return; }
  // (on écoute quelle que soit la réponse : refusé, rien n'arrive ; demandé hors d'un appui, on redemandera au suivant)
  ask.call(DeviceOrientationEvent).catch(() => { gyroOn = false; })
    .finally(() => addEventListener('deviceorientation', onOrient));
}
if (typeof window.DeviceOrientationEvent?.requestPermission === 'function') {
  const onTap = (e) => { if (e.target.closest?.('.tile-open, #dlg-zoom')) startGyro(); };
  document.addEventListener('click', onTap, true);
  document.addEventListener('touchend', onTap, true);
} else startGyro();

// ------------------------------------------------------------------ carte en grand

let current = null;

// L'adresse de la carte ouverte : carte/<numéro>-R<rareté>.html (ex. carte/GCG01B-C005-R4.html), pour y revenir ou la
// partager. C'est une vraie page (écrite par tools/apercus.mjs) : elle porte l'aperçu du lien, avec le nom et l'image
// de la carte, et renvoie ici avec ?carte=<numéro>-R<rareté>, que l'appli ouvre. Un site statique ne peut pas donner
// un aperçu différent à ?carte=… : il faut une page par carte. Les anciens liens (?carte=…, #<numéro>-R<rareté>)
// s'ouvrent toujours.
const cardUrl = (id, g) => `${ROOT}carte/${id}-R${g}.html`;
// L'adresse du classeur, sans carte : la racine et les filtres.
const baseUrl = () => ROOT + filterQuery();
function parseRef(ref) {
  const m = /^(.+)-R([1-4])$/.exec(ref ?? '');
  const c = m && byId.get(m[1]);
  if (!c) return null;
  return { id: c.id, g: c.grades.includes(m[2]) ? m[2] : c.grades[0] };
}
function cardInUrl() {
  const m = location.pathname.startsWith(`${ROOT}carte/`) && /^([^/]+?)(?:\.html)?$/.exec(location.pathname.slice(ROOT.length + 6));
  return parseRef(m ? m[1] : new URLSearchParams(location.search).get('carte'));
}
// Ancien lien : la carte est lue après le #, qui est retiré de l'adresse (la carte s'ouvre ensuite à la nouvelle).
function takeOldHash() {
  let ref = location.hash.slice(1);
  try { ref = decodeURIComponent(ref); } catch { return null; }
  const h = parseRef(ref);
  if (h) history.replaceState(null, '', baseUrl());
  return h;
}
const TITLE = document.title;
function setCardUrl(id, g) {
  const url = cardUrl(id, g);
  document.title = `${byId.get(id).name} · R${g} · Classeur TCG`; // (le titre que reprend le partage du navigateur)
  if (location.pathname === url && !location.search && !location.hash) return;
  // Ouvrir une carte ajoute une étape (le retour du navigateur la ferme) ; changer de rareté ou de carte la remplace.
  if (history.state?.card) history.replaceState({ card: true }, '', url);
  else history.pushState({ card: true }, '', url);
}

// Raretés dans l'ordre où la carte les a, et le sens d'un changement (1 : la suivante, -1 : la précédente).
const stepOf = (from, to) => Math.sign(GRADE_ORDER.indexOf(to) - GRADE_ORDER.indexOf(from));

// Une image est prête : chargée (ou, si l'agrandie @2x manque, son remplaçant chargé), sinon on n'attend pas plus de 3 s.
function loaded(img) {
  if (img.complete && img.naturalWidth) return img.decode().catch(() => {});
  return new Promise((res) => {
    img.addEventListener('load', () => img.decode().catch(() => {}).then(res));
    setTimeout(res, 3000);
  });
}

// Pose une carte sur la scène : la nouvelle attend ses images (un repère animé s'affiche si c'est long), puis arrive en
// fondu ou en glissant pendant que l'ancienne s'en va (dir : 1 depuis la droite, -1 depuis la gauche ; vert : depuis le
// bas, ou le haut), ou en tournant (flip : on retourne la carte). Un changement plus récent annule celui qui attendait
// encore. back : le dos de la carte au lieu de sa face.
function showFace(stage, g, { dir = 0, vert = false, back = false, flip = false } = {}) {
  const n = (stage._n = (stage._n || 0) + 1);
  const olds = [...stage.querySelectorAll('.cf')];
  const card = byId.get(current.id);
  stage.insertAdjacentHTML('beforeend', back ? backHtml() : faceHtml(card, g, { big: true }));
  const cf = stage.lastElementChild;
  if (flip) cf.classList.add('flip');
  cf.classList.toggle('vert', vert);
  fallback1x(cf);
  cf.style.setProperty('--dir', dir);
  cf.classList.add('enter');
  const leave = () => {
    for (const o of olds) {
      if (!o.isConnected || o.classList.contains('leave')) continue;
      untilt(o);
      o.classList.toggle('flip', flip);
      o.classList.toggle('vert', vert);
      o.style.setProperty('--dir', -dir);
      o.classList.add('leave');
      setTimeout(() => o.remove(), reduceMotion.matches ? 0 : 420);
    }
  };
  if (flip) leave(); // on retourne la carte : l'ancienne face tourne tout de suite, la nouvelle suit une fois prête
  const slow = setTimeout(() => { if (n === stage._n) stage.classList.add('loading'); }, 120);
  Promise.all([...cf.querySelectorAll('img:not(.cf-hd)')].map(loaded)).then(() => {
    clearTimeout(slow);
    if (n !== stage._n) { cf.remove(); return; }
    stage.classList.remove('loading');
    requestAnimationFrame(() => {
      cf.classList.remove('enter');
      if (!back) setTimeout(prefetchNeighbours, 600);
      if (flip) setTimeout(() => cf.classList.remove('flip'), 500);
      leave();
    });
  });
  bindTilt(cf);
  gyroEl = cf;
  return cf;
}

// Un appui bref sans glisser (bouton principal seulement : un clic droit ne fait rien).
function onTap(el, fn) {
  let down = null;
  el.addEventListener('pointerdown', (e) => { down = e.button === 0 ? { x: e.clientX, y: e.clientY, t: e.timeStamp } : null; });
  el.addEventListener('pointerup', (e) => {
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 8 && e.timeStamp - down.t < 450) fn();
    down = null;
  });
}

// La carte en grand, ouverte directement depuis le classeur. À gauche, ses raretés (un appui, ou un glissé horizontal
// sur la carte : vers la gauche, la rareté suivante) et la coche « je l'ai » de celle qu'on regarde. Flèches (boutons ou
// clavier) et glissé vertical (vers le haut : la suivante) : la carte suivante ou précédente du classeur (dans l'ordre
// et avec les filtres de la grille). Un appui sur la carte la referme ; « Retourner » montre son dos (changer de rareté garde le côté regardé).
let zoomBack = false;
function openCard(id, g, dir = 0, { vert = false } = {}) {
  if (!byId.get(id)) return;
  current = { id, g };
  setCardUrl(id, g);
  const dlg = $('#dlg-zoom');
  if (!dlg.open) {
    zoomBack = false;
    $('#z-stage').innerHTML = '';
    $('#z-stage')._n = 0;
  }
  drawZoom({ dir, vert });
  if (!dlg.open) {
    dlg.showModal();
    moreIO.disconnect();
    startSway();
  }
}
$('#dlg-zoom').addEventListener('close', () => moreIO.observe($('#more')));

// ------------------------------------------------------------------ fluidité (2026-12-09)
// Demandé : « pas très fluide » sur un PC portable. Mesuré (processeur ralenti 6 fois) : la carte en grand passait de
// 236 à 22 images par seconde quand elle se balançait seule : tous ses calques d'effet recalculés et repeints à chaque
// image de l'écran (240 fois par seconde sur un écran à 240 Hz), plus la page cachée derrière. Le balancement est donc
// mené ici, à 30 images par seconde au plus (avant : une animation CSS, à la fréquence de l'écran), la page derrière
// n'est plus dessinée (css/style.css), et sur une machine qui peine, les effets sont allégés (.leger : la carte ne se
// balance plus, elle reste posée de biais ; le pointeur à 30 images par seconde, sans transition ; pas de flou
// derrière) : choisi tout seul d'après la durée des images du balancement, ou au bouton « Allégé ».
const LEGER = 'classeur-tcg-leger';
let leger = localStorage.getItem(LEGER) === '1';
function setLeger(on, save) {
  leger = on;
  document.documentElement.classList.toggle('leger', on);
  $('#z-leger').setAttribute('aria-pressed', on);
  if (save) localStorage.setItem(LEGER, on ? '1' : '0');
  const cf = $('#z-stage .cf.has-photo');
  if (cf) { cf.classList.remove('swaying'); delete cf.dataset.swayT; delete cf.dataset.pose; }
}
setLeger(leger, false);
$('#z-leger').addEventListener('click', () => setLeger(!leger, true));
// Les trois poses du balancement (0, 50 et 100 %), parcourues en 7 s, aller puis retour, adoucies entre deux poses
// (comme l'ancienne animation sway) ; R2 : l'arc-en-ciel dérive en plus, en 5 s (ancienne arc-drift).
const POSES = [[38, 42, 30, 25, .35, 3, -4], [52, 50, 55, 40, .15, 0, 1], [64, 58, 75, 55, .4, -3, 5]];
const doux = (s) => s * s * (3 - 2 * s);
const aller = (t, d) => { const p = (t / d) % 2; return p > 1 ? 2 - p : p; };
function pose(t) {
  const p = aller(t, 7000), i = p < .5 ? 0 : 1, k = doux((p - i * .5) * 2);
  return POSES[i].map((a, j) => a + (POSES[i + 1][j] - a) * k);
}
let swayRaf = 0, swayLast = 0, mesure = null;
function startSway() {
  if (!swayRaf) swayRaf = requestAnimationFrame(swayTick);
  if (localStorage.getItem(LEGER) === null && !leger) mesure = { t0: performance.now(), at: 0, d: [] };
}
function swayTick(t) {
  const dlg = $('#dlg-zoom');
  if (!dlg.open) { swayRaf = 0; mesure = null; return; }
  swayRaf = requestAnimationFrame(swayTick);
  // durée d'une image qui a porté une mise à jour (après la première seconde : le chargement des images)
  if (mesure?.at) {
    if (t - mesure.t0 > 1000 && !document.hidden) mesure.d.push(t - mesure.at);
    mesure.at = 0;
    if (mesure.d.length >= 40) {
      const d = mesure.d.sort((a, b) => a - b)[20];
      if (d > 30) { setLeger(true, true); console.info(`effets allégés : ${d.toFixed(0)} ms par image`); }
      mesure = null;
    }
  }
  if (t - swayLast < 33) return;
  const cf = dlg.querySelector('.zoom-card > .cf.has-photo:not(.leave)');
  if (!cf || cf.matches('.active, .gyro') || reduceMotion.matches || document.hidden) return;
  if (leger && cf.dataset.pose) return;
  swayLast = t;
  const [bgx, bgy, mx, my, hyp, rx, ry] = leger ? POSES[0] : pose(t);
  const set = (k, v) => cf.style.setProperty(k, v);
  set('--bgx', `${bgx.toFixed(1)}%`); set('--bgy', `${bgy.toFixed(1)}%`);
  set('--mx', `${mx.toFixed(1)}%`); set('--my', `${my.toFixed(1)}%`);
  set('--hyp', hyp.toFixed(3)); set('--rx', `${rx.toFixed(2)}deg`); set('--ry', `${ry.toFixed(2)}deg`);
  if (cf.classList.contains('g2')) {
    const k = doux(aller(t, 5000));
    set('--dr', `${(15 * k).toFixed(1)}%`); set('--dry', `${(10 * k).toFixed(1)}%`);
  }
  if (leger) { cf.dataset.pose = '1'; return; }
  if (mesure) mesure.at = t;
  // les 0,7 s de transition d'abord (retour en douceur depuis le pointeur), puis sans transition
  if (!cf.dataset.swayT) cf.dataset.swayT = t;
  else if (t - cf.dataset.swayT > 700) cf.classList.add('swaying');
}
function drawZoom({ dir = 0, vert = false, flip = false } = {}) {
  const c = byId.get(current.id);
  if (!zoomBack) new Image().src = 'img/dos-commun.webp'; // (préchargé : retourner la carte ne fait pas attendre)
  const cf = showFace($('#z-stage'), current.g, { dir, vert, back: zoomBack, flip });
  onTap(cf, () => closeDialog($('#dlg-zoom')));
  syncMaskList();
  stackMasks();
  const flipBtn = $('#z-flip');
  flipBtn.setAttribute('aria-pressed', zoomBack);
  flipBtn.setAttribute('aria-label', zoomBack ? 'Voir la face de la carte' : 'Voir le dos de la carte');
  $('#z-name').textContent = c.name;
  $('#z-num').textContent = c.name === c.id ? '' : c.id;
  drawGrades();
  $('#z-prev').disabled = !nextCard(-1);
  $('#z-next').disabled = !nextCard(1);
}
function drawGrades() {
  const c = byId.get(current.id);
  $('#z-grades').innerHTML = c.grades.map((g) => `
    <button class="zg${count(c.id, g) ? ' has' : ''}" type="button" data-g="${g}" aria-pressed="${g === current.g}"
      aria-label="${GRADES[g].label}${count(c.id, g) ? ', je l\'ai' : ''}">${GRADES[g].label}<i aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></i></button>`).join('');
  const own = $('#z-own');
  own.setAttribute('aria-checked', String(count(c.id, current.g) > 0));
  own.setAttribute('aria-label', `Je l'ai en ${GRADES[current.g].label}`);
}

// vert : la nouvelle rareté arrive par le bas ou le haut (pastilles, flèches haut / bas), sinon par un côté (glissé).
function pickGrade(g, { vert = true } = {}) {
  if (g === current.g) return;
  const dir = stepOf(current.g, g);
  current.g = g;
  setCardUrl(current.id, g);
  drawZoom({ dir, vert });
}
function stepGrade(step, opts) {
  const gs = byId.get(current.id).grades;
  const g = gs[gs.indexOf(current.g) + step];
  if (g) pickGrade(g, opts);
}

// La carte suivante (step 1) ou précédente (-1) dans la grille : la prochaine case d'un autre numéro, dans la rareté
// qu'on regarde (demandé le 2026-12-08 : même si la grille montre cette carte dans une autre rareté) ; si la carte ne
// l'a pas, la plus proche qu'elle a.
function nextCard(step) {
  let i = shown.findIndex((v) => v.c.id === current.id && v.g === current.g);
  if (i < 0) i = shown.findIndex((v) => v.c.id === current.id);
  if (i < 0) return null;
  for (let j = i + step; j >= 0 && j < shown.length; j += step) {
    const { c } = shown[j];
    if (c.id === current.id) continue;
    const gs = c.grades || [];
    const g = gs.includes(current.g) ? current.g
      : [...gs].sort((a, b) => Math.abs(GRADE_ORDER.indexOf(a) - GRADE_ORDER.indexOf(current.g)) - Math.abs(GRADE_ORDER.indexOf(b) - GRADE_ORDER.indexOf(current.g)))[0] || shown[j].g;
    return { c, g };
  }
  return null;
}
function stepCard(step, { vert = false } = {}) {
  const v = nextCard(step);
  if (!v) return;
  zoomBack = false;
  openCard(v.c.id, v.g, step, { vert });
}

// Glissé sur la carte (demandé le 2026-12-07) : horizontal, la rareté (vers la gauche : la suivante, qui arrive par la
// droite) ; vertical, la carte suivante ou précédente (vers le haut : la suivante, qui arrive par le bas).
{
  const box = $('#z-stage');
  let down = null;
  box.addEventListener('pointerdown', (e) => { down = e.button === 0 ? { x: e.clientX, y: e.clientY, t: e.timeStamp } : null; });
  box.addEventListener('pointerup', (e) => {
    if (!down) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y, dt = e.timeStamp - down.t;
    down = null;
    if (dt > 1200) return;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5) stepGrade(dx < 0 ? 1 : -1, { vert: false });
    else if (Math.abs(dy) > 50 && Math.abs(dy) > Math.abs(dx) * 1.5) stepCard(dy < 0 ? 1 : -1, { vert: true });
  });
  box.addEventListener('pointercancel', () => { down = null; });
}
$('#z-grades').addEventListener('click', (e) => {
  const b = e.target.closest('[data-g]');
  if (b) pickGrade(b.dataset.g);
});
$('#z-own').addEventListener('click', () => {
  setOwned(current.id, current.g, !count(current.id, current.g));
  syncGridTile(current.id);
  drawGrades();
});
$('#z-prev').addEventListener('click', () => stepCard(-1));
$('#z-next').addEventListener('click', () => stepCard(1));
// « Masques » : ouvre la liste des masques ; chaque case cochée montre le sien dans sa couleur, à la place des effets.
// Les cases restent d'une carte à l'autre ; celles des calques sont grisées sur les cartes qui n'en ont pas.
$('#z-masks').addEventListener('click', (e) => {
  const list = $('#z-mlist');
  list.hidden = !list.hidden;
  e.currentTarget.setAttribute('aria-expanded', !list.hidden);
});
$('#z-mlist').addEventListener('change', () => {
  const dlg = $('#dlg-zoom');
  let any = false;
  for (const box of $('#z-mlist').querySelectorAll('input')) {
    dlg.classList.toggle(`show-${box.value}`, box.checked);
    any ||= box.checked;
  }
  dlg.classList.toggle('masks', any);
  stackMasks();
});
// Empilement : un calque montré cache ceux de dessous (dans l'ordre de calquesNoms, du fond aux icônes) ; chacun
// n'est donc dessiné que là où aucun calque montré au-dessus de lui n'est posé (la goutte par-dessus le contour…).
function stackMasks() {
  const dlg = $('#dlg-zoom');
  const shown = calquesNoms(current.g).filter((k) => dlg.classList.contains(`show-${k}`));
  for (const el of document.querySelectorAll('#z-stage .mv[data-k]')) {
    const above = shown.slice(shown.indexOf(el.dataset.k) + 1);
    const cf = el.closest('.cf');
    const urls = [el.dataset.url, ...above.map((k) => cf.querySelector(`.mv[data-k="${k}"]`).dataset.url)];
    const img = urls.map((u) => `url("${u}")`).join(', ');
    const ops = urls.map((_, i) => (i === 0 ? 'subtract' : 'add')).slice(0, -1).concat('add');
    const wops = urls.map((_, i) => (i === 0 ? 'source-out' : 'source-over')).slice(0, -1).concat('source-over');
    Object.assign(el.style, {
      maskImage: img, maskComposite: ops.join(', '), maskSize: '100% 100%', maskRepeat: 'no-repeat',
      webkitMaskImage: img, webkitMaskComposite: wops.join(', '), webkitMaskSize: '100% 100%', webkitMaskRepeat: 'no-repeat',
    });
  }
}
// Carte avec calques : un empilement (le fond reçoit le holo, les autres calques posés dessus le cachent là où ils
// sont). « Holo » : l'effet seul (arc-en-ciel des R1 / R3 / R4, cosmos et liseré des R2) sur un gris neutre, sans
// l'illustration, sur toutes les cartes (demandé le 2026-12-08).
function syncMaskList() {
  const own = hasCalques(current.id, current.g);
  for (const box of $('#z-mlist').querySelectorAll('input')) {
    const off = box.value !== 'm' && (!own || !calquesNoms(current.g).includes(box.value));  // (R3 / R4 : pas de contour)
    box.disabled = off;
    if (off && box.checked) { box.checked = false; $('#z-mlist').dispatchEvent(new Event('change')); }
  }
}
$('#z-flip').addEventListener('click', () => {
  zoomBack = !zoomBack;
  drawZoom({ flip: !reduceMotion.matches });
});
$('#dlg-zoom').addEventListener('keydown', (e) => {
  const step = { ArrowRight: [stepCard, 1], ArrowLeft: [stepCard, -1], ArrowDown: [stepGrade, 1], ArrowUp: [stepGrade, -1] }[e.key];
  if (!step) return;
  e.preventDefault();
  step[0](step[1]);
});

function syncGridTile(id) {
  for (const li of document.querySelectorAll(`.tile[data-id="${CSS.escape(id)}"]`)) refreshTile(li);
  refreshProgress();
  dirty = true;
}

// Quand on ferme la carte après avoir changé des coches, on redessine (filtre « manquantes »…).
let dirty = false;
$('#dlg-zoom').addEventListener('close', () => {
  zoomBack = false;
  $('#z-stage').innerHTML = '';
  $('#z-stage')._n = 0;
  gyroEl = null;
  if (dirty) { dirty = false; render(); }
  if (!$('#dlg-zoom').open) document.title = TITLE;
  // Carte fermée : l'adresse redevient celle du classeur (en revenant sur l'étape ajoutée à l'ouverture) ; sauf si
  // elle a été rouverte entre-temps (avance du navigateur).
  if (cardInUrl() && !$('#dlg-zoom').open) {
    if (history.state?.card) history.back();
    else history.replaceState(null, '', baseUrl());
  }
});
// Retour ou avance du navigateur, lien collé : la carte suit l'adresse.
addEventListener('popstate', () => {
  const h = takeOldHash() || cardInUrl();
  if (h) { if (!$('#dlg-zoom').open || h.id !== current?.id) openCard(h.id, h.g); else pickGrade(h.g); }
  else {
    for (const d of document.querySelectorAll('dialog[open]')) closeDialog(d);
    history.replaceState(history.state, '', baseUrl()); // (les filtres en cours, s'ils ont changé entre-temps)
  }
});

// ------------------------------------------------------------------ grille : clics

$('#grid').addEventListener('click', (e) => {
  const li = e.target.closest('.tile');
  if (!li) return;
  const { id, g } = li.dataset;
  if (e.target.closest('.tile-check')) {
    setOwned(id, g, !count(id, g));
    refreshTile(li);
    refreshProgress();
    if (count(id, g)) {
      li.classList.remove('pop'); void li.offsetWidth; li.classList.add('pop');
    }
    return;
  }
  if (e.target.closest('.tile-open')) openCard(id, g);
});

// ------------------------------------------------------------------ filtres : événements

let qTimer;
$('#f-q').addEventListener('input', (e) => {
  clearTimeout(qTimer);
  qTimer = setTimeout(() => { ui.q = e.target.value.trim(); saveUi(); render(); }, 120);
});
for (const [sel, k] of [['#f-set', 'set'], ['#f-type', 'type'], ['#f-grade', 'grade'], ['#f-sort', 'sort']]) {
  $(sel).addEventListener('change', (e) => { ui[k] = e.target.value; saveUi(); render(); });
}
$('.seg').addEventListener('click', (e) => {
  const b = e.target.closest('[data-status]');
  if (!b) return;
  ui.status = b.dataset.status;
  saveUi(); render();
});
$('.seg').addEventListener('keydown', (e) => {
  if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
  const bs = [...document.querySelectorAll('.seg [data-status]')];
  const i = bs.findIndex((b) => b.dataset.status === ui.status);
  const nb = bs[(i + (e.key === 'ArrowRight' ? 1 : bs.length - 1)) % bs.length];
  ui.status = nb.dataset.status; saveUi(); render(); nb.focus();
});
$('#filters-more').addEventListener('click', (e) => {
  const b = e.target.closest('.pick-b');
  if (!b) return;
  ui[b.dataset.k] = ui[b.dataset.k] === b.dataset.v ? '' : b.dataset.v;
  saveUi(); render();
});
$('#f-reset').addEventListener('click', () => {
  Object.assign(ui, { q: '', set: '', type: '', char: '', elem: '', region: '', grade: '' });
  saveUi(); render();
});
$('#btn-filters').addEventListener('click', () => {
  const open = !document.body.classList.contains('filters-open');
  document.body.classList.toggle('filters-open', open);
  $('#btn-filters').setAttribute('aria-expanded', String(open));
});

// ------------------------------------------------------------------ sauvegarde

function exportData() {
  return {
    app: 'classeur-tcg',
    format: 1,
    exported: new Date().toISOString(),
    owned: store.owned,
  };
}

async function doExport() {
  const day = new Date().toISOString().slice(0, 10);
  const name = `classeur-tcg-${day}.json`;
  const blob = new Blob([JSON.stringify(exportData(), null, 2)], { type: 'application/json' });
  const file = new File([blob], name, { type: 'application/json' });
  // Sur téléphone : feuille de partage (Drive, mail, fichiers…), sinon téléchargement.
  if (navigator.canShare?.({ files: [file] }) && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ files: [file], title: 'Classeur TCG' }); markExported(); return; }
    catch (err) { if (err.name === 'AbortError') return; }
  }
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement('a'), { href: url, download: name });
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
  markExported();
}
function markExported() {
  store.exported = new Date().toISOString();
  save(); drawSaveInfo();
  toast('Collection exportée.');
}

function drawSaveInfo() {
  const total = Object.keys(store.owned).length;
  const fmt = (d) => new Date(d).toLocaleString('fr-FR', { dateStyle: 'medium', timeStyle: 'short' });
  $('#s-last').textContent = `${total} carte${total > 1 ? 's' : ''} cochée${total > 1 ? 's' : ''}` +
    (store.exported ? `. Dernier export : ${fmt(store.exported)}.` : '. Jamais exportée.');
}

let pending = null;
$('#s-file').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f) return;
  try {
    if (f.size > 20e6) throw new Error('trop gros');
    const data = JSON.parse(await f.text());
    if (!data || typeof data !== 'object' || !data.owned) throw new Error('format');
    pending = clean(data);
    const n = Object.keys(pending.owned).length;
    $('#i-summary').textContent = `Ce fichier contient ${n} carte${n > 1 ? 's' : ''} cochée${n > 1 ? 's' : ''}` +
      (data.exported ? `, exporté le ${new Date(data.exported).toLocaleDateString('fr-FR')}.` : '.') +
      ' L\'ajouter à ta collection garde toutes les coches ; remplacer efface ce qui est sur cet appareil.';
    $('#dlg-import').showModal();
  } catch {
    toast('Ce fichier n\'est pas une sauvegarde du Classeur TCG.');
  }
});
$('#i-merge').addEventListener('click', () => {
  if (!pending) return;
  Object.assign(store.owned, pending.owned);
  finishImport('Fichier ajouté à ta collection.');
});
$('#i-replace').addEventListener('click', () => {
  if (!pending) return;
  store = { ...pending, exported: store.exported };
  finishImport('Collection remplacée par le fichier.');
});
function finishImport(msg) {
  pending = null;
  save(); rebuild(); render(); drawSaveInfo();
  closeDialog($('#dlg-import'));
  closeDialog($('#dlg-save'));
  toast(msg);
}

$('#s-export').addEventListener('click', doExport);
$('#s-reset').addEventListener('click', () => {
  if (!confirm('Effacer toute ta collection sur cet appareil ? C\'est définitif si tu n\'as pas exporté.')) return;
  store = clean({});
  save(); rebuild(); render(); drawSaveInfo();
  closeDialog($('#dlg-save'));
  toast('Collection effacée.');
});
$('#btn-save').addEventListener('click', async () => {
  drawSaveInfo();
  $('#dlg-save').showModal();
  // Demande au navigateur de ne pas effacer les données de lui-même (nettoyage auto quand l'espace manque).
  let txt = '';
  if (navigator.storage?.persist) {
    const ok = (await navigator.storage.persisted()) || (await navigator.storage.persist());
    txt = ok ? 'Le navigateur garde ces données tant que tu ne les effaces pas toi-même.'
      : 'Le navigateur peut effacer ces données s\'il manque de place : un export de temps en temps évite les mauvaises surprises.';
  }
  $('#s-persist').textContent = txt;
});

// ------------------------------------------------------------------ fenêtres

// Fermeture animée (fondu, ou glissement vers le bas sur mobile) : .closing, puis close() à la fin de l'animation.
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
function closeDialog(dlg) {
  if (!dlg.open || dlg.classList.contains('closing')) return;
  if (reduceMotion.matches) { dlg.close(); return; }
  dlg.classList.add('closing');
  let timer;
  const done = (e) => {
    if (e && e.target !== dlg) return;
    clearTimeout(timer);
    dlg.removeEventListener('animationend', done);
    dlg.classList.remove('closing');
    dlg.close();
  };
  dlg.addEventListener('animationend', done);
  timer = setTimeout(done, 400);
}

for (const dlg of document.querySelectorAll('dialog')) {
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg || e.target.closest('[data-close]')) closeDialog(dlg);
  });
  dlg.addEventListener('cancel', (e) => { e.preventDefault(); closeDialog(dlg); });
}

let toastTimer;
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  t.classList.remove('show'); void t.offsetWidth; t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.classList.remove('show'); setTimeout(() => { t.hidden = true; }, 250); }, 2600);
}

// Une autre fenêtre de l'appli a modifié la collection : on se remet à jour.
addEventListener('storage', (e) => {
  if (e.key !== KEY) return;
  store = load(); rebuild(); render();
});

// ------------------------------------------------------------------ démarrage

rebuild();
render();
// L'adresse est mise au propre (la racine et les filtres en cours). Lien vers une carte : elle s'ouvre par-dessus le
// classeur (le retour du navigateur la ferme et y ramène).
{ const h = takeOldHash() || cardInUrl(); history.replaceState(null, '', baseUrl()); if (h) openCard(h.id, h.g); }

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
