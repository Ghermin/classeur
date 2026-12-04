// Classeur TCG : la collection de cartes physiques Genius Invokation.
// Le catalogue (js/catalog.js) est la seule source des cartes : on ne fait que cocher celles qu'on a.
// Tout reste sur l'appareil (localStorage) ; export / import en JSON pour sauvegarder ou changer d'appareil.
'use strict';

const KEY = 'classeur-tcg:v1';
const KEY_UI = 'classeur-tcg:ui';

// Raretés : R1 à R4 sur la carte (et SP, illustration alternative, pour les promos qui en auraient).
const GRADES = { '1': { label: 'R1' }, '2': { label: 'R2' }, '3': { label: 'R3' }, '4': { label: 'R4' }, 'SP': { label: 'SP' } };
const GRADE_ORDER = ['1', '2', '3', '4', 'SP'];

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
const ui = Object.assign({ q: '', status: 'all', set: '', type: '', char: '', elem: '', region: '', grade: '', sort: 'num' }, loadUi());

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
    if (Number(v) > 0 && /^[\w-]+#(?:[1-4]|SP)$/.test(k)) out.owned[k] = 1;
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
function saveUi() { try { localStorage.setItem(KEY_UI, JSON.stringify(ui)); } catch { /* sans gravité */ } }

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
// Masques (tools/masques.py) : --fm, où se pose le holo (jamais sur le personnage) ; R3 / R4 : --ff, la dorure
// (bandeau du nom, goutte des PV), --fs, les points brillants du personnage ; R4 : trois calques, du fond vers le
// dessus : .b.webp le décor reconstitué derrière le personnage (sans texte) ; .p.webp le personnage, avec son arme et
// ses vêtements (sans texte), qui glisse quand on incline ; --ft (.t.webp) où reposer l'image elle-même, immobile, par-
// dessus : tous les textes et icônes de la carte (nom, PV, coin en haut à droite, effets, ligne du bas, sceau).
// --fe (R3 / R4) : le contour du personnage et son lineart intérieur, plus léger (.cf-edge, argent et or) ;
// --fl (R3 / R4) : le contour des formes du décor (.cf-line) ; --fx (R3 / R4) : les effets que le calque du personnage
// contient sans être lui (eau, flammes…), sans contour et avec leur propre holo (.fx).
// R2 : --fc, le trait doré du cadre et les étoiles des coins, le même pour toutes les R2.
const maskUrl = (id, g, kind) => new URL(`img/${id.split('-')[0]}/${encodeURIComponent(`${id}(${g})`)}.${kind}.webp`, location.href).href;
// (R3 : ni parties brillantes ni effets du personnage, réservés aux R4 : pas de --fs ni de --fx)
const MASKS = { '1': ['m'], '2': ['m'], '3': ['m', 'f', 'l', 'e'], '4': ['m', 'f', 's', 'x', 't', 'l', 'e'] };
const FRAME_R2 = new URL('img/cadre-2.webp', location.href).href;
// Lv3 / Lv4 : texture du pelliculage propre à la carte (js/textures.js, jamais la même sur deux cartes), en variables.
function shineAttrs(id, g) {
  const vars = [];
  let cls = '';
  if (MASKS[g] && IMAGES.has(`${id}#${g}`)) for (const k of MASKS[g]) vars.push(`--f${k}:url('${maskUrl(id, g, k)}')`);
  if (g === '2') vars.push(`--fc:url('${FRAME_R2}')`);
  // R3 / R4 : la couleur des contours (personnage, décor), accordée à la palette de la carte (js/contours.js :
  // teinte, chaleur) : or sur une carte chaude, argent teinté de sa couleur sur une froide.
  const pal = typeof CONTOURS !== 'undefined' && CONTOURS[`${id}(${g})`];
  if ((g === '3' || g === '4') && pal) {
    const [h, w, ph, ps, fh, fs] = pal;
    vars.push(`--eh:${h}`, `--ew:${Math.min(1, Math.max(0, (w - .3) / .4)).toFixed(2)}`);
    if (ph !== undefined) vars.push(`--ph:${ph}`, `--ps:${ps}`);  // R4 : la couleur du bord du personnage
    // R4 : la couleur de ses effets (flammes, eau…), mêlée à la palette de l'élément pour leur holo, d'autant plus
    // qu'elle est franche (--xw) : des effets pâles gardent surtout la couleur de l'élément.
    if (fh >= 0) vars.push(`--fh:${fh}`, `--fsat:${Math.round(35 + 55 * Math.min(1, fs / .6))}%`, `--xw:${Math.round(65 * Math.min(1, fs / .35))}%`);
  }
  // R4 : le holo des effets varie d'une carte à l'autre (pas, angle à ±14° du sens du holo du fond, phase, place du
  // reflet clair), tiré de son numéro : jamais tout à fait le même.
  if (g === '4') {
    const rnd = (salt) => { let x = 2166136261 ^ salt; for (const c of id) x = Math.imul(x ^ c.charCodeAt(0), 16777619); return ((x >>> 0) % 1000) / 1000; };
    vars.push(`--xp:${(10 + 10 * rnd(1)).toFixed(1)}%`, `--xa:${Math.round(-14 + 28 * rnd(2))}deg`, `--xo:${Math.round(100 * rnd(3))}%`,
      `--xl:${(.28 + .2 * rnd(4)).toFixed(2)}`);
  }
  // R3 / R4 : la forme de son holo du fond (bandes, anneaux ou rayons), la même dans les deux raretés, tirée du dessin
  // de son décor (js/contours.js) ; et le sens de ses reflets, que suivent tous les autres (dorure, contours).
  if ((g === '3' || g === '4') && typeof HOLOS !== 'undefined' && HOLOS[id]) vars.push(...holoCss(HOLOS[id]));
  if (g === '3' || g === '4') {
    const t = textureCss(id);
    cls = ` tx-${t.kind}`;
    vars.push(`--tx:${t.tx}`, `--txs:${t.txs}`);
  }
  return { cls, style: vars.length ? ` style="${vars.join(';')}"` : '' };
}
// Holo du fond d'une R3 / R4 : [forme, angle, centre x, centre y, pas (%), reflets par pas] (tools/masques.py, holo_design).
// .prism : reflets gris en overlay (bandes, anneaux ou rayons) ; .iris : l'arc-en-ciel, même forme, décalé.
const PRISM_STOPS = {
  2: [[0, '#6a6a6a'], [.09, '#5a5e62'], [.197, '#c8d2d8'], [.258, '#ece6f2'], [.318, '#d8d0b8'], [.424, '#6e6a64'], [.515, '#565656'],
    [.606, '#5a5a5a'], [.682, '#6a6470'], [.773, '#e0d8c4'], [.833, '#d0e2ea'], [.924, '#747a82'], [1, '#6a6a6a']],
  1: [[0, '#606060'], [.3, '#5c6066'], [.42, '#cfd8de'], [.5, '#f0eaf4'], [.58, '#ddd4bc'], [.7, '#686460'], [1, '#606060']],
};
const IRIS_STOPS = [[0, 'hsl(0 70% 32%)'], [1 / 6, 'hsl(45 70% 30%)'], [2 / 6, 'hsl(120 60% 28%)'], [3 / 6, 'hsl(190 70% 34%)'],
  [4 / 6, 'hsl(250 65% 40%)'], [5 / 6, 'hsl(310 60% 34%)'], [1, 'hsl(360 70% 32%)']];
function holoCss([shape, a, cx, cy, period, n]) {
  // Le centre des anneaux et des rayons (leur point de fuite) reste fixe sur la carte : en inclinant, les anneaux
  // s'ouvrent ou se resserrent et les rayons tournent autour de lui (tous les arrêts décalés d'autant, --hm : force du
  // mouvement, moindre en R4) ; les bandes glissent en travers d'elles-mêmes.
  const shift = (k) => `((var(--bgx) - 50%) + (var(--bgy) - 50%) * .5) * ${k} * var(--hm, 1)`;
  const stops = (list, p, u, k) => list.map(([f, c]) => `${c} calc(${+(f * p).toFixed(4)}${u} + ${shift(k)})`).join(', ');
  const one = (p, list, a2, x, y, k) => {
    if (shape === 'l') {
      const r = a2 * Math.PI / 180, kx = (.4 + 1.6 * Math.abs(Math.sin(r))).toFixed(2), ky = (.4 + 1.6 * Math.abs(Math.cos(r))).toFixed(2);
      return [`repeating-linear-gradient(${a2}deg, ${list.map(([f, c]) => `${c} ${(f * p).toFixed(2)}%`).join(', ')})`, '250% 250%',
        `calc(50% + (var(--bgx) - 50%) * ${kx} * var(--hm, 1)) calc(50% + (var(--bgy) - 50%) * ${ky} * var(--hm, 1))`];
    }
    // Anneaux larges et espacés (deux sur la carte au plus) : serrés, ils faisaient des ondes criardes.
    if (shape === 'r') return [`repeating-radial-gradient(circle at ${x}% ${y}%, ${stops(list, Math.max(24, p) * 2.3 * (list === IRIS_STOPS ? 1.7 : 1), '%', .9 * k)})`, '100% 100%', '0 0'];
    // Rayons : un nombre entier de pas sur le tour, sinon le dernier est coupé net (une ligne droite depuis le centre).
    const turn = 360 / Math.max(1, Math.round(360 / (p * 1.1)));
    return [`repeating-conic-gradient(from ${a2}deg at ${x}% ${y}%, ${stops(list, turn, 'deg', .14 * k)})`, '100% 100%', '0 0'];
  };
  // (anneaux : un seul reflet par pas, deux les rapprochaient de moitié)
  const [hp, hps, hpp] = one(period, PRISM_STOPS[shape === 'r' ? 1 : n] || PRISM_STOPS[2], a, cx, cy, 1);
  // L'arc-en-ciel : même forme, plus serré, de biais (bandes) ou d'un centre un peu à côté (anneaux, rayons) ; il
  // tourne ou s'ouvre à l'opposé.
  const [hi, his, hip] = one(shape === 'r' ? period : period * .75, IRIS_STOPS, (a + (a % 2 ? 17 : -17) + 360) % 360, cx + (cx < 50 ? 6 : -6), cy + (cy < 50 ? 5 : -5), -.8);
  // Le sens de la lumière (--la) : le long des bandes ; en travers de la direction du centre pour les anneaux ; le
  // long des rayons. Les reflets des contours, de la dorure et des effets le suivent. --hk : force des anneaux, plus
  // discrète (larges cercles concentriques, vite voyants).
  const la = shape === 'c' ? (a + 90) % 360 : a;
  return [`--hp:${hp}`, `--hps:${hps}`, `--hpp:${hpp}`, `--hi:${hi}`, `--his:${his}`, `--hip:${hip}`, `--la:${la}deg`, `--hk:${shape === 'r' ? .6 : 1}`];
}
function imageUrl(id, g) {
  const own = bundled(id, g);
  if (own) return own;
  const c = byId.get(id);
  for (const o of c?.grades || []) { const u = bundled(id, o); if (u) return u; }
  return null;
}

function faceHtml(card, g, { big = false } = {}) {
  const icon = card.type === 'personnage' ? (card.element || 'neutre') : card.sub === 'resonance' && card.element ? card.element : card.sub;
  const meta = card.type === 'personnage' ? (ELEMENTS[card.element] || 'Personnage') : SUBS[card.type][card.sub];
  // Grande carte (fiche, vue en grand) : l'image en double taille, agrandie par tools/agrandir.py.
  const photo = imageUrl(card.id, g)?.replace(/\.webp$/, big ? '@2x.webp' : '.webp');
  if (photo) {
    const shine = shineAttrs(card.id, g);
    const lazy = big ? '' : ' loading="lazy"';
    return `
    <div class="cf g${g} t-${card.type}${card.element ? ` el-${card.element}` : ''} has-photo${shine.cls}${big ? ' big' : ''}"${shine.style}>
      <img class="cf-photo" src="${photo}" alt="" draggable="false" decoding="async"${lazy}>${g === '3' ? '<i class="cf-line"></i><i class="cf-edge"><i></i></i>' : ''}
      ${g === '4' && IMAGES.has(`${card.id}#4`) ? `<img class="cf-plate" src="${maskUrl(card.id, g, 'b')}" alt="" draggable="false" decoding="async"${lazy}>
      <i class="cf-line"></i>
      <img class="cf-pop" src="${maskUrl(card.id, g, 'p')}" alt="" draggable="false" decoding="async"${lazy}>
      <i class="cf-edge"><i></i></i>
      <img class="cf-text" src="${photo}" alt="" draggable="false" decoding="async"${lazy}>` : ''}
      <i class="holo"></i><i class="prism"></i><i class="iris"></i><i class="spot"></i><i class="fx"></i><i class="ink"></i><i class="rim"></i><i class="foil"></i><i class="glare"></i>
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
      <i class="holo"></i><i class="glare"></i>
    </div>`;
}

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
const ICONS = new URL('img/icones/', location.href).href; // URL absolue : dans une variable CSS, une URL relative partirait de css/
const icon = (name) => `<i class="ico" style="--ico:url('${ICONS}${name}.webp')" aria-hidden="true"></i>`;
function fillPick(box, key, options, value) {
  const v = options.some((o) => o.v === value) ? value : '';
  box.innerHTML = options.map((o) => `<button type="button" class="pick-b" data-k="${key}" data-v="${esc(o.v)}" aria-pressed="${o.v === v}" title="${esc(o.t)}" aria-label="${esc(o.t)}">${
    o.img ? `<img src="${esc(o.img)}" alt="" loading="lazy" decoding="async" width="40" height="40">` : icon(o.ico)}</button>`).join('');
  return v;
}

// Image @2x absente (pas encore agrandie par tools/agrandir.py) : on reprend l'image normale.
function fallback1x(root) {
  for (const img of root.querySelectorAll('img[src*="@2x"]')) {
    img.addEventListener('error', () => { img.src = img.src.replace('@2x', ''); }, { once: true });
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
new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting)) drawMore(); }, { rootMargin: '1200px 0px' })
  .observe($('#more'));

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
  el.classList.remove('active');
}
// La position du pointeur se lit sur le cadre qui porte la carte, jamais sur la carte inclinée : ses bords bougent avec
// l'inclinaison, et au bord la carte échapperait au pointeur puis reviendrait dessous (effet saccadé). Une seule mise à
// jour par image affichée (la souris envoie souvent plusieurs mouvements par image) : la dernière position.
const pointerAt = new Map();
function tiltAt(el, e) {
  const first = !pointerAt.has(el);
  pointerAt.set(el, [e.clientX, e.clientY]);
  if (!first) return;
  requestAnimationFrame(() => {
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

// Survol des cartes de la grille (souris seulement : au doigt, l'effet est dans la fiche).
const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
$('#grid').addEventListener('pointermove', (e) => {
  if (!finePointer.matches || e.pointerType !== 'mouse') return;
  const cf = e.target.closest('.tile.owned .tile-open')?.querySelector('.cf');
  if (cf) tiltAt(cf, e);
});
$('#grid').addEventListener('pointerout', (e) => {
  const box = e.target.closest('.tile-open');
  const cf = box?.querySelector('.cf');
  if (cf && !box.contains(e.relatedTarget)) untilt(cf);
});

// Gyroscope dans la fiche (Android ; iOS demande une autorisation, on s'en passe) : la carte suit le téléphone, en
// douceur (il faut l'incliner de 40° pour aller au bout), et l'effet un peu plus fort qu'à la souris.
let gyroEl = null;
function onOrient(e) {
  if (!gyroEl || !gyroEl.isConnected || gyroEl.matches(':hover') || e.beta == null) return;
  const x = Math.max(0, Math.min(1, 0.5 + (e.gamma || 0) / 80));
  const y = Math.max(0, Math.min(1, 0.5 + ((e.beta || 0) - 45) / 80));
  tilt(gyroEl, x, y, 1.2);
  gyroEl.classList.add('active');
}
if ('DeviceOrientationEvent' in window && typeof DeviceOrientationEvent.requestPermission !== 'function') {
  addEventListener('deviceorientation', onOrient);
}

// ------------------------------------------------------------------ fiche d'une carte

let current = null;

// L'adresse de la fiche : #<numéro>-R<rareté> (ex. #GCG01B-C005-R4), pour y revenir ou la partager.
const cardHash = (id, g) => `#${id}-R${g}`;
function parseHash(h = location.hash) {
  const m = /^#(.+)-R([1-4])$/.exec(decodeURIComponent(h));
  const c = m && byId.get(m[1]);
  if (!c) return null;
  return { id: c.id, g: c.grades.includes(m[2]) ? m[2] : c.grades[0] };
}
function setHash(id, g) {
  if (location.hash === cardHash(id, g)) return;
  // Ouvrir une fiche ajoute une étape (le retour du navigateur la ferme) ; changer de rareté la remplace.
  if (history.state?.card) history.replaceState({ card: true }, '', cardHash(id, g));
  else history.pushState({ card: true }, '', cardHash(id, g));
}

function openCard(id, g) {
  const c = byId.get(id);
  if (!c) return;
  current = { id, g };
  setHash(id, g);
  $('#d-num').textContent = `${c.id} · ${TYPES[c.type]}`;
  $('#d-name').textContent = c.name;
  // Étiquettes : série, type, élément et région (avec leur icône), personnage (avec son avatar).
  const tags = [];
  const set = CATALOG.sets.find((s) => s.id === c.set);
  tags.push(esc(set ? set.name : c.set));
  if (c.type !== 'personnage') tags.push(esc(SUBS[c.type][c.sub]));
  if (c.element) tags.push(`${icon(c.element)}${esc(ELEMENTS[c.element])}`);
  for (const r of PERSOS[c.character] || []) tags.push(`${icon(r)}${esc(REGIONS[r])}`);
  if (c.character && c.character !== c.name) tags.push(`<img class="av" src="${esc(avatarUrl(c.character))}" alt="">${esc(c.character)}`);
  $('#d-tags').innerHTML = tags.map((t) => `<li class="pg-chip">${t}</li>`).join('');
  $('#d-stage').innerHTML = '';
  $('#d-stage')._n = 0;
  drawDetailCard();
  drawGrades();
  const dlg = $('#dlg-card');
  if (!dlg.open) dlg.showModal();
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

// Pose une carte sur une scène (fiche ou vue en grand) : la nouvelle attend ses images (un repère animé s'affiche si
// c'est long), puis arrive en fondu ou en glissant (dir : 1 depuis la droite, -1 depuis la gauche) pendant que
// l'ancienne s'en va. Un changement plus récent annule celui qui attendait encore.
function showFace(stage, g, { dir = 0 } = {}) {
  const n = (stage._n = (stage._n || 0) + 1);
  const olds = [...stage.querySelectorAll('.cf')];
  stage.insertAdjacentHTML('beforeend', faceHtml(byId.get(current.id), g, { big: true }));
  const cf = stage.lastElementChild;
  fallback1x(cf);
  cf.style.setProperty('--dir', dir);
  cf.classList.add('enter');
  const slow = setTimeout(() => { if (n === stage._n) stage.classList.add('loading'); }, 120);
  Promise.all([...cf.querySelectorAll('img')].map(loaded)).then(() => {
    clearTimeout(slow);
    if (n !== stage._n) { cf.remove(); return; }
    stage.classList.remove('loading');
    requestAnimationFrame(() => {
      cf.classList.remove('enter');
      for (const o of olds) {
        if (!o.isConnected) continue;
        untilt(o);
        o.style.setProperty('--dir', -dir);
        o.classList.add('leave');
        setTimeout(() => o.remove(), reduceMotion.matches ? 0 : 420);
      }
    });
  });
  bindTilt(cf);
  gyroEl = cf;
  return cf;
}

function drawDetailCard(dir = 0) {
  // Toujours en couleurs, avec ses effets, même une rareté qu'on n'a pas encore (seule la coche le dit).
  const cf = showFace($('#d-stage'), current.g, { dir });
  onTap(cf, openZoom);
}

// Un appui bref sans glisser.
function onTap(el, fn) {
  let down = null;
  el.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: e.timeStamp }; });
  el.addEventListener('pointerup', (e) => {
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 8 && e.timeStamp - down.t < 450) fn();
    down = null;
  });
}

// Change la rareté affichée (fiche, et vue en grand si elle est ouverte).
function pickGrade(g) {
  if (g === current.g) return;
  const dir = stepOf(current.g, g);
  current.g = g;
  setHash(current.id, g);
  drawGrades();
  drawDetailCard(dir);
  if ($('#dlg-zoom').open) drawZoom(dir);
}

// La carte en grand, par-dessus la fiche, toujours en couleurs (même une rareté qu'on n'a pas encore) ; un appui
// dessus la referme, un glissé rapide vers la gauche ou la droite passe à la rareté suivante ou précédente.
function drawZoom(dir = 0) {
  const cf = showFace($('#z-stage'), current.g, { dir });
  onTap(cf, () => closeDialog($('#dlg-zoom')));
  const c = byId.get(current.id);
  $('#z-dots').innerHTML = c.grades.length < 2 ? '' : c.grades.map((g) =>
    `<button type="button" data-g="${g}" aria-pressed="${g === current.g}" aria-label="${GRADES[g].label}">${GRADES[g].label}</button>`).join('');
}
function openZoom() {
  drawZoom();
  $('#dlg-zoom').showModal();
}
function stepGrade(step) {
  const gs = byId.get(current.id).grades;
  const g = gs[gs.indexOf(current.g) + step];
  if (g) pickGrade(g);
}
// Un glissé vers la gauche ou la droite (sur la carte de la fiche ou en grand) : la rareté suivante ou précédente.
for (const box of [$('#d-stage'), $('#z-stage')]) {
  let down = null;
  box.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, t: e.timeStamp }; });
  box.addEventListener('pointerup', (e) => {
    if (!down) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y, dt = e.timeStamp - down.t;
    down = null;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5 && dt < 1200) stepGrade(dx < 0 ? 1 : -1);
  });
  box.addEventListener('pointercancel', () => { down = null; });
}
$('#z-dots').addEventListener('click', (e) => {
  const b = e.target.closest('[data-g]');
  if (b) pickGrade(b.dataset.g);
});
$('#dlg-zoom').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowRight') stepGrade(1);
  else if (e.key === 'ArrowLeft') stepGrade(-1);
});
$('#dlg-zoom').addEventListener('close', () => {
  $('#z-stage').innerHTML = '';
  $('#z-stage')._n = 0;
  gyroEl = $('#dlg-card').open ? $('#d-stage .cf:last-child') : null;
});

// Les raretés de la carte, sur une ligne : la carte en petit, R1 à R4, et la coche « je l'ai ».
function drawGrades() {
  const c = byId.get(current.id);
  $('#d-grades').innerHTML = c.grades.map((g) => {
    const has = count(c.id, g) > 0;
    const src = imageUrl(c.id, g);
    return `
      <li class="rv${g === current.g ? ' sel' : ''}${has ? ' has' : ''}" data-g="${g}">
        <button class="rv-pick" type="button" aria-pressed="${g === current.g}" aria-label="Voir en ${GRADES[g].label}">
          ${src ? `<img src="${src}" alt="" draggable="false" decoding="async">` : `<span class="gem g${g}"></span>`}
        </button>
        <button class="rv-check" type="button" role="checkbox" aria-checked="${has}" aria-label="Je l'ai en ${GRADES[g].label}">
          <i aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></i>${GRADES[g].label}
        </button>
      </li>`;
  }).join('');
}

$('#d-grades').addEventListener('click', (e) => {
  const li = e.target.closest('.rv');
  if (!li) return;
  const g = li.dataset.g;
  if (e.target.closest('.rv-check')) {
    setOwned(current.id, g, !count(current.id, g));
    syncGridTile(current.id);
    if (g === current.g) {
      drawGrades();
      return;
    }
  } else if (!e.target.closest('.rv-pick')) return;
  pickGrade(g);
});

function syncGridTile(id) {
  for (const li of document.querySelectorAll(`.tile[data-id="${CSS.escape(id)}"]`)) refreshTile(li);
  refreshProgress();
  dirty = true;
}

// Quand on ferme une fiche après avoir changé des quantités, on redessine (filtre « manquantes »…).
let dirty = false;
$('#dlg-card').addEventListener('close', () => {
  gyroEl = null;
  if (dirty) { dirty = false; render(); }
  // Fiche fermée : l'adresse redevient celle du classeur (en revenant sur l'étape ajoutée à l'ouverture) ; sauf si
  // elle a été rouverte entre-temps (avance du navigateur).
  if (parseHash() && !$('#dlg-card').open) {
    if (history.state?.card) history.back();
    else history.replaceState(null, '', location.pathname + location.search);
  }
});
// Retour ou avance du navigateur, lien collé : la fiche suit l'adresse.
addEventListener('popstate', () => {
  const h = parseHash();
  if (h) { if (!$('#dlg-card').open || h.id !== current?.id) openCard(h.id, h.g); else pickGrade(h.g); }
  else for (const d of document.querySelectorAll('dialog[open]')) closeDialog(d);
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
{ const h = parseHash(); if (h) { history.replaceState(null, '', location.pathname + location.search); openCard(h.id, h.g); } }

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
