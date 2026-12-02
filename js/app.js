// Classeur TCG : la collection de cartes physiques Genius Invokation.
// Tout reste sur l'appareil (localStorage) ; export / import en JSON pour sauvegarder ou changer d'appareil.
'use strict';

const KEY = 'classeur-tcg:v1';
const KEY_UI = 'classeur-tcg:ui';

const GRADES = {
  '0': { label: 'Lv0', name: 'Standard', info: 'cartes des decks de démarrage, sans finition' },
  '1': { label: 'Lv1', name: 'Holo', info: 'pelliculage holographique' },
  '2': { label: 'Lv2', name: 'Pailleté', info: 'pelliculage à paillettes fines' },
  '3': { label: 'Lv3', name: 'Dorure', info: 'dorure à chaud, argent, encre blanche' },
  '4': { label: 'Lv4', name: 'Dorure intégrale', info: 'Lv3 + nom et PV dorés' },
  'SP': { label: 'SP', name: 'Illustration alternative', info: 'illustration alternative (异画), texture prismatique' },
};
const GRADE_ORDER = ['0', '1', '2', '3', '4', 'SP'];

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

/** owned : { "GCG01B-C003#2": 1 } ; cards : cartes ajoutées ou modifiées ; hidden : cartes du catalogue retirées. */
let store = load();
let cards = [];       // catalogue fusionné
let byId = new Map();
const ui = Object.assign({ q: '', status: 'all', set: '', type: '', char: '', elem: '', grade: '', sort: 'num' }, loadUi());

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY));
    if (s && typeof s === 'object') return clean(s);
  } catch { /* stockage illisible : on repart de zéro */ }
  return clean({});
}
function loadUi() { try { return JSON.parse(localStorage.getItem(KEY_UI)) || {}; } catch { return {}; } }
function clean(s) {
  const out = { owned: {}, cards: {}, hidden: [], updated: s.updated || null, exported: s.exported || null };
  for (const [k, v] of Object.entries(s.owned || {})) {
    const n = Math.max(0, Math.min(999, Math.floor(Number(v) || 0)));
    if (n > 0 && /^[\w-]+#(?:[0-4]|SP)$/.test(k)) out.owned[k] = n;
  }
  for (const [id, c] of Object.entries(s.cards || {})) {
    const card = cleanCard({ ...c, id });
    if (card) out.cards[card.id] = card;
  }
  out.hidden = [...new Set((s.hidden || []).filter((x) => typeof x === 'string'))];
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
    if (card) map.set(card.id, { ...card, builtin: true });
  }
  for (const c of Object.values(store.cards)) map.set(c.id, { ...c, builtin: map.has(c.id) && map.get(c.id).builtin, edited: true });
  for (const id of store.hidden) map.delete(id);
  byId = map;
  cards = [...map.values()];
}

const key = (id, g) => `${id}#${g}`;
const count = (id, g) => store.owned[key(id, g)] || 0;
function setCount(id, g, n) {
  n = Math.max(0, Math.min(999, n));
  if (n) store.owned[key(id, g)] = n; else delete store.owned[key(id, g)];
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
// Masque de brillance des Lv3 / Lv4 (tools/masques.py) : le holo suit le dessin, le personnage reste mat.
const maskStyle = (id, g) => ((g === '3' || g === '4') && IMAGES.has(`${id}#${g}`)
  ? ` style="--fm:url('${new URL(`img/${id.split('-')[0]}/${encodeURIComponent(`${id}(${g})`)}.m.webp`, location.href).href}')"`
  : '');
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
  const photo = imageUrl(card.id, g);
  if (photo) {
    return `
    <div class="cf g${g} t-${card.type} has-photo${big ? ' big' : ''}"${maskStyle(card.id, g)}>
      <img class="cf-photo" src="${photo}" alt="" draggable="false" decoding="async"${big ? '' : ' loading="lazy"'}>
      <i class="holo"></i><i class="ink"></i><i class="foil"></i><i class="glare"></i>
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

function buildFilters() {
  const all = variants();
  // Chaque liste ne propose que les valeurs encore possibles avec les autres filtres.
  const pool = (skip) => all.filter((v) => matches(v, ui, skip));

  // Séries regroupées par vague : booster N + ses 8 decks de démarrage ; puis promos et séries ajoutées à la main.
  const sets = new Set(pool('set').map((v) => v.c.set));
  const setOpts = [];
  const waves = [...new Set(CATALOG.sets.map((s) => s.wave).filter(Boolean))];
  for (const w of waves) {
    const items = CATALOG.sets.filter((s) => s.wave === w && sets.has(s.id))
      .map((s) => ({ v: s.id, t: s.kind === 'deck' ? `${s.name} · ${s.detail}` : `${s.name} (${s.id})` }));
    if (items.length) setOpts.push({ group: `Vague ${w}`, items: [{ v: `wave:${w}`, t: `Toute la vague ${w}` }, ...items] });
  }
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
  ui.char = fillSelect($('#f-char'), 'Tous les personnages', chars.map((c) => ({ v: c, t: c })), ui.char);

  const elems = new Set(pool('elem').map((v) => v.c.element).filter(Boolean));
  ui.elem = fillSelect($('#f-elem'), 'Tous les éléments',
    Object.keys(ELEMENTS).filter((e) => elems.has(e)).map((e) => ({ v: e, t: ELEMENTS[e] })), ui.elem);

  const grades = new Set(pool('grade').map((v) => v.g));
  ui.grade = fillSelect($('#f-grade'), 'Toutes les raretés',
    GRADE_ORDER.filter((g) => grades.has(g)).map((g) => ({ v: g, t: `${GRADES[g].label} · ${GRADES[g].name}` })), ui.grade);

  $('#f-sort').value = ui.sort;
  $('#f-q').value = ui.q;
  for (const b of document.querySelectorAll('.seg [data-status]')) b.setAttribute('aria-checked', String(b.dataset.status === ui.status));

  const n = ['set', 'type', 'char', 'elem', 'grade'].filter((k) => ui[k]).length;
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
  const filtered = ui.q || ui.set || ui.type || ui.char || ui.elem || ui.grade;
  $('#p-scope').textContent = filtered ? 'avec ces filtres' : 'toute la collection, chaque rareté compte';

  $('#empty').hidden = list.length > 0;
  // Plus de 3 000 cartes : on les affiche par paquets, le suivant arrive quand on approche du bas.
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
        <button class="tile-open" type="button" aria-label="${esc(c.name)}, ${GRADES[g].label} ${GRADES[g].name}${n ? ', possédée' : ''}">${faceHtml(c, g)}</button>
        <button class="tile-check" type="button" role="checkbox" aria-checked="${n > 0}" aria-label="Je l'ai : ${esc(c.name)} ${GRADES[g].label}">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>
        </button>
        ${n > 1 ? `<span class="tile-n">×${n}</span>` : ''}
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
  let badge = li.querySelector('.tile-n');
  if (n > 1) {
    if (!badge) { badge = document.createElement('span'); badge.className = 'tile-n'; li.append(badge); }
    badge.textContent = `×${n}`;
  } else badge?.remove();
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

function tilt(el, x, y) {
  // x, y entre 0 et 1
  el.style.setProperty('--mx', `${(x * 100).toFixed(1)}%`);
  el.style.setProperty('--my', `${(y * 100).toFixed(1)}%`);
  el.style.setProperty('--rx', `${((0.5 - y) * 22).toFixed(2)}deg`);
  el.style.setProperty('--ry', `${((x - 0.5) * 26).toFixed(2)}deg`);
  el.style.setProperty('--hyp', Math.min(1, Math.hypot(x - 0.5, y - 0.5) * 2).toFixed(3));
  el.style.setProperty('--bgx', `${(30 + x * 40).toFixed(1)}%`);
  el.style.setProperty('--bgy', `${(30 + y * 40).toFixed(1)}%`);
}
function untilt(el) {
  for (const p of ['--mx', '--my', '--rx', '--ry', '--hyp', '--bgx', '--bgy']) el.style.removeProperty(p);
  el.classList.remove('active');
}
function bindTilt(el) {
  const move = (e) => {
    const r = el.getBoundingClientRect();
    tilt(el, Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)), Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)));
    el.classList.add('active');
  };
  el.addEventListener('pointermove', move);
  el.addEventListener('pointerdown', move);
  el.addEventListener('pointerleave', () => untilt(el));
}

// Survol des cartes de la grille (souris seulement : au doigt, l'effet est dans la fiche).
const finePointer = matchMedia('(hover: hover) and (pointer: fine)');
$('#grid').addEventListener('pointermove', (e) => {
  if (!finePointer.matches || e.pointerType !== 'mouse') return;
  const cf = e.target.closest('.tile.owned .cf');
  if (!cf) return;
  const r = cf.getBoundingClientRect();
  tilt(cf, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
  cf.classList.add('active');
});
$('#grid').addEventListener('pointerout', (e) => {
  const cf = e.target.closest('.cf');
  if (cf && !cf.contains(e.relatedTarget)) untilt(cf);
});

// Gyroscope dans la fiche (Android ; iOS demande une autorisation, on s'en passe).
let gyroEl = null;
function onOrient(e) {
  if (!gyroEl || gyroEl.matches(':hover') || e.beta == null) return;
  const x = Math.max(0, Math.min(1, 0.5 + (e.gamma || 0) / 50));
  const y = Math.max(0, Math.min(1, 0.5 + ((e.beta || 0) - 45) / 50));
  tilt(gyroEl, x, y);
  gyroEl.classList.add('active');
}
if ('DeviceOrientationEvent' in window && typeof DeviceOrientationEvent.requestPermission !== 'function') {
  addEventListener('deviceorientation', onOrient);
}

// ------------------------------------------------------------------ fiche d'une carte

let current = null;

function openCard(id, g) {
  const c = byId.get(id);
  if (!c) return;
  current = { id, g };
  $('#d-num').textContent = `${c.id} · ${TYPES[c.type]}`;
  $('#d-name').textContent = c.name;
  const tags = [];
  const set = CATALOG.sets.find((s) => s.id === c.set);
  tags.push(set ? set.name : c.set);
  if (c.type !== 'personnage') tags.push(SUBS[c.type][c.sub]);
  if (c.element) tags.push(ELEMENTS[c.element]);
  if (c.character && c.character !== c.name) tags.push(c.character);
  if (c.edited) tags.push(c.builtin ? 'modifiée par toi' : 'ajoutée par toi');
  $('#d-tags').innerHTML = tags.map((t) => `<li class="pg-chip">${esc(t)}</li>`).join('');
  drawDetailCard();
  drawGrades();
  const dlg = $('#dlg-card');
  if (!dlg.open) dlg.showModal();
}

function drawDetailCard() {
  const c = byId.get(current.id);
  const n = count(c.id, current.g);
  $('#d-stage').innerHTML = faceHtml(c, current.g, { big: true });
  const cf = $('#d-stage .cf');
  cf.classList.toggle('missing', !n);
  bindTilt(cf);
  gyroEl = cf;
  $('#d-hint').textContent = n
    ? (current.g === '0' ? 'Lv0 : pas de finition brillante.' : 'Bouge le doigt ou la souris sur la carte.')
    : 'Pas encore dans ta collection : coche-la pour la voir briller.';
  // Les images officielles ne sont pas copiées ici : lien vers la fiche de la carte sur Turplector.
  $('#d-real').href = `https://turpentina.github.io/turplector/card.html?serial=${encodeURIComponent(`${c.id}(${current.g})`)}`;
}

function drawGrades() {
  const c = byId.get(current.id);
  $('#d-grades').innerHTML = c.grades.map((g) => {
    const n = count(c.id, g);
    return `
      <li class="grade${g === current.g ? ' sel' : ''}${n ? ' has' : ''}" data-g="${g}">
        <button class="grade-pick" type="button" aria-pressed="${g === current.g}">
          <span class="gem g${g}" aria-hidden="true"></span>
          <span><b>${GRADES[g].label} · ${GRADES[g].name}</b><small>${GRADES[g].info}</small></span>
        </button>
        <div class="qty">
          <button type="button" data-d="-1" aria-label="Une de moins" ${n ? '' : 'disabled'}>−</button>
          <output aria-label="Exemplaires">${n}</output>
          <button type="button" data-d="1" aria-label="Une de plus">+</button>
        </div>
      </li>`;
  }).join('');
}

$('#d-grades').addEventListener('click', (e) => {
  const li = e.target.closest('.grade');
  if (!li) return;
  const g = li.dataset.g;
  const step = e.target.closest('[data-d]');
  if (step) {
    setCount(current.id, g, count(current.id, g) + Number(step.dataset.d));
    if (g !== current.g) current.g = g;
    drawGrades();
    drawDetailCard();
    syncGridTile(current.id);
    return;
  }
  if (e.target.closest('.grade-pick')) {
    current.g = g;
    drawGrades();
    drawDetailCard();
  }
});

function syncGridTile(id) {
  for (const li of document.querySelectorAll(`.tile[data-id="${CSS.escape(id)}"]`)) refreshTile(li);
  refreshProgress();
  dirty = true;
}

$('#d-edit').addEventListener('click', () => openEdit(current.id));

// Quand on ferme une fiche après avoir changé des quantités, on redessine (filtre « manquantes »…).
let dirty = false;
$('#dlg-card').addEventListener('close', () => { gyroEl = null; if (dirty) { dirty = false; render(); } });

// ------------------------------------------------------------------ grille : clics

$('#grid').addEventListener('click', (e) => {
  const li = e.target.closest('.tile');
  if (!li) return;
  const { id, g } = li.dataset;
  if (e.target.closest('.tile-check')) {
    setCount(id, g, count(id, g) > 0 ? 0 : 1);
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
for (const [sel, k] of [['#f-set', 'set'], ['#f-type', 'type'], ['#f-char', 'char'], ['#f-elem', 'elem'], ['#f-grade', 'grade'], ['#f-sort', 'sort']]) {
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
$('#f-reset').addEventListener('click', () => {
  Object.assign(ui, { q: '', set: '', type: '', char: '', elem: '', grade: '' });
  saveUi(); render();
});
$('#btn-filters').addEventListener('click', () => {
  const open = !document.body.classList.contains('filters-open');
  document.body.classList.toggle('filters-open', open);
  $('#btn-filters').setAttribute('aria-expanded', String(open));
});

// ------------------------------------------------------------------ ajout / modification

let editing = null;

function fillSubs(type, value) {
  $('#e-sub').innerHTML = Object.entries(SUBS[type]).map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join('');
  $('#e-sub').value = SUBS[type][value] ? value : Object.keys(SUBS[type])[0];
  $('#e-sub').disabled = type !== 'action';
}

function openEdit(id) {
  const c = id ? byId.get(id) : null;
  editing = c ? c.id : null;
  $('#e-title').textContent = c ? 'Modifier la carte' : 'Ajouter une carte';
  $('#e-id').value = c ? c.id : '';
  $('#e-name').value = c ? c.name : '';
  $('#e-set').value = c ? c.set : (ui.set || CATALOG.sets[0]?.id || '');
  $('#e-type').value = c ? c.type : 'action';
  fillSubs($('#e-type').value, c?.sub);
  $('#e-elem').innerHTML = '<option value="">Aucun</option>' + Object.entries(ELEMENTS).map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  $('#e-elem').value = c ? c.element : '';
  $('#e-char').value = c && c.type !== 'personnage' ? c.character : '';
  $('#e-char').closest('label').hidden = $('#e-type').value === 'personnage';
  const gs = c ? c.grades : defaultGrades($('#e-type').value);
  $('#e-grades').innerHTML = GRADE_ORDER.map((g) => `
    <label class="check"><input type="checkbox" value="${g}" ${gs.includes(g) ? 'checked' : ''}><span>${GRADES[g].label} <small>${GRADES[g].name}</small></span></label>`).join('');
  $('#e-sets').innerHTML = [...new Set([...CATALOG.sets.map((s) => s.id), ...cards.map((x) => x.set)])].map((s) => `<option value="${esc(s)}">`).join('');
  $('#e-chars').innerHTML = [...new Set(cards.filter((x) => x.type === 'personnage').map((x) => x.name))].sort(collator.compare).map((s) => `<option value="${esc(s)}">`).join('');
  $('#e-del').hidden = !c;
  $('#e-del').textContent = c?.builtin ? (c.edited ? 'Revenir à l\'original' : 'Retirer du catalogue') : 'Supprimer';
  $('#e-err').hidden = true;
  if ($('#dlg-card').open) $('#dlg-card').close();
  $('#dlg-edit').showModal();
  (c ? $('#e-name') : $('#e-id')).focus();
}
function defaultGrades(type) {
  // Decks de démarrage (GCGxxS) : Lv0 ; promos (GCG-PR) : Lv3 ; boosters : selon le type.
  const set = $('#e-set').value.toUpperCase();
  if (/^GCG\d+S$/.test(set)) return ['0'];
  if (set === 'GCG') return ['3'];
  return type === 'personnage' ? ['1', '2', '3', '4'] : type === 'jeton' ? ['1'] : ['1', '2'];
}

$('#e-type').addEventListener('change', (e) => {
  const t = e.target.value;
  fillSubs(t);
  $('#e-char').closest('label').hidden = t === 'personnage';
  const d = defaultGrades(t);
  for (const cb of document.querySelectorAll('#e-grades input')) cb.checked = d.includes(cb.value);
});
$('#e-id').addEventListener('input', (e) => {
  const m = e.target.value.toUpperCase().match(/^([A-Z0-9]+)-([CAT])/);
  if (!m) return;
  if (!editing) $('#e-set').value = m[1];
  const t = { C: 'personnage', A: 'action', T: 'jeton' }[m[2]];
  if ($('#e-type').value !== t) { $('#e-type').value = t; $('#e-type').dispatchEvent(new Event('change')); }
});

$('#e-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const type = $('#e-type').value;
  const name = $('#e-name').value.trim();
  const card = cleanCard({
    id: $('#e-id').value,
    name,
    type,
    sub: $('#e-sub').value,
    set: $('#e-set').value,
    element: $('#e-elem').value,
    character: type === 'personnage' ? name : $('#e-char').value,
    grades: [...document.querySelectorAll('#e-grades input:checked')].map((x) => x.value),
  });
  const err = (m) => { $('#e-err').textContent = m; $('#e-err').hidden = false; };
  if (!card) return err('Numéro invalide : lettres, chiffres et tirets seulement (ex. GCG01B-A028).');
  if (!document.querySelector('#e-grades input:checked')) return err('Coche au moins une rareté.');
  if (card.id !== editing && byId.has(card.id)) return err(`La carte ${card.id} existe déjà.`);
  if (editing && editing !== card.id) {
    // Numéro changé : on déplace les coches et on retire l'ancienne carte.
    for (const g of GRADE_ORDER) {
      const n = count(editing, g);
      if (n) { store.owned[key(card.id, g)] = n; delete store.owned[key(editing, g)]; }
    }
    if (byId.get(editing)?.builtin) store.hidden.push(editing);
    delete store.cards[editing];
  }
  store.hidden = store.hidden.filter((x) => x !== card.id);
  store.cards[card.id] = card;
  save(); rebuild(); render();
  $('#dlg-edit').close();
  toast(editing ? 'Carte modifiée.' : `${card.name} ajoutée.`);
  openCard(card.id, card.grades.includes(current?.g) ? current.g : card.grades[Math.min(1, card.grades.length - 1)]);
});

$('#e-del').addEventListener('click', () => {
  const c = byId.get(editing);
  if (!c) return;
  if (c.builtin && c.edited) {
    if (!confirm(`Annuler tes modifications de ${c.name} ?`)) return;
    delete store.cards[c.id];
  } else {
    const owned = GRADE_ORDER.reduce((s, g) => s + count(c.id, g), 0);
    if (!confirm(`Retirer ${c.name} (${c.id})${owned ? ` et tes ${owned} exemplaire(s) cochés` : ''} ?`)) return;
    delete store.cards[c.id];
    for (const g of GRADE_ORDER) delete store.owned[key(c.id, g)];
    if (c.builtin) store.hidden.push(c.id);
  }
  save(); rebuild(); render();
  $('#dlg-edit').close();
  toast('C\'est fait.');
});

$('#btn-add').addEventListener('click', () => openEdit(null));

// ------------------------------------------------------------------ sauvegarde

function exportData() {
  return {
    app: 'classeur-tcg',
    format: 1,
    exported: new Date().toISOString(),
    owned: store.owned,
    cards: store.cards,
    hidden: store.hidden,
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
  const total = Object.values(store.owned).reduce((a, b) => a + b, 0);
  const custom = Object.keys(store.cards).length;
  const fmt = (d) => new Date(d).toLocaleString('fr-FR', { dateStyle: 'medium', timeStyle: 'short' });
  $('#s-last').textContent = `${total} exemplaire${total > 1 ? 's' : ''} coché${total > 1 ? 's' : ''}` +
    (custom ? `, ${custom} carte${custom > 1 ? 's' : ''} ajoutée${custom > 1 ? 's' : ''} ou modifiée${custom > 1 ? 's' : ''}` : '') +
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
    if (!data || typeof data !== 'object' || (!data.owned && !data.cards)) throw new Error('format');
    pending = clean(data);
    const n = Object.values(pending.owned).reduce((a, b) => a + b, 0);
    const c = Object.keys(pending.cards).length;
    $('#i-summary').textContent = `Ce fichier contient ${n} exemplaire${n > 1 ? 's' : ''} coché${n > 1 ? 's' : ''}` +
      (c ? `, ${c} carte${c > 1 ? 's' : ''} ajoutée${c > 1 ? 's' : ''} ou modifiée${c > 1 ? 's' : ''}` : '') +
      (data.exported ? `, exporté le ${new Date(data.exported).toLocaleDateString('fr-FR')}.` : '.') +
      ' L\'ajouter à ta collection garde la plus grande quantité pour chaque carte ; remplacer efface ce qui est sur cet appareil.';
    $('#dlg-import').showModal();
  } catch {
    toast('Ce fichier n\'est pas une sauvegarde du Classeur TCG.');
  }
});
$('#i-merge').addEventListener('click', () => {
  if (!pending) return;
  for (const [k, v] of Object.entries(pending.owned)) store.owned[k] = Math.max(store.owned[k] || 0, v);
  Object.assign(store.cards, pending.cards);
  store.hidden = [...new Set([...store.hidden, ...pending.hidden])].filter((id) => !store.cards[id]);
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
  $('#dlg-import').close();
  $('#dlg-save').close();
  toast(msg);
}

$('#s-export').addEventListener('click', doExport);
$('#s-reset').addEventListener('click', () => {
  if (!confirm('Effacer toute ta collection sur cet appareil ? C\'est définitif si tu n\'as pas exporté.')) return;
  store = clean({});
  save(); rebuild(); render(); drawSaveInfo();
  $('#dlg-save').close();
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

for (const dlg of document.querySelectorAll('dialog')) {
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg || e.target.closest('[data-close]')) dlg.close();
  });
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

if ('serviceWorker' in navigator && location.protocol === 'https:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}
