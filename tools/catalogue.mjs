// Génère js/catalog.js depuis la liste communautaire des cartes physiques (Google Sheets publique).
//   node tools/catalogue.mjs            écrit js/catalog.js (liste gardée en cache dans tools/.cache)
//   node tools/catalogue.mjs --frais    retélécharge la liste d'abord
//   node tools/catalogue.mjs --noms     affiche les personnages sans élément (à compléter dans tools/elements.json)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const SHEET = '1dlg76pvm3Eid12iJ9wapuI6Fpkd2TFNKtfksztDItHg';
const TABS = { 1: '0', 2: '302544158', 3: '557065233', 4: '378429649', 5: '112619885', promo: '1616376682' };

function parseCsv(text) {
  const rows = []; let row = []; let cell = ''; let q = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (q) {
      if (c === '"') { if (text[i + 1] === '"') { cell += '"'; i++; } else q = false; } else cell += c;
    } else if (c === '"') q = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n') { row.push(cell.replace(/\r$/, '')); rows.push(row); row = []; cell = ''; }
    else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

const SUB = {
  'Character': ['personnage', 'personnage'],
  'Action Cards: Talent': ['action', 'talent'],
  'Action Cards: Weapon': ['action', 'arme'],
  'Action Cards: Artifact': ['action', 'artefact'],
  'Action Cards: Technique': ['action', 'technique'],
  'Action Cards: Location': ['action', 'lieu'],
  'Action Cards: Companion': ['action', 'compagnon'],
  'Action Cards: Item': ['action', 'objet'],
  'Action Cards: Elemental Resonance': ['action', 'resonance'],
  'Action Cards: Event': ['action', 'evenement'],
  'Action Cards: Event - Arcane Legend': ['action', 'legende'],
  'Action Cards: Food': ['action', 'nourriture'],
  'Accessory Cards: Talent': ['jeton', 'invocation'],
  'Accessory Cards: Elemental Reaction': ['jeton', 'reaction'],
};
// Résonances : l'élément se lit dans le nom (« Elemental Resonance: Woven Ice »).
const RESONANCE = [['Ice', 'cryo'], ['Water', 'hydro'], ['Fire', 'pyro'], ['Flame', 'pyro'], ['Thunder', 'electro'], ['Winds', 'anemo'], ['Wind', 'anemo'], ['Stone', 'geo'], ['Rock', 'geo'], ['Wood', 'dendro'], ['Nature', 'dendro'], ['Vine', 'dendro'], ['Weeds', 'dendro'], ['Greenery', 'dendro'], ['Voltage', 'electro']];

const ELEMENTS = JSON.parse(fs.readFileSync(path.join(ROOT, 'tools', 'elements.json'), 'utf8'));

async function tab(name, gid) {
  const cache = path.join(ROOT, 'tools', '.cache');
  fs.mkdirSync(cache, { recursive: true });
  const f = path.join(cache, `${name}.csv`);
  if (!fs.existsSync(f) || process.argv.includes('--frais')) {
    const res = await fetch(`https://docs.google.com/spreadsheets/d/${SHEET}/export?format=csv&gid=${gid}`);
    if (!res.ok) throw new Error(`onglet ${name} : HTTP ${res.status}`);
    fs.writeFileSync(f, await res.text());
  }
  return parseCsv(fs.readFileSync(f, 'utf8'));
}

const cards = new Map();
const sets = [];

for (const [name, gid] of Object.entries(TABS)) {
  const rows = await tab(name, gid);
  const wave = name === 'promo' ? null : Number(name);
  if (wave) sets.push({ id: `GCG0${wave}B`, kind: 'booster', wave, name: `Booster ${wave}`, detail: '' });
  let section = null; // { colonne: { cat, deck } }
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (r.includes('ID') && r.includes('Name (EN)')) {
      section = {};
      for (let j = 0; j < r.length; j++) if (r[j] === 'ID') {
        // Titre de la colonne quelques lignes plus haut : catégorie (booster) ou « Preset Deck 1 | GCG01S: Xiangling, … ».
        let cat = '', deck = '';
        for (let k = i - 1; k >= Math.max(0, i - 4); k--) {
          const v = rows[k][j] || '';
          if (/^GCG\d+S:/.test(rows[k][j + 1] || '')) { deck = rows[k][j + 1]; break; }
          if (SUB[v] || v === 'Promo') { cat = v; break; }
        }
        section[j] = { cat, deck };
      }
      continue;
    }
    if (!section) continue;
    for (const [jStr, info] of Object.entries(section)) {
      const j = Number(jStr);
      const m = (r[j] || '').trim().match(/^(GCG[\w]*-([A-Z]+)\d+)(?:\((\w+)\))?$/);
      if (!m) continue;
      const [, id, letter, g] = m;
      const setId = id.split('-')[0];
      let c = cards.get(id);
      if (!c) {
        const cn = (r[j + 1] || '').trim();
        const en = (r[j + 2] || '').trim();
        let [type, sub] = SUB[info.cat] || [];
        const guessed = !type;
        if (guessed) {
          if (letter === 'C') [type, sub] = ['personnage', 'personnage'];
          else if (letter === 'T') [type, sub] = ['jeton', 'invocation'];
          else [type, sub] = ['action', 'evenement'];
        }
        c = {
          id, set: setId, type, sub, grades: [], guessed,
          name: en && !/^GCG/.test(en) ? en : (cn && !/^GCG/.test(cn) ? cn : id),
          cn: /^GCG/.test(cn) ? '' : cn,
        };
        cards.set(id, c);
        if (info.deck && !sets.some((s) => s.id === setId)) {
          sets.push({ id: setId, kind: 'deck', wave, name: `Deck ${Number(setId.slice(3, 5))}`, detail: info.deck.split(':')[1].trim() });
        }
      }
      if (g != null && !c.grades.includes(g)) c.grades.push(g);
    }
  }
}
sets.push({ id: 'GCG-PR', kind: 'promo', wave: null, name: 'Promo', detail: '' });

// Les cartes des decks et les promos ne disent pas leur catégorie : on la reprend de la même carte dans un booster.
const known = new Map();
for (const c of cards.values()) if (!c.guessed) known.set(c.name, [c.type, c.sub]);
for (const c of cards.values()) {
  if (c.guessed && known.has(c.name)) [c.type, c.sub] = known.get(c.name);
  delete c.guessed;
  c.grades.sort();
  if (!c.grades.length) c.grades = c.set.endsWith('S') ? ['0'] : ['3'];
  c.element = '';
  if (c.type === 'personnage') c.element = ELEMENTS[c.name] || '';
  if (c.sub === 'resonance') c.element = (RESONANCE.find(([w]) => c.name.includes(w)) || [])[1] || '';
}

if (process.argv.includes('--noms')) {
  const miss = [...new Set([...cards.values()].filter((c) => c.type === 'personnage' && !c.element).map((c) => c.name))];
  console.log(miss.join('\n') || 'tout est classé');
  process.exit(0);
}

const list = [...cards.values()].sort((a, b) => a.id.localeCompare(b.id, 'en', { numeric: true }));
const rows = list.map((c) => JSON.stringify([c.id, c.name, c.cn, c.type, c.sub, c.element, c.grades.join('')]));
const out = `// Généré par tools/catalogue.mjs : ne pas modifier à la main, relancer le script.
// Source : liste communautaire des cartes physiques, https://docs.google.com/spreadsheets/d/${SHEET}/
// (noms anglais non officiels : les cartes n'existent qu'en chinois simplifié).
// Cartes PHYSIQUES Genius Invokation TCG (七圣召唤 对战卡牌, Shining Soul), pas le mode de jeu dans Genshin.
// Numéro : <série>-<C|A|T><n> (C personnage, A action, T accessoire), suivi de la rareté (Lv0 à Lv4).
// Série B = booster, S = deck de démarrage (Lv0), GCG-PR = promo.
'use strict';

const CATALOG = (() => {
  const sets = ${JSON.stringify(sets, null, 1).replace(/\n\s*/g, ' ')};
  // [numéro, nom anglais, nom chinois, type, catégorie, élément, raretés]
  const rows = [
    ${rows.join(',\n    ')},
  ];
  const cards = rows.map(([id, name, cn, type, sub, element, g]) => ({
    id, name, cn, type, sub, element, character: type === 'personnage' ? name : '',
    set: id.split('-')[0], grades: g.split(''),
  }));
  return { sets, cards };
})();
`;
fs.writeFileSync(path.join(ROOT, 'js', 'catalog.js'), out);
const n = list.reduce((s, c) => s + c.grades.length, 0);
const byType = list.reduce((o, c) => ((o[`${c.type}/${c.sub}`] = (o[`${c.type}/${c.sub}`] || 0) + 1), o), {});
console.log(`${list.length} cartes, ${n} variantes, ${sets.length} séries -> js/catalog.js`);
console.log(byType);
