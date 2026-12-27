// Écrit carte/<numéro>-R<rareté>.html pour chaque carte du catalogue : la page que l'appli met dans l'adresse quand
// une carte est ouverte. Elle ne montre rien : elle porte l'aperçu du lien (nom, numéro et image de la carte) pour
// les messageries, puis renvoie au classeur (carte/go.js), qui ouvre la carte.
//
// Usage : node tools/apercus.mjs     (Node 18+ ; à relancer après tools/catalogue.mjs ou tools/images.py)
//
// Aucune image en plus : l'aperçu prend l'image @2x déjà publiée (688 × 960, WebP). Une carte sans image prend
// l'image de partage du classeur (og.png). Les pages des cartes sorties du catalogue sont retirées.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT = path.join(ROOT, 'carte');
const SITE = 'https://ghermin.github.io/classeur/';

const read = (f) => fs.readFileSync(path.join(ROOT, f), 'utf8');
const ctx = vm.createContext({});
vm.runInContext(`${read('js/catalog.js')}\n${read('js/images.js')}\nglobalThis.out = { cards: CATALOG.cards, images: [...IMAGES] };`, ctx);
const { cards, images } = ctx.out;
const hasImage = new Set(images);

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

function page(card, g) {
  const ref = `${card.id}-R${g}`;
  const named = card.name && card.name !== card.id;
  const title = `${named ? card.name : card.id} · R${g}`;
  const desc = `${named ? `${card.id} · ` : ''}Carte physique Genius Invokation TCG, à voir dans le Classeur TCG.`;
  const photo = hasImage.has(`${card.id}#${g}`);
  const image = photo
    ? `${SITE}img/${card.set}/${encodeURIComponent(`${card.id}(${g})`).replace(/\(/g, '%28').replace(/\)/g, '%29')}@2x.webp`
    : `${SITE}og.png`;
  return `<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>${esc(title)} · Classeur TCG</title>
<meta name="description" content="${esc(desc)}">
<meta property="og:site_name" content="Classeur TCG">
<meta property="og:type" content="website">
<meta property="og:title" content="${esc(title)}">
<meta property="og:description" content="${esc(desc)}">
<meta property="og:url" content="${SITE}carte/${ref}.html">
<meta property="og:image" content="${image}">
${photo ? `<meta property="og:image:type" content="image/webp">
<meta property="og:image:width" content="688">
<meta property="og:image:height" content="960">` : `<meta property="og:image:width" content="1280">
<meta property="og:image:height" content="640">`}
<meta name="twitter:card" content="summary_large_image">
<script src="go.js"></script>
<noscript><meta http-equiv="refresh" content="0;url=../?carte=${ref}"></noscript>
</head>
<body>
<p><a href="../?carte=${ref}">${esc(title)} dans le Classeur TCG</a></p>
</body>
</html>
`;
}

const GO = `// Page d'une carte (écrite par tools/apercus.mjs) : elle ne sert qu'à l'aperçu du lien. On ouvre la carte dans le classeur.
location.replace('../?carte=' + encodeURIComponent(location.pathname.split('/').pop().replace(/\\.html$/, '')));
`;

fs.mkdirSync(OUT, { recursive: true });
const wanted = new Map([['go.js', GO]]);
for (const card of cards) for (const g of card.grades) wanted.set(`${card.id}-R${g}.html`, page(card, g));

let written = 0;
let removed = 0;
for (const [name, text] of wanted) {
  const file = path.join(OUT, name);
  if (fs.existsSync(file) && fs.readFileSync(file, 'utf8') === text) continue;
  fs.writeFileSync(file, text);
  written++;
}
for (const name of fs.readdirSync(OUT)) {
  if (!wanted.has(name)) { fs.rmSync(path.join(OUT, name)); removed++; }
}
const sans = [...wanted.keys()].filter((n) => n.endsWith('.html') && !hasImage.has(n.replace(/-R(\d)\.html$/, '#$1'))).length;
console.log(`${wanted.size - 1} pages de cartes dans carte/ : ${written} écrite(s), ${removed} retirée(s)${sans ? `, ${sans} sans image (aperçu du classeur)` : ''}.`);
