// Hors ligne : réseau d'abord (mises à jour immédiates), cache si pas de connexion.
const CACHE = 'classeur-tcg-v123';
const IMG = 'classeur-tcg-img-v36'; // photos des cartes, gardées d'une version à l'autre ; changer le nom si des photos changent
const MASQUES = 'classeur-tcg-masques-v68'; // masques et calques (.m.webp, .c.webp, calques/, holo/) : changer le nom si des masques changent
// (à part : refaire les masques ne fait pas retélécharger les photos)
const isMask = (path) => path.endsWith('.m.webp') || path.endsWith('.c.webp') || path.includes('/calques/') || path.includes('/holo/');
const ASSETS = [
  './', 'index.html', 'css/playground.css', 'css/style.css', 'css/cosmos-fond.webp', 'css/cosmos-milieu.webp', 'css/cosmos-dessus.webp', 'manifest.webmanifest',
  'js/catalog.js', 'js/images.js', 'js/calques.js', 'js/couleurs.js', 'js/personnages.js', 'js/glyphs.js', 'js/amazing.js', 'js/app.js',
  'icons/icon.svg', 'icons/favicon.ico', 'icons/apple-touch-icon.png', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/icon-maskable-512.png'
];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE && k !== IMG && k !== MASQUES).map(k => caches.delete(k))))
    // les masques rangés avec les photos avant la séparation des deux caches
    .then(() => caches.open(IMG)).then(c => c.keys().then(reqs => Promise.all(reqs.filter(r => isMask(new URL(r.url).pathname)).map(r => c.delete(r)))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  // Images des cartes : cache d'abord (une fois vue, une carte s'affiche hors ligne et sans réseau).
  const path = new URL(req.url).pathname;
  if (path.includes('/img/')) {
    e.respondWith(caches.open(isMask(path) ? MASQUES : IMG).then(cache => cache.match(req).then(hit => hit || fetch(req).then(res => {
      if (res.ok) cache.put(req, res.clone());
      return res;
    }))));
    return;
  }
  // Adresse d'une carte (carte/<numéro>-R<rareté>.html, la page qui porte l'aperçu de son lien) : droit au classeur,
  // qui l'ouvre, sans passer par le réseau (marche hors ligne).
  const carte = req.mode === 'navigate' && /\/carte\/([^/]+?)(?:\.html)?$/.exec(path);
  if (carte) {
    e.respondWith(Response.redirect(new URL(`../?carte=${encodeURIComponent(carte[1])}`, req.url).href));
    return;
  }
  // La page se range sans sa requête : un lien vers une carte (?carte=…) ne crée pas une copie de la page par carte.
  const key = req.mode === 'navigate' ? req.url.split(/[?#]/)[0] : req;
  e.respondWith(caches.open(CACHE).then(cache =>
    fetch(req, { cache: 'no-cache' })
      .then(res => { if (res.ok) cache.put(key, res.clone()); return res; })
      .catch(() => cache.match(req, { ignoreSearch: true }))
  ));
});
