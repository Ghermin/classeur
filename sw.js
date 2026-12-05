// Hors ligne : réseau d'abord (mises à jour immédiates), cache si pas de connexion.
const CACHE = 'classeur-tcg-v18';
const IMG = 'classeur-tcg-img-v20'; // images des cartes, gardées d'une version à l'autre ; changer le nom si des images ou des masques changent
const ASSETS = [
  './', 'index.html', 'css/playground.css', 'css/style.css', 'manifest.webmanifest',
  'js/catalog.js', 'js/images.js', 'js/textures.js', 'js/contours.js', 'js/personnages.js', 'js/glyphs.js', 'js/app.js',
  'icons/icon.svg', 'icons/favicon.ico', 'icons/apple-touch-icon.png', 'icons/icon-192.png', 'icons/icon-512.png', 'icons/icon-maskable-512.png'
];
self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});
self.addEventListener('activate', e => {
  e.waitUntil(caches.keys()
    .then(keys => Promise.all(keys.filter(k => k !== CACHE && k !== IMG).map(k => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  // Images des cartes : cache d'abord (une fois vue, une carte s'affiche hors ligne et sans réseau).
  if (new URL(req.url).pathname.includes('/img/')) {
    e.respondWith(caches.open(IMG).then(cache => cache.match(req).then(hit => hit || fetch(req).then(res => {
      if (res.ok) cache.put(req, res.clone());
      return res;
    }))));
    return;
  }
  e.respondWith(caches.open(CACHE).then(cache =>
    fetch(req, { cache: 'no-cache' })
      .then(res => { if (res.ok) cache.put(req, res.clone()); return res; })
      .catch(() => cache.match(req, { ignoreSearch: true }))
  ));
});
