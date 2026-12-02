// Pictos dessinés pour l'appli (trait blanc, grille 24) : éléments, catégories de cartes.
// Aucune image officielle : la face des cartes est construite avec ces pictos.
'use strict';

const GLYPHS = {
  // Éléments
  pyro: 'M12 3c.6 3.2 5.5 5.4 5.5 10.5a5.5 5.5 0 0 1-11 0c0-2.4 1.1-4 2.3-5 0 2.1.9 3.4 2.2 3.4.3-3.6-.8-5.9 1-8.9z',
  hydro: 'M12 3.5c3.2 4.6 6 7.6 6 11a6 6 0 0 1-12 0c0-3.4 2.8-6.4 6-11zM9.2 15a2.8 2.8 0 0 0 2.8 2.8',
  anemo: 'M3.5 9.5h10a3 3 0 1 0-3-3M3.5 13.5h14a3 3 0 1 1-3 3M3.5 17.5h5',
  electro: 'M13.5 3 6 13.2h5.2L10.4 21 18 10.8h-5.2z',
  dendro: 'M5 19C5 10.5 10.5 5 19 5c0 8.5-5.5 14-14 14zM5 19l8.5-8.5',
  cryo: 'M12 3v18M4.2 7.5l15.6 9M4.2 16.5l15.6-9M9.6 4.6 12 7l2.4-2.4M9.6 19.4 12 17l2.4 2.4',
  geo: 'M12 3l7 9-7 9-7-9zM5 12h14M12 3v18',
  neutre: 'M12 4a8 8 0 1 0 0 16 8 8 0 0 0 0-16zM12 8.5l1.1 2.4 2.4 1.1-2.4 1.1-1.1 2.4-1.1-2.4-2.4-1.1 2.4-1.1z',
  // Catégories des cartes action
  arme: 'M5 19l9.5-9.5M14.5 9.5 19 5V3.5h-1.5L13 8M7.5 13.5l3 3M4 20l1.8-1.8',
  artefact: 'M12 9.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5zM12 3.5c1.8 1.4 1.8 4.6 0 6-1.8-1.4-1.8-4.6 0-6zM20.5 12c-1.4 1.8-4.6 1.8-6 0 1.4-1.8 4.6-1.8 6 0zM12 20.5c-1.8-1.4-1.8-4.6 0-6 1.8 1.4 1.8 4.6 0 6zM3.5 12c1.4-1.8 4.6-1.8 6 0-1.4 1.8-4.6 1.8-6 0z',
  talent: 'M12 3.5l2.5 5.3 5.8.7-4.3 4 1.1 5.8L12 16.5l-5.1 2.8L8 13.5l-4.3-4 5.8-.7z',
  lieu: 'M4 20V10.5L12 4l8 6.5V20zM9.5 20v-5.5h5V20',
  compagnon: 'M12 4a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7zM5 20c.5-4 3.3-6.5 7-6.5s6.5 2.5 7 6.5',
  objet: 'M6 8.5h12L17 20H7zM9 8.5a3 3 0 0 1 6 0',
  evenement: 'M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.6 2.6M15.4 15.4 18 18M6 18l2.6-2.6M15.4 8.6 18 6',
  nourriture: 'M4 12.5h16a8 8 0 0 1-16 0zM8.5 9c0-2 1.8-2 1.8-4M13.5 9c0-2 1.8-2 1.8-4',
  resonance: 'M9 6.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM15 6.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11z',
  jeton: 'M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 8v8M8.5 10l7 4M15.5 10l-7 4',
};

function glyph(name, cls = 'gl') {
  const d = GLYPHS[name] || GLYPHS.neutre;
  return `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true"><path d="${d}"/></svg>`;
}
