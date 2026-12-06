// Repasse de l'étape 1 dans l'AI Photo Editor d'ezremove.ai (https://ezremove.ai/ai-photo-editor/, connecté) :
// GPT Image 2.6 Flare, qualité Low, 1K, rapport Auto (5 crédits par carte), prompt 9. Il retire en un passage la
// goutte des PV, le bandeau du nom, les icônes du coin, les textes du bas et le numéro, là où le Text Remover garde
// souvent la goutte et le bandeau. Le sceau (filigrane en bas à gauche) n'est pas demandé : il reste sur la carte.
// Avant : choisir le modèle « GPT Image 2.6 Flare », « Low », et « Auto » dans Aspect Ratio (1:1 rend une image
// carrée, recadrée : inutilisable). La carte doit être inscrite dans sources/repasse.tsv (python tools/repasse.py
// suivantes, qui donne aussi la ligne à lancer). À coller une fois dans la page (console), puis, une carte à la fois :
//   await ezRepasse({carte: "GCG01B-C016(4)", pv: 10, nom: "纯水精灵・洛蒂娅", legendes: "水元素, 魔物, 其他武器"})
//     (pv, nom et légendes des 3 icônes : lus sur la carte) : vérifie les réglages, pose la carte et le prompt, lance ;
//     si la modération du site refuse le prompt, rien n'est dépensé : relancer avec nom: null ;
//   await ezAttendre("GCG01B-C016(4)")  // le lien du résultat, quand il arrive en tête de l'historique
//   ezRepEtat()  // {carte: lien} à donner à : python tools/repasse.py recup <fichier.json>
window.ezRep = window.ezRep || {};
window.ezRepEtat = () => JSON.stringify(window.ezRep);
window.ezPrompt = ({ pv, nom, code, legendes }) => `Edit this trading card image. Remove only the 5 printed card elements listed below. They are printed on top of the painting and are not part of it.
1. Top-right corner, most important: the vertical column of three small white interface icons, each with a tiny white Chinese caption under it${legendes ? ' (' + legendes + ')' : ''}. These are game interface icons printed on the card, not part of the painting: erase all three icons and their captions completely.
2. Top-left corner: the gold teardrop badge with ${pv ? 'the number ' + pv : 'a number inside'}.
3. Top center: the long gold banner with ${nom ? 'the Chinese name ' + nom : 'the Chinese name of the card'} inside.
4. Bottom: the lines of Chinese text with their small numbered circles and small icons, and the line "©miHoYo ©SHININGSOUL".
5. Bottom-right corner: the card code "${code}" and the small rarity badge next to it.
Erase these 5 elements completely and repaint what is behind them, continuing the background and anything of the painting that passes behind them.
Everything else stays exactly as it is, even the smallest details: do not remove, move or redraw anything that is not in the list.
Do not add anything: no light, no glow, no dot, no flare, no sparkle, no new effect, no text, no icon, no frame.
Same colors, same contrast, same sharpness, same framing and size. Do not lighten the dark areas: the darkest parts stay as dark as in the original.
Check before finishing: the top-right corner must show only the painting, with no white icon and no caption left.`;
window.ezRepasse = async ({ carte, pv, nom, legendes }) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const id = s => s.split('?')[0].split('/').pop();
  // Le résultat arrive en tête de l'historique (le plus récent en premier) ; les anciens s'y chargent peu à peu.
  const first = () => document.querySelector('.history-list .history-item img[src*="/photo_editor/output/"]')?.src || '';
  const visible = t => [...document.querySelectorAll('*')].filter(e => e.childElementCount === 0 && e.offsetParent && e.innerText?.trim() === t);
  const active = t => visible(t).some(e => e.closest('[class*=active],[class*=selected]'));
  const model = document.body.innerText.includes('GPT Image 2.6 Flare') && visible('GPT Image 2.6 Flare').length;
  if (!model) return 'modèle : choisir GPT Image 2.6 Flare';
  for (const t of ['Low', 'Auto', '1K']) if (!active(t)) return `réglage : choisir « ${t} »`;
  const genBtn = () => [...document.querySelectorAll('button')].find(b => /Generate Images/.test(b.innerText));
  if (!genBtn() || !/\b5 credits/.test(genBtn().innerText)) return 'coût différent de 5 crédits : rien lancé';
  // L'image déjà posée (carte précédente) est retirée : une seule image envoyée.
  for (let n = 0; n < 4; n++) {
    const close = [...document.querySelectorAll('img')].filter(i => i.alt && /\.(webp|png|jpe?g)$/i.test(i.alt))
      .map(i => i.parentElement.parentElement.querySelector('button, [class*=close], [class*=delete]')).find(Boolean);
    if (!close) break;
    close.click(); await sleep(500);
  }
  const code = carte.replace(/\(\d\)$/, '');
  const r = await fetch(`https://ghermin.github.io/classeur/img/${carte.split('-')[0]}/${encodeURIComponent(carte + '@2x.webp')}`, { cache: 'reload' });
  if (!r.ok) return 'image ' + r.status;
  const f = new File([await r.blob()], carte.replace(/[()]/g, '_') + '.webp', { type: 'image/webp' });
  const dt = new DataTransfer(); dt.items.add(f);
  const inp = document.querySelector('input[type=file]');
  inp.files = dt.files; inp.dispatchEvent(new Event('change', { bubbles: true }));
  const ta = document.querySelector('textarea');
  Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set.call(ta, window.ezPrompt({ pv, nom, code, legendes }));
  ta.dispatchEvent(new Event('input', { bubbles: true }));
  await sleep(2500);
  const thumbs = [...document.querySelectorAll('img')].filter(i => i.alt && /\.(webp|png|jpe?g)$/i.test(i.alt));
  if (thumbs.length !== 1 || !thumbs[0].alt.startsWith(carte.replace(/[()]/g, '_'))) return 'image posée : ' + thumbs.map(i => i.alt).join(', ');
  window.ezAvant = id(first());
  window.ezToasts = [];
  // Lancé ; la modération du site peut refuser le prompt (message « restricted content », rien n'est dépensé) :
  // un nom chinois (纯水精灵・洛蒂娅) l'a fait. Relancer alors sans le nom (nom: null).
  const credits = () => document.body.innerText.match(/\n(\d{3,6})\n/)?.[1];
  const c0 = credits();
  genBtn().click();
  for (let t = 0; t < 20; t++) {
    await sleep(1000);
    if (credits() !== c0) { window.ezRep[carte] = 'en cours'; return 'lancée : await ezAttendre("' + carte + '")'; }
    if (/restricted content/.test(document.body.innerText)) return 'refusée par la modération (rien dépensé) : relancer avec nom: null';
  }
  return 'pas lancée (crédits inchangés) : regarder la page';
};
// Refus après coup : « NSFW content is restricted » (faux positif sur l'image, ex. GCG01B-C018(3) ; les crédits
// reviennent), aucun résultat n'arrive : ezAttendre rend « pas encore de résultat ». La carte garde le Text Remover.
window.ezToasts = [];
if (!window.ezObs) {
  window.ezObs = new MutationObserver(ms => { for (const m of ms) for (const n of m.addedNodes) {
    const t = n.innerText?.trim();
    if (t && t.length < 300 && /error|restricted|fail/i.test(t)) window.ezToasts.push(t);
  } });
  window.ezObs.observe(document.body, { childList: true, subtree: true });
}
window.ezAttendre = async (carte, sec = 240) => {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const id = s => s.split('?')[0].split('/').pop();
  const first = () => document.querySelector('.history-list .history-item img[src*="/photo_editor/output/"]')?.src || '';
  const t0 = Date.now();
  while (Date.now() - t0 < sec * 1000) {
    const got = first();
    if (got && id(got) !== window.ezAvant) { window.ezRep[carte] = got; window.ezAvant = id(got); return got; }
    if (window.ezToasts.some(t => /NSFW|restricted/i.test(t))) { window.ezRep[carte] = 'refusée'; return 'refusée par le site : ' + window.ezToasts.join(' / '); }
    await sleep(1500);
  }
  return 'pas encore de résultat';
};
'ok';
