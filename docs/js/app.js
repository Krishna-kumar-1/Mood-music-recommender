import { loadNet, read, Tracker, Playlist, Taste, link, songKey, starsOf } from './mood.js';

const MEDIAPIPE = 'https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/'; // Google's package, fixed version
const SETTLE = { camera: 6, film: 2.5 }; // seconds a playlist stays before a new mood may replace it
const $ = (id) => document.getElementById(id);
const view = $('view'), pen = view.getContext('2d'), map = $('map'), ink = map.getContext('2d');
const calm = matchMedia('(prefers-reduced-motion:reduce)').matches;

const [model, songs, moodList] = await Promise.all(['model', 'songs', 'moods'].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));
const net = loadNet(model), moods = Object.fromEntries(moodList.map((m) => [m.key, m]));
const memory = { // private windows can refuse storage, the page then simply forgets
  get(k, other) { try { return JSON.parse(localStorage.getItem(`moodmusic.${k}`)) ?? other; } catch { return other; } },
  set(k, v) { try { localStorage.setItem(`moodmusic.${k}`, JSON.stringify(v)); } catch { /* fine */ } },
};
const taste = new Taste(memory.get('votes', {}));
let recent = memory.get('recent', []), playlist = null, made = 0, lift = false, chosen = '', source = '', liked = new Set();
const tracker = new Tracker(), video = document.createElement('video');
video.muted = video.playsInline = true;
const dot = { x: 0.58, y: 0.44, at: 0, trail: [] };

// ------------------------------------------------------------------ controls
const languages = [...new Set(songs.map((s) => s.language))];
$('language').append(...[...languages, 'All languages'].map((l) => new Option(l)));
$('language').value = memory.get('language', 'Hindi');
$('platform').value = memory.get('platform', 'YouTube');
fillStars(memory.get('star', ''));
function fillStars(keep) {
  const count = {};
  for (const s of songs) if (!language() || s.language === language()) for (const w of starsOf(s)) count[w] = (count[w] || 0) + 1;
  const names = Object.keys(count).sort((a, b) => count[b] - count[a] || a.localeCompare(b));
  $('star').replaceChildren(new Option('Anyone', ''), ...names.map((n) => new Option(n, n)));
  $('star').value = names.includes(keep) ? keep : '';
}
function language() { return $('language').value === 'All languages' ? '' : $('language').value; }
$('language').onchange = () => { fillStars($('star').value); memory.set('language', $('language').value); build(); };
$('star').onchange = () => { memory.set('star', $('star').value); build(); };
$('platform').onchange = () => { memory.set('platform', $('platform').value); showSongs(); };
for (const id of ['stay', 'lift']) $(id).onclick = () => { lift = id === 'lift'; $('lift').ariaPressed = lift; $('stay').ariaPressed = !lift; build(); };
$('again').onclick = () => { recent = [...playlist.picks.map((p) => songKey(p.song)), ...recent].slice(0, 12); build(); };
for (const m of moodList) {
  const b = document.createElement('button');
  b.textContent = `${m.emoji} ${m.name}`; b.dataset.mood = m.key; b.style.setProperty('--m', m.colour); b.ariaPressed = false; b.title = m.how;
  b.onclick = () => { if (source) stop(); chosen = m.key; build(m.key); };
  $('moods').append(b);
}

// ------------------------------------------------------------------ playlist
function build(key = playlist?.mood.key || 'neutral') {
  playlist = new Playlist(songs, moods[key], { language: language(), star: $('star').value, lift, taste, recent });
  made = performance.now() / 1000; liked = new Set();
  document.documentElement.style.setProperty('--c', moods[key].colour);
  for (const b of $('moods').children) b.ariaPressed = b.dataset.mood === key;
  showSongs();
}
const CORNERS = [[91, 141, 239], [54, 226, 160], [255, 90, 78], [255, 194, 60]]; // sad, calm, angry, happy
function mapColour(valence, energy) {
  const [v, e] = [valence, energy].map((x) => Math.min(Math.max((x - 0.5) * 1.5 + 0.5, 0), 1));
  const share = [(1 - v) * (1 - e), v * (1 - e), (1 - v) * e, v * e];
  return `rgb(${[0, 1, 2].map((i) => Math.round(share.reduce((n, k, c) => n + k * CORNERS[c][i], 0))).join(' ')})`;
}
function cover(s) {
  const box = document.createElement('div');
  box.className = 'cover'; box.ariaHidden = true;
  box.style.background = `linear-gradient(135deg,${mapColour(s.valence, s.energy)},${mapColour(s.valence + 0.28, s.energy - 0.12)})`;
  box.textContent = s.title.replace('(', '').split(' ').slice(0, 2).map((w) => w[0]).join('').toUpperCase();
  return box;
}
function showSongs() {
  const m = playlist.mood;
  $('title').textContent = lift ? `From ${m.name.toLowerCase()} to brighter` : `${m.name} playlist`;
  $('songs').replaceChildren(...playlist.picks.map(({ song: s, why }, i) => {
    const row = document.createElement('li'), text = document.createElement('div'), t = document.createElement('b'), a = document.createElement('span'), w = document.createElement('em');
    t.textContent = `${i + 1}. ${s.title}`; a.textContent = s.artists.slice(0, 2).join(', ') + (s.film ? ` · ${s.film}` : ''); w.textContent = why;
    text.append(t, a, w);
    const play = Object.assign(document.createElement('a'), { href: link(s, $('platform').value), target: '_blank', rel: 'noopener', textContent: 'Play' });
    const like = Object.assign(document.createElement('button'), { textContent: '♥', title: 'More like this', className: `like${liked.has(s) ? ' on' : ''}`, disabled: liked.has(s) });
    const skip = Object.assign(document.createElement('button'), { textContent: '⏭', title: 'Not for me: swap it' });
    play.ariaLabel = `Play ${s.title}`; like.ariaLabel = `Like ${s.title}`; skip.ariaLabel = `Skip ${s.title}`;
    const vote = (good) => { taste.learn(s, good); recent = [songKey(s), ...recent].slice(0, 12); memory.set('votes', taste.votes); memory.set('recent', recent); showSongs(); };
    like.onclick = () => { liked.add(s); vote(true); };
    skip.onclick = () => { playlist.swap(i); vote(false); };
    row.append(cover(s), text, play, like, skip);
    return row;
  }));
}

// ------------------------------------------------------------------ mood map
function drawMap(time) {
  const W = map.width, H = map.height, P = 54, X = (v) => P + v * (W - 2 * P), Y = (e) => H - P - e * (H - 2 * P);
  ink.clearRect(0, 0, W, H);
  for (const [x, y, c] of [[W, 0, '255,194,60'], [0, 0, '255,90,78'], [0, H, '91,141,239'], [W, H, '54,226,160']]) {
    const g = ink.createRadialGradient(x, y, 0, x, y, W * 0.62);
    g.addColorStop(0, `rgba(${c},.36)`); g.addColorStop(1, `rgba(${c},0)`); ink.fillStyle = g; ink.fillRect(0, 0, W, H);
  }
  ink.font = '22px system-ui,sans-serif'; ink.fillStyle = '#A79FB8'; ink.textAlign = 'left'; ink.fillText('more energy ↑', 22, 36); ink.textAlign = 'right'; ink.fillText('happier →', W - 22, H - 20); ink.textAlign = 'left';
  for (const m of moodList) {
    ink.globalAlpha = 0.75; ink.fillStyle = m.colour; circle(ink, X(m.valence), Y(m.energy), 7); ink.fillText(m.name, X(m.valence) + 14, Y(m.energy) + 8); ink.globalAlpha = 1;
  }
  if (playlist) {
    if (lift) {
      ink.setLineDash([3, 12]); ink.lineCap = 'round'; ink.lineWidth = 4; ink.strokeStyle = '#ffffff66'; ink.beginPath();
      playlist.targets.forEach(([v, e]) => ink.lineTo(X(v), Y(e))); ink.stroke(); ink.setLineDash([]);
    }
    ink.font = '700 23px system-ui,sans-serif'; ink.textAlign = 'center';
    apart(playlist.picks.map(({ song: s }) => [X(s.valence), Y(s.energy)]), 40).forEach(([x, y], i) => { ink.fillStyle = '#F3EEFA'; circle(ink, x, y, 19); ink.fillStyle = '#120E1B'; ink.fillText(i + 1, x, y + 8); });
  }
  if (source && tracker.mood) {
    let v = 0, e = 0, n = 0; // you: the average of the moods, weighted by how much the net sees of each
    for (const [k, p] of Object.entries(tracker.avg)) { v += p * moods[k].valence; e += p * moods[k].energy; n += p; }
    const now = performance.now() / 1000, ease = 1 - Math.exp(-3 * Math.min(now - dot.at, 0.2));
    dot.at = now; dot.x += (v / n - dot.x) * ease; dot.y += (e / n - dot.y) * ease;
    dot.trail.push([dot.x, dot.y, now]);
    while (now - dot.trail[0][2] > 2.2) dot.trail.shift();
    const c = moods[tracker.mood].colour;
    ink.lineCap = 'round';
    for (let i = 1; i < dot.trail.length; i++) {
      ink.globalAlpha = (i / dot.trail.length) ** 2 * 0.8; ink.lineWidth = 3 + 7 * (i / dot.trail.length); ink.strokeStyle = c;
      ink.beginPath(); ink.moveTo(X(dot.trail[i - 1][0]), Y(dot.trail[i - 1][1])); ink.lineTo(X(dot.trail[i][0]), Y(dot.trail[i][1])); ink.stroke();
    }
    ink.globalAlpha = 0.3; ink.fillStyle = c; circle(ink, X(dot.x), Y(dot.y), 26 + (calm ? 0 : 5 * Math.sin(time * 4))); ink.globalAlpha = 1;
    ink.fillStyle = '#fff'; circle(ink, X(dot.x), Y(dot.y), 11);
  }
}
function apart(spots, gap) { // push overlapping numbers aside until each can be read
  for (let turn = 0; turn < 40; turn++) {
    for (const a of spots) for (const b of spots) {
      if (a === b) continue;
      const dx = b[0] - a[0] || 0.1, dy = b[1] - a[1], d = Math.hypot(dx, dy), push = (gap - d) / 2;
      if (push > 0) { a[0] -= (dx / d) * push; a[1] -= (dy / d) * push; b[0] += (dx / d) * push; b[1] += (dy / d) * push; }
    }
  }
  return spots;
}
function circle(c, x, y, r) { c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); }

// ------------------------------------------------------------------ camera
let mesher, face = null, busy = false, contours = [], tessellation = [];
async function prepare() {
  if (mesher) return;
  if (!window.FaceMesh) await new Promise((ok, no) => document.head.append(Object.assign(document.createElement('script'), { src: `${MEDIAPIPE}face_mesh.js`, crossOrigin: 'anonymous', onload: ok, onerror: () => no(new Error('The face reader could not be loaded. Check your connection and try again.')) })));
  contours = window.FACEMESH_CONTOURS; tessellation = window.FACEMESH_TESSELATION;
  mesher = new window.FaceMesh({ locateFile: (f) => MEDIAPIPE + f });
  mesher.setOptions({ maxNumFaces: 1, refineLandmarks: false, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  mesher.onResults((r) => { face = r.multiFaceLandmarks?.[0]?.map((p) => ({ x: p.x * video.videoWidth, y: p.y * video.videoHeight })) || null; });
}
async function start(kind) {
  const button = $(kind), label = button.textContent;
  button.disabled = true; button.textContent = 'Getting ready…';
  try {
    if (kind === 'camera') video.srcObject = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: 'user' } });
    else { video.srcObject = null; video.src = 'media/face.mp4'; video.loop = true; }
    await Promise.all([prepare(), video.play()]);
    source = kind; chosen = ''; tracker.reset(); dot.trail = [];
    $('intro').hidden = true; $('now').hidden = $('stop').hidden = $('numbers').hidden = false;
    requestAnimationFrame(look);
  } catch (e) {
    stop();
    document.querySelector('.intro .small').textContent = e.name === 'NotAllowedError' ? 'The browser did not get permission to use the camera. The 3D face works without one.' : e.name === 'NotFoundError' ? 'No camera found. The 3D face works without one.' : e.message;
  } finally { button.disabled = false; button.textContent = label; }
}
function stop() {
  video.srcObject?.getTracks().forEach((t) => t.stop()); video.pause(); video.srcObject = null; video.removeAttribute('src');
  source = ''; face = null; $('intro').hidden = false; $('now').hidden = $('stop').hidden = $('numbers').hidden = true; poster();
}
$('camera').onclick = () => start('camera'); $('film').onclick = () => start('film'); $('stop').onclick = stop;

async function look() {
  if (!source) return;
  if (!busy && video.readyState >= 2) {
    busy = true;
    try { await mesher.send({ image: video }); } finally { busy = false; }
    if (!source) return;
    const now = performance.now() / 1000;
    tracker.update(face && read(net, face), now);
    paint(); tell(now);
  }
  requestAnimationFrame(look);
}
function paint() {
  const W = view.width, H = view.height, vw = video.videoWidth, vh = video.videoHeight, s = Math.max(W / vw, H / vh), flip = source === 'camera';
  pen.save();
  if (flip) { pen.translate(W, 0); pen.scale(-1, 1); }
  pen.translate((W - vw * s) / 2, (H - vh * s) / 2); pen.scale(s, s);
  pen.drawImage(video, 0, 0);
  if (face) {
    pen.strokeStyle = tracker.mood ? moods[tracker.mood].colour : '#fff';
    const web = (pairs, width, alpha) => { pen.lineWidth = width / s; pen.globalAlpha = alpha; pen.beginPath(); for (const [a, b] of pairs) { pen.moveTo(face[a].x, face[a].y); pen.lineTo(face[b].x, face[b].y); } pen.stroke(); };
    web(tessellation, 0.8, 0.34); web(contours, 2.2, 0.95);
  }
  pen.restore();
}
function tell(now) {
  const m = moods[tracker.mood];
  $('emoji').textContent = m?.emoji || '🫥'; $('mood').textContent = m?.name || 'No face yet'; $('reason').textContent = m ? tracker.reason : 'Look at the camera';
  const g = tracker.measures;
  if (g.jaw !== undefined) {
    $('n-smile').textContent = `${(g.smile * 100).toFixed(1)}%`; $('n-jaw').textContent = `${(g.jaw * 100).toFixed(0)}%`; $('n-brow').textContent = `${(g.brow * 100).toFixed(1)}%`; $('n-roll').textContent = `${Math.round(g.roll) || 0}°`;
  }
  if (m && playlist.mood !== m && !$('hold').checked && now - made > SETTLE[source]) build(m.key);
  else if (m && playlist.mood !== m) document.documentElement.style.setProperty('--c', m.colour);
}
function poster() {
  const img = new Image(); img.src = 'media/poster.jpg';
  img.onload = () => { if (source) return; const s = Math.max(view.width / img.width, view.height / img.height); pen.drawImage(img, (view.width - img.width * s) / 2, (view.height - img.height * s) / 2, img.width * s, img.height * s); };
}

poster(); build('happy'); made = -99;
let last = 0;
(function frame(t) { if (t - last > 30) { last = t; drawMap(t / 1000); } requestAnimationFrame(frame); })(0);
