// The mood engine in plain JavaScript: the same maths and the same weights as the Python package.
// No DOM in here, so Node can test it (tests/web.test.mjs).

export function loadNet(json) {
  const f32 = (s) => new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
  return {
    labels: json.labels,
    points: json.points,
    anchors: json.anchors,
    template: f32(json.template),
    mean: f32(json.mean),
    axes: f32(json.axes),
    layers: json.layers.map((l) => ({ w: f32(l.w), b: f32(l.b) })),
  };
}

// Move, turn and resize the face so the anchors land on the template (see moodmusic/features.py).
export function vector(net, face) {
  const { anchors: A, template: T, points } = net, n = A.length;
  let cx = 0, cy = 0, tx = 0, ty = 0;
  A.forEach((k, i) => { cx += face[k].x / n; cy += face[k].y / n; tx += T[2 * i] / n; ty += T[2 * i + 1] / n; });
  let re = 0, im = 0, size = 0;
  A.forEach((k, i) => {
    const x = face[k].x - cx, y = face[k].y - cy, u = T[2 * i] - tx, v = T[2 * i + 1] - ty;
    re += x * u + y * v; im += x * v - y * u; size += x * x + y * y;
  });
  re /= size; im /= size;
  const out = new Float32Array(points.length * 2);
  points.forEach((k, i) => {
    const x = face[k].x - cx, y = face[k].y - cy;
    out[2 * i] = re * x - im * y; out[2 * i + 1] = im * x + re * y;
  });
  return out;
}

export function predict(net, face) {
  const multiply = (x, w, columns) => {
    const y = new Float32Array(columns);
    for (let i = 0; i < x.length; i++) if (x[i]) for (let j = 0; j < columns; j++) y[j] += x[i] * w[i * columns + j];
    return y;
  };
  let x = vector(net, face).map((v, i) => v - net.mean[i]);
  x = multiply(x, net.axes, net.axes.length / net.mean.length);
  net.layers.forEach(({ w, b }, i) => {
    x = multiply(x, w, b.length).map((v, j) => v + b[j]);
    if (i < net.layers.length - 1) x = x.map((v) => Math.max(v, 0));
  });
  const top = Math.max(...x), e = [...x].map((v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
  return Object.fromEntries(net.labels.map((l, i) => [l, e[i] / sum]));
}

export function measure(p) {
  const gap = (a, b) => Math.hypot(p[a].x - p[b].x, p[a].y - p[b].y);
  const height = gap(10, 152) || 1, width = gap(234, 454) || 1;
  const roll = Math.atan2(p[263].y - p[33].y, p[263].x - p[33].x), c = Math.cos(-roll), s = Math.sin(-roll);
  const up = (k) => s * p[k].x + c * p[k].y;
  return {
    jaw: gap(13, 14) / height,
    smile: (up(13) + up(14) - up(61) - up(291)) / 2 / height,
    mouth: gap(61, 291) / width,
    brow: (gap(105, 159) + gap(334, 386)) / 2 / height,
    eyes: (gap(159, 145) + gap(386, 374)) / 2 / height,
    roll: (roll * 180) / Math.PI,
  };
}

const WIDE_JAW = 0.125, TILT = 9;

export function read(net, face) {
  const probs = predict(net, face), m = measure(face);
  if (m.jaw > WIDE_JAW) return { mood: 'shocked', reason: 'jaw wide open', probs, measures: m, pose: true };
  if (probs.happy > 0.5 && Math.abs(m.roll) > TILT) {
    return { mood: 'romantic', reason: `a smile with the head tilted ${Math.abs(m.roll).toFixed(0)}°`, probs, measures: m, pose: true };
  }
  const mood = Object.keys(probs).reduce((a, b) => (probs[b] > probs[a] ? b : a));
  const seen = [];
  if (m.smile > 0.012) seen.push('mouth corners up'); else if (m.smile < -0.004) seen.push('mouth corners down');
  if (m.jaw > 0.06) seen.push('mouth open');
  if (m.brow > 0.145) seen.push('brows raised'); else if (m.brow < 0.12) seen.push('brows lowered');
  return { mood, reason: seen.join(', ') || (mood === 'neutral' ? 'relaxed face' : 'the whole face together'), probs, measures: m, pose: false };
}

// Averages the last moments and refuses to flicker (moodmusic/tracker.py).
export class Tracker {
  constructor(memory = 0.7, hold = 0.45, forget = 2.5) {
    Object.assign(this, { memory, hold, forget });
    this.reset();
  }
  reset() { this.mood = ''; this.reason = ''; this.avg = {}; this.last = null; this.seen = null; this.candidate = ''; this.since = 0; this.measures = {}; }
  update(reading, now) {
    if (!reading) { if (this.seen !== null && now - this.seen > this.forget) this.reset(); return this; }
    const keep = this.last === null ? 0 : Math.exp(-Math.max(now - this.last, 0) / this.memory);
    this.last = this.seen = now;
    let votes = { [reading.mood]: 0, ...reading.probs };
    if (reading.pose) { for (const k in votes) votes[k] *= 0.15; votes[reading.mood] = 0.85; }
    for (const k of new Set([...Object.keys(this.avg), ...Object.keys(votes)])) this.avg[k] = keep * (this.avg[k] || 0) + (1 - keep) * (votes[k] || 0);
    const best = Object.keys(this.avg).reduce((a, b) => (this.avg[b] > this.avg[a] ? b : a));
    if (best !== this.mood) {
      if (best !== this.candidate) { this.candidate = best; this.since = now; }
      if (!this.mood || now - this.since >= this.hold) this.mood = best;
    } else this.candidate = best;
    if (reading.mood === this.mood) this.reason = reading.reason;
    this.measures = reading.measures;
    return this;
  }
}

// ------------------------------------------------------------------ songs (moodmusic/recommend.py)
const WIDTH = 0.17, PULL = 3, LIFT_TARGET = [0.88, 0.7];

export const songKey = (s) => `${s.title}|${s.artists[0]}`;
export const starsOf = (s) => [...new Set([...s.artists, ...s.actors])];
const features = (s) => [...starsOf(s).map((w) => `star:${w}`), `language:${s.language}`];

export function path(start, steps, lift) {
  return Array.from({ length: steps }, (_, i) => {
    if (!lift || steps < 2) return start;
    const t = (1 - Math.cos((Math.PI * i) / (steps - 1))) / 2;
    return start.map((a, k) => a + (LIFT_TARGET[k] - a) * t);
  });
}

function gamma(shape, random) { // Marsaglia and Tsang, shape >= 1
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()), v = (1 + c * x) ** 3;
    if (v > 0 && Math.log(1 - random()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
  }
}

export class Taste {
  constructor(votes = {}) { this.votes = votes; }
  learn(song, liked) { for (const f of features(song)) (this.votes[f] ||= [0, 0])[liked ? 0 : 1]++; }
  sample(song, random) {
    let pull = 0;
    for (const f of features(song)) {
      const [up, down] = this.votes[f] || [0, 0], a = gamma(2 + up, random), b = gamma(2 + down, random);
      pull += a / (a + b) - 0.5;
    }
    return Math.exp(PULL * pull);
  }
  favourite(song) {
    const net = (f) => { const [u, d] = this.votes[f] || [0, 0]; return u - d; };
    const best = features(song).reduce((a, b) => (net(b) > net(a) ? b : a));
    return net(best) >= 1 ? best.slice(best.indexOf(':') + 1) : null;
  }
}

export class Playlist {
  constructor(songs, mood, { language = '', star = '', lift = false, taste = new Taste(), recent = [], n = 6, random = Math.random } = {}) {
    Object.assign(this, { mood, lift, taste, random, star: star.toLowerCase(), recent: new Set(recent) });
    this.pool = songs.filter((s) => !language || s.language === language);
    this.targets = path([mood.valence, mood.energy], n, lift);
    this.picks = [];
    const draws = this.draw();
    for (let i = 0; i < Math.min(n, this.pool.length); i++) this.picks.push(this.best(i, this.picks, draws));
  }
  draw() { return new Map(this.pool.map((s) => [s, this.taste.sample(s, this.random)])); }
  swap(i) {
    const old = this.picks[i].song;
    this.recent.add(songKey(old));
    if (this.pool.length > this.picks.length) this.picks[i] = this.best(i, this.picks.filter((_, j) => j !== i), this.draw(), old);
  }
  best(i, others, draws, avoid) {
    const [v, e] = this.targets[i], taken = new Set([avoid, ...others.map((p) => p.song)]);
    const kind = !this.lift || i < this.targets.length / 3;
    let song, high = -Infinity;
    for (const s of this.pool) {
      if (taken.has(s)) continue;
      const fit = Math.exp(-((s.valence - v) ** 2 + (s.energy - e) ** 2) / (2 * WIDTH ** 2));
      const isStar = this.star && starsOf(s).some((w) => w.toLowerCase() === this.star);
      const sameArtist = others.filter((p) => p.song.artists.some((a) => s.artists.includes(a))).length;
      const sameFilm = others.filter((p) => s.film && p.song.film === s.film).length;
      const score = fit * (1 + 0.35 * (kind && s.tags.includes(this.mood.tag)) + 0.9 * !!isStar) * draws.get(s)
        - 0.16 * (isStar ? 0 : sameArtist) - 0.12 * sameFilm - 0.45 * this.recent.has(songKey(s));
      if (score > high) { high = score; song = s; }
    }
    return { song, target: [v, e], why: this.why(song, i) };
  }
  why(song, i) {
    const match = starsOf(song).find((w) => w.toLowerCase() === this.star);
    if (match) return `with ${match}, your pick`;
    const fav = this.taste.favourite(song);
    if (fav) return `you liked ${fav} before`;
    if (this.lift) return i === 0 ? 'starts where you are' : i >= this.targets.length - 2 ? 'brighter' : 'one step up';
    return song.tags.includes(this.mood.tag) ? `${this.mood.tag} song` : 'same spot on the mood map';
  }
}

export function link(song, platform) {
  const query = `${song.title} ${song.artists[0]}${song.film && song.film !== song.title ? ` ${song.film}` : ''}`;
  if (platform === 'Spotify') return `https://open.spotify.com/search/${encodeURIComponent(query)}`;
  const q = encodeURIComponent(query).replace(/%20/g, '+');
  return platform === 'YouTube Music' ? `https://music.youtube.com/search?q=${q}` : `https://www.youtube.com/results?search_query=${q}`;
}
