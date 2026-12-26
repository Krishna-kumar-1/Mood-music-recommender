// The browser version must say exactly what the Python version says. Run by test_web.py with Node.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { test } from 'node:test';
import { loadNet, read, Tracker, Playlist, Taste, link } from '../docs/js/mood.js';

const json = (f) => JSON.parse(fs.readFileSync(new URL(f, import.meta.url), 'utf8'));
const net = loadNet(json('../docs/data/model.json')), songs = json('../docs/data/songs.json');
const moods = Object.fromEntries(json('../docs/data/moods.json').map((m) => [m.key, m]));

test('same answers as Python', { skip: !process.env.MM_CASES }, () => {
  for (const c of JSON.parse(fs.readFileSync(process.env.MM_CASES, 'utf8'))) {
    const r = read(net, c.face.map(([x, y]) => ({ x, y })));
    assert.equal(r.mood, c.mood); assert.equal(r.reason, c.reason);
    for (const [k, p] of Object.entries(c.probs)) assert.ok(Math.abs(r.probs[k] - p) < 1e-4, `${k} ${r.probs[k]} ${p}`);
    for (const [k, p] of Object.entries(c.measures)) assert.ok(Math.abs(r.measures[k] - p) < 1e-6, k);
  }
});

test('every mood and language fills a playlist', () => {
  for (const mood of Object.values(moods)) for (const language of ['', ...new Set(songs.map((s) => s.language))]) for (const lift of [false, true]) {
    const p = new Playlist(songs, mood, { language, lift });
    assert.equal(new Set(p.picks.map((x) => x.song)).size, 6);
    const [a, , c] = p.picks.map((x) => x.song); p.swap(1);
    assert.equal(p.picks[0].song, a); assert.equal(p.picks[2].song, c);
  }
});

test('likes pull a star forward', () => {
  const votes = {}, taste = new Taste(votes);
  const count = () => { let n = 0; for (let i = 0; i < 60; i++) n += new Playlist(songs, moods.neutral, { language: 'Hindi', taste }).picks.filter((p) => p.song.artists.includes('Lucky Ali')).length; return n; };
  const before = count();
  for (let i = 0; i < 6; i++) taste.learn(songs.find((s) => s.title === 'O Sanam'), true);
  assert.ok(count() > before);
});

test('tracker ignores one odd frame', () => {
  const t = new Tracker(), say = (m) => ({ mood: m, reason: m, probs: { [m]: 1 }, measures: {}, pose: false });
  for (let i = 0; i < 20; i++) t.update(say('neutral'), i / 20);
  assert.equal(t.update(say('angry'), 1).mood, 'neutral');
  for (let i = 1; i < 30; i++) t.update(say('happy'), 1 + i / 20);
  assert.equal(t.mood, 'happy');
  assert.equal(t.update(null, 20).mood, '');
});

test('links name the song', () => {
  assert.equal(link(songs.find((s) => s.title === 'Kesariya'), 'YouTube'), 'https://www.youtube.com/results?search_query=Kesariya+Arijit+Singh+Brahmastra');
});
