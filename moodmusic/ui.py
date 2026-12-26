"""The page: your face on the left, a playlist that follows it on the right."""

from __future__ import annotations

import base64
import itertools
import math
import time
from html import escape

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from . import personal, store
from .engine import MoodNet
from .moods import FACE_MOODS, MOODS
from .recommend import Playlist, languages, search_link, stars
from .tracker import MoodTracker, State
from .vision import FaceReader, draw

TAKE, FRAMES = 5.0, 30  # seconds and pictures per mood in "Teach it your face"
SETTLE = 6.0  # seconds a playlist stays before a new mood may replace it
ANY = "Anyone"

CSS = """
<style>
.block-container{max-width:1240px;padding-top:2.6rem}
[data-testid="stHeader"]{background:transparent}
[data-stale="true"]{opacity:1!important}
.mm-top{display:flex;align-items:center;gap:14px;margin-bottom:.4rem}
.mm-top b{font-size:1.55rem;letter-spacing:-.02em}
.mm-top span{color:#A79FB8;font-size:.95rem}
.mm-bars{display:flex;align-items:center;gap:3px;height:30px}
.mm-bars i{width:5px;border-radius:3px;background:linear-gradient(#FFC23C,#FF6F91 55%,#B07CFF)}
.mm-mood{display:flex;align-items:center;gap:16px;padding:14px 18px;border-radius:18px;margin-bottom:10px;
  background:color-mix(in srgb,var(--c) 17%,#191425);border:1px solid color-mix(in srgb,var(--c) 45%,transparent)}
.mm-mood .e{font-size:2.3rem;line-height:1}
.mm-mood .n{font-size:1.5rem;font-weight:750;color:var(--c);line-height:1.15}
.mm-mood .r{color:#CFC7DE;font-size:.92rem}
.mm-row{display:grid;grid-template-columns:84px 1fr 44px;gap:10px;align-items:center;font-size:.86rem;color:#CFC7DE;margin:5px 0}
.mm-row div{height:8px;border-radius:5px;background:#2A2338;overflow:hidden}
.mm-row div i{display:block;height:100%;border-radius:5px;background:var(--c);transition:width .5s}
.mm-row em{font-style:normal;text-align:right;color:#A79FB8}
.mm-song{display:flex;gap:14px;align-items:center;min-height:62px}
.mm-cover{flex:none;width:56px;height:56px;border-radius:13px;display:grid;place-items:center;font-weight:800;color:#120E1B;font-size:1.15rem}
.mm-song .t{font-weight:680;font-size:1.03rem;line-height:1.2}
.mm-song .a{color:#CFC7DE;font-size:.88rem}
.mm-song .w{color:#A79FB8;font-size:.8rem;margin-top:1px}
.mm-song .d{flex:1;min-width:0}
.mm-song a{flex:none;color:#F3EEFA!important;text-decoration:none!important;background:#2A2338;border:1px solid #3B3250;border-radius:12px;padding:7px 15px;font-size:.92rem}
.mm-song a:hover{border-color:#A79FB8}
div[data-testid="stButton"] button{border-radius:12px}
</style>
"""


def refresh() -> None:
    """Draw this part of the page again, or all of it when Streamlit is not in a fragment run."""
    try:
        st.rerun(scope="fragment")
    except st.errors.StreamlitAPIException:
        st.rerun()


@st.cache_resource
def net() -> MoodNet:
    shared = MoodNet()
    personal.put_on(shared)
    return shared


class Camera(VideoProcessorBase):
    """Runs on the video thread. Every viewer gets their own reader and their own tracker."""

    def __init__(self) -> None:
        self.reader = FaceReader(net())
        self.tracker = MoodTracker()
        self.lesson, self.began = "", 0.0
        self.takes: dict[str, list[np.ndarray]] = {}

    def record(self, mood: str) -> None:
        """Keep the face points (not the pictures) of the next seconds as an example of ``mood``."""
        self.takes[mood] = []
        self.began, self.lesson = time.monotonic(), mood

    def progress(self) -> float:
        """0 to 1 while a lesson is being filmed. A slow computer gets more time for enough frames."""
        if not self.lesson:
            return 1.0
        passed = (time.monotonic() - self.began) / TAKE
        return max(min(passed, len(self.takes[self.lesson]) / FRAMES, 1.0), passed / 4)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        picture = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        reading, face, hands = self.reader.read(picture)
        state = self.tracker.update(reading)
        if face is not None and self.progress() < 1:
            self.takes[self.lesson].append(face)
        return av.VideoFrame.from_ndarray(draw(picture, face, hands, state.mood), format="bgr24")

    def on_ended(self) -> None:
        self.reader.close()


# ---------------------------------------------------------------- pictures made of text


def mood_card(state: State) -> str:
    if not state.mood:
        return (
            '<div class="mm-mood" style="--c:#8C84A0"><div class="e">🫥</div><div><div class="n">No face yet</div>'
            '<div class="r">Press START and look at the camera, or choose a mood yourself.</div></div></div>'
        )
    m = MOODS[state.mood]
    return (
        f'<div class="mm-mood" style="--c:{m.colour}"><div class="e">{m.emoji}</div><div>'
        f'<div class="n">{m.name}</div><div class="r">{escape(state.reason)}</div></div></div>'
    )


def bars(probs: dict[str, float]) -> str:
    rows = []
    for key in FACE_MOODS:
        p = probs.get(key, 0.0)
        rows.append(
            f'<div class="mm-row" style="--c:{MOODS[key].colour}"><span>{MOODS[key].name}</span>'
            f'<div><i style="width:{p:.0%}"></i></div><em>{p:.0%}</em></div>'
        )
    return "".join(rows)


def apart(spots: list[list[float]], gap: float) -> list[list[float]]:
    """Push overlapping numbers on the map aside until each can be read."""
    for _ in range(40):
        for a, b in itertools.permutations(spots, 2):
            dx, dy = b[0] - a[0] or 0.1, b[1] - a[1]
            d = math.hypot(dx, dy)
            push = max(gap - d, 0) / 2 / d
            a[0], a[1], b[0], b[1] = a[0] - dx * push, a[1] - dy * push, b[0] + dx * push, b[1] + dy * push
    return spots


def mood_map(playlist: Playlist | None, state_mood: str) -> str:
    """Valence-energy map as an SVG picture: moods, the path of the playlist, its songs."""
    w, h, pad = 560, 330, 26
    x = lambda v: pad + v * (w - 2 * pad)  # noqa: E731
    y = lambda e: h - pad - e * (h - 2 * pad)  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="system-ui,sans-serif">'
        '<defs><radialGradient id="a" cx="1" cy="0" r="1"><stop offset="0" stop-color="#FFC23C" stop-opacity=".34"/><stop offset="1" stop-color="#FFC23C" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="b" cx="0" cy="0" r="1"><stop offset="0" stop-color="#FF5A4E" stop-opacity=".34"/><stop offset="1" stop-color="#FF5A4E" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="c" cx="0" cy="1" r="1"><stop offset="0" stop-color="#5B8DEF" stop-opacity=".38"/><stop offset="1" stop-color="#5B8DEF" stop-opacity="0"/></radialGradient>'
        '<radialGradient id="d" cx="1" cy="1" r="1"><stop offset="0" stop-color="#36E2A0" stop-opacity=".26"/><stop offset="1" stop-color="#36E2A0" stop-opacity="0"/></radialGradient></defs>'
        f'<rect width="{w}" height="{h}" rx="18" fill="#15101F"/>'
    ]
    out += [f'<rect width="{w}" height="{h}" rx="18" fill="url(#{g})"/>' for g in "abcd"]
    label = 'fill="#A79FB8" font-size="12"'
    out.append(
        f'<text x="14" y="20" {label}>more energy ↑</text><text x="{w - 14}" y="{h - 10}" text-anchor="end" {label}>happier →</text>'
    )
    for m in MOODS.values():
        on = m.key == state_mood
        out.append(
            f'<circle cx="{x(m.valence):.0f}" cy="{y(m.energy):.0f}" r="{11 if on else 4}" fill="{m.colour}" fill-opacity="{0.35 if on else 0.55}"/>'
        )
        if not on:
            out.append(
                f'<text x="{x(m.valence) + 8:.0f}" y="{y(m.energy) + 4:.0f}" font-size="11" fill="{m.colour}" fill-opacity=".8">{m.name}</text>'
            )
    if playlist and playlist.picks:
        spots = apart([[x(p.song.valence), y(p.song.energy)] for p in playlist.picks], 24)
        if playlist.lift:
            road = " ".join(f"{x(v):.0f},{y(e):.0f}" for v, e in playlist.targets)
            out.append(
                f'<polyline points="{road}" fill="none" stroke="#fff" stroke-opacity=".35" stroke-width="2" stroke-dasharray="2 6" stroke-linecap="round"/>'
            )
        for i, (px, py) in enumerate(spots, 1):
            out.append(
                f'<circle cx="{px:.0f}" cy="{py:.0f}" r="11" fill="#F3EEFA"/><text x="{px:.0f}" y="{py + 4.5:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#120E1B">{i}</text>'
            )
    out.append("</svg>")
    data = base64.b64encode("".join(out).encode()).decode()
    return f'<img alt="Mood map" style="width:100%;border-radius:18px" src="data:image/svg+xml;base64,{data}">'


CORNERS = ((91, 141, 239), (54, 226, 160), (255, 90, 78), (255, 194, 60))  # sad, calm, angry, happy


def map_colour(valence: float, energy: float) -> str:
    """The colour of a spot on the mood map, blended from its four corners."""
    v, e = (min(max((x - 0.5) * 1.5 + 0.5, 0), 1) for x in (valence, energy))
    share = ((1 - v) * (1 - e), v * (1 - e), (1 - v) * e, v * e)
    return "rgb({:.0f} {:.0f} {:.0f})".format(*(sum(k * c[i] for k, c in zip(share, CORNERS)) for i in range(3)))


def cover(title: str, valence: float, energy: float) -> str:
    """A small colour cover from where the song sits on the map (no artwork is downloaded)."""
    letters = "".join(w[0] for w in title.replace("(", "").split()[:2]).upper()
    blend = f"linear-gradient(135deg,{map_colour(valence, energy)},{map_colour(valence + 0.28, energy - 0.12)})"
    return f'<div class="mm-cover" style="background:{blend}">{escape(letters)}</div>'


# ---------------------------------------------------------------- the page


def page() -> None:
    st.set_page_config(page_title="Mood Music Recommender", page_icon="🎧", layout="wide", initial_sidebar_state="collapsed")
    heights = (11, 20, 30, 17, 25, 13)
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="mm-top"><div class="mm-bars">'
        + "".join(f'<i style="height:{h}px"></i>' for h in heights)
        + "</div><b>Mood Music</b><span>Your face picks the next song.</span></div>",
        unsafe_allow_html=True,
    )
    profile = st.session_state.setdefault("profile", store.load())
    left, right = st.columns([1, 1.12], gap="large")
    with left:
        source = st.segmented_control(
            "How should the app know your mood?", ["Live camera", "One photo", "I'll choose"], default="Live camera", key="source"
        )
        live, chosen = mood_source(source or "Live camera")
    with right:
        options = listener_options(profile)
    follow(live, chosen, options, left.container(), right.container())
    memory(profile)


def mood_source(source: str):
    """Returns (a function giving the live state, a mood chosen by hand)."""
    if source == "Live camera":
        # No STUN server: browser and app are on the same computer, so nothing has to go outside.
        ctx = webrtc_streamer(
            key="camera",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration={"iceServers": []},
            video_processor_factory=Camera,
            media_stream_constraints={"video": {"width": {"ideal": 640}, "frameRate": {"ideal": 24}}, "audio": False},
            async_processing=True,
        )
        with st.expander("Teach it your face", icon=":material/school:"):
            school(ctx)
        return lambda: ctx.video_processor.tracker.read() if ctx.video_processor else State(), None
    if source == "One photo":
        shot = st.camera_input("Look at the camera and take a photo")
        state = State()
        if shot:
            picture = cv2.imdecode(np.frombuffer(shot.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            reader = FaceReader(net(), still=True)
            reading, face, hands = reader.read(picture)
            reader.close()
            if reading:
                state = MoodTracker().update(reading)
                st.image(cv2.cvtColor(draw(picture, face, hands, state.mood), cv2.COLOR_BGR2RGB))
            else:
                st.warning("No face found. More light, or a little closer to the camera, usually helps.")
        return lambda: state, None
    key = st.pills("Your mood", list(MOODS), format_func=lambda k: f"{MOODS[k].emoji} {MOODS[k].name}", default="happy")
    return State, key or "happy"


@st.fragment(run_every=0.5)
def school(ctx) -> None:
    """Five short recordings, then a correction that is kept only if it does better on unseen frames."""
    st.caption("Everybody smiles and rests differently. Show each mood for five seconds and the app learns the difference.")
    camera: Camera | None = ctx.video_processor
    if camera is None:
        st.write("Press START first, so the camera is on.")
        return
    busy = camera.progress() < 1
    for column, key in zip(st.columns(5), FACE_MOODS):
        done = len(camera.takes.get(key, ())) >= personal.MIN_FRAMES and not (busy and camera.lesson == key)
        if column.button(
            f"{MOODS[key].emoji} {'✓' if done else ''}",
            key=f"take_{key}",
            help=f"{MOODS[key].name}: {MOODS[key].how.lower()}",
            disabled=busy,
            width="stretch",
        ):
            camera.record(key)
            refresh()
    if busy:
        st.progress(min(camera.progress(), 1.0), f"{MOODS[camera.lesson].name}: {MOODS[camera.lesson].how.lower()}")
        return
    if camera.lesson and len(camera.takes[camera.lesson]) < personal.MIN_FRAMES:
        st.warning(f"Your face was hardly visible. Please record {MOODS[camera.lesson].name.lower()} again.")
    ready = {k: np.array(v) for k, v in camera.takes.items() if len(v) >= personal.MIN_FRAMES}
    learn, clear = st.columns(2)
    if learn.button("Learn my face", type="primary", disabled=len(ready) < 2, width="stretch"):
        st.session_state.lesson = personal.teach(net(), ready)
    if clear.button("Forget my face", disabled=not net().personal, width="stretch"):
        personal.forget(net())
        st.session_state.pop("lesson", None)
        refresh()
    if result := st.session_state.get("lesson"):
        text = f"Right on pictures it had not learned from: {result.before:.0%} before, {result.after:.0%} after."
        (st.success if result.kept else st.info)(f"{'Learned.' if result.kept else 'Not kept, it would not help.'} {text}")


def listener_options(profile: store.Profile) -> dict:
    known = [*languages(), "All languages"]
    a, b, c = st.columns([1, 1.25, 1])
    language = a.selectbox("Language", known, index=known.index(profile.language) if profile.language in known else 0)
    names = [ANY, *dict.fromkeys(([profile.star] if profile.star else []) + stars(None if language == known[-1] else language))]
    star = b.selectbox("Singer or film star", names, index=names.index(profile.star) if profile.star in names else 0)
    platform = c.selectbox(
        "Open songs in",
        store.PLATFORMS,
        index=store.PLATFORMS.index(profile.platform) if profile.platform in store.PLATFORMS else 0,
    )
    if (language, star if star != ANY else "", platform) != (profile.language, profile.star, profile.platform):
        profile.language, profile.star, profile.platform = language, "" if star == ANY else star, platform
        store.save(profile)
    way = st.segmented_control(
        "Where should the music take you?", ["Stay in this mood", "Lift me up"], default="Stay in this mood",
        help="Lift me up starts with songs that feel like you do now and gets a little brighter with each one.",
    )  # fmt: skip
    return {
        "language": None if language == known[-1] else language,
        "star": profile.star,
        "lift": way == "Lift me up",
        "platform": platform,
        "profile": profile,
    }


@st.fragment(run_every=1.0)
def follow(live, chosen: str | None, options: dict, left, right) -> None:
    """Runs every second: shows the live mood and keeps the playlist in step with it."""
    state, mem, profile = live(), st.session_state, options["profile"]
    mood = chosen or state.mood or (mem.playlist.mood.key if "playlist" in mem else "")
    wish = (options["language"], options["star"], options["lift"])
    if mood:
        old: Playlist | None = mem.get("playlist")
        new_mood = old is None or old.mood.key != mood
        settled = chosen or old is None or time.monotonic() - mem.made > SETTLE
        if old is None or mem.wish != wish or (new_mood and settled and not mem.get("hold")):
            keep = old.mood.key if old and mem.get("hold") else mood
            mem.playlist = Playlist(
                keep, language=wish[0], star=wish[1], lift=wish[2], taste=profile.taste, recent=profile.recent
            )
            mem.wish, mem.made = wish, time.monotonic()
            mem.marks = {}
    playlist: Playlist | None = mem.get("playlist")
    with left:
        if not chosen:
            st.markdown(mood_card(state), unsafe_allow_html=True)
            if state.probs:
                st.markdown(bars(state.probs), unsafe_allow_html=True)
    with right:
        if playlist:
            show_playlist(playlist, options)
        else:
            st.info("The playlist appears as soon as the app knows your mood.")
        st.markdown(mood_map(playlist, chosen or state.mood), unsafe_allow_html=True)


def show_playlist(playlist: Playlist, options: dict) -> None:
    mem, profile, platform = st.session_state, options["profile"], options["platform"]
    m = playlist.mood
    a, b, c = st.columns([2.2, 0.9, 1.25], vertical_alignment="center")
    a.markdown(f"#### {m.emoji} {'From ' + m.name.lower() + ' to brighter' if playlist.lift else m.name + ' playlist'}")
    b.toggle("Hold", key="hold", help="Keep this playlist even when your face changes.")
    if c.button("New songs", icon=":material/refresh:", width="stretch"):
        profile.log[:0] = [{"key": p.song.key} for p in playlist.picks]  # do not repeat these at once
        mem.playlist = Playlist(
            m.key, language=options["language"], star=options["star"], lift=options["lift"],
            taste=profile.taste, recent=profile.recent,
        )  # fmt: skip
        del profile.log[: len(playlist.picks)]
        mem.made, mem.marks = time.monotonic(), {}
        refresh()
    for i, pick in enumerate(playlist.picks):
        s = pick.song
        info, like, skip = st.columns([7, 0.8, 0.8], vertical_alignment="center")
        film = f" · {escape(s.film)}" if s.film else ""
        info.markdown(
            f'<div class="mm-song">{cover(s.title, s.valence, s.energy)}<div class="d"><div class="t">{i + 1}. {escape(s.title)}</div>'
            f'<div class="a">{escape(", ".join(s.artists[:2]))}{film}</div><div class="w">{escape(pick.why)}</div></div>'
            f'<a href="{escape(s.link(platform))}" target="_blank" rel="noopener">▶ Play</a></div>',
            unsafe_allow_html=True,
        )
        liked = mem.marks.get(s.key)
        if like.button(
            "",
            key=f"like{i}{s.key}",
            icon=":material/favorite:",
            help="More like this",
            type="primary" if liked else "secondary",
            disabled=bool(liked),
        ):
            profile.note(s, m.key, "liked")
            store.save(profile)
            mem.marks[s.key] = True
            refresh()
        if skip.button("", key=f"skip{i}{s.key}", icon=":material/skip_next:", help="Not for me: swap it"):
            profile.note(s, m.key, "skipped")
            store.save(profile)
            playlist.swap(i)
            refresh()
    words = " ".join(x for x in (options["language"], options["star"], m.name.lower(), "songs") if x)
    st.caption(f"Nothing here for you? [Search {platform} for “{words}”]({search_link(words, platform)}).")


def memory(profile: store.Profile) -> None:
    with st.sidebar:
        st.subheader("What the app remembers")
        ranked = sorted(profile.votes.items(), key=lambda kv: kv[1][1] - kv[1][0])
        likes = [f.split(":", 1)[1] for f, (up, down) in ranked if up > down and f.startswith("star:")][:8]
        st.write(
            "You seem to like: " + ", ".join(likes) if likes else "Nothing yet. Like or skip songs and it learns who you enjoy."
        )
        for entry in profile.log[:8]:
            if entry.get("title"):
                mark = "❤️" if entry["action"] == "liked" else "⏭️"
                st.caption(f"{mark} {entry['title']}, {entry['artist']} ({MOODS[entry['mood']].name.lower()})")
        if st.button("Forget everything", icon=":material/delete:"):
            store.DEFAULT_PATH.unlink(missing_ok=True)
            st.session_state.clear()
            st.rerun()
        st.divider()
        st.subheader("How to show a mood")
        for m in MOODS.values():
            st.markdown(f"{m.emoji} **{m.name}**: {m.how.lower()}")
        st.caption("Pictures are read on this computer and never stored or sent anywhere.")
