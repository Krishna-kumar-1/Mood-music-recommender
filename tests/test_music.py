import json
import math
import random
import statistics

import pytest

from moodmusic import store
from moodmusic.moods import LIFT_TARGET, LIFTABLE, MOODS
from moodmusic.recommend import Playlist, Taste, catalogue, languages, recommend, stars


def test_catalogue_is_clean():
    songs = catalogue()
    assert len({(s.title, s.language) for s in songs}) == len(songs) >= 200
    for s in songs:
        assert s.title and s.artists and 0 <= s.valence <= 1 and 0 <= s.energy <= 1
        assert s.tags <= {"sad", "romantic", "dance", "workout", "calm", "angry", "travel"}, s
        assert all(x == x.strip() for x in (s.title, s.film, *s.artists, *s.actors))


@pytest.mark.parametrize("mood", MOODS)
@pytest.mark.parametrize("language", [None, *languages()])
def test_every_mood_and_language_gives_a_full_playlist(mood, language):
    picks = recommend(mood, language=language, seed=1)
    assert len({p.song.key for p in picks}) == 6
    assert all(language in (None, p.song.language) for p in picks)


@pytest.mark.parametrize("mood", LIFTABLE)
def test_lift_starts_with_the_mood_and_ends_bright(mood):
    first, last = [], []
    for seed in range(20):
        picks = recommend(mood, language="Hindi", lift=True, seed=seed)
        first.append(math.dist((picks[0].song.valence, picks[0].song.energy), (MOODS[mood].valence, MOODS[mood].energy)))
        last.append(math.dist((picks[-1].song.valence, picks[-1].song.energy), LIFT_TARGET))
        targets = [p.target[0] for p in picks]
        assert targets == sorted(targets)
    assert statistics.mean(first) < 0.2 and statistics.mean(last) < 0.2


def test_a_chosen_star_shows_up():
    picks = recommend("happy", language="Hindi", star="ranbir kapoor", seed=3)
    assert sum("Ranbir Kapoor" in p.song.stars for p in picks) >= 2
    assert any(p.why == "with Ranbir Kapoor, your pick" for p in picks)


def test_skip_swaps_one_song_and_keeps_the_rest():
    lst = Playlist("romantic", language="Tamil", seed=5)
    before = [p.song.key for p in lst.picks]
    lst.swap(2)
    after = [p.song.key for p in lst.picks]
    assert after[2] not in before and after[:2] + after[3:] == before[:2] + before[3:]


def test_likes_change_what_comes_next():
    """150 made-up listeners who enjoy four stars they never mention, over 12 playlists."""
    liked = [[], []]
    for who in range(150):
        rng = random.Random(who)
        language = rng.choice(["Hindi", "Tamil", "Telugu", "English", "Punjabi"])
        loves, taste, heard = set(rng.sample(stars(language)[:16], 4)), Taste(), []
        for turn in range(12):
            picks = recommend(rng.choice(list(MOODS)), language=language, taste=taste, recent=heard[-12:], seed=who * 100 + turn)
            fun = [rng.random() < (0.85 if loves & set(p.song.stars) else 0.25) for p in picks]
            for p, f in zip(picks, fun):
                taste.learn(p.song, f)
                heard.append(p.song.key)
            if turn in (0, 11):
                liked[turn // 11].append(statistics.mean(fun))
    first, last = map(statistics.mean, liked)
    print(f"\nliked songs: {first:.0%} of the first playlist, {last:.0%} of the twelfth")
    assert last > first + 0.08


def test_links_are_safe_and_specific():
    song = next(s for s in catalogue() if s.title == "Can't Stop the Feeling!")
    assert (
        song.link("YouTube")
        == "https://www.youtube.com/results?search_query=Can%27t+Stop+the+Feeling%21+Justin+Timberlake+Trolls"
    )
    assert " " not in song.link("Spotify")


def test_memory_survives_a_restart_and_a_damaged_file(tmp_path):
    path = tmp_path / "data" / "history.json"
    me = store.load(path)
    me.language, me.star = "Tamil", "Suriya"
    me.note(catalogue()[0], "sad", "liked")
    store.save(me, path)
    again = store.load(path)
    assert again == me and again.taste.votes[f"star:{catalogue()[0].artists[0]}"] == [1.0, 0.0]
    path.write_text("{ half a fi", "utf-8")
    assert store.load(path) == store.Profile()
    assert path.with_suffix(".broken.json").exists()


def test_history_of_version_1_is_understood(tmp_path):
    path = tmp_path / "user_history.json"
    old = {"last_language": "Telugu", "last_actor": "Prabhas", "last_platform": "Spotify", "favorite_actors": ["Prabhas"],
           "history": [{"actor": "Prabhas", "language": "Telugu", "mood": "happy"}, {"actor": "Any Artist", "language": "Hindi"}]}  # fmt: skip
    path.write_text(json.dumps(old), "utf-8")
    me = store.load(path)
    assert (me.language, me.star, me.platform) == ("Telugu", "Prabhas", "Spotify")
    assert me.votes["star:Prabhas"][0] > 0 and "star:Any Artist" not in me.votes
