"""The GitHub Pages site in docs/: every video of the playlist, in order, in the IR theme."""

from html.parser import HTMLParser
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1] / "docs"
PLAYLIST = "PLJpLF56tWVVM"
REPOSITORY = "https://github.com/di37/moe-spam-classifier"
BRAND_LINE = "IR · Isham Rashik · AI Engineer · Making AI simplified for all"
THEME = {"--canvas": "#f2f8fb", "--navy": "#0f2541", "--heading": "#1557d6",  # the IR theme
         "--model": "#2a78d6", "--unseen": "#eb6834", "--teal": "#0b8f9c"}
SERIES = [  # (YouTube id, label), in the playlist's order
    ("veJ9_JMmwIM", "Introduction"),
    ("6-pSixDI07Y", "Part 1 of 7"),
    ("7QPLyElVW54", "Part 2 of 7"),
    ("27OWClqSTYk", "Part 3 of 7"),
    ("XfRts6E6Uf4", "Part 4 of 7"),
    ("kUgmrOx2bL8", "Part 5 of 7"),
    ("y9CNffycwy8", "Part 6 of 7"),
    ("OdNXthBM8KA", "Part 7 of 7"),
    ("465jglr71Wg", "Conclusion"),
]


class Page(HTMLParser):
    """Collects what the tests look at: the series' cards, every video link, links, ids, text."""

    def __init__(self):
        super().__init__()
        self.cards, self.videos, self.links, self.ids = [], [], [], set()
        self.lang, self.text = None, []
        self._card = self._badge = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "html":
            self.lang = attrs.get("lang")
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if "data-video" in attrs:
            self.videos.append(attrs)
        if tag == "a" and "card" in classes:
            self._card = {"video": attrs.get("data-video"), "badge": None, "thumbs": []}
            self.cards.append(self._card)
        if self._card is not None and "badge" in classes:
            self._badge = []
        if self._card is not None and tag == "img":
            self._card["thumbs"].append(attrs)
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])

    def handle_endtag(self, tag):
        if self._badge is not None and tag == "span":
            self._card["badge"] = " ".join("".join(self._badge).split())
            self._badge = None
        if tag == "a":
            self._card = None

    def handle_data(self, data):
        self.text.append(data)
        if self._badge is not None:
            self._badge.append(data)


@pytest.fixture(scope="module")
def page():
    parsed = Page()
    parsed.feed((SITE / "index.html").read_text(encoding="utf-8"))
    return parsed


def watch_url(video):
    return f"https://www.youtube.com/watch?v={video}&list={PLAYLIST}"


def test_the_series_has_one_card_per_video_of_the_playlist_in_order(page):
    assert [card["video"] for card in page.cards] == [video for video, _ in SERIES]


def test_every_card_is_labelled_with_its_place_in_the_series(page):
    assert [card["badge"] for card in page.cards] == [label for _, label in SERIES]


def test_the_opening_player_starts_the_series_at_the_introduction(page):
    opening = [v["data-video"] for v in page.videos if "card" not in v.get("class", "").split()]
    assert opening == [SERIES[0][0]]


def test_every_video_opens_on_youtube_without_javascript(page):
    assert page.videos
    assert all(v.get("href") == watch_url(v["data-video"]) for v in page.videos)


def test_every_card_shows_its_own_thumbnail_with_words_for_screen_readers(page):
    for card in page.cards:
        assert len(card["thumbs"]) == 1, card["video"]
        thumb = card["thumbs"][0]
        assert f"https://i.ytimg.com/vi/{card['video']}/" in thumb.get("src", "")
        assert thumb.get("alt") and thumb.get("width") and thumb.get("height")


def test_videos_play_in_place_from_the_privacy_enhanced_domain():
    player = (SITE / "assets" / "site.js").read_text(encoding="utf-8")
    assert "https://www.youtube-nocookie.com/embed/" in player
    assert "www.youtube.com/embed" not in player


def test_the_page_links_the_playlist_and_the_code(page):
    assert f"https://www.youtube.com/playlist?list={PLAYLIST}" in page.links
    assert REPOSITORY in page.links


def test_every_local_file_and_anchor_the_page_points_to_exists(page):
    for link in page.links:
        if link.startswith("#"):
            assert link[1:] in page.ids, link
        elif not link.startswith(("https://", "data:", "mailto:")):
            assert (SITE / link).is_file(), link


def test_nothing_loads_over_plain_http(page):
    assert not [link for link in page.links if link.startswith("http://")]


def test_the_page_says_its_language_and_github_skips_jekyll(page):
    assert page.lang == "en"
    assert (SITE / ".nojekyll").is_file()


def test_the_page_wears_the_ir_theme_of_the_other_video_sites(page):
    stylesheet = (SITE / "assets" / "site.css").read_text(encoding="utf-8")
    for token, colour in THEME.items():
        assert f"{token}: {colour};" in stylesheet, token
    assert "assets/site.css" in page.links
    assert BRAND_LINE in " ".join("".join(page.text).split())


@pytest.mark.parametrize("tool", ["ElevenLabs", "Manim"])
def test_the_site_does_not_credit_the_tools_behind_the_videos(tool):
    for path in (SITE / "index.html", SITE / "assets" / "site.js", SITE / "assets" / "site.css"):
        assert tool.lower() not in path.read_text(encoding="utf-8").lower(), path.name
