"""Robot archetypes (what kind of weapon a robot has) from the NHRL wiki.

Each robot page on https://wiki.nhrl.io has a "Robot Facts" table with a free-text "Weapon" row
("Horizontal Midcutter Spinner", "Vertical Spinner/ Eggbeater", "Drum spinner", ...) and weapon-type
categories ("Category:Drums", "Category:Lifters", ...). classify() turns these into a fixed vocabulary:
family (how the weapon delivers energy) and kind (the variant). The row is read first, because it is
more specific; the categories only decide when the row says nothing usable. Answers are cached in the
data folder, so each robot is asked for once. The wiki's text is CC BY-NC-SA: keep it to this lookup.
"""
from __future__ import annotations

import json
import re
import time
import zlib
from dataclasses import asdict, dataclass

from . import config

WIKI_API = "https://wiki.nhrl.io/wiki/api.php"

# (pattern, family, kind), first match wins: specific names before general ones
_RULES = [
    (r"hammer\s*-?\s*saw", "hammer", "hammersaw"),
    (r"melty|translational drift", "meltybrain", "meltybrain"),
    (r"full[\s-]*body|shell spinner|ring spinner|\bshell\b|\bring\b", "full_body", "full body spinner"),
    (r"egg\s*-?\s*be[ae]ter", "vertical", "eggbeater"),
    (r"drisk", "vertical", "drisk"),
    (r"\bdrum", "vertical", "drum"),
    (r"be[ae]ter\s*bar|\bbe[ae]ter\b", "vertical", "beater bar"),
    (r"vertical|\bvert\b", "vertical", "vertical spinner"),
    (r"under\s*-?\s*cutter|undah\s*-?\s*cuttah", "horizontal", "undercutter"),     # Zenith's row: "Undahcuttah"
    (r"mid\s*-?\s*cutter", "horizontal", "midcutter"),
    (r"overhead", "horizontal", "overhead spinner"),
    # a bar or disk spinner is horizontal unless the row says otherwise ("Vertical Split Disk Spinner")
    (r"horizontal|\bhorz\b|^(?!.*(?:vert|be[ae]ter)).*(?:bar|dis[ck]) spinner", "horizontal", "horizontal spinner"),
    (r"flame|fire", "flame", "flamethrower"),
    (r"flipper|launcher|catapult", "flipper", "flipper"),
    (r"lifter|lift\b|forklift", "lifter", "lifter"),
    (r"\baxe\b|hammer|hatchet|spike", "hammer", "axe/hammer"),
    (r"crusher|grabber|clamp|grappler|gripper|claw", "grabber", "grabber/crusher"),
    (r"\bsaw\b", "other", "saw"),
    (r"wedge|rammer|pusher|plow|plough|control", "wedge", "wedge/rammer"),
    (r"\bspinner\b", "spinner", "spinner"),
]
_CATEGORIES = {
    "Drums": ("vertical", "drum"), "Eggbeaters": ("vertical", "eggbeater"),
    "Vertical Spinners": ("vertical", "vertical spinner"), "Horizontal Spinners": ("horizontal", "horizontal spinner"),
    "Undercutters": ("horizontal", "undercutter"), "Full Body Spinners": ("full_body", "full body spinner"),
    "Meltybrain Spinners": ("meltybrain", "meltybrain"), "Lifters": ("lifter", "lifter"),
    "Flippers": ("flipper", "flipper"), "Axes": ("hammer", "axe/hammer"), "Hammersaws": ("hammer", "hammersaw"),
    "Grapplers": ("grabber", "grabber/crusher"), "Rammers": ("wedge", "wedge/rammer"),
    "Flamethrowers": ("flame", "flamethrower"), "Unique Weapons": ("other", "unique"),
}
SPINNERS = {"vertical", "horizontal", "full_body", "meltybrain", "spinner", "modular"}   # a weapon tone to listen for


@dataclass
class Archetype:
    name: str                        # as asked
    page: str | None = None          # wiki page title it was read from
    weapon_text: str | None = None   # the "Weapon" row as written
    categories: tuple = ()           # weapon-type categories on the page
    family: str = "unknown"          # vertical, horizontal, full_body, meltybrain, spinner, modular, lifter,
                                     # flipper, hammer, grabber, wedge, flame, other, unknown
    kind: str = "unknown"
    source: str = "none"             # "weapon row", "category", "none"

    @property
    def spinner(self) -> bool:
        """Does its weapon spin (and so make a tone)?"""
        return self.family in SPINNERS

    def describe(self) -> str:
        """One line for people: name, kind, and what the wiki said."""
        if self.family == "unknown":
            return f"{self.name}: archetype unknown" + (f" (wiki page {self.page})" if self.page else " (no wiki page)")
        said = self.weapon_text if self.source == "weapon row" else ", ".join(self.categories)
        return f"{self.name}: {self.kind} ({self.family}; NHRL wiki {self.source}: {said})"


def classify(weapon_text: str | None, categories=()) -> tuple[str, str, str]:
    """(family, kind, source) from the wiki's Weapon row, else its weapon-type categories."""
    t = (weapon_text or "").strip().lower()
    if t and t not in ("(tba)", "tba", "n/a", "?", "unknown"):
        hits = [(fam, kind) for pat, fam, kind in _RULES if re.search(pat, t)]
        fams = {f for f, _ in hits}
        # weapons swapped between fights; a meltybrain with modular teeth is still a meltybrain
        if ("modular" in t and fams != {"meltybrain"}) or {"vertical", "horizontal"} <= fams:
            kinds = [k for k in dict.fromkeys(k for _, k in hits) if k != "spinner"] or ["spinner"]
            return "modular", "modular: " + ", ".join(kinds), "weapon row"
        if hits:
            return (*hits[0], "weapon row")
    for c in categories:
        if c in _CATEGORIES:
            return (*_CATEGORIES[c], "category")
    return "unknown", "unknown", "none"


def parse_page(wikitext: str, categories=()) -> tuple[str | None, tuple]:
    """The Weapon row's text and the weapon-type categories, from a page's source. Categories come from
    the API and from the source (some pages write their category links so they do not render)."""
    m = (re.search(r"^\s*[|!]\s*Weapon\s*(?:\|\||!!)\s*(.+?)\s*$", wikitext, re.M | re.I)        # | Weapon || x
         or re.search(r"^\s*[|!]\s*Weapon\s*\n\s*[|!]\s*(.+?)\s*$", wikitext, re.M | re.I))      # one cell a line
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", m.group(1)).strip() if m else None
    cats = {c.split(":", 1)[-1] for c in categories}
    cats |= set(re.findall(r"\[\[(?:index\.php\?title=)?Category:([^\]|]+)", wikitext))
    return text, tuple(sorted(c.strip() for c in cats if c.strip() in _CATEGORIES))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _missing_other(data: dict, title: str) -> bool:
    """Does this cached answer say "no such page" about another title? Windows file names ignore case, wiki
    titles do not: the answer saved for Bluecheese must not hide the page BlueCheese."""
    q = data.get("query", {})
    pages = q.get("pages", [])
    asked = {p.get("title") for p in pages} | {r["from"] for r in q.get("normalized", [])}
    return any(p.get("missing") for p in pages) and title not in asked


class Wiki:
    """The few wiki API calls the lookup needs, each answer cached on disk."""

    def __init__(self, settings: config.Settings | None = None, min_interval_s: float = 1.0):
        self.s = settings or config.Settings()
        self.dir = self.s.cache_dir / "nhrl_wiki"
        self.min_interval, self._last = min_interval_s, 0.0

    def _get(self, params: dict, refresh: bool = False) -> dict:
        key = re.sub(r"[^A-Za-z0-9._-]+", "_", "_".join(f"{k}-{v}" for k, v in sorted(params.items())))[:180]
        cp = self.dir / f"{key}.json"
        title = params.get("titles")
        if title and cp.exists() and _missing_other(json.loads(cp.read_text(encoding="utf-8")), title):
            cp = self.dir / f"{key}.{zlib.crc32(title.encode()):08x}.json"
        if cp.exists() and not refresh:
            return json.loads(cp.read_text(encoding="utf-8"))
        import requests
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = requests.get(WIKI_API, params=dict(params, format="json", formatversion=2), timeout=30,
                         headers={"User-Agent": "roborcv/0.1 (robot fight analysis)"})
        self._last = time.time()
        r.raise_for_status()
        data = r.json()
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(data), encoding="utf-8")
        return data

    def page(self, title: str, refresh: bool = False) -> dict | None:
        """{title, wikitext, categories} of a page (redirects followed), or None if there is none."""
        d = self._get(dict(action="query", prop="revisions|categories", rvprop="content", rvslots="main",
                           titles=title, redirects=1, cllimit=50), refresh)
        pages = d.get("query", {}).get("pages", [])
        if not pages or pages[0].get("missing") or "revisions" not in pages[0]:
            return None
        p = pages[0]
        return dict(title=p["title"], wikitext=p["revisions"][0]["slots"]["main"]["content"],
                    categories=[c["title"] for c in p.get("categories", [])])

    def find(self, name: str, refresh: bool = False) -> dict | None:
        """The page of a robot by its BrettZone name: the title itself, else a search hit whose title is
        the same name written differently (case, spaces, punctuation). Never a merely similar name."""
        p = self.page(name, refresh)
        if p is not None:
            return p
        hits = self._get(dict(action="query", list="search", srsearch=name, srlimit=10), refresh)
        for h in hits.get("query", {}).get("search", []):
            if _norm(h["title"]) == _norm(name):
                return self.page(h["title"], refresh)
        return None


def lookup(name: str, wiki: Wiki | None = None, refresh: bool = False) -> Archetype:
    """A robot's archetype from the NHRL wiki (unknown when there is no page or the page says nothing)."""
    wiki = wiki or Wiki()
    try:
        p = wiki.find(name, refresh)
    except Exception:  # noqa: BLE001     # no network: the archetype stays unknown
        p = None
    if p is None:
        return Archetype(name)
    text, cats = parse_page(p["wikitext"], p["categories"])
    fam, kind, src = classify(text, cats)
    return Archetype(name, p["title"], text, cats, fam, kind, src)


def as_dict(a: Archetype) -> dict:
    """The archetype as plain values, ready for JSON."""
    return dict(asdict(a), categories=list(a.categories), spinner=a.spinner)
