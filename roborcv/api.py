"""BrettZone API v2.2 client with an on-disk JSON cache, plus a normalised fight record.

BrettZone asks clients to identify themselves with an X-API-Key header, to cache archive data,
and not to poll real-time endpoints faster than every 5 s. roborcv only reads archive endpoints,
caches every response, and spaces requests out.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import config
from .media import filename_start_unix


class BrettZone:
    def __init__(self, settings: config.Settings | None = None, min_interval_s: float = 0.25):
        self.s = settings or config.Settings()
        self.min_interval = min_interval_s
        self._last = 0.0
        self._session = None

    def _http(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
            self._session.headers.update({"X-API-Key": self.s.api_key, "User-Agent": "roborcv/0.1"})
        return self._session

    def _cache_path(self, path: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", path.strip("/"))
        return self.s.cache_dir / f"{safe}.json"

    def get(self, path: str, refresh: bool = False) -> Any:
        """JSON at an API path, e.g. "/tournaments", from the cache on disk unless refresh. Waits
        between real requests; raises on an HTTP error."""
        cp = self._cache_path(path)
        if cp.exists() and not refresh:
            return json.loads(cp.read_text(encoding="utf-8"))
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self._http().get(self.s.api_base + path, timeout=30)
        self._last = time.time()
        r.raise_for_status()
        data = r.json()
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps(data), encoding="utf-8")
        return data

    # archive endpoints
    def tournaments(self, refresh=False):
        """Every tournament on BrettZone."""
        return self.get("/tournaments", refresh)

    def tournament_fights(self, t, refresh=False):
        """The fights of tournament t, e.g. "nhrl_oct26_12lb": a dict with a "fights" list."""
        return self.get(f"/tournaments/{t}/fights", refresh)

    def fight(self, t, g, refresh=False):
        """One fight: tournament t, game g (e.g. "W-11")."""
        return self.get(f"/tournaments/{t}/fights/{g}", refresh)

    def video_feeds(self, t, g, refresh=False):
        """The fight's recordings, with the address of each video."""
        return self.get(f"/video-feeds/fight/{t}/{g}", refresh)

    def stats(self, t, g, refresh=False):
        """The match record: win method, judges' decision, times."""
        return self.get(f"/stats/fight/{t}/{g}", refresh)

    def moments(self, t, g, refresh=False):
        """Moments marked by BrettZone (knockouts, launches, fires), or None if there are none."""
        try:
            return self.get(f"/moments/fight/{t}/{g}", refresh)
        except Exception:
            return None

    def transcript(self, t, g, refresh=False):
        """The commentary as timed lines, or None if there is none."""
        try:
            return self.get(f"/transcripts/fight/{t}/{g}", refresh)
        except Exception:
            return None


@dataclass
class Recording:
    camera: str
    role: str                    # fixed / audio_only / ignore
    url_original: str
    url_720: str | None
    url_360: str | None
    file_start_unix: float | None
    local_path: str | None = None


@dataclass
class FightRecord:
    tournament_id: str
    game_id: str
    weight_class: int
    cage: str
    names: list[str]             # [slot0 (red), slot1 (blue)]
    clean: list[str]
    win_method: str
    winner_slot: int | None
    start_unix: float | None
    stop_unix: float | None
    timer_s: float
    fight_start_offset: float | None
    recordings: list[Recording] = field(default_factory=list)
    moments: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    judges: Any = None
    raw: dict = field(default_factory=dict)

    @property
    def fight_id(self) -> str:
        """The name of the fight in the database: "tournament/game"."""
        return f"{self.tournament_id}/{self.game_id}"


def _f(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def build_record(fight: dict, feeds: dict | None = None, stats: dict | None = None,
                 moments: dict | None = None, transcript: dict | None = None) -> FightRecord:
    """One FightRecord from the raw API answers. Robots are ordered by BrettZone slot; anything not given
    or not known stays None or empty."""
    fi = fight.get("fight", fight)
    p = [fi["player1"], fi["player2"]]
    p.sort(key=lambda x: int(x.get("slotIdx", 0)))
    recs = (feeds or {}).get("recordings") or fi.get("recordings") or []
    recordings = []
    for r in recs:
        url = r.get("s3path") or ""
        recordings.append(Recording(r["camera"], config.camera_role(r["camera"]), url, r.get("proxy720"),
                                    r.get("proxy360"), filename_start_unix(url) if url else None))
    win = None
    for k, x in enumerate(p):
        if str(x.get("isWinner", "0")) == "1":
            win = k
    st = (stats or {}).get("fightStats", {}) if stats else {}
    km = (moments or {}).get("keyMoments") if moments else None
    tr = (transcript or {}).get("transcript") if transcript else None
    return FightRecord(
        tournament_id=p[0]["tournamentID"], game_id=p[0]["gameID"],
        weight_class=int(p[0].get("WeightClass") or (fi.get("tournament") or {}).get("WeightClass") or 0),
        cage=next((r.camera.split("-")[1] for r in recordings if r.camera.startswith("Cage-")),
                  str(p[0].get("locationID", "")).replace("cage_", "")),
        names=[x["name"] for x in p], clean=[x.get("cleanName", x["name"]).lower() for x in p],
        win_method=str(p[0].get("winAnnotation") or st.get("winMethod") or ""), winner_slot=win,
        start_unix=_f(p[0].get("startTime")), stop_unix=_f(p[0].get("stopTime")),
        timer_s=_f(p[0].get("duration"), 180.0),
        fight_start_offset=_f((feeds or {}).get("fightStartOffset", fi.get("fightStartOffset"))),
        recordings=recordings,
        moments=(km or {}).get("moments", []) if km else [],
        transcript=(tr or {}).get("lines", []) if tr else [],
        judges=st.get("judgesScorecard"), raw={"stats": st})
