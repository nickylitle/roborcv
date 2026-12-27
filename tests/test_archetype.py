"""Robot archetypes from NHRL wiki pages (page sources as the wiki writes them; no network)."""
from roborcv.archetype import Archetype, classify, lookup, parse_page

ROW = """{| class="wikitable" style="width: 60%"
|-
| Weight Class || [[12lb Weight Class|12lb]]
|-
| Weapon || Horizontal Midcutter Spinner
|-
| Weapon Drive || (TBA)
|}
[[Category:12lb Bots]]
[[Category:Horizontal Spinners]]"""

ONE_CELL_A_LINE = """{| class="wikitable"
|Weapon
|Overhead Spinner
|-
|Weapon Drive
|(TBA)
|}"""

BROKEN_CATEGORY_LINKS = """| Weapon || (TBA)
|}
[[index.php?title=Category:Drums]]"""


def test_the_weapon_row_is_read_in_both_table_layouts():
    assert parse_page(ROW)[0] == "Horizontal Midcutter Spinner"
    assert parse_page(ONE_CELL_A_LINE)[0] == "Overhead Spinner"           # not the "Weapon Drive" row
    assert parse_page(ROW, ["Category:Horizontal Spinners", "Category:12lb Bots"])[1] == ("Horizontal Spinners",)
    assert parse_page(BROKEN_CATEGORY_LINKS)[1] == ("Drums",)             # links that do not render still count


def test_weapon_text_maps_to_family_and_kind():
    cases = {
        "Horizontal Midcutter Spinner": ("horizontal", "midcutter"),
        "Vertical Spinner/ Eggbeater": ("vertical", "eggbeater"),
        "Drum spinner": ("vertical", "drum"),
        "Hardened S7 Beater Bar": ("vertical", "beater bar"),
        "beeter bar": ("vertical", "beater bar"),
        "12L14 Vertical Drisk": ("vertical", "drisk"),
        "Overhead Spinner": ("horizontal", "overhead spinner"),
        "Hammersaw": ("hammer", "hammersaw"),
        "Pneumatic Flipper": ("flipper", "flipper"),
        "Wedge": ("wedge", "wedge/rammer"),
    }
    for text, want in cases.items():
        assert classify(text)[:2] == want, text
    fam, kind, _ = classify("Modular: Horizontal spinner, Vertical Spinner, ???")
    assert fam == "modular" and "vertical spinner" in kind and "horizontal spinner" in kind


def test_the_row_wins_and_categories_only_fill_a_blank_row():
    assert classify("Overhead Spinner", ["Vertical Spinners"])[2] == "weapon row"
    assert classify("(TBA)", ["Drums"]) == ("vertical", "drum", "category")
    assert classify("(TBA)", []) == ("unknown", "unknown", "none")
    assert classify("Undahcuttah", ["Vertical Spinners"])[:2] == ("horizontal", "undercutter")   # row beats a wrong category
    assert classify("Vertical Disk Spinner")[:2] == ("vertical", "vertical spinner")      # Zenith (II), 2022


class _Wiki:
    """Stands in for the wiki: one page under a differently written title, nothing else."""
    def find(self, name, refresh=False):
        if name.lower().replace(" ", "") == "bluecheese":
            return dict(title="Blue Cheese", wikitext="| Weapon || Beater Bar\n", categories=[])
        return None


def test_lookup_gives_unknown_rather_than_a_guess():
    a = lookup("BlueCheese", _Wiki())
    assert (a.page, a.family, a.kind, a.spinner) == ("Blue Cheese", "vertical", "beater bar", True)
    b = lookup("Nobody", _Wiki())
    assert b == Archetype("Nobody") and not b.spinner and "no wiki page" in b.describe()


def test_a_vertical_disk_or_bar_spinner_and_a_meltybrain_with_modular_teeth_are_not_modular():
    assert classify("Vertical Split Disk Spinner")[:2] == ("vertical", "vertical spinner")
    assert classify("Vertical Beater Bar Spinner")[:2] == ("vertical", "beater bar")
    assert classify("Meltybrain with Modular Tooth Configurations")[:2] == ("meltybrain", "meltybrain")
    assert classify("Disk Spinner")[0] == "horizontal" and classify("Drum or undercutter")[0] == "modular"


def test_a_missing_page_saved_for_another_spelling_does_not_hide_the_page(tmp_path, monkeypatch):
    """Windows file names ignore case, so both titles share one cache file name; here the file is shared by hand."""
    import json
    import requests
    from types import SimpleNamespace
    from roborcv import config
    from roborcv.archetype import Wiki
    pages = {"BlueCheese": dict(title="BlueCheese", revisions=[dict(slots=dict(main=dict(content="x")))])}
    asked = []

    def get(url, params, **k):
        asked.append(params["titles"])
        page = pages.get(params["titles"], dict(title=params["titles"], missing=True))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(query=dict(pages=[page])))
    monkeypatch.setattr(requests, "get", get)
    w = Wiki(config.Settings(data_dir=tmp_path), 0)
    assert w.page("Bluecheese") is None
    f = next(w.dir.glob("*.json"))
    f.with_name(f.name.replace("Bluecheese", "BlueCheese")).write_text(json.dumps(json.loads(f.read_text())))
    for _ in range(2):
        assert w.page("BlueCheese")["title"] == "BlueCheese" and w.page("Bluecheese") is None
    assert asked == ["Bluecheese", "BlueCheese"]                         # each asked for once
