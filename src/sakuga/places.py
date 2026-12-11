"""Offline reverse geocoding for Japan from GeoNames (CC BY 4.0) and optional OSM extracts.

Only public dumps are downloaded; the user's coordinates never leave the machine.
"""

from __future__ import annotations

import io
import json
import math
import shutil
import sqlite3
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import numpy as np
from scipy.spatial import cKDTree

from .config import Config
from .util import log, run, which

PLACES_VERSION = "places-v1"
EARTH_R = 6371008.8

LANDMARK_CODES = {
    "SHRN", "TMPL", "CSTL", "PRK", "GDN", "MUS", "MNMT", "TOWR", "PGDA", "PAL", "HSTS", "BDG", "STNR", "MKT",
    "OBPT", "AMUS", "ZOO", "MT", "VLC", "LK", "WTRF", "ONSN", "SPA", "ISL", "BCH", "RUIN", "SQR", "STDM",
}
CITY_CODES = {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPL"}
HOOD_CODES = {"PPLX", "PPL", "PPLL"}
KIND_LABEL = {
    "SHRN": "shrine", "TMPL": "temple", "CSTL": "castle", "PRK": "park", "GDN": "garden", "MUS": "museum",
    "MNMT": "monument", "TOWR": "tower", "PGDA": "pagoda", "PAL": "palace", "HSTS": "historic site",
    "BDG": "bridge", "STNR": "station", "MKT": "market", "OBPT": "viewpoint", "AMUS": "amusement park",
    "ZOO": "zoo", "MT": "mountain", "VLC": "volcano", "LK": "lake", "WTRF": "waterfall", "ONSN": "hot spring",
    "SPA": "spa", "ISL": "island", "BCH": "beach", "RUIN": "ruins", "SQR": "square", "STDM": "stadium",
    "ATTR": "attraction", "VIEW": "viewpoint", "WRSHP": "place of worship", "OSMPARK": "park",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
  id TEXT PRIMARY KEY, source TEXT, name TEXT, en TEXT, ja TEXT, lat REAL, lon REAL,
  fclass TEXT, fcode TEXT, admin1 TEXT, population INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Place:
    landmark: str | None = None
    landmark_ja: str | None = None
    landmark_kind: str | None = None
    landmark_m: float | None = None
    neighborhood: str | None = None
    city: str | None = None
    prefecture: str | None = None
    country: str | None = None
    country_code: str | None = None

    def short_label(self) -> str | None:
        if self.landmark and self.city:
            return f"{self.landmark}, {self.city}"
        return self.landmark or (f"{self.neighborhood}, {self.city}" if self.neighborhood and self.city else None) \
            or self.city

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------
# Download + build
# --------------------------------------------------------------------------------------------
def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def download(cfg: Config, force: bool = False) -> list[Path]:
    d = cfg.places_dir
    out = []
    for url, name in ((cfg.places.geonames_country_url, "geonames_country.zip"),
                      (cfg.places.geonames_altnames_url, "geonames_altnames.zip")):
        p = d / name
        if force or not p.exists():
            try:
                _download(url, p)
            except httpx.HTTPError as e:
                if "altnames" in name:
                    log.warning("alternate names download failed (%s); English names will be limited", e)
                    continue
                raise
        out.append(p)
    return out


def _zip_member(zpath: Path, suffix: str = ".txt") -> Iterator[str]:
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith(suffix) and not n.startswith("readme"))
        with z.open(member) as f:
            yield from io.TextIOWrapper(f, encoding="utf-8")


def parse_geonames(lines: Iterable[str]) -> Iterator[dict]:
    for line in lines:
        c = line.rstrip("\n").split("\t")
        if len(c) < 19:
            continue
        fclass, fcode = c[6], c[7]
        keep = fcode in LANDMARK_CODES or fclass == "P" or fcode in ("ADM1", "ADM2")
        if not keep:
            continue
        yield {
            "id": f"gn:{c[0]}", "source": "geonames", "name": c[1] or c[2], "en": None, "ja": None,
            "lat": float(c[4]), "lon": float(c[5]), "fclass": fclass, "fcode": fcode, "admin1": c[10],
            "population": int(c[14] or 0),
        }


def parse_altnames(lines: Iterable[str], ids: set[str]) -> dict[str, dict[str, str]]:
    """geonameid -> {'en': ..., 'ja': ...} preferring preferred/short, non-historic names."""
    best: dict[str, dict[str, tuple[int, str]]] = {}
    for line in lines:
        c = line.rstrip("\n").split("\t")
        if len(c) < 8:
            continue
        gid, lang, name = f"gn:{c[1]}", c[2], c[3]
        if gid not in ids or lang not in ("en", "ja"):
            continue
        preferred, short, colloquial, historic = (c[i] == "1" for i in (4, 5, 6, 7))
        if colloquial or historic:
            continue
        rank = (2 if preferred else 0) + (1 if short else 0)
        cur = best.setdefault(gid, {}).get(lang)
        if cur is None or rank > cur[0]:
            best[gid][lang] = (rank, name)
    return {gid: {lang: v[1] for lang, v in d.items()} for gid, d in best.items()}


def db_path(cfg: Config) -> Path:
    return cfg.places_dir / "places.sqlite"


def build(cfg: Config) -> int:
    country = cfg.places_dir / "geonames_country.zip"
    if not country.exists():
        raise FileNotFoundError("GeoNames dump missing; run `sakuga places download` first")
    rows = list(parse_geonames(_zip_member(country)))
    alt = cfg.places_dir / "geonames_altnames.zip"
    if alt.exists():
        names = parse_altnames(_zip_member(alt), {r["id"] for r in rows})
        for r in rows:
            n = names.get(r["id"], {})
            r["en"], r["ja"] = n.get("en"), n.get("ja")
    return _write_features(cfg, rows, replace_source="geonames")


def _write_features(cfg: Config, rows: list[dict], replace_source: str) -> int:
    p = db_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.executescript(SCHEMA)
    con.execute("DELETE FROM features WHERE source=?", (replace_source,))
    con.executemany(
        "INSERT OR REPLACE INTO features VALUES (:id,:source,:name,:en,:ja,:lat,:lon,:fclass,:fcode,:admin1,:population)",
        rows)
    con.execute("INSERT OR REPLACE INTO meta VALUES ('version', ?)", (PLACES_VERSION,))
    con.commit()
    con.close()
    _INDEX_CACHE.clear()
    log.info("places index: %d %s features", len(rows), replace_source)
    return len(rows)


# --------------------------------------------------------------------------------------------
# Optional OSM (Geofabrik extract filtered with osmium)
# --------------------------------------------------------------------------------------------
OSM_FILTERS = [
    "nwr/tourism=attraction,viewpoint,museum", "nwr/historic=castle,monument,memorial,ruins,archaeological_site",
    "nwr/amenity=place_of_worship", "nwr/leisure=park,garden", "nwr/man_made=tower",
]


def osm_category(tags: dict) -> str | None:
    rel = tags.get("religion")
    if tags.get("amenity") == "place_of_worship":
        return "SHRN" if rel == "shinto" else ("TMPL" if rel == "buddhist" else "WRSHP")
    if tags.get("historic") == "castle":
        return "CSTL"
    if tags.get("historic"):
        return "HSTS"
    if tags.get("tourism") == "viewpoint":
        return "VIEW"
    if tags.get("tourism") == "museum":
        return "MUS"
    if tags.get("tourism") == "attraction":
        return "ATTR"
    if tags.get("leisure") == "garden":
        return "GDN"
    if tags.get("leisure") == "park":
        return "OSMPARK"
    if tags.get("man_made") == "tower":
        return "TOWR"
    return None


def _centroid(geom: dict) -> tuple[float, float] | None:
    t, coords = geom.get("type"), geom.get("coordinates")
    if not coords:
        return None
    if t == "Point":
        return coords[1], coords[0]
    if t == "Polygon":
        pts = coords[0]
    elif t == "MultiPolygon":
        pts = max((poly[0] for poly in coords), key=len)
    elif t == "LineString":
        pts = coords
    else:
        return None
    arr = np.array(pts, dtype=float)
    return float(arr[:, 1].mean()), float(arr[:, 0].mean())


def parse_geojsonseq(lines: Iterable[str]) -> Iterator[dict]:
    for i, line in enumerate(lines):
        line = line.strip().lstrip("\x1e")
        if not line:
            continue
        try:
            feat = json.loads(line)
        except json.JSONDecodeError:
            continue
        tags = feat.get("properties") or {}
        name = tags.get("name")
        if not name:
            continue
        code = osm_category(tags)
        c = _centroid(feat.get("geometry") or {})
        if not code or c is None:
            continue
        yield {"id": f"osm:{feat.get('id', i)}", "source": "osm", "name": name, "en": tags.get("name:en"),
               "ja": tags.get("name:ja") or name, "lat": c[0], "lon": c[1], "fclass": "S", "fcode": code,
               "admin1": "", "population": 0}


def import_osm(cfg: Config, pbf: Path) -> int:
    if not which("osmium"):
        raise RuntimeError("osmium not found: `sudo dnf install osmium-tool`")
    work = cfg.places_dir / "osm"
    work.mkdir(parents=True, exist_ok=True)
    filtered, seq = work / "filtered.osm.pbf", work / "features.geojsonseq"
    run(["osmium", "tags-filter", "--overwrite", "-o", filtered, pbf, *OSM_FILTERS])
    run(["osmium", "export", "--overwrite", "-f", "geojsonseq", "-o", seq, filtered])
    with open(seq, encoding="utf-8") as f:
        rows = list(parse_geojsonseq(f))
    shutil.rmtree(work, ignore_errors=True)
    return _write_features(cfg, rows, replace_source="osm")


# --------------------------------------------------------------------------------------------
# Lookup
# --------------------------------------------------------------------------------------------
def _xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)


def _chord(m: float) -> float:
    return 2 * math.sin(m / (2 * EARTH_R))


def _arc_m(chord: float) -> float:
    return 2 * EARTH_R * math.asin(min(1.0, chord / 2))


class _Layer:
    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.tree = cKDTree(_xyz(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))) \
            if rows else None

    def near(self, lat: float, lon: float, radius_m: float) -> list[tuple[float, dict]]:
        if self.tree is None:
            return []
        p = _xyz(np.array(lat), np.array(lon))
        idx = self.tree.query_ball_point(p, _chord(radius_m))
        out = []
        for i in idx:
            d = float(np.linalg.norm(self.tree.data[i] - p))
            out.append((_arc_m(d), self.rows[i]))
        return sorted(out, key=lambda x: x[0])


def display_name(r: dict) -> str:
    return r.get("en") or r.get("name")


_INDEX_CACHE: dict[tuple[str, int], PlaceIndex] = {}


class PlaceIndex:
    def __init__(self, cfg: Config, rows: list[dict]):
        self.cfg = cfg
        pc = cfg.places
        self.radius = pc.landmark_radius_m
        self.landmarks = _Layer([r for r in rows if r["fcode"] in self.radius])
        self.hoods = _Layer([r for r in rows if r["fcode"] in HOOD_CODES and r["population"] < pc.city_min_population])
        self.cities = _Layer([r for r in rows if r["fcode"] in CITY_CODES and
                              (r["fcode"] != "PPL" or r["population"] >= pc.city_min_population)])
        self.places = _Layer([r for r in rows if r["fclass"] == "P"])
        self.admin1 = {r["admin1"]: _strip_admin(display_name(r)) for r in rows if r["fcode"] == "ADM1"}

    @classmethod
    def open(cls, cfg: Config) -> PlaceIndex:
        p = db_path(cfg)
        if not p.exists():
            raise FileNotFoundError(f"places index missing ({p}); run `sakuga places download && sakuga places build`")
        key = (str(p), p.stat().st_mtime_ns)
        if key not in _INDEX_CACHE:
            con = sqlite3.connect(p)
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute("SELECT * FROM features")]
            con.close()
            _INDEX_CACHE.clear()
            _INDEX_CACHE[key] = cls(cfg, rows)
        return _INDEX_CACHE[key]

    def lookup(self, lat: float, lon: float) -> Place:
        pc = self.cfg.places
        pl = Place(country=pc.country_name, country_code=pc.country_code)
        max_r = max(self.radius.values()) if self.radius else 0
        best = None
        for dist, r in self.landmarks.near(lat, lon, max_r):
            score = dist / self.radius.get(r["fcode"], 300) * (0.85 if r.get("en") else 1.0)
            if score <= 1 and (best is None or score < best[0]):
                best = (score, dist, r)
        if best:
            _, dist, r = best
            pl.landmark, pl.landmark_ja = display_name(r), r.get("ja")
            pl.landmark_kind, pl.landmark_m = KIND_LABEL.get(r["fcode"], r["fcode"].lower()), round(dist)
        hood = self.hoods.near(lat, lon, pc.neighborhood_radius_m)
        if hood:
            pl.neighborhood = display_name(hood[0][1])
        cities = self.cities.near(lat, lon, pc.city_radius_m)
        if cities:
            def cscore(x):
                d, r = x
                return d / 1000 / (1 + 0.35 * math.log10(max(r["population"], 10)))

            pl.city = _strip_admin(display_name(min(cities, key=cscore)[1]))
        anyp = self.places.near(lat, lon, 50000)
        if anyp:
            pl.prefecture = self.admin1.get(anyp[0][1]["admin1"])
            if pl.city is None:
                pl.city = _strip_admin(display_name(anyp[0][1]))
        if pl.neighborhood and pl.neighborhood == pl.city:
            pl.neighborhood = None
        return pl


def _strip_admin(name: str | None) -> str | None:
    if not name:
        return name
    for suf in (" Prefecture", " Metropolis", "-ken", "-fu", "-to", " Shi", "-shi", " City"):
        if name.endswith(suf) and len(name) > len(suf) + 2:
            return name[: -len(suf)]
    return name


def assign_places(cfg: Config, cat) -> int:
    """Reverse geocode every geotagged asset into the catalog ``places`` table."""
    idx = PlaceIndex.open(cfg)
    rows = cat.query("SELECT a.hash, a.lat, a.lon FROM assets a LEFT JOIN places p ON p.hash=a.hash "
                     "WHERE a.lat IS NOT NULL")
    updates = []
    for r in rows:
        pl = idx.lookup(r["lat"], r["lon"])
        updates.append((r["hash"], PLACES_VERSION, pl.landmark, pl.landmark_kind, pl.landmark_m, pl.neighborhood,
                        pl.city, pl.prefecture, pl.country, pl.country_code, json.dumps(pl.to_dict(), ensure_ascii=False)))
    cat.executemany("INSERT OR REPLACE INTO places VALUES (?,?,?,?,?,?,?,?,?,?,?)", updates)
    return len(updates)
