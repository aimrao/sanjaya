"""Offline reverse geocoding for any country from GeoNames (CC BY 4.0) + optional OSM extracts.

Countries are detected offline from GPS (time-zone polygons -> ISO code via tzdata's zone.tab).
Only public per-country dumps are downloaded (URLs contain country codes, never coordinates),
cached in a data dir shared by all collections.
"""

from __future__ import annotations

import importlib.resources
import io
import json
import math
import shutil
import sqlite3
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np
from scipy.spatial import cKDTree

from .config import Config
from .util import log, run, which

PLACES_VERSION = "places-v2"
EARTH_R = 6371008.8

CITY_CODES = {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPL", "PPLG"}
HOOD_CODES = {"PPLX", "PPL", "PPLL"}
KIND_LABEL = {
    "SHRN": "shrine", "TMPL": "temple", "CH": "church", "MSQE": "mosque", "SYG": "synagogue",
    "MNST": "monastery", "CTRR": "religious site", "CSTL": "castle", "PAL": "palace", "MUS": "museum",
    "MNMT": "monument", "TOWR": "tower", "PGDA": "pagoda", "HSTS": "historic site", "RUIN": "ruins",
    "ANS": "ancient site", "PRK": "park", "GDN": "garden", "ZOO": "zoo", "AMUS": "amusement park",
    "STDM": "stadium", "OPRA": "opera house", "THTR": "theatre", "SQR": "square", "BDG": "bridge",
    "STNR": "station", "MKT": "market", "MALL": "mall", "OBPT": "viewpoint", "LTHSE": "lighthouse",
    "PIER": "pier", "BCH": "beach", "ISL": "island", "MT": "mountain", "VLC": "volcano", "PK": "peak",
    "LK": "lake", "WTRF": "waterfall", "ONSN": "hot spring", "SPA": "spa", "CAVE": "cave",
    "GLCR": "glacier", "CNYN": "canyon", "RSRT": "resort",
    "ATTR": "attraction", "VIEW": "viewpoint", "WRSHP": "place of worship", "OSMPARK": "park",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS features (
  id TEXT PRIMARY KEY, source TEXT, country TEXT, name TEXT, en TEXT, local TEXT, lat REAL, lon REAL,
  fclass TEXT, fcode TEXT, admin1 TEXT, population INTEGER
);
CREATE INDEX IF NOT EXISTS features_country ON features(country, source);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Place:
    landmark: str | None = None
    landmark_local: str | None = None
    landmark_kind: str | None = None
    landmark_m: float | None = None
    neighborhood: str | None = None
    city: str | None = None
    prefecture: str | None = None  # first-level admin region (state / prefecture / province)
    country: str | None = None
    country_code: str | None = None

    def short_label(self) -> str | None:
        if self.landmark and self.city:
            return f"{self.landmark}, {self.city}"
        if self.neighborhood and self.city:
            return f"{self.neighborhood}, {self.city}"
        return self.landmark or self.city

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------------
# Offline country detection
# --------------------------------------------------------------------------------------------
def _tzdata_file(name: str) -> str | None:
    try:
        return importlib.resources.files("tzdata").joinpath(f"zoneinfo/{name}").read_text(encoding="utf-8")
    except (ModuleNotFoundError, FileNotFoundError, OSError):
        pass
    p = Path("/usr/share/zoneinfo") / name
    return p.read_text(encoding="utf-8") if p.exists() else None


@lru_cache(maxsize=1)
def zone_countries() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (_tzdata_file("zone.tab") or "").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cols = line.split("\t")
        if len(cols) >= 3:
            out[cols[2]] = cols[0]
    return out


@lru_cache(maxsize=1)
def iso_country_names() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (_tzdata_file("iso3166.tab") or "").splitlines():
        if line.startswith("#") or "\t" not in line:
            continue
        cc, name = line.split("\t", 1)
        out[cc.strip()] = name.strip()
    return out


def country_for_point(lat: float, lon: float) -> str | None:
    from .ingest import tz_for

    zone = tz_for(round(lat, 3), round(lon, 3))
    return zone_countries().get(zone) if zone else None


def detect_countries(cfg: Config, cat) -> dict[str, int]:
    """ISO country code -> number of geotagged assets (offline)."""
    if cfg.places.countries:
        return {c.upper(): 0 for c in cfg.places.countries}
    counts: Counter = Counter()
    for r in cat.query("SELECT lat, lon FROM assets WHERE lat IS NOT NULL AND gps_source='exif'"):
        cc = country_for_point(r["lat"], r["lon"])
        if cc:
            counts[cc] += 1
    return {cc: n for cc, n in counts.most_common() if n >= cfg.places.min_assets_per_country}


# --------------------------------------------------------------------------------------------
# Download (public dumps only)
# --------------------------------------------------------------------------------------------
def gn_dir(cfg: Config) -> Path:
    return cfg.places_dir / "geonames"


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with httpx.stream("GET", url, follow_redirects=True, timeout=180,
                      headers={"User-Agent": "sanjaya (offline media organizer)"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def download(cfg: Config, countries: Iterable[str], force: bool = False) -> list[Path]:
    d, base = gn_dir(cfg), cfg.places.base_url.rstrip("/")
    wanted = [("countryInfo.txt", d / "countryInfo.txt", False)]
    for cc in countries:
        cc = cc.upper()
        wanted.append((f"{cc}.zip", d / f"{cc}.zip", False))
        wanted.append((f"alternatenames/{cc}.zip", d / "alternatenames" / f"{cc}.zip", True))
    if cfg.places.cities500:
        wanted.append(("cities500.zip", d / "cities500.zip", True))
    out = []
    for rel, dest, optional in wanted:
        if dest.exists() and not force:
            out.append(dest)
            continue
        try:
            out.append(_download(f"{base}/{rel}", dest))
        except httpx.HTTPError as e:
            if optional:
                log.warning("optional download %s failed: %s", rel, e)
                continue
            raise
    return out


def country_info(cfg: Config) -> dict[str, dict]:
    """ISO -> {name, languages}; from GeoNames countryInfo.txt if present, else tzdata names."""
    p = gn_dir(cfg) / "countryInfo.txt"
    out: dict[str, dict] = {cc: {"name": n, "languages": []} for cc, n in iso_country_names().items()}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                continue
            c = line.split("\t")
            if len(c) > 15:
                langs = [x.split("-")[0] for x in c[15].split(",") if x]
                out[c[0]] = {"name": c[4], "languages": langs}
    return out


def local_language(cfg: Config, cc: str) -> str | None:
    langs = country_info(cfg).get(cc, {}).get("languages", [])
    for lang in langs:
        if lang != "en":
            return lang
    return langs[0] if langs else None


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------
def _zip_lines(zpath: Path) -> Iterator[str]:
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith(".txt") and not n.lower().startswith("readme"))
        with z.open(member) as f:
            yield from io.TextIOWrapper(f, encoding="utf-8")


def parse_geonames(lines: Iterable[str], landmark_codes: set[str], source: str = "geonames",
                   populated_only: bool = False) -> Iterator[dict]:
    for line in lines:
        c = line.rstrip("\n").split("\t")
        if len(c) < 19:
            continue
        fclass, fcode = c[6], c[7]
        if populated_only:
            keep = fclass == "P"
        else:
            keep = fcode in landmark_codes or fclass == "P" or fcode in ("ADM1", "ADM2")
        if not keep:
            continue
        yield {
            "id": f"gn:{c[0]}", "source": source, "country": c[8], "name": c[1] or c[2], "en": None,
            "local": None, "lat": float(c[4]), "lon": float(c[5]), "fclass": fclass, "fcode": fcode,
            "admin1": c[10], "population": int(c[14] or 0),
        }


def parse_altnames(lines: Iterable[str], ids: set[str], langs: set[str]) -> dict[str, dict[str, str]]:
    """geonameid -> {lang: name}, preferring preferred/short, non-colloquial, non-historic names."""
    best: dict[str, dict[str, tuple[int, str]]] = {}
    for line in lines:
        c = line.rstrip("\n").split("\t")
        if len(c) < 8:
            continue
        gid, lang, name = f"gn:{c[1]}", c[2], c[3]
        if gid not in ids or lang not in langs:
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


def _connect(cfg: Config) -> sqlite3.Connection:
    p = db_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.executescript(SCHEMA)
    return con


def built_sources(cfg: Config) -> dict[str, str]:
    if not db_path(cfg).exists():
        return {}
    con = _connect(cfg)
    rows = dict(con.execute("SELECT key, value FROM meta").fetchall())
    con.close()
    return rows


def build(cfg: Config, countries: Iterable[str] | None = None) -> int:
    """(Re)build the index for downloaded countries (only those whose dump changed)."""
    d = gn_dir(cfg)
    ccs = [c.upper() for c in countries] if countries else sorted(p.stem for p in d.glob("??.zip"))
    if not ccs:
        raise FileNotFoundError("no GeoNames country dumps; run `sanjaya places download`")
    codes = set(cfg.places.landmark_radius_m)
    built = built_sources(cfg)
    total = 0
    for cc in ccs:
        z = d / f"{cc}.zip"
        if not z.exists():
            log.warning("GeoNames dump for %s missing (%s)", cc, z)
            continue
        alt = d / "alternatenames" / f"{cc}.zip"
        stamp = f"{PLACES_VERSION}:{z.stat().st_mtime_ns}:{alt.stat().st_mtime_ns if alt.exists() else 0}"
        if built.get(f"gn:{cc}") == stamp:
            continue
        rows = list(parse_geonames(_zip_lines(z), codes))
        local = local_language(cfg, cc)
        if alt.exists():
            names = parse_altnames(_zip_lines(alt), {r["id"] for r in rows}, {"en", local} - {None})
            for r in rows:
                n = names.get(r["id"], {})
                r["en"] = n.get("en")
                r["local"] = n.get(local) if local and local != "en" else None
        total += _write(cfg, rows, "DELETE FROM features WHERE source='geonames' AND country=?", (cc,),
                        f"gn:{cc}", stamp)
    c500 = d / "cities500.zip"
    if cfg.places.cities500 and c500.exists():
        stamp = f"{PLACES_VERSION}:{c500.stat().st_mtime_ns}"
        if built.get("cities500") != stamp:
            rows = list(parse_geonames(_zip_lines(c500), codes, source="cities500", populated_only=True))
            total += _write(cfg, rows, "DELETE FROM features WHERE source='cities500'", (), "cities500", stamp)
    return total


def _write(cfg: Config, rows: list[dict], delete_sql: str, params: tuple, key: str, stamp: str) -> int:
    con = _connect(cfg)
    con.execute(delete_sql, params)
    con.executemany(
        "INSERT OR REPLACE INTO features VALUES (:id,:source,:country,:name,:en,:local,:lat,:lon,:fclass,:fcode,"
        ":admin1,:population)", rows)
    con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, stamp))
    con.commit()
    con.close()
    _INDEX_CACHE.clear()
    log.info("places index: %d features from %s", len(rows), key)
    return len(rows)


# --------------------------------------------------------------------------------------------
# Optional OSM (Geofabrik extract filtered with osmium)
# --------------------------------------------------------------------------------------------
OSM_FILTERS = [
    "nwr/tourism=attraction,viewpoint,museum,theme_park,zoo",
    "nwr/historic=castle,monument,memorial,ruins,archaeological_site",
    "nwr/amenity=place_of_worship,theatre", "nwr/leisure=park,garden,stadium", "nwr/man_made=tower,lighthouse",
    "nwr/natural=peak,volcano,beach,waterfall",
]


def osm_category(tags: dict) -> str | None:
    rel = tags.get("religion")
    if tags.get("amenity") == "place_of_worship":
        return {"shinto": "SHRN", "buddhist": "TMPL", "christian": "CH", "muslim": "MSQE", "jewish": "SYG",
                "hindu": "TMPL", "sikh": "TMPL"}.get(rel, "WRSHP")
    if tags.get("historic") == "castle":
        return "CSTL"
    if tags.get("historic"):
        return "HSTS"
    t = tags.get("tourism")
    if t in ("viewpoint", "museum", "zoo", "theme_park", "attraction"):
        return {"viewpoint": "VIEW", "museum": "MUS", "zoo": "ZOO", "theme_park": "AMUS"}.get(t, "ATTR")
    if tags.get("amenity") == "theatre":
        return "THTR"
    leisure = tags.get("leisure")
    if leisure in ("garden", "park", "stadium"):
        return {"garden": "GDN", "park": "OSMPARK", "stadium": "STDM"}[leisure]
    mm = tags.get("man_made")
    if mm in ("tower", "lighthouse"):
        return "TOWR" if mm == "tower" else "LTHSE"
    nat = tags.get("natural")
    if nat in ("peak", "volcano", "beach", "waterfall"):
        return {"peak": "PK", "volcano": "VLC", "beach": "BCH", "waterfall": "WTRF"}[nat]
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


def parse_geojsonseq(lines: Iterable[str], country: str = "") -> Iterator[dict]:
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
        yield {"id": f"osm:{feat.get('id', i)}", "source": "osm", "country": country, "name": name,
               "en": tags.get("name:en"), "local": name, "lat": c[0], "lon": c[1], "fclass": "S", "fcode": code,
               "admin1": "", "population": 0}


def import_osm(cfg: Config, pbf: Path) -> int:
    if not which("osmium"):
        raise RuntimeError("osmium not found (Fedora: `sudo dnf install osmium-tool`)")
    work = cfg.places_dir / "osm-tmp"
    work.mkdir(parents=True, exist_ok=True)
    filtered, seq = work / "filtered.osm.pbf", work / "features.geojsonseq"
    run(["osmium", "tags-filter", "--overwrite", "-o", filtered, pbf, *OSM_FILTERS])
    run(["osmium", "export", "--overwrite", "-f", "geojsonseq", "-o", seq, filtered])
    with open(seq, encoding="utf-8") as f:
        rows = list(parse_geojsonseq(f))
    shutil.rmtree(work, ignore_errors=True)
    key = f"osm:{Path(pbf).resolve()}"
    for r in rows:
        r["id"] = f"{r['id']}@{Path(pbf).stem}"
        r["source"] = key
    return _write(cfg, rows, "DELETE FROM features WHERE source=?", (key,), key,
                  f"{PLACES_VERSION}:{Path(pbf).stat().st_mtime_ns}")


def ensure_places(cfg: Config, cat, download_missing: bool | None = None) -> list[str]:
    """Detect countries, fetch missing public dumps (if allowed), build the index. Returns countries."""
    countries = list(detect_countries(cfg, cat))
    if not countries:
        log.info("no geotagged media: skipping places")
        return []
    d = gn_dir(cfg)
    missing = [cc for cc in countries if not (d / f"{cc}.zip").exists()]
    allow = cfg.places.auto_download if download_missing is None else download_missing
    if missing and allow:
        log.info("fetching GeoNames dumps for %s (only country codes are sent)", ", ".join(missing))
        download(cfg, missing)
    elif missing:
        log.warning("no GeoNames data for %s; run `sanjaya places download`", ", ".join(missing))
    if allow and cfg.places.cities500 and not (d / "cities500.zip").exists():
        download(cfg, [])
    present = [cc for cc in countries if (d / f"{cc}.zip").exists()]
    if present:
        build(cfg, present)
    built = built_sources(cfg)
    for pbf in cfg.places.osm_pbfs:
        if pbf.exists() and built.get(f"osm:{pbf.resolve()}") != f"{PLACES_VERSION}:{pbf.stat().st_mtime_ns}":
            import_osm(cfg, pbf)
    return countries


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
        out = []
        for i in self.tree.query_ball_point(p, _chord(radius_m)):
            out.append((_arc_m(float(np.linalg.norm(self.tree.data[i] - p))), self.rows[i]))
        return sorted(out, key=lambda x: x[0])


def display_name(r: dict) -> str:
    return r.get("en") or r.get("name")


_INDEX_CACHE: dict[tuple[str, int], PlaceIndex] = {}


class PlaceIndex:
    def __init__(self, cfg: Config, rows: list[dict]):
        self.cfg = cfg
        pc = cfg.places
        self.radius = pc.landmark_radius_m
        self.landmarks = _Layer([r for r in rows if r["fcode"] in self.radius and r["fclass"] != "P"])
        self.hoods = _Layer([r for r in rows if r["fcode"] in HOOD_CODES and r["population"] < pc.city_min_population])
        self.cities = _Layer([r for r in rows if r["fcode"] in CITY_CODES and
                              (r["fcode"] in ("PPLC", "PPLA") or r["population"] >= pc.city_min_population)])
        self.places = _Layer([r for r in rows if r["fclass"] == "P"])
        self.admin1 = {(r["country"], r["admin1"]): _strip_admin(display_name(r)) for r in rows if r["fcode"] == "ADM1"}
        self.countries = country_info(cfg)

    @classmethod
    def open(cls, cfg: Config) -> PlaceIndex:
        p = db_path(cfg)
        if not p.exists():
            raise FileNotFoundError(f"places index missing ({p}); run `sanjaya places download` / `places build`")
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
        pl = Place()
        max_r = max(self.radius.values()) if self.radius else 0
        best = None
        for dist, r in self.landmarks.near(lat, lon, max_r):
            score = dist / self.radius.get(r["fcode"], 300) * (0.85 if r.get("en") else 1.0)
            if score <= 1 and (best is None or score < best[0]):
                best = (score, dist, r)
        if best:
            _, dist, r = best
            pl.landmark, pl.landmark_local = display_name(r), r.get("local")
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
        anyp = self.places.near(lat, lon, 60000)
        ref = anyp[0][1] if anyp else (best[2] if best else None)
        if ref is not None:
            pl.country_code = ref["country"] or None
            pl.prefecture = self.admin1.get((ref["country"], ref["admin1"]))
            if pl.city is None and anyp:
                pl.city = _strip_admin(display_name(anyp[0][1]))
        if pl.country_code is None:
            pl.country_code = country_for_point(lat, lon)
        if pl.country_code:
            pl.country = self.countries.get(pl.country_code, {}).get("name") or pl.country_code
        if pl.neighborhood and pl.neighborhood == pl.city:
            pl.neighborhood = None
        return pl


_ADMIN_SUFFIXES = (" Prefecture", " Province", " Region", " Governorate", " Metropolis", " Metropolitan City",
                   "-ken", "-fu", "-to", " Shi", "-shi", " City", " State")


def _strip_admin(name: str | None) -> str | None:
    if not name:
        return name
    for suf in _ADMIN_SUFFIXES:
        if name.endswith(suf) and len(name) > len(suf) + 2:
            return name[: -len(suf)]
    return name


def assign_places(cfg: Config, cat) -> int:
    """Reverse geocode every geotagged asset into the catalog ``places`` table."""
    idx = PlaceIndex.open(cfg)
    rows = cat.query("SELECT hash, lat, lon FROM assets WHERE lat IS NOT NULL")
    updates = []
    for r in rows:
        pl = idx.lookup(r["lat"], r["lon"])
        updates.append((r["hash"], PLACES_VERSION, pl.landmark, pl.landmark_kind, pl.landmark_m, pl.neighborhood,
                        pl.city, pl.prefecture, pl.country, pl.country_code, json.dumps(pl.to_dict(), ensure_ascii=False)))
    cat.execute("DELETE FROM places")
    cat.executemany("INSERT OR REPLACE INTO places VALUES (?,?,?,?,?,?,?,?,?,?,?)", updates)
    return len(updates)
