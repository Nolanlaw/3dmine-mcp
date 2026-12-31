"""Offline, read-only discovery across the four Chinese 3DMine profiles."""

from collections import Counter, defaultdict, OrderedDict
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
from weakref import finalize
from xml.etree import ElementTree

from ._catalog.pool import ReaderPool, open_reader
from ._infra.files import is_link

COMMAND = re.compile(r"(?:AppServer\w*|AppModule\w*)::[A-Za-z0-9_]+", re.ASCII)
COMMENT = re.compile(r"<!--(.*?)-->", re.S)
HAN = re.compile(r"[\u3400-\u9fff]+")
TOKEN = re.compile(r"[a-zA-Z0-9]+|[\u3400-\u9fff]")
CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
PROFILES = ("00_标准界面", "01_煤炭界面", "02_地勘界面", "03_通风界面")
EXPECTED = {"command": 753, "xml_comment": 27, "namespace": 35,
            "alias": 37, "alias_names": 34, "help": 231}
SEARCH_KEYWORDS = {
    ("pyd_class", "OrdinaryKriging"): "普通克里金 ordinary kriging",
    ("pyd_class", "SimpleKriging"): "简单克里金 simple kriging",
    ("pyd_class", "IndicatorKriging"): "指示克里金 indicator kriging",
    ("pyd_class", "InverseDist"): "反距离加权 距离反比 inverse distance weighting IDW",
}


def terms(text: str, *, index=False) -> list[str]:
    """Index CJK bigrams plus single characters for one-character searches."""
    result = []
    for part in re.split(r"([\u3400-\u9fff]+)", CAMEL_BOUNDARY.sub(" ", text)):
        if HAN.fullmatch(part):
            if index or len(part) == 1:
                result.extend(part)
            result.extend(a + b for a, b in zip(part, part[1:]))
        else:
            result.extend(t.lower() for t in TOKEN.findall(part))
    return result


class HelpPage(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = None
        self.in_title = False
        self.title = []
        self.body = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden = tag
        elif tag == "title":
            self.in_title = True
        for attr, value in attrs:
            if not self.hidden and attr == "alt" and value:
                self.body.append(value)

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        elif tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if not self.hidden and data.strip():
            (self.title if self.in_title else self.body).append(" ".join(data.split()))


def decode_help(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            continue
    return raw.decode("gb18030", errors="replace")


def xml_annotations(element, names=()):
    attributes = element.attrib
    label = attributes.get("name") or attributes.get("Name") or attributes.get("Desc")
    if label and not COMMAND.fullmatch(label):
        names = (*names, label)
    tips = [value for child in element if child.tag.lower() in {"help", "tooltip"}
            for key, value in child.attrib.items() if key.lower() in {"tip", "text", "longtip"}]
    for value in attributes.values():
        if COMMAND.fullmatch(value):
            yield value, " ".join((*names, *tips))
    for child in element:
        yield from xml_annotations(child, names)


def cui_rows(install: Path):
    live, comments, annotations, aliases = (defaultdict(set) for _ in range(4))
    cui = install / "common/cui/3dmine_profile_chinese"
    for profile in PROFILES:
        for path in sorted((cui / profile).glob("*.xml")):
            source = path.relative_to(install).as_posix()
            source_text = path.read_text(encoding="utf-8-sig")
            xml = COMMENT.sub("", source_text)
            for cmd in COMMAND.findall(xml):
                live[cmd].add(source)
            for comment in COMMENT.findall(source_text):
                for cmd in COMMAND.findall(comment):
                    comments[cmd].add(source)
            # Vendor XML roots start with a digit, which XML 1.0 prohibits.
            root = ElementTree.fromstring(re.sub(r"<(/?)3dmine_", r"<\1dmine_", xml))
            for cmd, annotation in xml_annotations(root):
                if annotation:
                    annotations[cmd].add(annotation)
            if path.name == "alias_default.xml":
                for binding in root.findall("alias_item"):
                    name, cmd = binding.find("Alias"), binding.find("MenuFunc")
                    if name is not None and cmd is not None:
                        aliases[name.attrib["name"], cmd.attrib["name"]].add(profile)
    for cmd in sorted(live.keys() | comments.keys()):
        active = cmd in live
        yield (cmd, "command" if active else "xml_comment", cmd,
               "\n".join(sorted(annotations[cmd])), "\n".join(sorted((live if active else comments)[cmd])))
    for (name, cmd), profiles in sorted(aliases.items()):
        yield (f"{name}:{cmd}", "alias", name,
               f"{cmd}\n" + "\n".join(sorted(annotations[cmd])), "\n".join(sorted(profiles)))


def catalog_rows(install: Path, help_root: Path):
    yield from cui_rows(install)
    binary = install / "bin/nt_x64/mine.pyd"
    data = binary.read_bytes()
    # Boost.Python holder types corroborated by NUL-delimited exposed names.
    for candidate in sorted(set(re.findall(rb"holder@V([A-Za-z_]\w*)@@", data))):
        if b"\0" + candidate + b"\0" in data:
            name = candidate.decode("ascii")
            yield (name, "pyd_class", name, "", binary.relative_to(install).as_posix())
    enums = install / "bin/nt_x64/mine_enum.py"
    for match in re.finditer(
        r"^class\s+(\w+)([^\n]*)(\n(?:[ \t].*\n)*)", enums.read_text(encoding="gb18030"), re.M
    ):
        name = match[1]
        yield (name, "python_enum", name, match[0].strip(), enums.relative_to(install).as_posix())
    for path in sorted(help_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".html", ".htm"}:
            continue
        page = HelpPage()
        page.feed(decode_help(path.read_bytes()))
        page.close()
        key = path.relative_to(help_root).as_posix()
        yield (key, "help", " ".join(page.title) or path.stem, "\n".join(page.body), key)


def _write_catalog(rows, counts, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if any(destination.with_name(destination.name + tail).exists() for tail in ("-wal", "-shm", "-journal")):
        raise ValueError("catalog destination has SQLite sidecars")
    with TemporaryDirectory(dir=destination.parent, prefix=".catalog-") as temporary:
        draft = Path(temporary) / "catalog.sqlite"
        with closing(sqlite3.connect(draft)) as db, db:
            mode = db.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            db.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, key TEXT, kind TEXT, title TEXT, body TEXT, source TEXT)")
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value INTEGER)")
            db.execute("CREATE VIRTUAL TABLE search USING fts5(title, body, tokenize='unicode61')")
            db.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)",
                           ((idx, *row) for idx, row in enumerate(rows, 1)))
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS docs_k ON docs(kind, key)")
            db.execute("CREATE INDEX IF NOT EXISTS docs_kind_lower_title ON docs(kind, lower(title))")
            db.executemany("INSERT INTO search(rowid,title,body) VALUES (?, ?, ?)", (
                (idx, " ".join(terms(title + " " + SEARCH_KEYWORDS.get((kind, key), ""), index=True)),
                 " ".join(terms(body, index=True)))
                for idx, (key, kind, title, body, _) in enumerate(rows, 1)
            ))
            db.executemany("INSERT INTO metadata VALUES (?, ?)", sorted(counts.items()))
            db.execute("INSERT INTO search(search) VALUES ('optimize')")
            db.execute("INSERT INTO search(search) VALUES ('integrity-check')")
        draft.replace(destination)
    return {**counts, "journal_mode": mode}


def ledger_rows(ledger: dict):
    """Rows for commands, aliases, classes and enums from the bundled reachability ledger."""
    labels = {}
    for item in ledger["commands"]:
        labels[item["key"]] = "\n".join(item["labels"])
        yield (item["key"], item["kind"], item["key"], labels[item["key"]], "\n".join(item["sources"]))
    for item in ledger["aliases"]:
        yield (item["key"], "alias", item["alias"], f"{item['command']}\n{labels.get(item['command'], '')}",
               "\n".join(item["profiles"]))
    for item in ledger["classes"]:
        yield (item["key"], "pyd_class", item["key"], "", "bin/nt_x64/mine.pyd")
    for item in ledger["enums"]:
        yield (item["key"], "python_enum", item["key"], "", "bin/nt_x64/mine_enum.py")


def build_command_catalog(ledger: Path, destination: Path) -> dict:
    """Build a searchable command catalog without 3DMine installed. Vendor help pages are not included."""
    import json

    rows = list(ledger_rows(json.loads(Path(ledger).read_text(encoding="utf-8"))))
    counts = Counter(row[1] for row in rows)
    counts["namespace"] = len({key.split("::")[0] for key, kind, *_ in rows if kind == "command"})
    counts["alias_names"] = len({title for _, kind, title, *_ in rows if kind == "alias"})
    counts["help"] = 0
    return _write_catalog(rows, counts, Path(destination).resolve())


def build_catalog(install: Path, help_root: Path, destination: Path) -> dict:
    destination = destination.resolve()
    if destination.is_relative_to(install.resolve()) or destination.is_relative_to(help_root.resolve()):
        raise ValueError("catalog output must be separate from installation and help inputs")
    rows = list(catalog_rows(install, help_root))
    counts = Counter(row[1] for row in rows)
    counts["namespace"] = len({key.split("::")[0] for key, kind, *_ in rows if kind == "command"})
    counts["alias_names"] = len({title for _, kind, title, *_ in rows if kind == "alias"})
    if any(counts[key] != value for key, value in EXPECTED.items()) or counts["pyd_class"] < 80:
        raise ValueError(f"catalog sources differ from 2017.5 contract: {dict(counts)}")
    return _write_catalog(rows, counts, destination)


class Catalog:
    def __init__(self, path: Path, *, max_connections=8):
        self.path = Path(path)
        if is_link(self.path) or any(is_link(parent) for parent in self.path.parents):
            raise ValueError("catalog must be a physical file, not a reparse point")
        if type(max_connections) is not int or max_connections < 1:
            raise ValueError("max_connections must be a positive integer")
        self._lock = RLock()
        self._pool = ReaderPool(max_connections)
        self._local = self._pool  # Compatibility view of the current reader.
        self._connections = self._pool.connections
        finalize(self, self._pool.close)
        self._fingerprint = None
        self._names = self._metadata = None
        self._searches = OrderedDict()
        self._documents = OrderedDict()

    def _connect(self):
        """Open a caller-owned read-only connection."""
        return open_reader(self.path)

    def _reader(self):
        return self._pool.reader(self._connect)

    def _invalidate(self):
        self._names = self._metadata = None
        self._searches.clear()
        self._documents.clear()

    def close(self):
        with self._lock:
            self._pool.close()
            self._fingerprint = None
            self._invalidate()

    def _refresh(self):
        # The lock stays held through fetch. No borrower can race close().
        fingerprint = self._pool.refresh(self.path, self._fingerprint, self._connect)
        if fingerprint != self._fingerprint:
            self._invalidate()
            self._fingerprint = fingerprint

    def metadata(self):
        with self._lock:
            self._refresh()
            if self._metadata is None:
                db = self._reader()
                self._metadata = {**dict(db.execute("SELECT key,value FROM metadata")),
                                  "journal_mode": db.execute("PRAGMA journal_mode").fetchone()[0]}
            return dict(self._metadata)

    def _spelling(self, db, exact):
        if self._names is None:
            # First id wins within a priority. A title beats a key which beats
            # a command suffix, independently of the requested kind filter.
            titles, keys, suffixes = {}, {}, {}
            for title, key, kind in db.execute("SELECT title,key,kind FROM docs ORDER BY id"):
                pair = (title, key)
                titles.setdefault(title.lower(), pair)
                keys.setdefault(key.lower(), pair)
                if kind == "command" and "::" in title:
                    suffixes.setdefault(title.split("::", 1)[1].lower(), pair)
            self._names = suffixes | keys | titles
        return self._names.get(exact)

    def search(self, query: str, limit: int = 5, kind: str | None = None) -> list[dict]:
        if type(limit) is not int or not 1 <= limit <= 50 or not 1 <= len(query) <= 250:
            raise ValueError("query must have 1–250 characters and limit must be 1–50")
        cache_key = (query, limit, kind)
        with self._lock:
            self._refresh()
            if cache_key in self._searches:
                self._searches.move_to_end(cache_key)
            else:
                self._searches[cache_key] = self._search(self._reader(), query, limit, kind)
                if len(self._searches) > 256:
                    self._searches.popitem(last=False)
            return [dict(row) for row in self._searches[cache_key]]

    def _search(self, db, query, limit, kind):
        exact = query.strip().lower()
        if re.fullmatch(r"[a-z0-9_:]+", exact):
            spelling = self._spelling(db, exact)
            if spelling:
                title, key = spelling
                query = key if key.lower() == exact else title[-len(exact):]
        tokens = list(dict.fromkeys(terms(query)))
        if not tokens:
            return []
        match = " AND ".join(f'"{token}"' for token in tokens)
        return [dict(row) for row in db.execute("""
                SELECT d.key, d.kind AS source_kind, d.title, d.source,
                       substr(d.body,1,450) AS excerpt, bm25(search,9.0,1.0) AS score
                FROM search JOIN docs AS d ON d.id=search.rowid
                WHERE search MATCH ? AND (? IS NULL OR d.kind=?)
                ORDER BY CASE WHEN lower(d.title)=? THEN 0
                              WHEN d.kind='command' AND lower(substr(d.title,instr(d.title,'::')+2))=? THEN 1
                              WHEN instr(lower(d.title),?)>0 THEN 2 ELSE 3 END, score, d.id
                LIMIT ?
            """, (match, kind, kind, exact, exact, exact, limit))]

    def document(self, kind: str, key: str) -> dict:
        cache_key = (kind, key)
        with self._lock:
            self._refresh()
            if cache_key in self._documents:
                self._documents.move_to_end(cache_key)
            else:
                row = self._reader().execute(
                    "SELECT key,kind AS source_kind,title,body,source FROM docs WHERE kind=? AND key=?",
                    cache_key).fetchone()
                if row is None:
                    raise KeyError(key)
                self._documents[cache_key] = dict(row)
                if len(self._documents) > 128:
                    self._documents.popitem(last=False)
            return dict(self._documents[cache_key])
