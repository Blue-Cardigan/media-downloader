"""SQLite corpus shared by content projects.

A project keeps its own database file and may add its own tables with
``extra_schema``; the tables below are the contract the analysis modules read.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
  page_id TEXT PRIMARY KEY,            -- e.g. ig:terriblemaps, r/mapporncirclejerk, yt:@channelhandle
  platform TEXT NOT NULL,              -- instagram | reddit | youtube | tiktok | own
  url TEXT NOT NULL,
  title TEXT,
  followers INTEGER,                   -- latest observed followers/subscribers (NULL if unknown)
  followers_observed_at TEXT,
  neighbour_weight REAL NOT NULL DEFAULT 0.5,  -- 0..1 audience closeness to the project's own page
  niche TEXT,                          -- main taxonomy subject value
  origin TEXT NOT NULL,                -- how the page entered the corpus
  notes TEXT NOT NULL DEFAULT '',
  added_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS posts (
  post_id TEXT PRIMARY KEY,            -- source id, or yt:<video_id>
  page_id TEXT NOT NULL REFERENCES pages(page_id),
  url TEXT NOT NULL,
  publishing_format TEXT NOT NULL,     -- taxonomy publishing_format value
  title TEXT,
  caption TEXT,
  published_at TEXT,                   -- ISO UTC
  observed_at TEXT NOT NULL,           -- ISO UTC of the metrics below
  likes INTEGER, comments INTEGER, views INTEGER, score INTEGER,
  followers_at_obs INTEGER,
  duration_s REAL, slide_count INTEGER, caption_chars INTEGER, hashtag_count INTEGER,
  media TEXT NOT NULL DEFAULT '[]',    -- JSON list of absolute local media paths
  preview TEXT,                        -- absolute path to image used for labelling (image itself or contact sheet)
  transcript TEXT,                     -- plain text when available
  sampling_frame TEXT,                 -- e.g. channel-recent, top-month, new, grid
  extra TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS posts_page ON posts(page_id);
CREATE TABLE IF NOT EXISTS labels (
  post_id TEXT NOT NULL REFERENCES posts(post_id),
  labeller TEXT NOT NULL,              -- codex-visual | manual | ...
  run_id TEXT NOT NULL,
  labels TEXT NOT NULL,                -- JSON object: every taxonomy dimension -> value
  confidence REAL,
  rationale TEXT,
  created_at TEXT NOT NULL,
  PRIMARY KEY (post_id, labeller, run_id)
);
CREATE TABLE IF NOT EXISTS fits (
  fit_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  taxonomy_version TEXT NOT NULL,
  summary TEXT NOT NULL                -- JSON metadata of the saved fit
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode(value, default):
    try:
        return json.loads(value) if value else default
    except (TypeError, ValueError):
        return default


def connect(path, extra_schema: str = "") -> sqlite3.Connection:
    """Open (creating if needed) the corpus database at ``path``, a file path."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA + extra_schema)
    return con


def home(con: sqlite3.Connection) -> Path:
    """Directory holding the open database; fits and profiles are written beside it."""
    return Path(con.execute("PRAGMA database_list").fetchone()[2]).parent


def upsert(con, table, values, key):
    columns = list(values)
    updates = ",".join(f"{c}=excluded.{c}" for c in columns if c != key)
    con.execute(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)}) "
                f"ON CONFLICT({key}) DO UPDATE SET {updates}", list(values.values()))


def latest_labels(con: sqlite3.Connection, prefer: tuple[str, ...] = ("manual",)) -> dict[str, dict]:
    """post_id -> labels dict. Labellers in ``prefer`` beat all others; the newest run wins within a rank."""
    out: dict[str, tuple[int, str, dict]] = {}
    for r in con.execute("SELECT post_id, labeller, created_at, labels FROM labels"):
        key = (1 if r["labeller"] in prefer else 0, r["created_at"])
        cur = out.get(r["post_id"])
        if cur is None or key > (cur[0], cur[1]):
            out[r["post_id"]] = (key[0], key[1], json.loads(r["labels"]))
    return {k: v[2] for k, v in out.items()}
