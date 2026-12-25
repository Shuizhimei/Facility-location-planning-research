"""SQLite checkpoint storage for visited and infeasible layouts."""

import json
import os
import sqlite3
import time

from .layout import normalize_layout


class PersistentSearchDB:
    """
    Persistent checkpoint database for the R-set search.

    The database stores:
        1. visited layouts and their feasibility status;
        2. infeasible layouts used to reconstruct Cartesian cuts;
        3. basic search metadata.

    This replaces the in-memory ``visited_layouts`` dictionary as the
    long-term cache.  Only the current batch is kept in Python memory.

    The database is deliberately independent of the Gurobi model because
    a Gurobi model should not be serialized.  On restart, the Master is
    rebuilt and all saved Cartesian cuts are re-added automatically.
    """

    def __init__(self, db_path="rset_search.db", commit_every=1000):
        self.db_path = os.path.abspath(db_path)
        self.commit_every = max(1, int(commit_every))
        self.conn = sqlite3.connect(self.db_path, timeout=60)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=60000")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS visited_layouts (
                layout_key TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                reason TEXT,
                objective REAL,
                upper_bound REAL,
                checked_at REAL NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS failed_layouts (
                layout_key TEXT PRIMARY KEY,
                combination_json TEXT,
                reason TEXT,
                added_at REAL NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        self.conn.commit()
        self._pending = 0

    @staticmethod
    def layout_to_key(layout):
        return "|".join(f"{int(j)}:{str(q)}" for j, q in normalize_layout(layout))

    @staticmethod
    def key_to_layout(key):
        if not key:
            return tuple()
        result = []
        for item in key.split("|"):
            j, q = item.rsplit(":", 1)
            result.append((int(j), q))
        return tuple(result)

    def contains(self, layout):
        key = self.layout_to_key(layout)
        row = self.conn.execute(
            "SELECT 1 FROM visited_layouts WHERE layout_key = ? LIMIT 1",
            (key,),
        ).fetchone()
        return row is not None

    def get(self, layout):
        key = self.layout_to_key(layout)
        row = self.conn.execute(
            """
            SELECT status, reason, objective, upper_bound
            FROM visited_layouts
            WHERE layout_key = ?
            """,
            (key,),
        ).fetchone()
        if row is None:
            return None
        status, reason, objective, upper_bound = row
        result = {"status": status}
        if reason is not None:
            result["reason"] = reason
        if objective is not None:
            result["objective"] = objective
        if upper_bound is not None:
            result["upper_bound"] = upper_bound
        return result

    def add(self, layout, result):
        key = self.layout_to_key(layout)
        status = str(result.get("status", "unknown"))
        reason = result.get("reason", result.get("method"))
        objective = result.get("objective")
        upper_bound = result.get("upper_bound")

        self.conn.execute(
            """
            INSERT OR REPLACE INTO visited_layouts
            (layout_key, status, reason, objective, upper_bound, checked_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (key, status, reason, objective, upper_bound, time.time()),
        )
        self._pending += 1
        if self._pending >= self.commit_every:
            self.commit()

    def add_failed_layout(
        self,
        layout,
        combination=None,
        reason=None,
    ):
        """
        Store both:

        1. normalized layout:
        used for visited-layout identification;

        2. ordered combination:
        used to reconstruct the Cartesian cut.

        combination must follow selected_order:
            (
                alternative_for_R1,
                alternative_for_R2,
                ...
                alternative_for_Rp,
            )
        """

        # --------------------------------------------------------
        # Canonical layout for cache / unique identification
        # --------------------------------------------------------
        layout = normalize_layout(layout)

        key = self.layout_to_key(layout)

        # --------------------------------------------------------
        # Ordered Cartesian combination
        # --------------------------------------------------------
        if combination is not None:
            combination = tuple(
                tuple(item)
                for item in combination
            )

            combination_json = json.dumps(
                combination,
                separators=(",", ":")
            )
        else:
            combination_json = None

        # --------------------------------------------------------
        # Save
        # --------------------------------------------------------
        self.conn.execute(
            """
            INSERT OR IGNORE INTO failed_layouts
            (
                layout_key,
                combination_json,
                reason,
                added_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                key,
                combination_json,
                reason,
                time.time(),
            ),
        )

        # A failed layout is also a Master cut,
        # so persist it immediately.
        self.conn.commit()
        self._pending = 0

    def iter_failed_combinations(self):
        """
        Iterate over previously failed Cartesian combinations.

        Only rows containing combination_json can be restored
        as Master Cartesian cuts.
        """

        rows = self.conn.execute(
            """
            SELECT combination_json, reason
            FROM failed_layouts
            WHERE combination_json IS NOT NULL
            ORDER BY rowid
            """
        )

        for combination_json, reason in rows:

            raw = json.loads(combination_json)

            combination = tuple(
                (int(j), str(q))
                for j, q in raw
            )

            yield combination, reason


    def count_visited(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM visited_layouts").fetchone()[0])

    def count_failed(self):
        return int(self.conn.execute("SELECT COUNT(*) FROM failed_layouts").fetchone()[0])

    def set_metadata(self, key, value):
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            (str(key), json.dumps(value)),
        )
        self.conn.commit()
        self._pending = 0

    def get_metadata(self, key, default=None):
        row = self.conn.execute(
            "SELECT value FROM metadata WHERE key = ?", (str(key),)
        ).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row[0])
        except Exception:
            return row[0]

    def commit(self):
        self.conn.commit()
        self._pending = 0

    def close(self):
        self.commit()
        self.conn.close()
