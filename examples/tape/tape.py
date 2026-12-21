"""Who's on the tape: faces and voices in a folder of clips, named by a reporter, written straight against
`laceleaf_core.Core`. Each step prints what it checked; a failed check stops the run.

    LACELEAF_LIB=target/release/liblaceleaf_core.so PYTHONPATH=python \\
        python examples/tape/tape.py --media clips/ --face-models m/ --voice-models m/ --bucket /tmp/tape
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa

import extract
from laceleaf_core import Core, CoreError

FACES_V, VOICES_V = "faces@1", "voices@1"
FACE_SETTINGS = {"every": 2.0, "score_threshold": 0.72, "min_box_px": 40}
VOICE_SETTINGS = {"min_seconds": 2.0, "diarize_threshold": 0.9, "merge_gap": 1.5}

VEC = pa.list_(pa.float32())
SCHEMAS = {
    "faces": [("face_ref", "VARCHAR", pa.string()), ("file", "VARCHAR", pa.string()), ("t", "DOUBLE", pa.float64()),
              ("face", "BIGINT", pa.int64()), ("score", "DOUBLE", pa.float64()),
              ("box", "DOUBLE[]", pa.list_(pa.float64())), ("box_px", "BIGINT", pa.int64()), ("vec", "FLOAT[]", VEC)],
    "voices": [("turn_ref", "VARCHAR", pa.string()), ("file", "VARCHAR", pa.string()), ("t0", "DOUBLE", pa.float64()),
               ("t1", "DOUBLE", pa.float64()), ("file_speaker", "BIGINT", pa.int64()), ("vec", "FLOAT[]", VEC)],
    "face_groups": [("member_ref", "VARCHAR", pa.string()), ("group_id", "VARCHAR", pa.string()),
                    ("person_id", "VARCHAR", pa.string())],
    "voice_groups": [("member_ref", "VARCHAR", pa.string()), ("group_id", "VARCHAR", pa.string()),
                     ("person_id", "VARCHAR", pa.string())],
}
KEYS = {"faces": "face_ref", "voices": "turn_ref", "face_groups": "member_ref", "voice_groups": "member_ref"}

VIEWS = {
    # A member's person is its own assignment, else the most common assignment in its group.
    "on_screen": """
        WITH named AS (SELECT group_id, mode(person_id) AS person_id FROM face_groups
                       WHERE person_id IS NOT NULL GROUP BY group_id)
        SELECT f.face_ref, f.file, f.t, g.group_id, coalesce(g.person_id, n.person_id) AS person_id, p.name
        FROM faces f JOIN face_groups g ON g.member_ref = f.face_ref
        LEFT JOIN named n USING (group_id) LEFT JOIN people p ON p.person_id = coalesce(g.person_id, n.person_id)""",
    "who_speaks": """
        WITH named AS (SELECT group_id, mode(person_id) AS person_id FROM voice_groups
                       WHERE person_id IS NOT NULL GROUP BY group_id)
        SELECT v.turn_ref, v.file, v.t0, v.t1, g.group_id, coalesce(g.person_id, n.person_id) AS person_id, p.name
        FROM voices v JOIN voice_groups g ON g.member_ref = v.turn_ref
        LEFT JOIN named n USING (group_id) LEFT JOIN people p ON p.person_id = coalesce(g.person_id, n.person_id)""",
    "cast_list": """
        SELECT p.person_id, p.name,
               (SELECT count(*) FROM on_screen s WHERE s.person_id = p.person_id) AS faces,
               (SELECT round(sum(t1 - t0), 1) FROM who_speaks w WHERE w.person_id = p.person_id) AS seconds_spoken
        FROM people p""",
}


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        raise SystemExit(1)


def settings_hash(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def rows(core: Core, sql: str, params: list | None = None) -> list[dict]:
    return core.query(sql, params).to_pylist()


def ipc(relation: str, records: list[dict]) -> bytes:
    schema = pa.schema([pa.field(n, t) for n, _, t in SCHEMAS[relation]])
    table = pa.Table.from_pylist(records, schema=schema)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, schema) as w:
        w.write_table(table)
    return sink.getvalue().to_pybytes()


def write_person(core: Core, person_id: str, name: str) -> None:
    """Upsert one person, passing the unit_ref the row has now (None for a new row) as the expected one."""
    now = rows(core, "SELECT unit_ref FROM people WHERE person_id = ?", [person_id])
    core.call({"op": "write_mutable", "relation": "people", "rows": [{"person_id": person_id, "name": name}],
               "expected_unit_refs": [[[person_id], now[0]["unit_ref"] if now else None]]})


def define(core: Core) -> None:
    for name, cols in SCHEMAS.items():
        core.call({"op": "define_relation", "name": name, "kind": "bulk", "key_cols": [KEYS[name]],
                   "schema": [{"name": n, "type": t} for n, t, _ in cols]})
    core.call({"op": "define_relation", "name": "people", "kind": "mutable", "key_cols": ["person_id"],
               "schema": [{"name": "person_id", "type": "VARCHAR"}, {"name": "name", "type": "VARCHAR"}]})
    for name, sql in VIEWS.items():
        core.call({"op": "define_relation", "name": name, "kind": "view", "sql_def": sql})


def run_layer(core: Core, media: Path, files: list[dict], layer: str, version: str, settings: dict,
              models: str, only: set[str] | None = None) -> int:
    """Extract `layer` for every file the ledger says is pending (or for `only`), one commit per file."""
    sh = settings_hash(settings)
    pending = core.call({"op": "ledger_pending", "layer": layer, "tool_version": version, "settings_hash": sh,
                         "candidates": [{"unit_id": f["unit_ref"], "input_hash": f["sha256"]} for f in files]})
    todo = [f for f in files if f["unit_ref"] in set(pending["pending"]) and (only is None or f["unit_ref"] in only)]
    for f in todo:
        path = media / f["path"]
        if layer == "faces":
            recs = [{"face_ref": f"{f['unit_ref']}#t{r['t']:.3f}#f{r['face']}", "file": f["path"], **r}
                    for r in extract.faces(path, models=models, **settings)]
        else:
            recs = [{"turn_ref": f"{f['unit_ref']}#turn{r['turn']}", "file": f["path"], **r}
                    for r in extract.voices(path, models=models, **settings)]
        cites = [{"unit_id": f["unit_ref"], "unit_ref": f["unit_ref"], "kind": "TimeRange", "version": 1,
                  "args": [r.get("t", r.get("t0")), r.get("t", r.get("t1"))],
                  "label": r[KEYS[layer]]} for r in recs]
        core.call({"op": "commit_bulk_parquet", "relation": layer, "default_unit_id": f["unit_ref"],
                   "replaced_unit_ids": [f["unit_ref"]], "citations": cites,
                   "ledger_entries": [{"layer": layer, "unit_id": f["unit_ref"], "produced_input_hash": f["sha256"],
                                       "tool_version": version, "settings_hash": sh}]},
                  ipc(layer, recs))
    return len(todo)


def cluster(core: Core, layer: str, key: str, max_distance: float) -> int:
    """Greedy cosine clustering in key order; writes `face_groups`/`voice_groups` as one unit. Members keep their key."""
    groups = {"faces": "face_groups", "voices": "voice_groups"}[layer]
    recs = rows(core, f"SELECT {key} AS k, vec FROM {layer} WHERE vec IS NOT NULL ORDER BY {key}")
    centroids: list[np.ndarray] = []
    gids: list[str] = []
    members = []
    for r in recs:
        v = np.asarray(r["vec"], dtype=np.float64)
        best = int(np.argmax([c @ v for c in centroids])) if centroids else -1
        if best >= 0 and 1 - centroids[best] @ v <= max_distance:
            c = centroids[best] + v
            centroids[best] = c / np.linalg.norm(c)
        else:
            centroids.append(v)
            gids.append(r["k"])  # a group is named after its first member, so ids are stable across reruns
            best = len(centroids) - 1
        members.append({"member_ref": r["k"], "group_id": gids[best], "person_id": None})
    core.call({"op": "commit_bulk_parquet", "relation": groups, "default_unit_id": "clusters",
               "replaced_unit_ids": ["clusters"]}, ipc(groups, members))
    return len(centroids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", type=Path, required=True)
    ap.add_argument("--face-models", required=True)
    ap.add_argument("--voice-models", required=True)
    ap.add_argument("--bucket", type=Path, required=True)
    a = ap.parse_args()
    t_start = time.perf_counter()

    with Core(a.bucket) as core:
        print("1. sync and extract")
        core.call({"op": "sync_folder", "folder": str(a.media.resolve())})
        files = rows(core, "SELECT path, sha256, unit_ref FROM files ORDER BY path")
        define(core)
        n_f = run_layer(core, a.media, files, "faces", FACES_V, FACE_SETTINGS, a.face_models)
        n_v = run_layer(core, a.media, files, "voices", VOICES_V, VOICE_SETTINGS, a.voice_models)
        counts = rows(core, "SELECT (SELECT count(*) FROM faces) AS faces, (SELECT count(*) FROM voices) AS turns")[0]
        check(n_f == n_v == len(files) > 0, f"{len(files)} clips extracted: {counts['faces']} faces, {counts['turns']} turns")
        again = run_layer(core, a.media, files, "faces", FACES_V, FACE_SETTINGS, a.face_models)
        check(again == 0, "a second run finds nothing pending")

        print("2. cluster")
        fg = cluster(core, "faces", "face_ref", 0.35)
        vg = cluster(core, "voices", "turn_ref", 0.35)
        check(fg > 0 and vg > 0, f"{fg} face groups, {vg} voice groups")

        print("3. name the largest groups")
        top_f = rows(core, "SELECT group_id, count(*) n, min(member_ref) m FROM face_groups GROUP BY 1 ORDER BY n DESC, 1 LIMIT 1")[0]
        top_v = rows(core, "SELECT group_id, count(*) n, min(member_ref) m FROM voice_groups GROUP BY 1 ORDER BY n DESC, 1 LIMIT 1")[0]
        write_person(core, "p1", "Host")
        core.call({"op": "write_override", "reviewer": "reporter",
                   "expected_unit_refs": [[[[top_f["m"]], "person_id"], None], [[[top_v["m"]], "person_id"], None]],
                   "overrides": [
            {"target_relation": "face_groups", "subject_key": [top_f["m"]], "field": "person_id", "value": "p1"},
            {"target_relation": "voice_groups", "subject_key": [top_v["m"]], "field": "person_id", "value": "p1"}]})
        named = rows(core, "SELECT count(*) n FROM on_screen WHERE name = 'Host'")[0]["n"]
        check(named == top_f["n"], f"one assignment names all {top_f['n']} faces in its group")
        cast = rows(core, "SELECT * FROM cast_list")[0]
        check(cast["faces"] == top_f["n"] and (cast["seconds_spoken"] or 0) > 0,
              f"cast_list: Host on screen {cast['faces']} times, {cast['seconds_spoken']} s spoken")

        print("4. rename")
        write_person(core, "p1", "Hasan")
        check(rows(core, "SELECT count(*) n FROM on_screen WHERE name = 'Hasan'")[0]["n"] == named
              and rows(core, "SELECT count(*) n FROM who_speaks WHERE name = 'Host'")[0]["n"] == 0,
              "both views follow the rename")

        print("5. recluster tighter, then rerun one clip so its faces change")
        cluster(core, "faces", "face_ref", 0.25)
        own = rows(core, "SELECT person_id FROM face_groups WHERE member_ref = ?", [top_f["m"]])
        check(own == [{"person_id": "p1"}], "the assigned member keeps its person across a recluster")
        # A face at t=2 s exists when sampling every 2 s and vanishes at every 3 s.
        lost = rows(core, """SELECT g.member_ref m FROM face_groups g JOIN faces f ON f.face_ref = g.member_ref
                             WHERE f.t % 3 BETWEEN 0.5 AND 2.5 ORDER BY 1 LIMIT 1""")[0]["m"]
        core.call({"op": "write_override", "reviewer": "reporter",
                   "expected_unit_refs": [[[[lost], "person_id"], None]],
                   "overrides": [{"target_relation": "face_groups", "subject_key": [lost], "field": "person_id",
                                  "value": "p1"}]})
        victim = lost.split("#")[0]
        bumped = dict(FACE_SETTINGS, every=3.0)
        run_layer(core, a.media, files, "faces", "faces@2", bumped, a.face_models, only={victim})
        cluster(core, "faces", "face_ref", 0.25)
        orphan = rows(core, "SELECT subject_key_json FROM unmatched_overrides WHERE target_relation = 'face_groups'")
        check(orphan == [{"subject_key_json": json.dumps([lost], separators=(",", ":"))}],
              f"the assignment on a face the rerun dropped shows in unmatched_overrides: {orphan}")
        pend = core.call({"op": "ledger_pending", "layer": "faces", "tool_version": "faces@2",
                          "settings_hash": settings_hash(bumped),
                          "candidates": [{"unit_id": f["unit_ref"], "input_hash": f["sha256"]} for f in files]})
        check(len(pend["pending"]) == len(files) - 1, f"ledger: {len(pend['pending'])} clips still pending at faces@2")

        print("6. similar faces")
        probe = rows(core, "SELECT face_ref, vec FROM faces WHERE vec IS NOT NULL ORDER BY face_ref LIMIT 1")[0]
        found = core.call({"op": "search_vectors", "relation": "faces", "key_cols": ["face_ref"], "vector_col": "vec",
                           "query_vector": [float(v) for v in probe["vec"]], "limit": 6})
        hits = [(h["key"][0], h["score"]) for h in found["hits"] if h["key"][0] != probe["face_ref"]][:5]
        sql = rows(core, """SELECT b.face_ref, list_cosine_similarity(a.vec, b.vec) AS sim FROM faces a, faces b
                            WHERE a.face_ref = ? AND b.vec IS NOT NULL AND b.face_ref <> a.face_ref
                            ORDER BY sim DESC, b.face_ref LIMIT 5""", [probe["face_ref"]])
        check(len(hits) == 5 and [k for k, _ in hits] == [r["face_ref"] for r in sql]
              and all(abs(sc - r["sim"]) < 1e-5 for (_, sc), r in zip(hits, sql)),
              f"search_vectors top 5 match SQL cosine, best {hits[0][1] if hits else float('nan'):.3f}")

        print("7. publish and read with plain DuckDB")
        out = a.bucket.parent / (a.bucket.name + "-edition")
        res = core.call({"op": "publish_edition", "out_dir": str(out), "include_blobs": False})
        import duckdb

        m = json.loads((out / "manifest.json").read_text())
        db = duckdb.connect()
        for name, t in m["tables"].items():
            db.execute(f'CREATE VIEW "{name}" AS SELECT * FROM read_parquet(\'{out / t["path"]}\')')
        for name in m["view_order"]:
            db.execute(f'CREATE VIEW "{name}" AS {m["views"][name]}')
        live = sorted(tuple(r.values()) for r in rows(core, "SELECT * FROM cast_list"))
        check(sorted(db.execute("SELECT * FROM cast_list").fetchall()) == live, f"edition rev {res['rev']} cast_list matches live")

        print("8. a reporter's patch from the edition")
        unit = rows(core, "SELECT unit_ref FROM people WHERE person_id = 'p1'")[0]["unit_ref"]
        patch = {"format": "laceleaf-patch@2", "reviewer": "editor", "edits": [{"table": "people", "key": ["person_id"],
                 "rows": [{"person_id": "p1", "name": "Hasan Piker"}],
                 "expected_unit_refs": [[["p1"], unit]]}]}
        write_person(core, "p1", "H. Piker")
        stale = core.call({"op": "apply_patch_v2", "patch": patch})
        check(bool(stale["conflicts"]), f"a patch against a changed row reports a conflict: {stale['conflicts']}")
        fresh = rows(core, "SELECT unit_ref FROM people WHERE person_id = 'p1'")[0]["unit_ref"]
        patch["edits"][0]["expected_unit_refs"] = [[["p1"], fresh]]
        done = core.call({"op": "apply_patch_v2", "patch": patch})
        check(done["applied_rows"] == 1 and rows(core, "SELECT name FROM people")[0]["name"] == "Hasan Piker",
              "the same patch rebased on the new unit_ref applies")
    print(f"done in {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    try:
        main()
    except CoreError as e:
        raise SystemExit(f"core error {e.code}: {e.message}")
