"""Editorial decisions with keyed tables and saved views (no override API needed).

Run:
    python examples/decisions.py
"""
import tempfile
from pathlib import Path

import pyarrow as pa

import laceleaf


@laceleaf.tool(columns={"term": str})
def flag_events(row):
    text = row["narrative"]
    for term in ("death", "failure"):
        if term in text.lower():
            yield {"key": term, "term": term, "cite": row.cite(term, field="narrative")}


RESOLVED_SQL = """
SELECT r.report_id,
       f.term,
       coalesce(d.decision, 'unreviewed') AS decision,
       CASE WHEN d.report_id IS NULL THEN NULL
            WHEN d.reviewed_cite IN (SELECT unnest(cite) FROM flags) THEN 'verified'
            ELSE 'recheck' END AS passage_check,
       d.note
FROM flags f
JOIN reports r ON r.unit_ref = f.input_unit_ref
LEFT JOIN reviews d ON d.report_id = r.report_id
ORDER BY r.report_id, f.term
"""


def main():
    with tempfile.TemporaryDirectory() as tmp_dir:
        with laceleaf.open(Path(tmp_dir) / "bucket", create=True) as bucket:
            bucket.add_table("reports", pa.table({
                "report_id": ["R-101", "R-102", "R-103"],
                "narrative": [
                    "Battery failure reported during surgery.",
                    "Patient death followed alarm silence.",
                    "Routine inspection passed.",
                ],
            }), key="report_id")

            bucket.run(flag_events, over="reports", into="flags")

            # Record reporter decisions keyed by report_id, including the reviewed citation.
            cites = dict(bucket.sql(
                "SELECT reports.report_id, flags.cite[1] "
                "FROM flags JOIN reports ON reports.unit_ref = flags.input_unit_ref"
            ).fetchall())
            bucket.add_table("reviews", pa.table({
                "report_id": ["R-101", "R-102"],
                "decision": ["exclude", "confirm"],
                "reviewed_cite": [cites["R-101"], cites["R-102"]],
                "note": ["No harm reported", "Confirmed from full narrative"],
            }), key="report_id")

            bucket.save_view("resolved_flags", RESOLVED_SQL)
            print("Initial resolved flags:")
            for row in bucket.sql("SELECT * FROM resolved_flags").fetchall():
                print(" ", row)

            # When a source report changes, the layer reruns and stale reviews surface as 'recheck'.
            bucket.add_table("reports", pa.table({
                "report_id": ["R-102"],
                "narrative": ["Supplemental filing: patient death during power outage."],
            }), key="report_id")
            bucket.run(flag_events, over="reports", into="flags")

            print("\nAfter R-102 source text changed:")
            for row in bucket.sql("SELECT * FROM resolved_flags").fetchall():
                print(" ", row)

            # Retracting a decision uses mode='replace' on the decision table.
            bucket.add_table("reviews", pa.table({
                "report_id": ["R-102"],
                "decision": ["confirm"],
                "reviewed_cite": [cites["R-102"]],
                "note": ["Confirmed from full narrative"],
            }), key="report_id", mode="replace")

            print("\nAfter retracting R-101 review:")
            for row in bucket.sql("SELECT * FROM resolved_flags").fetchall():
                print(" ", row)


if __name__ == "__main__":
    main()
