import json

import pandas as pd

from support.db import DATA, connect


def analyze():
    with connect() as db:
        frames = {name: pd.read_sql_query(f"SELECT * FROM {name}", db) for name in ("customers", "products", "orders", "items", "payments", "shipments", "refunds", "tickets")}
        errors = db.execute("PRAGMA foreign_key_check").fetchall()
    shipping = frames["shipments"]
    delays = (pd.to_datetime(shipping.delivered) - pd.to_datetime(shipping.expected)).dt.days
    totals = frames["items"].assign(total=lambda x: x.quantity * x.cents).groupby("order_id").total.sum()
    report = {
        "counts": {name: len(frame) for name, frame in frames.items()},
        "missing": {name: frame.isna().sum().to_dict() for name, frame in frames.items()},
        "order_statuses": frames["orders"].status.value_counts().to_dict(),
        "refund_statuses": frames["refunds"].status.value_counts().to_dict(),
        "refund_total_cents": int(frames["refunds"].cents.sum()),
        "product_categories": frames["products"].category.value_counts().to_dict(),
        "delivered_late": int((delays > 0).sum()),
        "complaints": frames["tickets"].category.value_counts().to_dict(),
        "foreign_key_errors": len(errors),
        "payment_total_mismatches": int((frames["payments"].set_index("order_id").cents != totals).sum()),
    }
    if report["foreign_key_errors"] or report["payment_total_mismatches"]:
        raise ValueError(report)
    (DATA / "eda.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    analyze()

