import random
from datetime import date, timedelta

from support.db import TODAY, connect, init
from support.catalogue_query import PRODUCT_TYPES

CATEGORIES = ("Computing", "Audio", "Home", "Outdoor", "Office")


def product_name(index, category):
    kind = PRODUCT_TYPES[category][(index // len(CATEGORIES)) % 3]
    return f"{kind} Series {index}"


def seed():
    init()
    rng = random.Random(42)
    try:
        from faker import Faker
    except ImportError:
        name = lambda i: f"Demo Customer {i}"
    else:
        fake = Faker("en_US")
        fake.seed_instance(42)
        name = lambda i: fake.name()
    today = date.fromisoformat(TODAY)
    with connect(True) as db:
        if db.execute("SELECT count(*) FROM customers").fetchone()[0]:
            legacy = db.execute("SELECT id,category FROM products WHERE name = category || ' Series ' || id").fetchall()
            db.executemany("UPDATE products SET name=? WHERE id=?", [
                (product_name(row["id"], row["category"]), row["id"]) for row in legacy
            ])
            return
        db.executemany("INSERT INTO customers VALUES (?,?)", [(i, name(i)) for i in range(1, 5001)])
        products = [
            (i, product_name(i, category), category, rng.randrange(1500, 90000), rng.choice([90, 365, 730]), rng.choice(["Standard", "Compact", "Premium"]))
            for i in range(1, 1001) for category in [CATEGORIES[i % len(CATEGORIES)]]
        ]
        db.executemany("INSERT INTO products VALUES (?,?,?,?,?,?)", products)
        refund_count = 0
        for i in range(1, 20001):
            customer = i if i <= 5000 else rng.randint(1, 5000)
            status = rng.choices(["processing", "shipped", "delivered", "damaged", "returned", "cancelled"], [9, 10, 52, 8, 16, 5])[0]
            status = {1: "processing", 2: "damaged", 3: "delivered"}.get(i, status)
            age = rng.randint(0, 5) if status == "processing" else rng.randint(7, 410)
            placed = today - timedelta(days=9 if i in (2, 3) else age)
            db.execute("INSERT INTO orders VALUES (?,?,?,?,?)", (i, customer, placed.isoformat(), status, f"{i % 900 + 1} Demo Lane, Example City"))
            total = 0
            for product in rng.sample(products, rng.randint(1, 3)):
                quantity = rng.randint(1, 2)
                db.execute("INSERT INTO items VALUES (?,?,?,?)", (i, product[0], quantity, product[3]))
                total += quantity * product[3]
            payment = "voided" if status == "cancelled" else "captured"
            if status == "processing" and i != 1 and rng.random() < 0.15:
                payment = "failed"
            db.execute("INSERT INTO payments VALUES (?,?,?,?)", (i, rng.choice(["credit card", "debit card", "wallet"]), payment, total))
            if status not in {"processing", "cancelled"}:
                expected = placed + timedelta(days=5)
                delivered = None if status == "shipped" else min(today, expected + timedelta(days=rng.choice([-1, 0, 0, 1, 4]))).isoformat()
                db.execute("INSERT INTO shipments VALUES (?,?,?,?)", (i, expected.isoformat(), delivered, f"DEMO-{i:06d}"))
            if status == "returned" and refund_count < 2000:
                db.execute("INSERT INTO refunds(order_id,cents,status) VALUES (?,?,'completed')", (i, total))
                refund_count += 1
            if i <= 5000:
                category = {"returned": "return", "damaged": "damage", "shipped": "delivery", "cancelled": "cancellation"}.get(status, "product question")
                db.execute("INSERT INTO tickets(customer,order_id,category,status) VALUES (?,?,?,'closed')", (customer, i, category))


if __name__ == "__main__":
    seed()

