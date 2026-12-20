from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from support.db import TODAY, one, rows

Action = Literal["refund", "return", "cancel", "address", "ticket", "escalate", "replacement"]


class Proposal(BaseModel):
    id: str
    action: Action
    order: int | None = Field(default=None, gt=0)
    address: str | None = Field(default=None, min_length=8, max_length=250)
    cents: int | None = Field(default=None, ge=0)


class OrderArgs(BaseModel):
    order: int | None = Field(default=None, gt=0)


def profile(db, customer):
    return one(db, "SELECT id,name FROM customers WHERE id=?", customer)


def orders(db, customer):
    return rows(db, """SELECT o.id, o.placed, o.status, r.status AS refund_status
        FROM orders o LEFT JOIN refunds r ON r.order_id=o.id
        WHERE o.customer=? ORDER BY o.placed DESC,o.id DESC LIMIT 50""", customer)


def order_details(db, customer, args: OrderArgs):
    return one(db, """SELECT o.id,o.status,o.placed,p.status AS payment,p.cents,
        s.delivered,s.expected,s.tracking,r.status AS refund_status
        FROM orders o JOIN payments p ON p.order_id=o.id
        LEFT JOIN shipments s ON s.order_id=o.id LEFT JOIN refunds r ON r.order_id=o.id
        WHERE o.customer=? AND o.id=?""", customer, args.order)


def catalogue(db, term="", max_cents=None):
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    like = f"%{escaped}%"
    return rows(db, """SELECT * FROM products
        WHERE (name LIKE ? ESCAPE '\\' OR category LIKE ? ESCAPE '\\')
          AND (? IS NULL OR cents <= ?)
        ORDER BY CASE WHEN ? IS NOT NULL THEN cents END, id LIMIT 12""",
        like, like, max_cents, max_cents, max_cents)


def compare(db, first, second):
    return rows(db, "SELECT * FROM products WHERE id IN (?,?) ORDER BY id", first, second)


def product_details(db, product):
    return one(db, "SELECT * FROM products WHERE id=?", product)


def tickets(db, customer):
    return rows(db, "SELECT id,order_id,category,status FROM tickets WHERE customer=? ORDER BY id DESC LIMIT 50", customer)


def open_return(db, customer, order):
    return one(db, "SELECT id FROM tickets WHERE customer=? AND order_id=? AND category='return' AND status='open'",
               customer, order)


def days_since(delivered):
    return (date.fromisoformat(TODAY) - date.fromisoformat(delivered)).days if delivered else None


def warranty(db, order):
    duration = db.execute("SELECT max(p.warranty) FROM items i JOIN products p ON p.id=i.product WHERE i.order_id=?", (order["id"],)).fetchone()[0]
    age = days_since(order["delivered"])
    return bool(age is not None and duration and 0 <= age <= duration), duration


def refund_amount(order):
    return order["cents"] if order["payment"] == "captured" else 0


def check(action, order, address=None):
    if action in {"ticket", "escalate"}:
        return None
    if order is None:
        return "Enter an order number from your account."
    if action in {"address", "cancel"} and order["status"] != "processing":
        return "Only processing orders qualify."
    if action == "address" and not address:
        return "Provide the complete replacement address using the format “address to 123 Demo Lane, Example City”."
    if action in {"refund", "return", "replacement"}:
        age = days_since(order["delivered"])
        if age is None or not 0 <= age <= 30:
            return "This request requires delivery within the last 30 days."
    if action == "return" and order["status"] not in {"delivered", "damaged"}:
        return "Only delivered orders that have not already been returned qualify for return review."
    if action == "replacement" and order["status"] != "damaged":
        return "Replacement review requires a damaged order."
    if action == "refund" and (
        order["status"] not in {"delivered", "damaged", "returned"} or
        order["payment"] != "captured" or order["refund_status"]
    ):
        return "This order is ineligible for a refund or already has a refund record."
    return None


def execute(db, customer, proposal: Proposal):
    order = order_details(db, customer, OrderArgs(order=proposal.order)) if proposal.order else None
    if proposal.order and order is None:
        return {"status": "blocked", "message": "Order unavailable for this account."}
    reason = check(proposal.action, order, proposal.address)
    if reason:
        return {"status": "blocked", "message": reason}
    action = proposal.action
    if action == "return" and open_return(db, customer, proposal.order):
        return {"status": "blocked", "message": "A return request is already open."}
    if action == "refund":
        amount = refund_amount(order)
        if amount != proposal.cents:
            return {"status": "blocked", "message": "The refund amount changed. Request a new proposal."}
        cursor = db.execute("INSERT INTO refunds(order_id,cents,status) VALUES (?,?,'requested')", (proposal.order, amount))
        return {"status": "requested", "refund_id": cursor.lastrowid, "cents": amount}
    if action == "cancel":
        db.execute("UPDATE orders SET status='cancelled' WHERE id=? AND customer=?", (proposal.order, customer))
        db.execute("UPDATE payments SET status='voided' WHERE order_id=? AND status='captured'", (proposal.order,))
        return {"status": "cancelled", "order": proposal.order}
    if action == "address":
        db.execute("UPDATE orders SET address=? WHERE id=? AND customer=?", (proposal.address, proposal.order, customer))
        return {"status": "address updated", "order": proposal.order}
    cursor = db.execute("INSERT INTO tickets(customer,order_id,category,status) VALUES (?,?,?,'open')", (customer, proposal.order, action))
    return {"status": "open", "ticket_id": cursor.lastrowid, "category": action}

