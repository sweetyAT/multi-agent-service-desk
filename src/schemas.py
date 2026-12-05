"""Pydantic models shared by the shop tools, the agents and the evaluation.

Money is always an integer number of euro cents, gross (incl. 19 % VAT), exactly as
stored in the shop database. Every cents field has a matching ``*_eur`` float that is
computed from it, so an LLM never has to divide by 100 itself.

Dates are ISO strings (``2026-12-01``), timestamps ISO without time zone
(Europe/Berlin local time), as in the database.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- #
# Enumerations (mirror the CHECK constraints in data/shop/seed_shop.py)
# --------------------------------------------------------------------------- #

Language = Literal["de", "en"]
OrderStatus = Literal[
    "processing", "shipped", "delayed", "delivered", "cancelled", "return_requested", "returned"
]
PaymentMethod = Literal["paypal", "credit_card", "invoice", "sepa", "instant_transfer"]
PaymentStatus = Literal["paid", "open", "overdue", "refunded", "partially_refunded"]
ReturnReason = Literal["changed_mind", "defective", "wrong_item", "incompatible", "damaged_in_transit"]
ReturnStatus = Literal["requested", "received", "refunded", "rejected"]
TicketCategory = Literal["order_status", "return", "invoice", "product_question", "complaint", "other"]
TicketPriority = Literal["low", "normal", "high", "urgent"]
TicketStatus = Literal["open", "pending", "closed"]



def _eur(cents: Optional[int]) -> Optional[float]:
    return None if cents is None else round(cents / 100, 2)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _fill_eur(self):
        self._derive()
        # Every ``x_eur`` field is derived from ``x_cents``; callers never pass it.
        for name in type(self).model_fields:
            if name.endswith("_eur") and hasattr(self, name[:-4] + "_cents"):
                object.__setattr__(self, name, _eur(getattr(self, name[:-4] + "_cents")))
        return self

    def _derive(self) -> None:
        """Hook for other derived fields, filled before the euro amounts."""


# --------------------------------------------------------------------------- #
# Read models
# --------------------------------------------------------------------------- #

class OrderItem(_Model):
    line_no: int
    sku: str
    product_name: str
    quantity: int
    unit_price_cents: int
    line_total_cents: int = Field(0, description="quantity * unit_price_cents")
    line_total_eur: Optional[float] = Field(None, description="Derived from line_total_cents")

    def _derive(self) -> None:
        object.__setattr__(self, "line_total_cents", self.quantity * self.unit_price_cents)


class ReturnRecord(_Model):
    rma_number: str = Field(description="Return number, e.g. RMA-10482-1")
    order_id: int
    sku: str
    quantity: int
    reason_code: ReturnReason
    reason_text: str
    status: ReturnStatus
    requested_at: str
    refund_cents: Optional[int] = None
    note: Optional[str] = None

    refund_eur: Optional[float] = Field(None, description="Derived from refund_cents")


class Order(_Model):
    order_id: int
    customer_id: str
    order_date: str
    status: OrderStatus
    payment_method: PaymentMethod
    payment_status: PaymentStatus
    subtotal_cents: int
    shipping_cents: int
    total_cents: int
    carrier: Optional[str] = None
    tracking_number: Optional[str] = None
    shipped_at: Optional[str] = None
    delivered_at: Optional[str] = None
    expected_delivery: Optional[str] = None
    delivery_overdue: bool = Field(
        description="True if not delivered and the expected delivery date is before the shop's today")
    shipping_address: str
    invoice_number: Optional[str] = Field(None, description="Set once the order has shipped")
    items: list[OrderItem]
    returns: list[ReturnRecord] = []

    total_eur: Optional[float] = Field(None, description="Derived from total_cents")


class OrderSummary(_Model):
    order_id: int
    order_date: str
    status: OrderStatus
    total_cents: int

    total_eur: Optional[float] = Field(None, description="Derived from total_cents")


class Customer(_Model):
    customer_id: str = Field(description="e.g. KD-100042")
    first_name: str
    last_name: str
    email: str
    phone: Optional[str] = None
    street: str
    postal_code: str
    city: str
    country: str
    preferred_language: Language
    created_at: str
    orders: list[OrderSummary] = Field(description="All orders of this customer, newest first")


class Invoice(_Model):
    invoice_number: str = Field(description="e.g. RE-2026-004465")
    order_id: int
    customer_id: str
    customer_name: str
    issue_date: str
    due_date: Optional[str] = Field(None, description="Only for payment method 'invoice'")
    payment_method: PaymentMethod
    payment_status: PaymentStatus
    net_cents: int
    vat_cents: int
    gross_cents: int
    shipping_cents: int
    items: list[OrderItem]

    gross_eur: Optional[float] = Field(None, description="Derived from gross_cents")

    net_eur: Optional[float] = Field(None, description="Derived from net_cents")

    vat_eur: Optional[float] = Field(None, description="Derived from vat_cents")


class DocHit(_Model):
    source: str = Field(description="File under data/shop/, e.g. policies/rueckgabe-widerruf.md")
    doc_type: Literal["product", "policy"]
    sku: Optional[str] = Field(None, description="Set for product pages")
    title: str
    section: str
    text: str = Field(description="Section text in German")
    score: float


class DocSearchResult(_Model):
    query: str
    hits: list[DocHit] = Field(description="Best matching sections first; empty if nothing matched")


class Ticket(_Model):
    ticket_id: int
    customer_id: Optional[str] = None
    order_id: Optional[int] = None
    category: TicketCategory
    priority: TicketPriority
    status: TicketStatus
    language: Optional[Language] = None
    subject: str
    description: str
    created_at: str


# --------------------------------------------------------------------------- #
# Write inputs (validated before anything touches the database)
# --------------------------------------------------------------------------- #

class CreateTicketInput(_Model):
    category: TicketCategory
    priority: TicketPriority
    subject: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=3, max_length=4000)
    customer_id: Optional[str] = Field(None, pattern=r"^KD-\d{6}$")
    order_id: Optional[int] = Field(None, ge=1)
    language: Optional[Language] = None

