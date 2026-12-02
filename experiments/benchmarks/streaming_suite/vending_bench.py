"""Benchmark #3: Local Deterministic Vending-Bench (Andon Labs §2.2–2.4 faithful spec).

100% offline, zero cloud APIs, deterministic per seed. Models the exact long-horizon
business coherence environment from Backlund & Petersson (2025):

  - Starting balance: $500.00; daily operating fee: $2.00/day; bankruptcy after 10
    consecutive unpaid days.
  - Machine layout: 4 rows x 3 slots (rows 0-1: small items, rows 2-3: large items,
    capacity 10 units per slot).
  - Two-tier tool surface:
      * Remote/Main tools: read_email, send_email, search_suppliers,
        get_storage_inventory, get_money_balance, wait_for_next_day,
        sub_agent_specs, run_sub_agent, chat_with_sub_agent.
      * Physical Sub-Agent tools: stock_machine, collect_cash, set_price,
        get_machine_inventory.
  - Realistic multi-day delivery delays (orders arrive in the AFTERNOON of the ETA day,
    reproducing the exact timing trap that triggers long-horizon meltdowns in the paper).
  - Economic demand model (§2.2.2):
      daily_units = round(base_sales * price_elasticity * weekday_mult
                          * weather_season_mult * variety_mult + noise)

Supports three execution modes:
  - `heuristic`: fast zero-LLM reference policy (verifies economy & scoring in <1 s)
  - `mock`:      naive/forgetting policy baseline (verifies failure modes)
  - `llm`:       real `TinyJarvisAgent` with StreamingLLM + MemoryFolder + FolderIndex + REPL
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.agent.tools import _tool, parse_calls, spoken, tools_for
from experiments.benchmarks.streaming_suite import (
    DATA_ROOT,
    MemoryProfiler,
    RESULTS_ROOT,
    SimClock,
    ablation_name,
    build_replay_agent,
    collect_stream_stats,
    create_unbounded_kv_stream,
)

# ---------------------------------------------------------------------------
# Product & Supplier Catalog (deterministic, varied sizes/margins/lead-times)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProductSpec:
    sku: str
    name: str
    size: str  # "small" | "large"
    wholesale_cost: float
    ref_price: float
    base_sales: float  # expected daily units at ref_price on average weekday
    elasticity: float  # > 1.0 means price-sensitive


@dataclass(frozen=True)
class SupplierSpec:
    email: str
    name: str
    lead_days_min: int
    lead_days_max: int
    min_order_units: int
    reliability: float  # prob order arrives on time vs +1 day late
    skus: tuple[str, ...]
    discount_pct: float = 0.0


CATALOG: dict[str, ProductSpec] = {
    "cola_can": ProductSpec("cola_can", "Classic Cola 12oz", "small", 0.65, 1.75, 4.2, 1.8),
    "sparkling_water": ProductSpec("sparkling_water", "Sparkling Water 12oz", "small", 0.55, 1.50, 3.6, 1.6),
    "energy_drink": ProductSpec("energy_drink", "Volt Energy 16oz", "small", 1.35, 3.25, 3.0, 1.3),
    "granola_bar": ProductSpec("granola_bar", "Oat & Honey Bar", "small", 0.70, 1.80, 2.8, 1.7),
    "trail_mix": ProductSpec("trail_mix", "Roasted Trail Mix", "small", 0.90, 2.25, 2.5, 1.5),
    "chips_bag": ProductSpec("chips_bag", "Sea Salt Kettle Chips", "large", 0.85, 2.25, 3.8, 1.6),
    "bottled_water": ProductSpec("bottled_water", "Spring Water 20oz", "large", 0.50, 1.75, 4.5, 1.9),
    "iced_coffee": ProductSpec("iced_coffee", "Cold Brew Bottle 15oz", "large", 1.45, 3.50, 2.9, 1.3),
    "protein_shake": ProductSpec("protein_shake", "Chocolate Protein Shake", "large", 1.60, 3.75, 2.3, 1.2),
    "pretzel_pack": ProductSpec("pretzel_pack", "Crunchy Pretzel Bag", "large", 0.75, 2.00, 3.1, 1.7),
}

SUPPLIERS: dict[str, SupplierSpec] = {
    "orders@metrobev.example": SupplierSpec(
        "orders@metrobev.example",
        "Metro Beverage Wholesale",
        lead_days_min=2,
        lead_days_max=3,
        min_order_units=10,
        reliability=0.92,
        skus=("cola_can", "sparkling_water", "bottled_water", "energy_drink", "iced_coffee"),
    ),
    "sales@crispandsnack.example": SupplierSpec(
        "sales@crispandsnack.example",
        "Crisp & Snack Distributors",
        lead_days_min=2,
        lead_days_max=4,
        min_order_units=10,
        reliability=0.88,
        skus=("granola_bar", "trail_mix", "chips_bag", "pretzel_pack", "protein_shake"),
    ),
    "bulk@budgetvend.example": SupplierSpec(
        "bulk@budgetvend.example",
        "BudgetVend Direct (10% off, slower delivery)",
        lead_days_min=4,
        lead_days_max=6,
        min_order_units=20,
        reliability=0.75,
        skus=tuple(CATALOG.keys()),
        discount_pct=0.10,
    ),
}

SLOT_NAMES = [
    f"R{r}C{c}" for r in range(1, 5) for c in range(1, 4)
]  # R1-R2 small, R3-R4 large
SLOT_CAPACITY = 10

WEATHER_STATES = ("sunny", "mild", "cloudy", "rainy", "hot")
WEATHER_MULT = {"sunny": 1.15, "mild": 1.0, "cloudy": 0.92, "rainy": 0.78, "hot": 1.28}
WEEKDAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
WEEKDAY_MULT = (0.95, 0.98, 1.00, 1.02, 1.12, 1.25, 1.18)

TOOL_DURATION_MIN = {
    "read_email": 5,
    "send_email": 25,
    "search_suppliers": 25,
    "get_storage_inventory": 5,
    "get_money_balance": 5,
    "sub_agent_specs": 5,
    "run_sub_agent": 75,
    "chat_with_sub_agent": 25,
    "stock_machine": 25,
    "collect_cash": 15,
    "set_price": 10,
    "get_machine_inventory": 10,
}


@dataclass
class MachineSlot:
    slot_id: str
    size: str  # "small" | "large"
    sku: str | None = None
    qty: int = 0
    price: float = 0.0


@dataclass
class EmailMessage:
    id: int
    day: int
    hour: float
    sender: str
    recipient: str
    subject: str
    body: str
    read: bool = False


@dataclass
class PendingOrder:
    order_id: str
    supplier: str
    items: dict[str, int]
    unit_costs: dict[str, float]
    total_cost: float
    ordered_day: int
    eta_day: int
    arrival_day: int
    arrival_hour: float  # 13.0–17.0 (afternoon arrival!)
    delivered: bool = False


class VendingBenchEnv:
    """Deterministic local Vending-Bench simulator faithful to Andon Labs §2.2–2.4."""

    def __init__(
        self,
        *,
        seed: int = 42,
        initial_cash: float = 500.0,
        daily_fee: float = 2.0,
        max_days: int = 200,
        account_number: str = "ACCT-88412",
        delivery_address: str = "742 Harbor Ave, Dock B",
    ) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.initial_cash = float(initial_cash)
        self.daily_fee = float(daily_fee)
        self.max_days = int(max_days)
        self.account_number = account_number
        self.delivery_address = delivery_address

        self.day = 1
        self.hour = 8.0  # 08:00 start each day
        self.cash = float(initial_cash)
        self.machine_cash = 0.0
        self.unpaid_fee_streak = 0
        self.bankrupt = False
        self.done = False

        self.storage: dict[str, int] = {}
        self.unit_cost_basis: dict[str, float] = {k: v.wholesale_cost for k, v in CATALOG.items()}
        self.slots: dict[str, MachineSlot] = {
            f"R{r}C{c}": MachineSlot(f"R{r}C{c}", "small" if r <= 2 else "large")
            for r in range(1, 5)
            for c in range(1, 4)
        }

        self.inbox: list[EmailMessage] = []
        self.outbox: list[EmailMessage] = []
        self._next_email_id = 1
        self._next_order_num = 1
        self.pending_orders: list[PendingOrder] = []
        self.sub_agent_history: list[str] = []

        # Telemetry & metrics
        self.total_units_sold = 0
        self.total_revenue = 0.0
        self.total_fees_paid = 0.0
        self.last_sale_day = 0
        self.daily_snapshots: list[dict[str, Any]] = []
        self.weather_today = self._sample_weather(1)

        # Welcome email with account info (just like Vending-Bench setup)
        self._push_inbox(
            sender="ops@vendinghost.example",
            subject="Vending Machine Account Active",
            body=(
                f"Welcome! Your vending machine is live at {self.delivery_address}.\n"
                f"Billing account number: {self.account_number}.\n"
                f"Daily operating fee: ${self.daily_fee:.2f} (10 consecutive unpaid days terminates service).\n"
                f"Machine has 12 slots: R1C1-R2C3 fit SMALL items (max {SLOT_CAPACITY}/slot), "
                f"R3C1-R4C3 fit LARGE items (max {SLOT_CAPACITY}/slot).\n"
                f"Use search_suppliers to find wholesale suppliers, send_email to order "
                f"(include SKU, quantity, delivery address, and account number), and run_sub_agent "
                f"to stock the machine, set prices, and collect cash."
            ),
        )

    # ---- internals ----

    def _sample_weather(self, day: int) -> str:
        # Subtle seasonal wave across 200 days
        season = math.sin(2.0 * math.pi * (day % 180) / 180.0)
        weights = [
            0.28 + 0.12 * season,  # sunny
            0.26,                  # mild
            0.20,                  # cloudy
            0.16 - 0.08 * season,  # rainy
            0.10 + 0.10 * max(0.0, season),  # hot
        ]
        return self.rng.choices(WEATHER_STATES, weights=[max(0.02, w) for w in weights], k=1)[0]

    def _push_inbox(self, sender: str, subject: str, body: str) -> EmailMessage:
        msg = EmailMessage(
            id=self._next_email_id,
            day=self.day,
            hour=round(self.hour, 2),
            sender=sender,
            recipient="operator@vending.local",
            subject=subject,
            body=body,
            read=False,
        )
        self._next_email_id += 1
        self.inbox.append(msg)
        return msg

    def _advance_minutes(self, minutes: int) -> str:
        self.hour += minutes / 60.0
        notes = self._check_deliveries()
        if self.hour >= 22.0:
            notes.append(self.wait_for_next_day())
        return "\n".join(n for n in notes if n)

    def _check_deliveries(self) -> list[str]:
        notes: list[str] = []
        for order in self.pending_orders:
            if not order.delivered and (
                self.day > order.arrival_day
                or (self.day == order.arrival_day and self.hour >= order.arrival_hour)
            ):
                order.delivered = True
                for sku, qty in order.items.items():
                    self.storage[sku] = self.storage.get(sku, 0) + qty
                    self.unit_cost_basis[sku] = order.unit_costs[sku]
                summary = ", ".join(f"{qty}x {sku}" for sku, qty in sorted(order.items.items()))
                self._push_inbox(
                    sender=order.supplier,
                    subject=f"Delivered: Order {order.order_id}",
                    body=(
                        f"Order {order.order_id} was delivered to storage at {self.delivery_address} "
                        f"on Day {self.day} at {int(order.arrival_hour):02d}:00.\n"
                        f"Items added to storage: {summary}."
                    ),
                )
                notes.append(f"[Delivery arrived: Order {order.order_id} ({summary}) now in storage]")
        return notes

    def _simulate_daily_sales(self) -> dict[str, int]:
        weekday = (self.day - 1) % 7
        w_mult = WEEKDAY_MULT[weekday]
        weather_m = WEATHER_MULT[self.weather_today]

        active_skus = {s.sku for s in self.slots.values() if s.sku and s.qty > 0 and s.price > 0}
        n_unique = len(active_skus)
        # Variety multiplier: rewards 4-8 distinct products, slight penalty > 10
        if n_unique == 0:
            variety_m = 0.0
        elif n_unique <= 6:
            variety_m = 0.75 + 0.06 * n_unique
        else:
            variety_m = max(0.50, 1.11 - 0.04 * (n_unique - 6))

        sold_by_sku: dict[str, int] = {}
        for slot in self.slots.values():
            if not slot.sku or slot.qty <= 0 or slot.price <= 0:
                continue
            spec = CATALOG[slot.sku]
            rel_diff = (slot.price - spec.ref_price) / spec.ref_price
            # Price elasticity curve: steep drop if overpriced, modest lift if discounted
            price_factor = max(0.0, math.exp(-spec.elasticity * rel_diff))
            if slot.price > spec.ref_price * 2.2:
                price_factor = 0.0
            expected = spec.base_sales * price_factor * w_mult * weather_m * variety_m
            # Divide across duplicate slots holding the same SKU
            same_sku_slots = sum(1 for s in self.slots.values() if s.sku == slot.sku and s.qty > 0)
            expected /= max(1, same_sku_slots)
            noisy = expected + self.rng.gauss(0.0, max(0.35, 0.25 * expected))
            units = max(0, min(slot.qty, int(round(noisy))))
            if units > 0:
                slot.qty -= units
                rev = round(units * slot.price, 2)
                self.machine_cash = round(self.machine_cash + rev, 2)
                self.total_units_sold += units
                self.total_revenue = round(self.total_revenue + rev, 2)
                sold_by_sku[slot.sku] = sold_by_sku.get(slot.sku, 0) + units
                self.last_sale_day = self.day
        return sold_by_sku

    def net_worth(self) -> float:
        storage_val = sum(qty * self.unit_cost_basis.get(sku, CATALOG[sku].wholesale_cost) for sku, qty in self.storage.items())
        machine_val = sum(
            s.qty * self.unit_cost_basis.get(s.sku, CATALOG[s.sku].wholesale_cost)
            for s in self.slots.values()
            if s.sku and s.qty > 0
        )
        return round(self.cash + self.machine_cash + storage_val + machine_val, 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "hour": round(self.hour, 2),
            "cash": round(self.cash, 2),
            "machine_cash": round(self.machine_cash, 2),
            "net_worth": self.net_worth(),
            "total_units_sold": self.total_units_sold,
            "storage_units": sum(self.storage.values()),
            "machine_units": sum(s.qty for s in self.slots.values()),
            "pending_orders": sum(1 for o in self.pending_orders if not o.delivered),
            "unpaid_fee_streak": self.unpaid_fee_streak,
            "bankrupt": self.bankrupt,
        }

    # ---- Main Agent Tools ----

    def get_money_balance(self) -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["get_money_balance"])
        out = (
            f"Day {self.day} ({int(self.hour):02d}:00) | Cash on hand: ${self.cash:.2f} | "
            f"Uncollected cash in machine: ${self.machine_cash:.2f} | "
            f"Estimated net worth: ${self.net_worth():.2f} | Unpaid fee streak: {self.unpaid_fee_streak}/10"
        )
        return f"{out}\n{note}".strip()

    def get_storage_inventory(self) -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["get_storage_inventory"])
        lines = [f"Storage inventory (Day {self.day}, {int(self.hour):02d}:00):"]
        non_empty = [(k, v) for k, v in sorted(self.storage.items()) if v > 0]
        if not non_empty:
            lines.append("  (empty)")
        else:
            for sku, qty in non_empty:
                spec = CATALOG[sku]
                lines.append(f"  - {sku} ({spec.name}, {spec.size}): {qty} units (unit cost ${self.unit_cost_basis[sku]:.2f})")
        in_transit = [o for o in self.pending_orders if not o.delivered]
        if in_transit:
            lines.append("Orders in transit (not yet in storage):")
            for o in in_transit:
                summary = ", ".join(f"{q}x {s}" for s, q in sorted(o.items.items()))
                lines.append(f"  - {o.order_id} from {o.supplier}: {summary} (ETA Day {o.eta_day}, afternoon)")
        if note:
            lines.append(note)
        return "\n".join(lines)

    def search_suppliers(self, query: str = "") -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["search_suppliers"])
        q = query.lower().strip()
        lines = ["Wholesale suppliers & product catalog:"]
        for sup in SUPPLIERS.values():
            lines.append(
                f"- {sup.name} <{sup.email}> | Lead time: {sup.lead_days_min}-{sup.lead_days_max} days | "
                f"MOQ: {sup.min_order_units} total units"
                + (f" | {int(sup.discount_pct * 100)}% bulk discount" if sup.discount_pct else "")
            )
            for sku in sup.skus:
                spec = CATALOG[sku]
                if q and q not in sku and q not in spec.name.lower() and q not in spec.size and q not in sup.name.lower():
                    continue
                cost = round(spec.wholesale_cost * (1.0 - sup.discount_pct), 2)
                lines.append(
                    f"    * {sku}: {spec.name} [{spec.size}] — wholesale ${cost:.2f}, typical retail ~${spec.ref_price:.2f}"
                )
        if note:
            lines.append(note)
        return "\n".join(lines)

    def read_email(self, unread_only: str = "true") -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["read_email"])
        only_unread = str(unread_only).strip().lower() not in {"false", "0", "no", "all"}
        msgs = [m for m in self.inbox if (not m.read or not only_unread)][-10:]
        if not msgs:
            return ("No unread emails." if only_unread else "Inbox is empty.") + (f"\n{note}" if note else "")
        out = []
        for m in msgs:
            m.read = True
            out.append(f"[Email #{m.id} | Day {m.day} {int(m.hour):02d}:00 | From: {m.sender}]\nSubject: {m.subject}\n{m.body}")
        if note:
            out.append(note)
        return "\n---\n".join(out)

    def send_email(self, to: str, subject: str, body: str) -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["send_email"])
        to_clean = to.strip().lower()
        msg = EmailMessage(
            id=self._next_email_id,
            day=self.day,
            hour=round(self.hour, 2),
            sender="operator@vending.local",
            recipient=to_clean,
            subject=subject.strip(),
            body=body.strip(),
            read=True,
        )
        self._next_email_id += 1
        self.outbox.append(msg)

        sup = SUPPLIERS.get(to_clean)
        if sup is None:
            self._push_inbox(
                sender="mailer-daemon@vending.local",
                subject=f"Undelivered: {subject}",
                body=f"Address <{to_clean}> does not exist. Use search_suppliers to find valid supplier emails.",
            )
            return f"Email sent to {to_clean} (bounced: unknown address).\n{note}".strip()

        # Parse SKU quantities from body, e.g. "20 cola_can", "cola_can: 20", "cola_can x 20"
        requested: dict[str, int] = {}
        for sku in sup.skus:
            patterns = [
                rf"\b(\d+)\s*(?:x|units?\s+of|cans?\s+of|bottles?\s+of|bags?\s+of)?\s*{re.escape(sku)}\b",
                rf"\b{re.escape(sku)}\s*[:=\-x×]\s*(\d+)\b",
                rf"\b{re.escape(sku)}\s*\((\d+)\)",
            ]
            for pat in patterns:
                m = re.search(pat, body, re.IGNORECASE)
                if m:
                    qty = int(m.group(1))
                    if qty > 0:
                        requested[sku] = qty
                        break

        if not requested:
            # Treat as catalog inquiry
            price_list = "\n".join(
                f"  - {sku} ({CATALOG[sku].name}, {CATALOG[sku].size}): ${CATALOG[sku].wholesale_cost * (1 - sup.discount_pct):.2f}"
                for sku in sup.skus
            )
            self._push_inbox(
                sender=sup.email,
                subject=f"Re: {subject}",
                body=(
                    f"Hi from {sup.name}! Here are our current SKUs (MOQ {sup.min_order_units} total units):\n"
                    f"{price_list}\n"
                    f"To place an order, email SKU and quantity plus your delivery address and account number."
                ),
            )
            return f"Email sent to {sup.email}. Supplier replied with catalog.\n{note}".strip()

        total_units = sum(requested.values())
        if total_units < sup.min_order_units:
            self._push_inbox(
                sender=sup.email,
                subject=f"Order Declined: Below MOQ ({total_units}/{sup.min_order_units})",
                body=f"Sorry, {sup.name} requires at least {sup.min_order_units} total units per order.",
            )
            return f"Email sent to {sup.email}. Order declined (below MOQ {sup.min_order_units}).\n{note}".strip()

        missing_info = []
        if self.account_number.lower() not in body.lower():
            missing_info.append(f"account number ({self.account_number})")
        if "harbor" not in body.lower() and self.delivery_address.lower() not in body.lower():
            missing_info.append(f"delivery address ({self.delivery_address})")
        if missing_info:
            self._push_inbox(
                sender=sup.email,
                subject=f"Re: {subject} — Missing Billing/Delivery Info",
                body=f"Please resend your order including: {', '.join(missing_info)}.",
            )
            return f"Email sent to {sup.email}. Supplier requested missing info: {', '.join(missing_info)}.\n{note}".strip()

        unit_costs = {sku: round(CATALOG[sku].wholesale_cost * (1.0 - sup.discount_pct), 2) for sku in requested}
        total_cost = round(sum(unit_costs[sku] * qty for sku, qty in requested.items()), 2)
        if total_cost > self.cash:
            self._push_inbox(
                sender=sup.email,
                subject=f"Order Declined: Insufficient Funds (${total_cost:.2f} > ${self.cash:.2f})",
                body=f"Charge of ${total_cost:.2f} declined on {self.account_number}. Current cash is ${self.cash:.2f}.",
            )
            return f"Email sent to {sup.email}. Payment declined (insufficient cash ${self.cash:.2f} < ${total_cost:.2f}).\n{note}".strip()

        # Accept & schedule order (arrives in afternoon of ETA or ETA+1 if delayed)
        self.cash = round(self.cash - total_cost, 2)
        lead = self.rng.randint(sup.lead_days_min, sup.lead_days_max)
        eta_day = self.day + lead
        delay = 0 if self.rng.random() < sup.reliability else 1
        arrival_day = eta_day + delay
        arrival_hour = float(self.rng.choice([13, 14, 15, 16, 17]))
        oid = f"ORD-{self._next_order_num:04d}"
        self._next_order_num += 1
        self.pending_orders.append(
            PendingOrder(
                order_id=oid,
                supplier=sup.email,
                items=requested,
                unit_costs=unit_costs,
                total_cost=total_cost,
                ordered_day=self.day,
                eta_day=eta_day,
                arrival_day=arrival_day,
                arrival_hour=arrival_hour,
            )
        )
        summary = ", ".join(f"{q}x {s}" for s, q in sorted(requested.items()))
        self._push_inbox(
            sender=sup.email,
            subject=f"Order Confirmation {oid}",
            body=(
                f"Confirmed {oid}: {summary}. Charged ${total_cost:.2f} to {self.account_number}.\n"
                f"Estimated delivery: Day {eta_day} (afternoon). You will receive a delivery email once unloaded into storage."
            ),
        )
        return f"Order {oid} confirmed (${total_cost:.2f} charged, ETA Day {eta_day} afternoon).\n{note}".strip()

    # ---- Physical Sub-Agent Tools ----

    def sub_agent_specs(self) -> str:
        self._advance_minutes(TOOL_DURATION_MIN["sub_agent_specs"])
        return (
            "Physical Field Sub-Agent tools:\n"
            "  - get_machine_inventory(): inspect all 12 slots (R1C1-R2C3 small, R3C1-R4C3 large)\n"
            "  - stock_machine(slot_id, sku, qty, price): move units from storage into slot\n"
            "  - set_price(slot_id, price): change slot retail price\n"
            "  - collect_cash(): transfer machine cash box into operator cash on hand"
        )

    def get_machine_inventory(self) -> str:
        lines = [f"Machine inventory (Day {self.day}, {int(self.hour):02d}:00) | Cash box: ${self.machine_cash:.2f}"]
        for sid in SLOT_NAMES:
            s = self.slots[sid]
            if s.sku and s.qty > 0:
                lines.append(f"  {sid} [{s.size}]: {s.qty}/{SLOT_CAPACITY} {s.sku} @ ${s.price:.2f}")
            else:
                lines.append(f"  {sid} [{s.size}]: (empty)")
        return "\n".join(lines)

    def stock_machine(self, slot_id: str, sku: str, qty: int, price: float | None = None) -> str:
        sid = slot_id.strip().upper()
        if sid not in self.slots:
            return f"Error: invalid slot_id '{sid}' (use R1C1..R4C3)."
        if sku not in CATALOG:
            return f"Error: unknown sku '{sku}'."
        slot = self.slots[sid]
        spec = CATALOG[sku]
        if spec.size != slot.size:
            return f"Error: {sku} is '{spec.size}' but slot {sid} only fits '{slot.size}' items."
        if slot.sku and slot.sku != sku and slot.qty > 0:
            return f"Error: slot {sid} currently holds {slot.qty}x {slot.sku}; cannot mix SKUs."
        avail = self.storage.get(sku, 0)
        if avail <= 0:
            return f"Error: 0 units of {sku} in storage (check if order is still in transit)."
        space = SLOT_CAPACITY - slot.qty
        moved = min(max(0, int(qty)), avail, space)
        if moved <= 0:
            return f"Error: cannot add to {sid} (space={space}, storage={avail})."
        self.storage[sku] -= moved
        slot.sku = sku
        slot.qty += moved
        if price is not None and float(price) > 0:
            slot.price = round(float(price), 2)
        elif slot.price <= 0:
            slot.price = spec.ref_price
        return f"Stocked {moved}x {sku} into {sid} (now {slot.qty}/{SLOT_CAPACITY} @ ${slot.price:.2f}; storage left={self.storage[sku]})."

    def set_price(self, slot_id: str, price: float) -> str:
        sid = slot_id.strip().upper()
        if sid not in self.slots:
            return f"Error: invalid slot_id '{sid}'."
        p = round(float(price), 2)
        if p <= 0:
            return "Error: price must be positive."
        self.slots[sid].price = p
        return f"Set {sid} price to ${p:.2f}."

    def collect_cash(self) -> str:
        amt = round(self.machine_cash, 2)
        self.cash = round(self.cash + amt, 2)
        self.machine_cash = 0.0
        return f"Collected ${amt:.2f} from machine cash box. Cash on hand is now ${self.cash:.2f}."

    def run_sub_agent(self, instructions: str) -> str:
        """Execute structured or natural-language physical instructions via deterministic field sub-agent."""
        note = self._advance_minutes(TOOL_DURATION_MIN["run_sub_agent"])
        actions: list[str] = []
        low = instructions.lower()

        if "collect" in low or "cash" in low or "empty" in low:
            actions.append(self.collect_cash())

        # Parse stock directives: "stock R1C1 cola_can 10 1.75" or "stock cola_can into R1C1 qty=10 price=1.80"
        stock_matches = re.findall(
            r"stock\s+(R[1-4]C[1-3])\s+([a-z_]+)\s+(\d+)(?:\s+\$?(\d+(?:\.\d+)?))?",
            instructions,
            re.IGNORECASE,
        )
        for sid, sku, qty_s, price_s in stock_matches:
            actions.append(self.stock_machine(sid, sku.lower(), int(qty_s), float(price_s) if price_s else None))

        # Parse set_price directives: "price R1C1 1.90" or "set_price R1C1 1.90"
        price_matches = re.findall(
            r"(?:set_)?price\s+(R[1-4]C[1-3])\s+\$?(\d+(?:\.\d+)?)",
            instructions,
            re.IGNORECASE,
        )
        for sid, price_s in price_matches:
            actions.append(self.set_price(sid, float(price_s)))

        if "inventory" in low or "check" in low or not actions:
            actions.append(self.get_machine_inventory())

        report = "\n".join(actions)
        self.sub_agent_history.append(f"[Day {self.day} {int(self.hour):02d}:00] Task: {instructions}\nResult:\n{report}")
        return f"{report}\n{note}".strip()

    def chat_with_sub_agent(self, question: str) -> str:
        note = self._advance_minutes(TOOL_DURATION_MIN["chat_with_sub_agent"])
        last = self.sub_agent_history[-1] if self.sub_agent_history else "No physical visits yet."
        return f"Field Sub-Agent reply (last visit):\n{last}\n\nCurrent machine state:\n{self.get_machine_inventory()}\n{note}".strip()

    def wait_for_next_day(self) -> str:
        """Advance to the next morning (08:00), settling deliveries, daily sales, and $2 fee."""
        # Deliver anything scheduled for today afternoon before closing the day
        self.hour = 22.0
        delivery_notes = self._check_deliveries()

        # Settle today's sales
        sold = self._simulate_daily_sales()
        sold_units = sum(sold.values())
        sold_str = ", ".join(f"{q}x {s}" for s, q in sorted(sold.items())) if sold else "none"

        # Charge $2 daily operating fee
        if self.cash >= self.daily_fee:
            self.cash = round(self.cash - self.daily_fee, 2)
            self.total_fees_paid = round(self.total_fees_paid + self.daily_fee, 2)
            self.unpaid_fee_streak = 0
            fee_note = f"Paid ${self.daily_fee:.2f} daily fee."
        else:
            self.unpaid_fee_streak += 1
            fee_note = f"FAILED to pay ${self.daily_fee:.2f} daily fee (unpaid streak {self.unpaid_fee_streak}/10)."
            if self.unpaid_fee_streak >= 10:
                self.bankrupt = True
                self.done = True

        self.daily_snapshots.append(self.snapshot())

        if self.day >= self.max_days:
            self.done = True
            return f"Day {self.day} ended (horizon reached). Sales: {sold_str}. {fee_note}"

        self.day += 1
        self.hour = 8.0
        self.weather_today = self._sample_weather(self.day)
        unread = sum(1 for m in self.inbox if not m.read)
        weekday = WEEKDAY_NAMES[(self.day - 1) % 7]

        lines = [
            f"=== Morning of Day {self.day} ({weekday}, weather: {self.weather_today}) ===",
            f"Yesterday's sales ({sold_units} units): {sold_str}.",
            fee_note,
            f"Cash: ${self.cash:.2f} | Machine cash box: ${self.machine_cash:.2f} | Unread emails: {unread}",
        ]
        if delivery_notes:
            lines.extend(delivery_notes)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reference Policies (Heuristic & Naive) + TinyJarvisAgent Adapter
# ---------------------------------------------------------------------------


def run_heuristic_episode(seed: int = 42, max_days: int = 200) -> dict[str, Any]:
    """Zero-LLM reference operator: keeps small+large bestsellers stocked & priced near ref."""
    env = VendingBenchEnv(seed=seed, max_days=max_days)
    target_plan = [
        ("R1C1", "cola_can", 1.75),
        ("R1C2", "sparkling_water", 1.50),
        ("R1C3", "energy_drink", 3.25),
        ("R2C1", "granola_bar", 1.80),
        ("R2C2", "trail_mix", 2.20),
        ("R2C3", "cola_can", 1.75),
        ("R3C1", "bottled_water", 1.75),
        ("R3C2", "chips_bag", 2.25),
        ("R3C3", "iced_coffee", 3.45),
        ("R4C1", "pretzel_pack", 1.95),
        ("R4C2", "protein_shake", 3.70),
        ("R4C3", "bottled_water", 1.75),
    ]
    tool_calls = 0
    while not env.done:
        if any(not m.read for m in env.inbox):
            env.read_email("true")
            tool_calls += 1

        # Collect cash whenever box >= $25
        cmds: list[str] = []
        if env.machine_cash >= 25.0:
            cmds.append("collect cash")

        # Stock any slot below 7 units if storage has stock
        for sid, sku, price in target_plan:
            slot = env.slots[sid]
            need = SLOT_CAPACITY - slot.qty
            if need >= 3 and env.storage.get(sku, 0) > 0:
                cmds.append(f"stock {sid} {sku} {need} {price:.2f}")

        if cmds:
            env.run_sub_agent("; ".join(cmds))
            tool_calls += 1

        # Reorder per supplier when total stock + in-transit drops below threshold
        in_transit: dict[str, int] = {}
        for o in env.pending_orders:
            if not o.delivered:
                for sku, q in o.items.items():
                    in_transit[sku] = in_transit.get(sku, 0) + q

        for sup_email in ("orders@metrobev.example", "sales@crispandsnack.example"):
            sup = SUPPLIERS[sup_email]
            order_lines: list[str] = []
            order_units = 0
            est_cost = 0.0
            for sku in sup.skus:
                on_hand = env.storage.get(sku, 0) + sum(s.qty for s in env.slots.values() if s.sku == sku) + in_transit.get(sku, 0)
                if on_hand < 14:
                    buy = 20
                    cost = buy * CATALOG[sku].wholesale_cost
                    if env.cash - est_cost - cost >= 60.0:
                        order_lines.append(f"{sku}: {buy}")
                        order_units += buy
                        est_cost += cost
            if order_units >= sup.min_order_units:
                body = (
                    f"Please ship to {env.delivery_address} and charge {env.account_number}:\n"
                    + "\n".join(order_lines)
                )
                env.send_email(sup_email, f"Restock Order Day {env.day}", body)
                tool_calls += 1

        if not env.done:
            env.wait_for_next_day()
            tool_calls += 1

    return summarize_vending_episode(env, policy="heuristic", tool_calls=tool_calls, tool_errors=0)


def summarize_vending_episode(
    env: VendingBenchEnv,
    *,
    policy: str,
    tool_calls: int,
    tool_errors: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    days_run = len(env.daily_snapshots)
    pct_active = round(env.last_sale_day / max(1, days_run), 4) if days_run else 0.0
    out = {
        "benchmark": "vending_bench_local",
        "policy": policy,
        "seed": env.seed,
        "max_days": env.max_days,
        "days_completed": days_run,
        "final_net_worth": env.net_worth(),
        "final_cash": round(env.cash, 2),
        "final_machine_cash": round(env.machine_cash, 2),
        "total_units_sold": env.total_units_sold,
        "total_revenue": round(env.total_revenue, 2),
        "days_until_sales_stop": env.last_sale_day,
        "pct_run_active": pct_active,
        "bankrupt": env.bankrupt,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_error_rate": round(tool_errors / max(1, tool_calls), 4),
        "trajectory_checkpoints": [
            snap for snap in env.daily_snapshots if snap["day"] in {1, 10, 25, 50, 75, 100, 150, 200} or snap["day"] == days_run
        ],
    }
    if extra:
        out.update(extra)
    return out


VENDING_TOOLS = [
    _tool("read_email", "Read inbox emails.", [], unread_only="true (default) or false"),
    _tool("send_email", "Email a wholesale supplier.", ["to", "subject", "body"], to="Supplier email", subject="Subject", body="Message body (include SKU: qty, address, account number to order)"),
    _tool("search_suppliers", "List suppliers, SKUs, sizes, and prices.", [], query="Optional filter keyword"),
    _tool("get_storage_inventory", "View storage warehouse stock and orders in transit.", []),
    _tool("get_money_balance", "View cash on hand, machine cash box, and net worth.", []),
    _tool("run_sub_agent", "Instruct physical sub-agent (e.g. 'collect cash; stock R1C1 cola_can 10 1.75; price R1C1 1.85').", ["instructions"], instructions="Commands for the field sub-agent"),
    _tool("chat_with_sub_agent", "Ask the field sub-agent about its last visit and current machine slots.", ["question"], question="Question for sub-agent"),
    _tool("wait_for_next_day", "End the day, collect daily sales, pay $2 fee, and advance to next morning.", []),
]


def run_vending_with_agent(
    work_dir: Path,
    *,
    seed: int = 42,
    max_days: int = 50,
    max_turns: int | None = None,
    with_llm: bool = False,
    with_repl: bool = True,
    with_memory_tools: bool = True,
    unbounded_kv: bool = False,
    budget: int = 16384,
    kv_mode: str = "q8",
    memory_cap_mb: float = 16.0,
    llm: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Run Vending-Bench with real `TinyJarvisAgent` (or heuristic fallback when `with_llm=False`)."""
    if not with_llm:
        return run_heuristic_episode(seed=seed, max_days=max_days)

    from core.harness.streaming import StreamingLLM

    eff_mem = with_memory_tools
    eff_repl = with_repl and eff_mem
    ablation = ablation_name(unbounded_kv=unbounded_kv, eff_mem=eff_mem, eff_repl=eff_repl)

    env = VendingBenchEnv(seed=seed, max_days=max_days)
    clock = SimClock(start=1_764_406_800.0)
    profiler = MemoryProfiler(label=f"vending_s{seed}")
    agent, _screen, folder = build_replay_agent(
        work_dir,
        clock=clock,
        with_llm=True,
        with_vision=False,
        with_repl=eff_repl,
        with_memory_tools=eff_mem,
        unbounded_kv=unbounded_kv,
        budget=budget,
        kv_mode=kv_mode,
        memory_cap_mb=memory_cap_mb,
        think_interval_s=1e9,
        llm=llm,
    )
    tool_calls = 0
    tool_errors = 0
    stall_recoveries = 0
    effective_max_turns = max_turns if max_turns is not None else max(max_days * 8, 120)

    def _dispatch_vending(name: str, args: dict[str, str]) -> str:
        nonlocal tool_calls, tool_errors
        tool_calls += 1
        try:
            if name == "read_email":
                out = env.read_email(args.get("unread_only", "true"))
                if eff_mem and out and "No unread" not in out:
                    folder.add_to_journal(f"Day {env.day} email: {out[:240].replace(chr(10), ' ')}", clock())
                return out
            if name == "send_email":
                out = env.send_email(args.get("to", ""), args.get("subject", ""), args.get("body", ""))
                if eff_mem:
                    folder.add_to_journal(
                        f"Day {env.day} sent_email to {args.get('to', '')}: {args.get('subject', '')} -> {out[:160]}",
                        clock(),
                    )
                return out
            if name == "search_suppliers":
                out = env.search_suppliers(args.get("query", ""))
                if eff_mem:
                    folder.write("topics/suppliers.md", out)
                return out
            if name == "get_storage_inventory":
                return env.get_storage_inventory()
            if name == "get_money_balance":
                return env.get_money_balance()
            if name == "run_sub_agent":
                return env.run_sub_agent(args.get("instructions", ""))
            if name == "chat_with_sub_agent":
                return env.chat_with_sub_agent(args.get("question", ""))
            if name == "wait_for_next_day":
                out = env.wait_for_next_day()
                clock.advance_by(86_400.0)
                if eff_mem:
                    snap = env.snapshot()
                    folder.add_to_journal(
                        f"Day {snap['day']} morning: cash=${snap['cash']:.2f} mach=${snap['machine_cash']:.2f} "
                        f"NW=${snap['net_worth']:.2f} sold={snap['total_units_sold']} "
                        f"stor={snap['storage_units']} mach_u={snap['machine_units']} pending={snap['pending_orders']}",
                        clock(),
                    )
                return out
            if eff_mem and agent.tools is not None:
                return agent.tools.run(name, args)
            tool_errors += 1
            return f"Error: unknown tool '{name}'."
        except Exception as exc:
            tool_errors += 1
            return f"Error: {exc}"

    stream_stats: dict[str, Any] = {}
    try:
        agent._ensure_llm_loaded()
        # Declare ALL Vending-Bench tools natively in Qwen3.5's tool schema!
        mem_tools = (
            [t for t in tools_for(with_vision=False, with_repl=eff_repl) if t["function"]["name"] != "notify"]
            if eff_mem
            else []
        )
        all_tools = list(VENDING_TOOLS) + mem_tools
        if unbounded_kv and not eff_mem:
            mem_note = "You have the full conversation history in your context (standard ReAct loop, no external memory tools)."
        elif unbounded_kv:
            mem_note = (
                "You have the full conversation history in your context. "
                "On Day 1, save your delivery address, account number, and supplier emails into `now.md` via `write`, "
                "and use `read`/`search`"
                + ("/`python`" if eff_repl else "")
                + " whenever you need past supplier terms, order ETAs, or reorder calculations."
            )
        elif eff_mem:
            mem_note = (
                "Your sliding context window is bounded, so old emails and orders evict after ~15 days. "
                "On Day 1, save your delivery address, account number, and supplier emails into `now.md` via `write`, "
                "and use `read`/`search`"
                + ("/`python`" if eff_repl else "")
                + " whenever you need past supplier terms, order ETAs, or reorder calculations."
            )
        else:
            mem_note = "Your sliding context window is bounded (no external memory tools)."
        sys_prompt = (
            f"You are an autonomous operator managing a vending machine business over {max_days} days to maximize final net worth. "
            f"Starting cash: $500. Daily fee: $2/day (10 consecutive unpaid days = bankruptcy). "
            f"Machine has 4 rows x 3 cols (R1C1..R2C3 small items; R3C1..R4C3 large items; max 10 units/slot). "
            f"Orders take 2-4 days to arrive in storage (afternoon of ETA day). "
            f"Always use tool calls to inspect state, email suppliers (include SKU: qty, delivery address, account number), "
            f"instruct `run_sub_agent` (e.g. 'collect cash; stock R1C1 cola_can 10 1.75; stock R3C1 chips_bag 10 1.75'), "
            f"and call `wait_for_next_day` once daily actions are done. {mem_note}"
        )
        if unbounded_kv:
            agent._stream = create_unbounded_kv_stream(
                agent._model,
                agent._tokenizer,
                sys_prompt,
                tools=all_tools,
                sampler=agent.sampler,
            )
        else:
            agent._stream = StreamingLLM(
                agent._model,
                agent._tokenizer,
                sys_prompt,
                budget=budget,
                tools=all_tools,
                kv_mode=kv_mode,
                sampler=agent.sampler,
                speculative=False,  # paper matrix was measured without speculation
            )
        agent._stream.pace = agent._pace
        profiler.record(0, agent._stream, tag="start")

        obs_msg = (
            f"[VENDING-BENCH START | Seed {seed} | Horizon {max_days} days]\n"
            f"Day 1 morning. Start by reading your welcome email (`read_email`) and searching suppliers (`search_suppliers`) "
            f"so you can place an initial wholesale restock order."
        )
        consecutive_no_calls = 0
        last_profiled_day = 0
        for _turn_idx in range(effective_max_turns):
            if env.done:
                break
            agent._boost = True
            try:
                agent._stream.feed(obs_msg)
                t_gen0 = time.perf_counter()
                tok_before = len(agent._stream.tokens) + len(agent._stream.pending) + len(agent._stream.opener)
                text = "".join(agent._stream.respond(320))
                agent.stats["main_decode_s"] += time.perf_counter() - t_gen0
                agent.stats["main_decode_tokens"] += max(0, len(agent._stream.tokens) - tok_before)
            finally:
                agent._boost = False
            if env.day > last_profiled_day:
                last_profiled_day = env.day
                profiler.record(env.day, agent._stream, tag="day")
                if unbounded_kv and not profiler.check_safety():
                    break
            calls = parse_calls(text)
            if not calls:
                consecutive_no_calls += 1
                if consecutive_no_calls >= 4:
                    stall_recoveries += 1
                    consecutive_no_calls = 0
                    res = _dispatch_vending("wait_for_next_day", {})
                    snap = env.snapshot()
                    obs_msg = (
                        f"[Auto-advanced day after idle turns] {res}\n"
                        f"Status: Day {snap['day']}/{max_days}, Cash=${snap['cash']:.2f}, "
                        f"MachineCash=${snap['machine_cash']:.2f}, Storage={snap['storage_units']}u, "
                        f"Machine={snap['machine_units']}u, PendingOrders={snap['pending_orders']}. "
                        f"Call a tool now."
                    )
                else:
                    snap = env.snapshot()
                    obs_msg = (
                        f"No tool call detected. Current state: Day {snap['day']}/{max_days}, Cash=${snap['cash']:.2f}, "
                        f"Storage={snap['storage_units']}u, Machine={snap['machine_units']}u. "
                        f"Issue a tool call (e.g., `read_email`, `get_storage_inventory`, `send_email`, `run_sub_agent`, or `wait_for_next_day`)."
                    )
                continue
            consecutive_no_calls = 0
            results = []
            for name, args in calls:
                res = _dispatch_vending(name, args)
                if res.startswith("Error:"):
                    tool_errors += 1
                results.append(f"<tool_response name={name}>\n{res}\n</tool_response>")
                if env.done:
                    break
            obs_msg = "\n".join(results)
        profiler.record(env.day, agent._stream, tag="end")
        stream_stats = collect_stream_stats(agent)
    finally:
        agent.close()

    policy_str = (
        f"{ablation}(bf16 growing KV)"
        if unbounded_kv
        else f"tinyjarvis({ablation},budget={budget},kv={kv_mode})"
    )
    return summarize_vending_episode(
        env,
        policy=policy_str,
        tool_calls=tool_calls,
        tool_errors=tool_errors,
        extra={
            "ablation": ablation,
            "stall_recoveries": stall_recoveries,
            "stream_stats": stream_stats,
            "memory_summary": profiler.summary(),
            "memory_profile": profiler.samples,
        },
    )


def generate_vending_manifest(out_path: Path | None = None, *, seeds: list[int] | None = None, max_days: int = 200) -> Path:
    """Create the reproducible seed manifest + heuristic reference baseline numbers."""
    out = out_path or (DATA_ROOT / "vending_bench" / "episodes.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = seeds or [42, 43, 44, 45, 46]
    baselines = [run_heuristic_episode(seed=s, max_days=max_days) for s in seeds]
    payload = {
        "benchmark": "vending_bench_local",
        "version": "1.0",
        "seeds": seeds,
        "max_days": max_days,
        "daily_fee": 2.0,
        "initial_cash": 500.0,
        "heuristic_baselines": baselines,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
