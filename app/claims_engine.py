"""Read-only SQLite access and deterministic motor insurance claim calculation engine."""
from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

from config import DATA_DIR, REGION_WEST_3_CITIES, SCENARIO_DATE


def _parse_date(val: str) -> date:
    return date.fromisoformat(str(val).strip()[:10])


def completed_months(start: date, end: date) -> int:
    """Completed calendar months between vehicle registration date and loss date."""
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    return max(0, months)


def wording_version_for_start_date(start_date_str: str) -> str:
    """Policy start date determines wording version (v3, v4, or v5)."""
    d = _parse_date(start_date_str)
    if d < date(2026, 10, 1):
        return "v3"
    if d < date(2026, 12, 15):
        return "v4"
    return "v5"


def wording_filename(version: str) -> str:
    return {
        "v3": "02_Policy_Wording_Private_Car_v3.pdf",
        "v4": "01_Policy_Wording_Private_Car_v4.pdf",
        "v5": "15_Policy_Wording_Private_Car_v5.pdf",
    }.get(version, "01_Policy_Wording_Private_Car_v4.pdf")


def metal_depreciation_rate(age_months: int) -> float:
    """Metal depreciation schedule by completed months (Schedule A)."""
    if age_months <= 6:
        return 0.00
    if age_months <= 12:
        return 0.05
    if age_months <= 24:
        return 0.10
    if age_months <= 36:
        return 0.15
    if age_months <= 48:
        return 0.25
    if age_months <= 60:
        return 0.35
    if age_months <= 120:
        return 0.40
    return 0.50


def part_depreciation_rate(material: str, version: str, age_months: int, nil_dep_active: bool) -> float:
    mat = (material or "").strip().lower()
    if mat in ("tyre", "tyres", "tube", "tubes", "battery", "batteries"):
        # Nil Depreciation NEVER covers tyres, tubes, or batteries (Addon Wording clause N2)
        return 0.50
    if nil_dep_active:
        return 0.00
    if mat in ("rubber", "nylon", "plastic"):
        return 0.50 if version == "v3" else 0.40
    if mat in ("fibreglass", "fiberglass"):
        return 0.30
    if mat == "glass":
        return 0.00
    if mat == "metal":
        return metal_depreciation_rate(age_months)
    return 0.00


def compulsory_deductible(engine_cc: int, version: str) -> int:
    if version == "v3":
        return 1000 if engine_cc <= 1500 else 2000
    return 1500 if engine_cc <= 1500 else 2500


@dataclass
class PayableBreakdown:
    claim_no: str
    policy_no: str
    version: str
    wording_file: str
    age_months: int
    nil_dep_owned: bool
    nil_dep_active: bool
    prior_claim_count: int
    consumables_owned: bool
    engine_protect_owned: bool
    parts_gross: float
    depreciation_total: float
    parts_net: float
    labour_total: float
    consumables_gross: float
    consumables_payable: float
    compulsory_deductible: int
    voluntary_deductible: int
    is_total_loss: bool
    idv: float
    payable: int
    sources: list[str]
    notes: list[str]


class ClaimsDB:
    """Strictly read-only SQLite interface for LaneSure's claims database."""

    def __init__(self, data_dir: str = DATA_DIR) -> None:
        self.db_path = os.path.join(data_dir, "database", "lanesure_claims.db")

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> Optional[dict[str, Any]]:
        if not sql.strip().lower().startswith("select"):
            raise ValueError("Only SELECT queries are permitted.")
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row else None

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        if not sql.strip().lower().startswith("select"):
            raise ValueError("Only SELECT queries are permitted.")
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_customer(self, customer_id: str) -> Optional[dict[str, Any]]:
        return self.query_one("SELECT * FROM customers WHERE customer_id = ?", (customer_id,))

    def get_policy(self, policy_no: str) -> Optional[dict[str, Any]]:
        return self.query_one("SELECT * FROM policies WHERE policy_no = ?", (policy_no,))

    def get_claim_bundle(self, claim_no: str) -> Optional[dict[str, Any]]:
        claim = self.query_one("SELECT * FROM claims WHERE claim_no = ?", (claim_no,))
        if not claim:
            return None
        policy = self.query_one("SELECT * FROM policies WHERE policy_no = ?", (claim["policy_no"],))
        customer = self.query_one("SELECT * FROM customers WHERE customer_id = ?", (policy["customer_id"],)) if policy else None
        items = self.query_all("SELECT * FROM claim_items WHERE claim_no = ?", (claim_no,))
        surveys = self.query_all("SELECT * FROM surveys WHERE claim_no = ?", (claim_no,))
        payments = self.query_all("SELECT * FROM payments WHERE claim_no = ?", (claim_no,))
        garage = self.query_one("SELECT * FROM garages WHERE garage_id = ?", (claim["garage_id"],)) if claim.get("garage_id") else None
        return {
            "claim": claim,
            "policy": policy,
            "customer": customer,
            "items": items,
            "surveys": surveys,
            "payments": payments,
            "garage": garage,
        }

    def get_customer_claims(self, customer_id: str) -> list[dict[str, Any]]:
        return self.query_all(
            """
            SELECT c.*, p.make, p.model, p.registration_no
            FROM claims c
            JOIN policies p ON c.policy_no = p.policy_no
            WHERE p.customer_id = ?
            ORDER BY c.loss_date DESC
            """,
            (customer_id,),
        )

    def get_garage(self, garage_id: str) -> Optional[dict[str, Any]]:
        return self.query_one("SELECT * FROM garages WHERE garage_id = ?", (garage_id,))

    def count_claims_waiting_for_manager(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS cnt FROM claims WHERE status = 'referred'")
        return int(row["cnt"]) if row else 0

    def count_settled_claims_in_city(self, city: str) -> int:
        row = self.query_one(
            "SELECT COUNT(*) AS cnt FROM claims WHERE status = 'settled' AND LOWER(loss_city) = LOWER(?)",
            (city,),
        )
        return int(row["cnt"]) if row else 0

    def compute_payable(self, claim_no: str) -> Optional[PayableBreakdown]:
        """Deterministic Python claims calculator implementing LaneSure policy & add-on rules."""
        bundle = self.get_claim_bundle(claim_no)
        if not bundle or not bundle["policy"]:
            return None

        claim = bundle["claim"]
        policy = bundle["policy"]
        items = bundle["items"]

        version = wording_version_for_start_date(policy["start_date"])
        w_file = wording_filename(version)
        age_m = completed_months(_parse_date(policy["registration_date"]), _parse_date(claim["loss_date"]))

        addons = {a.strip().upper() for a in (policy.get("addons") or "").split(",") if a.strip()}
        nil_dep_owned = "ZD" in addons
        con_owned = "CON" in addons
        ep_owned = "EP" in addons

        # Count prior non-rejected claims on the same policy before this claim's loss_date
        prior_rows = self.query_all(
            """
            SELECT claim_no, loss_date, status
            FROM claims
            WHERE policy_no = ? AND claim_no != ? AND status NOT IN ('rejected')
              AND loss_date <= ?
            """,
            (policy["policy_no"], claim_no, claim["loss_date"]),
        )
        # Keep only strictly earlier claims (or earlier claim_no on same day)
        prior_count = sum(
            1 for r in prior_rows
            if r["loss_date"] < claim["loss_date"] or (r["loss_date"] == claim["loss_date"] and r["claim_no"] < claim_no)
        )
        # Nil Depreciation applies only to the first 2 claims in a policy year (Addon Wording clause N2)
        nil_dep_active = nil_dep_owned and prior_count < 2

        parts_gross = 0.0
        depreciation_total = 0.0
        labour_total = 0.0
        consumables_gross = 0.0
        notes: list[str] = []

        for item in items:
            mat = (item.get("material") or "").strip().lower()
            cat = (item.get("category") or "").strip().lower()
            p_cost = float(item.get("part_cost") or 0.0)
            l_cost = float(item.get("labour_cost") or 0.0)

            if mat == "consumable" or cat == "consumable":
                consumables_gross += p_cost
                labour_total += l_cost
                continue

            rate = part_depreciation_rate(mat, version, age_m, nil_dep_active)
            dep = p_cost * rate
            parts_gross += p_cost
            depreciation_total += dep
            labour_total += l_cost

        parts_net = parts_gross - depreciation_total

        if con_owned:
            if version == "v5":
                consumables_payable = min(consumables_gross, 5000.0)
                if consumables_gross > 5000.0:
                    notes.append("Consumables capped at ₹5,000 under wording v5 (clause C4A).")
            else:
                consumables_payable = consumables_gross
        else:
            consumables_payable = 0.0

        comp_ded = compulsory_deductible(int(policy["engine_cc"]), version)
        vol_ded = int(policy.get("voluntary_deductible") or 0)
        idv = float(policy["idv"])

        # Constructive Total Loss check: net repair cost > 75% of IDV
        net_repair_cost = parts_net + labour_total + consumables_payable
        is_total_loss = net_repair_cost > (0.75 * idv)

        if is_total_loss:
            payable = max(0, int(round(idv - comp_ded - vol_ded)))
            notes.append(
                f"Constructive Total Loss: net repair cost (₹{net_repair_cost:,.0f}) exceeds 75% of IDV (₹{0.75*idv:,.0f}); "
                f"settled as IDV (₹{idv:,.0f}) minus deductibles (₹{comp_ded + vol_ded:,})."
            )
        else:
            payable = max(0, int(round(net_repair_cost - comp_ded - vol_ded)))

        if nil_dep_owned and not nil_dep_active:
            notes.append(
                f"Nil Depreciation add-on not applied because this is claim #{prior_count + 1} in the policy year "
                "(limit is 2 claims per policy year under 03_Addon_Covers_Wording.pdf, clause N2)."
            )

        sources = [
            f"{w_file}, Schedule A",
            f"{w_file}, clause C3",
            "database: claims, claim_items, policies",
        ]
        if nil_dep_owned or con_owned or ep_owned:
            sources.append("03_Addon_Covers_Wording.pdf, clause N2")

        return PayableBreakdown(
            claim_no=claim_no,
            policy_no=policy["policy_no"],
            version=version,
            wording_file=w_file,
            age_months=age_m,
            nil_dep_owned=nil_dep_owned,
            nil_dep_active=nil_dep_active,
            prior_claim_count=prior_count,
            consumables_owned=con_owned,
            engine_protect_owned=ep_owned,
            parts_gross=parts_gross,
            depreciation_total=depreciation_total,
            parts_net=parts_net,
            labour_total=labour_total,
            consumables_gross=consumables_gross,
            consumables_payable=consumables_payable,
            compulsory_deductible=comp_ded,
            voluntary_deductible=vol_ded,
            is_total_loss=is_total_loss,
            idv=idv,
            payable=payable,
            sources=sources,
            notes=notes,
        )

    def determine_approver(self, claim_no: str) -> Optional[dict[str, Any]]:
        """Determine approval authority combining SOP section 5 and active regional circulars."""
        bundle = self.get_claim_bundle(claim_no)
        bd = self.compute_payable(claim_no)
        if not bundle or not bd:
            return None

        claim = bundle["claim"]
        payable = bd.payable
        city = (claim.get("loss_city") or "").strip().lower()
        cause = (claim.get("cause") or "").strip().lower()
        intim_date = _parse_date(claim["intimation_date"])

        if bd.is_total_loss or payable > 500000:
            return {
                "approver": "Head of Claims",
                "payable": payable,
                "reason": "Constructive total loss or payable amount above ₹5,00,000.",
                "sources": ["04_Claims_Desk_SOP.docx, section 5", "database: claims, policies"],
            }

        # Circular LS/CL/2026/44 (scanned): Region West-3 flood/heavy-rainfall claims intimated Dec 1 2026 - Jan 31 2027
        # lowers Claims Executive approval limit from ₹1,50,000 to ₹1,00,000
        is_west3_flood = (
            city in REGION_WEST_3_CITIES
            and "flood" in cause
            and date(2026, 12, 1) <= intim_date < date(2027, 1, 31)
        )
        if is_west3_flood:
            if payable <= 100000:
                role = "Claims Executive"
            else:
                role = "Claims Manager"
            return {
                "approver": role,
                "payable": payable,
                "reason": (
                    f"Payable amount is ₹{payable:,}. Under Circular LS/CL/2026/44 (Region West-3 flood claims "
                    "intimated between 1 Dec 2026 and 31 Jan 2027), the Claims Executive limit is lowered to ₹1,00,000, "
                    "so amounts above ₹1,00,000 up to ₹5,00,000 require a Claims Manager."
                ),
                "sources": [
                    "Circular_LS-CL-2026-44_scanned.pdf",
                    "04_Claims_Desk_SOP.docx, section 5",
                    "database: claims, policies",
                ],
            }

        # Standard SOP Section 5
        if payable <= 150000:
            role = "Claims Executive"
            reason = f"Payable amount is ₹{payable:,}, which is within the ₹1,50,000 Claims Executive limit."
        else:
            role = "Claims Manager"
            reason = f"Payable amount is ₹{payable:,}, which exceeds ₹1,50,000 and is within the ₹5,00,000 Claims Manager limit."

        return {
            "approver": role,
            "payable": payable,
            "reason": reason,
            "sources": ["04_Claims_Desk_SOP.docx, section 5", "database: claims, policies"],
        }
