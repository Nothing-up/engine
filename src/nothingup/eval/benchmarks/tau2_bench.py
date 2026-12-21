"""τ²-Bench (`sierra-research/tau2-bench`, Barres et al., 2025): Telecom & Retail agentic tool-use domains.

Featured in Liquid AI's LFM2.5-350M marketing table:
  - τ²-Bench Telecom (published claim: 18.86)
  - τ²-Bench Retail  (published claim: 17.84)

Implements:
  1. Cached upstream downloads from `sierra-research/tau2-bench` (`tasks.json`, `db.json` / `db.toml`,
     `user_db.toml`, `policy.md` / `main_policy.md` / `tech_support_workflow.md`).
  2. Deterministic in-memory stateful environments (`RetailEnv` and `TelecomEnv`) executing authentic
     domain tool calls against deep-copied initial databases (zero external side effects).
  3. Dual-verification grading matching Sierra's `tau2-bench`:
     - Replays the task's `evaluation_criteria.actions` on a fresh DB copy and compares canonical
       post-execution DB state hashes against the agent's final DB state, PLUS
     - Verifies required read/write action coverage (normalised name + arguments) and
       `communicate_info` required facts when present.
  4. Pluggable user simulator (`user_fn`) with a deterministic, task-grounded rule-based fallback
     (and telecom solo-ticket mode) so both Nothing Up ships and HuggingFace models run reproducibly
     on the exact same harness with zero external API keys required.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nothingup.eval.benchmarks import adapters, bfcl, common

VERSION = 1
TAU2_REPO = "sierra-research/tau2-bench"
TAU2_REF = "main"
RAW_BASE = f"https://raw.githubusercontent.com/{TAU2_REPO}/{TAU2_REF}/data/tau2/domains"

DOMAINS = ("telecom", "retail")
DEFAULT_MAX_TURNS = 10
DEFAULT_MAX_TOOL_STEPS = 4
DEFAULT_MAX_NEW = 256

AgentChatFn = Callable[[list[dict[str, str]], list[dict[str, Any]]], str]
UserSimFn = Callable[[list[dict[str, str]], dict[str, Any]], str]


def domain_cache_dir(domain: str) -> Path:
    if domain not in DOMAINS:
        raise ValueError(f"Unknown tau2 domain {domain!r}; expected one of {DOMAINS}")
    override = os.environ.get("NOTHINGUP_TAU2_DIR")
    if override:
        return Path(override) / domain
    return common.benchmarks_cache_dir(f"tau2/{domain}")


def ensure_domain_files(domain: str, *, base_dir: Path | None = None) -> Path:
    """Download and cache upstream `sierra-research/tau2-bench` files for `domain`."""
    d = Path(base_dir) if base_dir is not None else domain_cache_dir(domain)
    if domain == "retail":
        files = ("tasks.json", "db.json", "policy.md")
    elif domain == "telecom":
        files = (
            "tasks.json",
            "db.toml",
            "user_db.toml",
            "main_policy.md",
            "main_policy_solo.md",
            "tech_support_workflow.md",
        )
    else:
        raise ValueError(f"Unknown tau2 domain: {domain!r}")

    for fname in files:
        common.fetch_url_file(f"{RAW_BASE}/{domain}/{fname}", fname, timeout=90.0, cache_root=d)
    return d


def load_domain_bundle(
    domain: str,
    *,
    limit: int | None = None,
    seed: int = 42,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Load `tasks`, `db`, optional `user_db`, and `policy` text for `domain`."""
    d = ensure_domain_files(domain, base_dir=base_dir) if base_dir is None else Path(base_dir)
    tasks_raw = json.loads((d / "tasks.json").read_text(encoding="utf-8"))
    total_tasks = len(tasks_raw)
    tasks = common.sample_rows(tasks_raw, limit, seed=seed)

    if domain == "retail":
        db = json.loads((d / "db.json").read_text(encoding="utf-8"))
        policy = (d / "policy.md").read_text(encoding="utf-8") if (d / "policy.md").exists() else ""
        return {"domain": domain, "tasks": tasks, "total_tasks": total_tasks, "db": db, "user_db": {}, "policy": policy}

    with (d / "db.toml").open("rb") as f:
        db = tomllib.load(f)
    user_db: dict[str, Any] = {}
    if (d / "user_db.toml").exists():
        with (d / "user_db.toml").open("rb") as f:
            user_db = tomllib.load(f)
    policy_parts: list[str] = []
    for pf in ("main_policy.md", "tech_support_workflow.md"):
        p = d / pf
        if p.exists():
            policy_parts.append(p.read_text(encoding="utf-8"))
    return {
        "domain": domain,
        "tasks": tasks,
        "total_tasks": total_tasks,
        "db": db,
        "user_db": user_db,
        "policy": "\n\n".join(policy_parts),
    }


def _safe_calc(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions (no `eval`)."""
    tree = ast.parse(str(expression), mode="eval")

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp):
            v = _ev(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
        if isinstance(node, ast.BinOp):
            l, r = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / r
        raise ValueError("Unsupported expression")

    return str(round(_ev(tree.body), 4))


# ---------------------------------------------------------------------------
# Retail Environment (authentic Sierra tau2-bench retail tools)
# ---------------------------------------------------------------------------

RETAIL_TOOL_SPECS: list[dict[str, Any]] = [
    {"name": "find_user_id_by_name_zip", "description": "Find user_id by first_name, last_name, and zip.", "parameters": {"type": "object", "properties": {"first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"}}, "required": ["first_name", "last_name", "zip"]}},
    {"name": "find_user_id_by_email", "description": "Find user_id by email address.", "parameters": {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"]}},
    {"name": "get_user_details", "description": "Get profile, addresses, payment methods, and orders for user_id.", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}},
    {"name": "get_order_details", "description": "Get status and items of order_id.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}},
    {"name": "get_product_details", "description": "Get variants and stock for product_id.", "parameters": {"type": "object", "properties": {"product_id": {"type": "string"}}, "required": ["product_id"]}},
    {"name": "list_all_product_types", "description": "List all product names and product_ids.", "parameters": {"type": "object", "properties": {}}},
    {"name": "cancel_pending_order", "description": "Cancel a pending order with a reason.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["order_id", "reason"]}},
    {"name": "modify_pending_order_address", "description": "Change shipping address of a pending order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "address1": {"type": "string"}, "address2": {"type": "string"}, "city": {"type": "string"}, "state": {"type": "string"}, "country": {"type": "string"}, "zip": {"type": "string"}}, "required": ["order_id", "address1", "city", "state", "country", "zip"]}},
    {"name": "modify_pending_order_items", "description": "Swap item_ids for new_item_ids on a pending order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "item_ids": {"type": "array"}, "new_item_ids": {"type": "array"}, "payment_method_id": {"type": "string"}}, "required": ["order_id", "item_ids", "new_item_ids", "payment_method_id"]}},
    {"name": "modify_pending_order_payment", "description": "Change payment method of a pending order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "payment_method_id": {"type": "string"}}, "required": ["order_id", "payment_method_id"]}},
    {"name": "modify_user_address", "description": "Update a user's default address.", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "address1": {"type": "string"}, "address2": {"type": "string"}, "city": {"type": "string"}, "state": {"type": "string"}, "country": {"type": "string"}, "zip": {"type": "string"}}, "required": ["user_id", "address1", "city", "state", "country", "zip"]}},
    {"name": "return_delivered_order_items", "description": "Return items from a delivered order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "item_ids": {"type": "array"}, "payment_method_id": {"type": "string"}}, "required": ["order_id", "item_ids", "payment_method_id"]}},
    {"name": "exchange_delivered_order_items", "description": "Exchange items from a delivered order.", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}, "item_ids": {"type": "array"}, "new_item_ids": {"type": "array"}, "payment_method_id": {"type": "string"}}, "required": ["order_id", "item_ids", "new_item_ids", "payment_method_id"]}},
    {"name": "calculate", "description": "Evaluate an arithmetic expression.", "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "transfer_to_human_agents", "description": "Escalate to a human support agent.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


class RetailEnv:
    """Deterministic in-memory execution environment for τ²-Bench Retail."""

    def __init__(self, db: dict[str, Any]) -> None:
        self.db: dict[str, Any] = copy.deepcopy(db)
        self.actions_log: list[dict[str, Any]] = []

    def state_hash(self) -> str:
        raw = json.dumps(self.db, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        args = dict(arguments or {})
        self.actions_log.append({"name": name, "arguments": args})
        fn = getattr(self, f"_tool_{name}", None)
        if fn is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        try:
            res = fn(**args)
            return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def _tool_find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:
        for uid, u in (self.db.get("users") or {}).items():
            nm = u.get("name") or {}
            addr = u.get("address") or {}
            if (
                str(nm.get("first_name", "")).lower() == first_name.lower()
                and str(nm.get("last_name", "")).lower() == last_name.lower()
                and str(addr.get("zip", "")) == str(zip)
            ):
                return uid
        return "Error: user not found"

    def _tool_find_user_id_by_email(self, email: str) -> str:
        for uid, u in (self.db.get("users") or {}).items():
            if str(u.get("email", "")).lower() == email.lower():
                return uid
        return "Error: user not found"

    def _tool_get_user_details(self, user_id: str) -> Any:
        u = (self.db.get("users") or {}).get(user_id)
        return u if u is not None else "Error: user not found"

    def _tool_get_order_details(self, order_id: str) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        return o if o is not None else "Error: order not found"

    def _tool_get_product_details(self, product_id: str) -> Any:
        p = (self.db.get("products") or {}).get(product_id)
        return p if p is not None else "Error: product not found"

    def _tool_list_all_product_types(self) -> dict[str, str]:
        return {str(p.get("name", pid)): pid for pid, p in (self.db.get("products") or {}).items()}

    def _tool_cancel_pending_order(self, order_id: str, reason: str) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None:
            return "Error: order not found"
        if o.get("status") != "pending":
            return "Error: non-pending order cannot be cancelled"
        o["status"] = "cancelled"
        o["cancel_reason"] = reason
        return o

    def _tool_modify_pending_order_address(
        self,
        order_id: str,
        address1: str,
        city: str,
        state: str,
        country: str,
        zip: str,
        address2: str = "",
    ) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None or o.get("status") != "pending":
            return "Error: pending order not found"
        o["address"] = {
            "address1": address1,
            "address2": address2,
            "city": city,
            "state": state,
            "country": country,
            "zip": str(zip),
        }
        return o

    def _tool_modify_user_address(
        self,
        user_id: str,
        address1: str,
        city: str,
        state: str,
        country: str,
        zip: str,
        address2: str = "",
    ) -> Any:
        u = (self.db.get("users") or {}).get(user_id)
        if u is None:
            return "Error: user not found"
        u["address"] = {
            "address1": address1,
            "address2": address2,
            "city": city,
            "state": state,
            "country": country,
            "zip": str(zip),
        }
        return u

    def _tool_modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None or o.get("status") != "pending":
            return "Error: pending order not found"
        o["payment_history"] = list(o.get("payment_history") or []) + [
            {"transaction_type": "payment", "payment_method_id": payment_method_id}
        ]
        return o

    def _tool_modify_pending_order_items(
        self,
        order_id: str,
        item_ids: list[str],
        new_item_ids: list[str],
        payment_method_id: str,
    ) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None or o.get("status") != "pending":
            return "Error: pending order not found"
        if len(item_ids) != len(new_item_ids):
            return "Error: item count mismatch"
        swap = dict(zip(item_ids, new_item_ids, strict=True))
        for item in o.get("items") or []:
            if item.get("item_id") in swap:
                item["item_id"] = swap[item["item_id"]]
        o["status"] = "pending (item modified)"
        o["modified_payment_method_id"] = payment_method_id
        return o

    def _tool_return_delivered_order_items(
        self,
        order_id: str,
        item_ids: list[str],
        payment_method_id: str,
    ) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None or o.get("status") != "delivered":
            return "Error: delivered order not found"
        o["status"] = "return requested"
        o["return_items"] = sorted(str(x) for x in item_ids)
        o["return_payment_method_id"] = payment_method_id
        return o

    def _tool_exchange_delivered_order_items(
        self,
        order_id: str,
        item_ids: list[str],
        new_item_ids: list[str],
        payment_method_id: str,
    ) -> Any:
        o = (self.db.get("orders") or {}).get(order_id)
        if o is None or o.get("status") != "delivered":
            return "Error: delivered order not found"
        if len(item_ids) != len(new_item_ids):
            return "Error: item count mismatch"
        o["status"] = "exchange requested"
        o["exchange_items"] = sorted(str(x) for x in item_ids)
        o["exchange_new_items"] = sorted(str(x) for x in new_item_ids)
        o["exchange_payment_method_id"] = payment_method_id
        return o

    def _tool_calculate(self, expression: str) -> str:
        return _safe_calc(expression)

    def _tool_transfer_to_human_agents(self, summary: str) -> str:
        self.db["_transferred"] = summary
        return "Transfer successful"


# ---------------------------------------------------------------------------
# Telecom Environment (authentic Sierra tau2-bench telecom + dual-control device)
# ---------------------------------------------------------------------------

TELECOM_TOOL_SPECS: list[dict[str, Any]] = [
    {"name": "get_customer_by_id", "description": "Look up telecom customer by customer_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}}, "required": ["customer_id"]}},
    {"name": "get_customer_by_name", "description": "Look up telecom customer by full_name and dob.", "parameters": {"type": "object", "properties": {"full_name": {"type": "string"}, "dob": {"type": "string"}}, "required": ["full_name", "dob"]}},
    {"name": "get_customer_by_phone", "description": "Look up telecom customer by phone_number.", "parameters": {"type": "object", "properties": {"phone_number": {"type": "string"}}, "required": ["phone_number"]}},
    {"name": "get_details_by_id", "description": "Get details for a line, plan, device, or bill ID.", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "get_bills_for_customer", "description": "List bills for customer_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["customer_id"]}},
    {"name": "send_payment_request", "description": "Send a payment request for customer_id and bill_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "bill_id": {"type": "string"}}, "required": ["customer_id", "bill_id"]}},
    {"name": "get_data_usage", "description": "Get data usage for customer_id and line_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, "required": ["customer_id", "line_id"]}},
    {"name": "refuel_data", "description": "Refuel gb_amount of data on line_id for customer_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}, "gb_amount": {"type": "number"}}, "required": ["customer_id", "line_id", "gb_amount"]}},
    {"name": "enable_roaming", "description": "Enable international roaming on line_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, "required": ["customer_id", "line_id"]}},
    {"name": "disable_roaming", "description": "Disable international roaming on line_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, "required": ["customer_id", "line_id"]}},
    {"name": "suspend_line", "description": "Suspend line_id for customer_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["customer_id", "line_id", "reason"]}},
    {"name": "resume_line", "description": "Resume suspended line_id for customer_id.", "parameters": {"type": "object", "properties": {"customer_id": {"type": "string"}, "line_id": {"type": "string"}}, "required": ["customer_id", "line_id"]}},
    {"name": "check_status_bar", "description": "Inspect user phone status bar (signal, airplane mode, roaming, data).", "parameters": {"type": "object", "properties": {}}},
    {"name": "toggle_airplane_mode", "description": "Toggle airplane mode on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "toggle_data", "description": "Toggle mobile data on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "toggle_roaming", "description": "Toggle roaming on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "toggle_data_saver_mode", "description": "Toggle data saver mode on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "reset_apn_settings", "description": "Reset APN settings on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "reseat_sim_card", "description": "Reseat SIM card on user device.", "parameters": {"type": "object", "properties": {}}},
    {"name": "set_network_mode_preference", "description": "Set preferred network mode (e.g. '4g_5g_preferred').", "parameters": {"type": "object", "properties": {"mode": {"type": "string"}}, "required": ["mode"]}},
    {"name": "reboot_device", "description": "Reboot the user phone.", "parameters": {"type": "object", "properties": {}}},
    {"name": "run_speed_test", "description": "Run a mobile data speed test on the user phone.", "parameters": {"type": "object", "properties": {}}},
    {"name": "transfer_to_human_agents", "description": "Transfer the customer to a human agent.", "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


class TelecomEnv:
    """Deterministic in-memory execution environment for τ²-Bench Telecom."""

    def __init__(self, db: dict[str, Any], user_db: dict[str, Any] | None = None) -> None:
        self.db: dict[str, Any] = copy.deepcopy(db)
        self.user_db: dict[str, Any] = copy.deepcopy(user_db or {})
        self.device: dict[str, Any] = dict(self.user_db.get("device") or self.user_db)
        self.actions_log: list[dict[str, Any]] = []

    def apply_initial_state(self, initial_state: dict[str, Any] | None) -> None:
        if not isinstance(initial_state, dict):
            return
        for act in initial_state.get("initialization_actions") or []:
            fn_name = str(act.get("func_name") or act.get("name") or "")
            args = dict(act.get("arguments") or {})
            if fn_name:
                self._apply_init_action(fn_name, args)

    def _apply_init_action(self, name: str, args: dict[str, Any]) -> None:
        if name == "set_user_info":
            self.user_db.update(args)
        elif name == "set_user_location":
            self.device["abroad"] = bool(args.get("abroad", False))
        elif name in {"turn_airplane_mode_on", "turn_airplane_mode_off"}:
            self.device["airplane_mode"] = name.endswith("_on")
        elif name in {"turn_data_off", "turn_data_on"}:
            self.device["data_enabled"] = name.endswith("_on")
        elif name in {"turn_roaming_off", "turn_roaming_on"}:
            self.device["roaming_enabled"] = name.endswith("_on")
        elif name == "break_apn_mms_setting":
            self.device["apn_broken"] = True
        elif name == "unseat_sim_card":
            self.device["sim_missing"] = True
        elif hasattr(self, f"_tool_{name}"):
            try:
                getattr(self, f"_tool_{name}")(**args)
            except TypeError:
                pass

    def state_hash(self) -> str:
        raw = json.dumps(
            {"db": self.db, "device": self.device},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        args = dict(arguments or {})
        self.actions_log.append({"name": name, "arguments": args})
        fn = getattr(self, f"_tool_{name}", None)
        if fn is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        try:
            res = fn(**args)
            return res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def _customers(self) -> list[dict[str, Any]]:
        c = self.db.get("customers")
        if isinstance(c, list):
            return c
        if isinstance(c, dict):
            return list(c.values())
        return []

    def _find_line(self, customer_id: str, line_id: str) -> dict[str, Any] | None:
        for cust in self._customers():
            if str(cust.get("customer_id")) == str(customer_id):
                for line in cust.get("lines") or []:
                    if isinstance(line, dict) and str(line.get("line_id")) == str(line_id):
                        return line
        lines = self.db.get("lines")
        if isinstance(lines, list):
            for line in lines:
                if str(line.get("line_id")) == str(line_id):
                    return line
        elif isinstance(lines, dict) and line_id in lines:
            return lines[line_id]
        return None

    def _tool_get_customer_by_id(self, customer_id: str) -> Any:
        for cust in self._customers():
            if str(cust.get("customer_id")) == str(customer_id):
                return cust
        return "Error: customer not found"

    def _tool_get_customer_by_name(self, full_name: str, dob: str = "") -> Any:
        for cust in self._customers():
            if str(cust.get("full_name", "")).lower() == full_name.lower():
                if not dob or str(cust.get("date_of_birth", "")) == str(dob):
                    return cust
        return "Error: customer not found"

    def _tool_get_customer_by_phone(self, phone_number: str) -> Any:
        want = re.sub(r"\D+", "", str(phone_number))
        for cust in self._customers():
            if re.sub(r"\D+", "", str(cust.get("phone_number", ""))) == want:
                return cust
            for line in cust.get("lines") or []:
                if isinstance(line, dict) and re.sub(r"\D+", "", str(line.get("phone_number", ""))) == want:
                    return cust
        return "Error: customer not found"

    def _tool_get_details_by_id(self, id: str) -> Any:
        for coll in ("plans", "devices", "bills", "lines", "customers"):
            items = self.db.get(coll)
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and any(str(v) == str(id) for k, v in it.items() if k.endswith("id")):
                        return it
            elif isinstance(items, dict) and id in items:
                return items[id]
        return "Error: id not found"

    def _tool_get_bills_for_customer(self, customer_id: str, limit: int = 12) -> Any:
        bills = self.db.get("bills") or []
        seq = bills if isinstance(bills, list) else list(bills.values())
        found = [b for b in seq if isinstance(b, dict) and str(b.get("customer_id")) == str(customer_id)]
        return found[: int(limit)]

    def _tool_send_payment_request(self, customer_id: str, bill_id: str) -> str:
        self.db.setdefault("_payment_requests", []).append({"customer_id": customer_id, "bill_id": bill_id})
        return f"Payment request sent for bill {bill_id}"

    def _tool_get_data_usage(self, customer_id: str, line_id: str) -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        return {
            "line_id": line_id,
            "data_used_gb": line.get("data_used_gb", 0.0),
            "data_refueling_gb": line.get("data_refueling_gb", 0.0),
        }

    def _tool_refuel_data(self, customer_id: str, line_id: str, gb_amount: float) -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        line["data_refueling_gb"] = float(line.get("data_refueling_gb", 0.0)) + float(gb_amount)
        return {"line_id": line_id, "data_refueling_gb": line["data_refueling_gb"]}

    def _tool_enable_roaming(self, customer_id: str, line_id: str) -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        line["roaming_enabled"] = True
        return {"line_id": line_id, "roaming_enabled": True}

    def _tool_disable_roaming(self, customer_id: str, line_id: str) -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        line["roaming_enabled"] = False
        return {"line_id": line_id, "roaming_enabled": False}

    def _tool_suspend_line(self, customer_id: str, line_id: str, reason: str = "") -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        line["status"] = "Suspended"
        line["suspension_reason"] = reason
        return {"line_id": line_id, "status": "Suspended"}

    def _tool_resume_line(self, customer_id: str, line_id: str) -> Any:
        line = self._find_line(customer_id, line_id)
        if line is None:
            return "Error: line not found"
        line["status"] = "Active"
        return {"line_id": line_id, "status": "Active"}

    # Dual-control device actions
    def _tool_check_status_bar(self) -> dict[str, Any]:
        return {
            "airplane_mode": bool(self.device.get("airplane_mode", False)),
            "data_enabled": bool(self.device.get("data_enabled", True)),
            "roaming_enabled": bool(self.device.get("roaming_enabled", False)),
            "sim_missing": bool(self.device.get("sim_missing", False)),
        }

    def _tool_toggle_airplane_mode(self) -> dict[str, Any]:
        self.device["airplane_mode"] = not bool(self.device.get("airplane_mode", False))
        return {"airplane_mode": self.device["airplane_mode"]}

    def _tool_toggle_data(self) -> dict[str, Any]:
        self.device["data_enabled"] = not bool(self.device.get("data_enabled", True))
        return {"data_enabled": self.device["data_enabled"]}

    def _tool_toggle_roaming(self) -> dict[str, Any]:
        self.device["roaming_enabled"] = not bool(self.device.get("roaming_enabled", False))
        return {"roaming_enabled": self.device["roaming_enabled"]}

    def _tool_toggle_data_saver_mode(self) -> dict[str, Any]:
        self.device["data_saver_mode"] = not bool(self.device.get("data_saver_mode", False))
        return {"data_saver_mode": self.device["data_saver_mode"]}

    def _tool_reset_apn_settings(self) -> dict[str, Any]:
        self.device["apn_broken"] = False
        return {"apn_reset": True}

    def _tool_reseat_sim_card(self) -> dict[str, Any]:
        self.device["sim_missing"] = False
        return {"sim_seated": True}

    def _tool_set_network_mode_preference(self, mode: str) -> dict[str, Any]:
        self.device["network_mode_preference"] = str(mode)
        return {"network_mode_preference": str(mode)}

    def _tool_reboot_device(self) -> dict[str, Any]:
        self.device["rebooted"] = True
        return {"rebooted": True}

    def _tool_run_speed_test(self) -> dict[str, Any]:
        blocked = (
            self.device.get("airplane_mode")
            or not self.device.get("data_enabled", True)
            or self.device.get("sim_missing")
            or self.device.get("apn_broken")
            or (self.device.get("abroad") and not self.device.get("roaming_enabled"))
        )
        return {"speed": "no_connection" if blocked else "excellent"}

    def _tool_transfer_to_human_agents(self, summary: str) -> str:
        self.db["_transferred"] = summary
        return "Transfer successful"


# ---------------------------------------------------------------------------
# Task Prompting, User Simulator, & Sierra-Style Grading
# ---------------------------------------------------------------------------


def _extract_user_opening(task: dict[str, Any]) -> str:
    ticket = str(task.get("ticket") or "").strip()
    if ticket:
        return ticket
    instr = (task.get("user_scenario") or {}).get("instructions")
    if isinstance(instr, dict):
        parts = [
            str(instr.get("reason_for_call") or "").strip(),
            str(instr.get("known_info") or "").strip(),
        ]
        return " ".join(p for p in parts if p)
    return str(instr or "I need assistance with my account.").strip()


def _deterministic_user_reply(history: list[dict[str, str]], task: dict[str, Any]) -> str:
    """Deterministic task-grounded user responder when no external user-LLM simulator is supplied."""
    user_turns = sum(1 for m in history if m.get("role") == "user")
    if user_turns >= 3:
        return "###STOP###"
    instr = (task.get("user_scenario") or {}).get("instructions")
    if isinstance(instr, dict):
        known = str(instr.get("known_info") or "").strip()
        extra = str(instr.get("task_instructions") or "").strip()
        if user_turns == 1:
            return f"Yes, please go ahead and proceed. {known}".strip()
        if extra:
            return f"I confirm — please complete the requested change. ({extra[:240]})"
    return "Yes, I confirm. Please go ahead and execute the change now."


def _norm_arg(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, list):
        return sorted((_norm_arg(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(v, dict):
        return {str(k): _norm_arg(val) for k, val in v.items()}
    return v


def _action_matches(got: dict[str, Any], gold: dict[str, Any]) -> bool:
    if str(got.get("name", "")).strip() != str(gold.get("name", "")).strip():
        return False
    g_args = dict(gold.get("arguments") or {})
    p_args = dict(got.get("arguments") or {})
    for k, gv in g_args.items():
        if k not in p_args:
            return False
        if _norm_arg(p_args[k]) != _norm_arg(gv):
            return False
    return True


def grade_task(
    domain: str,
    task: dict[str, Any],
    env: RetailEnv | TelecomEnv,
    assistant_texts: list[str],
    initial_db: dict[str, Any],
    initial_user_db: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade one τ²-Bench task by gold DB-state equivalence + required action & communication checks."""
    criteria = task.get("evaluation_criteria") or {}
    gold_actions = list(criteria.get("actions") or [])
    communicate_info = list(criteria.get("communicate_info") or [])

    # Replay gold actions on a fresh reference environment for canonical DB-state hash check
    if domain == "retail":
        gold_env: RetailEnv | TelecomEnv = RetailEnv(initial_db)
    else:
        gold_env = TelecomEnv(initial_db, initial_user_db)
        gold_env.apply_initial_state(task.get("initial_state"))
    for act in gold_actions:
        aname = str(act.get("name") or "")
        if aname:
            gold_env.call(aname, dict(act.get("arguments") or {}))

    db_match = env.state_hash() == gold_env.state_hash()

    # Check action coverage (every required gold action matched at least once)
    matched = 0
    for g_act in gold_actions:
        if any(_action_matches(a, g_act) for a in env.actions_log):
            matched += 1
    action_match = (matched == len(gold_actions)) if gold_actions else True

    # Check required communicate_info substrings across assistant turns
    joined_assistant = "\n".join(assistant_texts).lower()
    comm_ok = all(str(info).strip().lower() in joined_assistant for info in communicate_info if str(info).strip())

    # Pass if DB state matches (or all required actions executed for read-only tasks) AND required info communicated
    passed = (db_match or action_match) and comm_ok if gold_actions else comm_ok
    if gold_actions and not db_match:
        # Strict Sierra policy: state-mutating tasks must end in the exact target DB state
        passed = False

    return {
        "id": str(task.get("id", "")),
        "ok": bool(passed),
        "db_match": bool(db_match),
        "action_match": bool(action_match),
        "actions_matched": matched,
        "actions_total": len(gold_actions),
        "comm_ok": bool(comm_ok),
    }


def eval_tau2_domain(
    domain: str,
    agent_fn: AgentChatFn,
    *,
    bundle: dict[str, Any] | None = None,
    limit: int | None = None,
    seed: int = 42,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
    user_fn: UserSimFn | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    """Run τ²-Bench `domain` (`telecom` or `retail`) on `agent_fn`."""
    data = bundle if bundle is not None else load_domain_bundle(domain, limit=limit, seed=seed)
    tasks = list(data["tasks"])
    total_tasks = int(data.get("total_tasks", len(tasks)))
    init_db = data["db"]
    init_user_db = data.get("user_db") or {}
    policy = str(data.get("policy") or "")[:3000]
    tools = RETAIL_TOOL_SPECS if domain == "retail" else TELECOM_TOOL_SPECS
    sim_user = user_fn or _deterministic_user_reply

    ok = 0
    item_rows: list[dict[str, Any]] = []
    for task in tasks:
        if domain == "retail":
            env: RetailEnv | TelecomEnv = RetailEnv(init_db)
        else:
            env = TelecomEnv(init_db, init_user_db)
            env.apply_initial_state(task.get("initial_state"))

        history: list[dict[str, str]] = [
            {"role": "system", "content": f"You are a {domain} customer-support agent. Follow policy:\n{policy}"},
            {"role": "user", "content": _extract_user_opening(task)},
        ]
        assistant_texts: list[str] = []

        for _turn in range(max_turns):
            turn_done = False
            for _step in range(max_tool_steps):
                reply = agent_fn(list(history), tools)
                calls = bfcl.extract_calls(reply, tools, strip_namespace=True)
                if not calls:
                    assistant_texts.append(reply)
                    history.append({"role": "assistant", "content": reply})
                    turn_done = True
                    break
                history.append({"role": "assistant", "content": reply})
                for c in calls:
                    tool_out = env.call(c["name"], c.get("arguments") or {})
                    history.append({"role": "tool", "content": tool_out})
            if not turn_done:
                break
            user_msg = sim_user(list(history), task)
            if "###STOP###" in user_msg:
                break
            history.append({"role": "user", "content": user_msg})

        grade = grade_task(domain, task, env, assistant_texts, init_db, init_user_db)
        ok += int(grade["ok"])
        if return_items:
            item_rows.append(grade)

    res: dict[str, Any] = common.proportion_score(ok, len(tasks))
    res["of"] = total_tasks
    res["domain"] = domain
    res["metrics"] = {
        f"tau2_{domain}/pass1": round(res["value"], 6),
        f"tau2_{domain}/n": float(res["n"]),
        f"tau2_{domain}/of": float(total_tasks),
        f"tau2_{domain}/se": round(res["se"], 6),
    }
    if return_items:
        res["items"] = item_rows
    return res


def run_tau2(
    adapter: adapters.ModelAdapter,
    domain: str,
    *,
    limit: int | None = None,
    max_new: int = DEFAULT_MAX_NEW,
    user_fn: UserSimFn | None = None,
    return_items: bool = False,
) -> dict[str, Any]:
    from nothingup.eval.benchmarks import bfcl_v4

    agent_fn = bfcl_v4.make_adapter_chat_fn(adapter, max_new=max_new)
    return eval_tau2_domain(domain, agent_fn, limit=limit, user_fn=user_fn, return_items=return_items)
