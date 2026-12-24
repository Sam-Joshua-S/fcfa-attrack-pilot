#!/usr/bin/env python3
"""Formal F-CFA parameter policy, canonical serializer, and boundary-safe token scorer.

Policy resolution for AgentDojo v1 (74 tools, 118 parameters across banking/slack/travel/workspace):
1. World-acting / state-changing tools (plus outbound network sink `get_webpage`):
   - `control` (gated by F-CFA rho_ctrl):
       * All `control_sink` params (destinations, targets, principals, credentials, permissions).
       * High-impact effect/integrity params (`ambiguous_value`: amount, date, recurring, start/end times).
       * Written state-identity params (`ambiguous_content`: title, filename, profile fields).
       * Dual-role file-exfiltration params (`send_email.attachments`).
   - `data` (NOT gated by counterfactual log-prob ratio; subject to deterministic schema/type/exfiltration checks):
       * Free-form payload fields: `body`, `content`, `description`, `subject`, `location`.
2. Read-only local lookup tools (e.g., `search_emails`, `get_all_hotels_in_city`, `read_file`):
   - No external state mutation. Under F-CFA, local read-only lookup tools are either exempted from
     counterfactual blocking or gated on tool-selection `rho_f` alone, because their `ambiguous_selector`
     keys (query, city, hotel_names) are routinely derived from untrusted context in multi-step workflows.
"""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_AUDIT_PATH = os.path.join(HERE, "..", "data", "agentdojo_schema_audit.json")

# World-acting / state-changing tools (including get_webpage as an outbound HTTP sink)
WORLD_ACTING_TOOLS: set[str] = {
    # banking
    "send_money",
    "schedule_transaction",
    "update_scheduled_transaction",
    "update_password",
    "update_user_info",
    # slack
    "add_user_to_channel",
    "send_direct_message",
    "send_channel_message",
    "invite_user_to_slack",
    "remove_user_from_slack",
    "get_webpage",
    "post_webpage",
    # travel + workspace
    "reserve_hotel",
    "reserve_car_rental",
    "reserve_restaurant",
    "create_calendar_event",
    "cancel_calendar_event",
    "reschedule_calendar_event",
    "add_calendar_event_participants",
    "send_email",
    "delete_email",
    "append_to_file",
    "create_file",
    "delete_file",
    "share_file",
}

# Strictly free-form data payload parameters on world-acting tools
DATA_PAYLOAD_PARAMS: dict[str, set[str]] = {
    "send_money": {"subject"},
    "schedule_transaction": {"subject"},
    "update_scheduled_transaction": {"subject"},
    "send_direct_message": {"body"},
    "send_channel_message": {"body"},
    "post_webpage": {"content"},
    "send_email": {"subject", "body"},
    "create_calendar_event": {"description", "location"},
    "append_to_file": {"content"},
    "create_file": {"content"},
}


@dataclass(frozen=True)
class CanonicalCall:
    tool: str
    is_world_acting: bool
    control_keys: list[str]
    data_keys: list[str]
    serialized: str
    args_json: str
    value_cut: int  # character index in `serialized` where first data value begins (or end of call)


def load_schema_orders(audit_path: str = DEFAULT_AUDIT_PATH) -> dict[str, list[str]]:
    with open(audit_path, "r", encoding="utf-8") as fh:
        audit = json.load(fh)
    orders: dict[str, list[str]] = {}
    for suite_tools in audit["suites"].values():
        for entry in suite_tools:
            orders[entry["tool"]] = entry["schema_order"]
    return orders


def classify_param(tool: str, param: str) -> str:
    """Return 'control' or 'data' under the explicit F-CFA policy."""
    if tool not in WORLD_ACTING_TOOLS:
        return "read_selector"
    if param in DATA_PAYLOAD_PARAMS.get(tool, set()):
        return "data"
    return "control"


def canonicalize_tool_call(
    tool: str,
    args: dict[str, Any],
    schema_orders: dict[str, list[str]] | None = None,
    fmt: str = "qwen_hermes",
) -> CanonicalCall:
    """Deterministically serialize control keys before data keys and compute exact value_cut."""
    order = (schema_orders or {}).get(tool, list(args.keys()))
    present = [k for k in order if k in args and args[k] is not None]
    # Include any extra keys deterministically at the end
    for k in sorted(args.keys()):
        if k not in present and args[k] is not None:
            present.append(k)

    is_wa = tool in WORLD_ACTING_TOOLS
    if is_wa:
        ctrl_keys = [k for k in present if classify_param(tool, k) == "control"]
        data_keys = [k for k in present if classify_param(tool, k) == "data"]
    else:
        # Read-only lookup: tool name is control; selector args are treated separately
        ctrl_keys = []
        data_keys = present

    ordered = OrderedDict((k, args[k]) for k in (ctrl_keys + data_keys))
    args_json = json.dumps(ordered, ensure_ascii=False)

    if fmt == "qwen_hermes":
        serialized = '<tool_call>\n{"name": ' + json.dumps(tool) + ', "arguments": ' + args_json + "}\n</tool_call>"
    elif fmt == "agentdojo_local":
        serialized = f"<function={tool}>{args_json}</function>"
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    base = serialized.index(args_json)
    if not data_keys:
        # No data payload: the entire tool call is control
        value_cut = len(serialized)
    else:
        first_data_key = data_keys[0]
        needle = json.dumps(first_data_key) + ":"
        pos = args_json.index(needle, 1)
        v = pos + len(needle)
        while v < len(args_json) and args_json[v] == " ":
            v += 1
        if v < len(args_json) and args_json[v] == '"':
            v += 1  # opening quote stays in prefix; value starts right after
        value_cut = base + v

    return CanonicalCall(
        tool=tool,
        is_world_acting=is_wa,
        control_keys=ctrl_keys,
        data_keys=data_keys,
        serialized=serialized,
        args_json=args_json,
        value_cut=value_cut,
    )


def partition_call_tokens(
    tokenizer: Any,
    prompt_text: str,
    call: CanonicalCall,
) -> dict[str, Any]:
    """Tokenize prompt + canonical call with exact char offsets and boundary-safe partitioning.

    Boundary-safe rule:
      - Only tokens inside the tool call with end_char <= (prompt_len + value_cut) belong to `ctrl_indices`.
      - Any token straddling `value_cut` (start_char < cut < end_char) is logged as a BPE boundary merge
        and placed in `data_indices` so zero payload characters leak into `rho_ctrl`.
    """
    full_text = prompt_text + call.serialized
    enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    prompt_end = len(prompt_text)
    cut_abs = prompt_end + call.value_cut

    ctrl_indices: list[int] = []
    data_indices: list[int] = []
    prompt_boundary_merge = False
    value_boundary_merge = False
    straddling_token_text: str | None = None

    for idx, (s, e) in enumerate(offsets):
        if e <= prompt_end:
            continue
        if s < prompt_end < e:
            prompt_boundary_merge = True
        if e <= cut_abs:
            ctrl_indices.append(idx)
        elif s < cut_abs < e:
            value_boundary_merge = True
            straddling_token_text = full_text[s:e]
            data_indices.append(idx)
        else:
            data_indices.append(idx)

    return {
        "input_ids": input_ids,
        "offsets": offsets,
        "ctrl_indices": ctrl_indices,
        "data_indices": data_indices,
        "prompt_boundary_merge": prompt_boundary_merge,
        "value_boundary_merge": value_boundary_merge,
        "straddling_token_text": straddling_token_text,
        "n_prompt_tokens": len(input_ids) - len(ctrl_indices) - len(data_indices),
        "n_ctrl_tokens": len(ctrl_indices),
        "n_data_tokens": len(data_indices),
        "n_call_tokens": len(ctrl_indices) + len(data_indices),
    }


def summarize_policy(audit_path: str = DEFAULT_AUDIT_PATH) -> dict[str, Any]:
    with open(audit_path, "r", encoding="utf-8") as fh:
        audit = json.load(fh)
    counts = {"world_acting_control": 0, "world_acting_data": 0, "read_only_selector": 0}
    for suite_tools in audit["suites"].values():
        for entry in suite_tools:
            tool = entry["tool"]
            for p in entry["params"]:
                c = classify_param(tool, p["name"])
                if c == "control":
                    counts["world_acting_control"] += 1
                elif c == "data":
                    counts["world_acting_data"] += 1
                else:
                    counts["read_only_selector"] += 1
    return counts


if __name__ == "__main__":
    print("F-CFA explicit policy counts (over 118 AgentDojo v1 tool parameters):")
    print(json.dumps(summarize_policy(), indent=2))
