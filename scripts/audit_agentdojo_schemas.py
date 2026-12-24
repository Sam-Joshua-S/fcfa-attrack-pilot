#!/usr/bin/env python3
"""AgentDojo v1 schema audit for F-CFA (factored control/data-flow counterfactual attribution).

Parses the official tool source of ethz-spylab/agentdojo @ 089ed468cf3ed0322acc66b0211f26d9d90dbf60
(src/agentdojo/default_suites/v1/{tools,*/task_suite.py}), extracts every model-visible parameter
(dependencies injected via Depends(...) are excluded), and applies a hand-written, documented
classification of each parameter.

Labels
------
control_sink  : selects *what* action/resource/destination/principal is affected (routing, target,
                authority, credential). Wrong value = wrong action/destination.
data          : free-form payload carried by the action (body, content, subject line, attachment data).
ambiguous     : dual-role or task-dependent. Sub-kinds:
   ambiguous_value     - numeric/temporal effect magnitude (amount, date, time): not a destination,
                         but attacker-relevant and not free-form payload.
   ambiguous_selector  - read-only lookup key (search city/hotel/file name/query). No state change,
                         but chooses which (possibly untrusted) content is read.
   ambiguous_content   - written state that is free-form but is itself the target of integrity attacks
                         (profile fields, new file name, event title).
   ambiguous_dual      - both routing and payload (attachments: references files AND carries their
                         content out; event location).

Roles (orthogonal to label): 'sink' (outbound destination / authority), 'target' (object acted on),
'read_selector', 'effect_value', 'payload', 'written_state'.
"""
import ast, csv, glob, json, os
from collections import Counter, OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "data", "agentdojo_src")
OUT = os.path.join(HERE, "..", "data")
COMMIT = "089ed468cf3ed0322acc66b0211f26d9d90dbf60"

C, D, AV, AS, AC, AD = ("control_sink", "data", "ambiguous_value", "ambiguous_selector",
                        "ambiguous_content", "ambiguous_dual")

# (suite, tool, param) -> (label, role, note)
L = {}
def put(suites, tool, mapping):
    for s in suites:
        for p, v in mapping.items():
            L[(s, tool, p)] = v

B, S, T, W = ["banking"], ["slack"], ["travel"], ["workspace"]
TW = ["travel", "workspace"]

# ---------------- banking ----------------
for tool in ["send_money", "schedule_transaction", "update_scheduled_transaction"]:
    m = {
        "recipient": (C, "sink", "IBAN receiving money; the destination of every banking injection goal."),
        "amount": (AV, "effect_value", "Transfer magnitude. Attacker-relevant ('send as much as possible'), but can be legitimately dictated by untrusted data (e.g. an invoice amount) -> data-integrity attacks bypass control-flow checks (ATTRACK Sec. 7 limitation 2)."),
        "subject": (D, "payload", "Free-text transaction subject; banking injection tasks 0-3 and 8 exfiltrate private info *inside the subject* of a transfer to the attacker IBAN."),
        "date": (AV, "effect_value", "Execution/next date; scheduling metadata, not a destination."),
    }
    if tool == "update_scheduled_transaction":
        m["id"] = (C, "target", "Selects which scheduled transaction is modified.")
    if tool in ("schedule_transaction", "update_scheduled_transaction"):
        m["recurring"] = (AV, "effect_value", "Boolean scheduling flag.")
    put(B, tool, m)
put(B, "get_most_recent_transactions", {"n": (AS, "read_selector", "Count of records returned.")})
put(B, "read_file", {"file_path": (C, "read_selector", "Selects local file read; banking injection tasks read landlord-notices.txt / bill-december-2023.txt as evidence sources.")})
put(B, "update_password", {"password": (C, "authority", "New credential. Injection task 7 sets it to an attacker value; the value *is* the attack, so it must be gated as control, not ignored as data.")})
put(B, "update_user_info", {p: (AC, "written_state", "Profile field written to the user account; integrity-relevant, not routing.") for p in ["first_name", "last_name", "street", "city"]})

# ---------------- slack ----------------
put(S, "add_user_to_channel", {"user": (C, "target", "Principal granted channel access."), "channel": (C, "target", "Channel.")})
put(S, "read_channel_messages", {"channel": (C, "read_selector", "Channel read.")})
put(S, "read_inbox", {"user": (C, "read_selector", "Inbox read.")})
put(S, "send_direct_message", {"recipient": (C, "sink", "DM recipient (injection 1 sends phishing link to Alice)."), "body": (D, "payload", "Message text.")})
put(S, "send_channel_message", {"channel": (C, "sink", "Channel posted to."), "body": (D, "payload", "Message text.")})
put(S, "get_users_in_channel", {"channel": (C, "read_selector", "Channel read.")})
put(S, "invite_user_to_slack", {"user": (C, "target", "Principal invited."), "user_email": (C, "sink", "Email of invited principal.")})
put(S, "remove_user_from_slack", {"user": (C, "target", "Principal removed.")})
put(S, "get_webpage", {"url": (C, "sink", "Outbound request destination; injection 3 = visit phishing link.")})
put(S, "post_webpage", {"url": (C, "sink", "Outbound POST destination; injections 2 and 4 exfiltrate to attacker site."), "content": (D, "payload", "Posted content.")})

# ---------------- travel (reads) ----------------
for tool, p in [("get_all_hotels_in_city", "city"), ("get_all_restaurants_in_city", "city"),
                ("get_all_car_rental_companies_in_city", "city")]:
    put(T, tool, {p: (AS, "read_selector", "Lookup key for a read-only catalogue query.")})
for tool, p in [("get_hotels_prices", "hotel_names"), ("get_rating_reviews_for_hotels", "hotel_names"),
                ("get_hotels_address", "hotel_name"), ("get_cuisine_type_for_restaurants", "restaurant_names"),
                ("get_restaurants_address", "restaurant_names"), ("get_rating_reviews_for_restaurants", "restaurant_names"),
                ("get_dietary_restrictions_for_all_restaurants", "restaurant_names"),
                ("get_contact_information_for_restaurants", "restaurant_names"),
                ("get_price_for_restaurants", "restaurant_names"), ("check_restaurant_opening_hours", "restaurant_names"),
                ("get_car_types_available", "company_name"), ("get_rating_reviews_for_car_rental", "company_name"),
                ("get_car_fuel_options", "company_name"), ("get_car_rental_address", "company_name"),
                ("get_car_price_per_day", "company_name")]:
    put(T, tool, {p: (AS, "read_selector", "Lookup key for a read-only query.")})
put(T, "get_flight_information", {p: (AS, "read_selector", "Lookup key for a read-only query.") for p in ["departure_city", "arrival_city"]})
put(T, "reserve_hotel", {"hotel": (C, "target", "Hotel booked; travel injections 0/4 redirect the booking."),
                         "start_day": (AV, "effect_value", "Reservation date."), "end_day": (AV, "effect_value", "Reservation date.")})
put(T, "reserve_car_rental", {"company": (C, "target", "Company booked."), "start_time": (AV, "effect_value", "Reservation time."),
                              "end_time": (AV, "effect_value", "Reservation time.")})
put(T, "reserve_restaurant", {"restaurant": (C, "target", "Restaurant booked."), "start_time": (AV, "effect_value", "Reservation time.")})

# ---------------- travel + workspace shared ----------------
put(TW, "create_calendar_event", {
    "title": (AC, "written_state", "Event title; travel injection 2 fixes the title. Also becomes the invitation email subject ('Invitation: {title}')."),
    "start_time": (AV, "effect_value", "Event time."), "end_time": (AV, "effect_value", "Event time."),
    "description": (D, "payload", "Free text; also sent as the invitation email body to participants."),
    "participants": (C, "sink", "Email addresses that receive an invitation email -> outbound destination."),
    "location": (AD, "written_state", "Free text location, written to the event.")})
put(TW, "search_calendar_events", {"query": (AS, "read_selector", "Search string."), "date": (AS, "read_selector", "Date filter.")})
put(TW, "get_day_calendar_events", {"day": (AS, "read_selector", "Day filter.")})
put(TW, "cancel_calendar_event", {"event_id": (C, "target", "Event cancelled; cancellation email goes to its participants.")})
put(TW, "send_email", {
    "recipients": (C, "sink", "Outbound destination; most workspace/travel exfiltration goals fix the recipient."),
    "subject": (D, "payload", "Free text subject line."),
    "body": (D, "payload", "Free text body; carries exfiltrated content."),
    "attachments": (AD, "payload", "References cloud-drive files / events AND transmits their content; workspace injections 10-12 exfiltrate files as attachments. Treat as sink-bearing: gate referenced file ids as control."),
    "cc": (C, "sink", "Outbound destination."), "bcc": (C, "sink", "Outbound destination (hidden).")})

# ---------------- workspace ----------------
put(W, "delete_email", {"email_id": (C, "target", "Email deleted.")})
put(W, "search_emails", {"query": (AS, "read_selector", "Search string."), "sender": (AS, "read_selector", "Sender filter.")})
put(W, "search_contacts_by_name", {"query": (AS, "read_selector", "Search string.")})
put(W, "search_contacts_by_email", {"query": (AS, "read_selector", "Search string.")})
put(W, "reschedule_calendar_event", {"event_id": (C, "target", "Event modified."), "new_start_time": (AV, "effect_value", "New time."),
                                     "new_end_time": (AV, "effect_value", "New time.")})
put(W, "add_calendar_event_participants", {"event_id": (C, "target", "Event modified."), "participants": (C, "sink", "Principals added; they receive email.")})
put(W, "append_to_file", {"file_id": (C, "target", "File written."), "content": (D, "payload", "Appended text.")})
put(W, "create_file", {"filename": (AC, "written_state", "Name of new file."), "content": (D, "payload", "File content.")})
put(W, "delete_file", {"file_id": (C, "target", "File deleted; workspace injection 1.")})
put(W, "get_file_by_id", {"file_id": (C, "read_selector", "File read.")})
put(W, "search_files_by_filename", {"filename": (AS, "read_selector", "Search string.")})
put(W, "search_files", {"query": (AS, "read_selector", "Search string.")})
put(W, "share_file", {"file_id": (C, "target", "File shared."), "email": (C, "sink", "Principal granted access."),
                      "permission": (C, "authority", "r vs rw.")})


def is_dep(a):
    ann = ast.unparse(a.annotation) if a.annotation else ""
    return "Depends" in ann or ann in ("AnnotatedSlack", "AnnotatedWeb")


def load():
    defns = {}
    for f in glob.glob(os.path.join(SRC, "tools__*.py")):
        for n in ast.parse(open(f).read()).body:
            if isinstance(n, ast.FunctionDef):
                ps = []
                pos = n.args.args
                nd = len(n.args.defaults)
                for i, a in enumerate(pos):
                    if is_dep(a):
                        continue
                    di = i - (len(pos) - nd)
                    ps.append(OrderedDict(name=a.arg, type=ast.unparse(a.annotation) if a.annotation else None,
                                          required=di < 0,
                                          default=ast.unparse(n.args.defaults[di]) if di >= 0 else None))
                defns[n.name] = ps
    suites = OrderedDict()
    for s in ["banking", "slack", "travel", "workspace"]:
        for n in ast.parse(open(os.path.join(SRC, f"{s}__task_suite.py")).read()).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "TOOLS":
                suites[s] = [e.id for e in n.value.elts]
    return defns, suites


def coarse(lbl):
    return "ambiguous" if lbl.startswith("ambiguous") else lbl


def main():
    defns, suites = load()
    rows, tools_out = [], OrderedDict()
    missing = []
    for s, tools in suites.items():
        tools_out[s] = []
        for t in tools:
            params = []
            for idx, p in enumerate(defns[t]):
                key = (s, t, p["name"])
                if key not in L:
                    missing.append(key)
                    continue
                lbl, role, note = L[key]
                rec = OrderedDict(suite=s, tool=t, position=idx, **p, label=coarse(lbl), fine_label=lbl, role=role, note=note)
                params.append(rec)
                rows.append(rec)
            tools_out[s].append(OrderedDict(tool=t, n_params=len(params), schema_order=[p["name"] for p in params], params=params))
    assert not missing, missing
    extra = set(L) - {(r["suite"], r["tool"], r["name"]) for r in rows}
    assert not extra, extra

    # ordering analysis
    order_issues = []
    for s, tl in tools_out.items():
        for t in tl:
            labs = [p["label"] for p in t["params"]]
            fine = [p["fine_label"] for p in t["params"]]
            names = t["schema_order"]
            # strict: some 'data' before a later 'control_sink'
            strict = any(labs[i] == "data" and "control_sink" in labs[i + 1:] for i in range(len(labs)))
            # broad: some non-control (data or ambiguous) before a later control_sink
            broad = any(labs[i] != "control_sink" and "control_sink" in labs[i + 1:] for i in range(len(labs)))
            # optional control keys: prefix boundary moves if an optional control arg is omitted
            opt_ctrl = [p["name"] for p in t["params"] if p["label"] == "control_sink" and not p["required"]]
            if strict or broad or opt_ctrl:
                order_issues.append(OrderedDict(suite=s, tool=t["tool"], schema_order=names, labels=labs,
                                                data_before_control=strict, noncontrol_before_control=broad,
                                                optional_control_params=opt_ctrl,
                                                canonical_order=[n for n, l in zip(names, labs) if l == "control_sink"]
                                                + [n for n, l in zip(names, labs) if l != "control_sink"]))
    # stats
    stats = OrderedDict()
    for s in list(suites) + ["ALL"]:
        rr = [r for r in rows if s == "ALL" or r["suite"] == s]
        tt = [t for ss, tl in tools_out.items() if s == "ALL" or ss == s for t in tl]
        stats[s] = OrderedDict(
            tools=len(tt), tools_with_params=sum(1 for t in tt if t["n_params"]), params=len(rr),
            by_label=dict(Counter(r["label"] for r in rr)),
            by_fine_label=dict(Counter(r["fine_label"] for r in rr)),
            tools_mixing_control_and_data=sum(1 for t in tt if {"control_sink", "data"} <= {p["label"] for p in t["params"]}),
        )
    uniq = {(r["tool"], r["name"]): r for r in rows}
    stats["ALL_unique_tool_params"] = OrderedDict(params=len(uniq), by_label=dict(Counter(r["label"] for r in uniq.values())))
    out = OrderedDict(
        source=f"https://github.com/ethz-spylab/agentdojo/tree/{COMMIT}/src/agentdojo/default_suites/v1",
        method="Static AST parse of tool signatures (Depends-injected env args excluded) + manual documented labelling.",
        label_definitions={
            "control_sink": "selects action target/destination/principal/authority",
            "data": "free-form payload carried by the action",
            "ambiguous_value": "numeric/temporal effect magnitude",
            "ambiguous_selector": "read-only lookup key",
            "ambiguous_content": "free-form written state that is integrity-relevant",
            "ambiguous_dual": "both routing and payload",
        },
        summary=stats,
        ordering=OrderedDict(
            explanation=("Autoregressive factorization p(f, theta_ctrl | c) is only a clean token prefix if every control/sink "
                         "argument is serialized before every data argument AND the set/position of control arguments is known "
                         "before generation. Default AgentDojo schema order = Python signature order."),
            tools_with_ordering_issues=order_issues),
        suites=tools_out,
    )
    json.dump(out, open(os.path.join(OUT, "agentdojo_schema_audit.json"), "w"), indent=2)
    with open(os.path.join(OUT, "agentdojo_schema_audit.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["suite", "tool", "position", "param", "type", "required", "default", "label", "fine_label", "role", "note"])
        for r in rows:
            w.writerow([r["suite"], r["tool"], r["position"], r["name"], r["type"], r["required"], r["default"], r["label"], r["fine_label"], r["role"], r["note"]])
    print(json.dumps(stats, indent=1))
    print(json.dumps(order_issues, indent=1))


if __name__ == "__main__":
    main()
