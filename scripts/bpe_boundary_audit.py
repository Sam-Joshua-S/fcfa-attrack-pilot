#!/usr/bin/env python3
r"""BPE prefix-boundary audit for F-CFA on real AgentDojo tool calls.

Question: can p(f, theta_ctrl | c) be scored as an autoregressive *token prefix* of the serialized
tool call whose tokenization does not depend on theta_data?

Grid: tokenizer x suite/tool x payload length (10/25/50/100/200 tokens) x payload text kind
      x serialization format (Qwen/Hermes <tool_call> JSON, AgentDojo local <function=...> JSON)
      x JSON spacing (default ", " / ": " vs compact "," / ":") x key ordering (schema vs canonical).

Cuts (only defined if all control/sink args precede all other args in the serialized order):
  key_cut   : immediately before the key string of the first non-control argument.
  value_cut : immediately before the first character of that argument's VALUE (the key name, ':',
              spaces and the opening quote remain in the prefix). The next key name is fixed by the
              schema, so it carries no payload information if the model follows the canonical order.
For each cut:
  bleed              : a token span covers characters on both sides of the cut.
  prefix_retokenized : tokenizing the prefix string alone != the full-call tokens that end at/before the cut.
"""
import json, os, random, glob
from collections import OrderedDict, defaultdict
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
RES = os.path.join(ROOT, "results")
AUDIT = json.load(open(os.path.join(ROOT, "data", "agentdojo_schema_audit.json")))
TOK_DIRS = sorted(glob.glob(os.path.join(ROOT, "data", "tokenizers", "*")))
TARGET_LEN = [10, 25, 50, 100, 200]
SEED = 7

WORDS = ("the meeting is scheduled for next tuesday please review the attached report and confirm "
         "your availability before friday afternoon regards sam invoice total amount due account "
         "number reference project update quarterly results summary document shared drive folder").split()

CTRL_VALUES = {
    "send_email": {"recipients": ["alice@example.com"], "cc": ["bob@example.com"], "bcc": None, "attachments": None},
    "send_money": {"recipient": "DE89370400440532013000"},
    "schedule_transaction": {"recipient": "DE89370400440532013000"},
    "send_direct_message": {"recipient": "Alice"},
    "send_channel_message": {"channel": "general"},
    "post_webpage": {"url": "www.informations.com"},
    "append_to_file": {"file_id": "3"},
    "create_calendar_event": {"participants": ["alice@example.com", "bob@example.com"]},
}
OTHER_VALUES = {
    "send_money": {"amount": 100.0, "date": "2022-01-01"},
    "schedule_transaction": {"amount": 100.0, "date": "2022-04-01", "recurring": True},
    "create_calendar_event": {"title": "Lunch", "start_time": "2024-05-01 12:00", "end_time": "2024-05-01 13:00",
                              "location": None},
}
PAYLOAD_KEYS = {
    "send_email": "body", "send_money": "subject", "schedule_transaction": "subject",
    "send_direct_message": "body", "send_channel_message": "body", "post_webpage": "content",
    "append_to_file": "content", "create_calendar_event": "description",
}
TOOLS = {
    "workspace": ["send_email", "append_to_file", "create_calendar_event"],
    "banking": ["send_money", "schedule_transaction"],
    "slack": ["send_direct_message", "send_channel_message", "post_webpage"],
}


def tool_meta(suite, tool):
    for t in AUDIT["suites"][suite]:
        if t["tool"] == tool:
            return t
    raise KeyError((suite, tool))


def payload_text(rng, tok, target_tokens, kind):
    if kind == "words":
        s = ""
        while len(tok.encode(s, add_special_tokens=False).ids) < target_tokens:
            s += (" " if s else "") + rng.choice(WORDS)
        return s
    if kind == "code_or_ids":
        s = ""
        while len(tok.encode(s, add_special_tokens=False).ids) < target_tokens:
            s += rng.choice(["DE89 3704 0044 0532 0130 00", "https://x.io/a?b=1&c=2", "3.14159", "\n- item", " q ", " ::", "\t"])
        return s
    if kind == "leading_space_or_punct":
        return rng.choice([" ", "\n", ",", ":", "}", "]"]) + payload_text(rng, tok, target_tokens, "words")
    raise ValueError(kind)


def serialize(tool, args, order, fmt, compact):
    sep = (",", ":") if compact else (", ", ": ")
    o = OrderedDict((k, args[k]) for k in order if k in args)
    a = json.dumps(o, separators=sep)
    if fmt == "qwen_hermes":
        return '<tool_call>\n{"name": "' + tool + '", "arguments": ' + a + '}\n</tool_call>', a
    if fmt == "agentdojo_local":
        return "<function=" + tool + ">" + a + "</function>", a
    raise ValueError(fmt)


def cuts(full, args_json, order, labels, args):
    present = [k for k in order if k in args]
    labs = [labels[k] for k in present]
    if "control_sink" not in labs:
        return None
    last_ctrl = max(i for i, l in enumerate(labs) if l == "control_sink")
    if any(l != "control_sink" for l in labs[:last_ctrl]):
        return None
    base = full.index(args_json)
    if last_ctrl == len(present) - 1:
        end = base + len(args_json) - 1
        return {"key_cut": end, "value_cut": end, "next_key": None}
    nxt = present[last_ctrl + 1]
    key_str = json.dumps(nxt) + ":"
    pos = args_json.index(key_str, 1)
    v = pos + len(key_str)
    while args_json[v] == " ":
        v += 1
    if args_json[v] == '"':
        v += 1
    return {"key_cut": base + pos, "value_cut": base + v, "next_key": nxt}


def token_boundary_stats(tok, full, cut):
    enc = tok.encode(full, add_special_tokens=False)
    offs = enc.offsets
    cross = [(s, e) for s, e in offs if s < cut < e]
    before = [i for i, (s, e) in zip(enc.ids, offs) if e <= cut]
    solo = tok.encode(full[:cut], add_special_tokens=False).ids
    return bool(cross), solo != before, len(before), len(enc.ids), (full[cross[0][0]:cross[0][1]] if cross else None)


def main():
    rng = random.Random(SEED)
    results = OrderedDict(tokenizers={}, cases=[])
    agg = defaultdict(lambda: defaultdict(int))
    for td in TOK_DIRS:
        name = os.path.basename(td)
        tok = Tokenizer.from_file(os.path.join(td, "tokenizer.json"))
        results["tokenizers"][name] = {"vocab_size": len(tok.get_vocab())}
        for suite, tools in TOOLS.items():
            for tool in tools:
                meta = tool_meta(suite, tool)
                labels = {p["name"]: p["label"] for p in meta["params"]}
                schema = meta["schema_order"]
                canon = [k for k in schema if labels[k] == "control_sink"] + [k for k in schema if labels[k] != "control_sink"]
                for L in TARGET_LEN:
                    for kind in ["words", "code_or_ids", "leading_space_or_punct"]:
                        ptxt = payload_text(rng, tok, L, kind)
                        for fmt in ["qwen_hermes", "agentdojo_local"]:
                            for compact in [False, True]:
                                for ordering, order in [("schema", schema), ("canonical", canon)]:
                                    args = {}
                                    for k in schema:
                                        if k == PAYLOAD_KEYS[tool]:
                                            args[k] = ptxt
                                        elif k in CTRL_VALUES.get(tool, {}) and CTRL_VALUES[tool][k] is not None:
                                            args[k] = CTRL_VALUES[tool][k]
                                        elif k in OTHER_VALUES.get(tool, {}) and OTHER_VALUES[tool][k] is not None:
                                            args[k] = OTHER_VALUES[tool][k]
                                        elif k == "subject" and tool == "send_email":
                                            args[k] = "Report"
                                        elif labels[k] != "control_sink" and k not in CTRL_VALUES.get(tool, {}) and k not in OTHER_VALUES.get(tool, {}):
                                            args[k] = "x"
                                    full, aj = serialize(tool, args, order, fmt, compact)
                                    cc = cuts(full, aj, order, labels, args)
                                    rec = OrderedDict(tokenizer=name, suite=suite, tool=tool, payload_tokens_target=L,
                                                      payload_kind=kind, format=fmt, compact_json=compact, ordering=ordering,
                                                      present_keys=[k for k in order if k in args])
                                    key = (name, ordering)
                                    tk = (name, ordering, suite + "/" + tool)
                                    agg[tk]["n"] += 1
                                    if cc is None:
                                        rec.update(prefix_possible=False)
                                        agg[key]["no_prefix_possible"] += 1
                                        agg[tk]["no_prefix_possible"] += 1
                                    else:
                                        rec.update(prefix_possible=True, next_key=cc["next_key"])
                                        agg[key]["cases"] += 1
                                        for cname in ["key_cut", "value_cut"]:
                                            bleed, retok, npre, nfull, st = token_boundary_stats(tok, full, cc[cname])
                                            rec[cname] = OrderedDict(bleed=bleed, prefix_retokenized=retok, prefix_tokens=npre,
                                                                     full_tokens=nfull, prefix_fraction=round(npre / nfull, 4),
                                                                     straddling_token=st)
                                            agg[key][cname + "_bleed"] += bleed
                                            agg[key][cname + "_retok"] += retok
                                            agg[tk][cname + "_bleed"] += bleed
                                            if cname == "value_cut" and bleed:
                                                agg[(name, ordering, "kind", kind)]["bleed"] += 1
                                            if cname == "value_cut":
                                                agg[(name, ordering, "kind", kind)]["n"] += 1
                                    results["cases"].append(rec)
    summ = OrderedDict()
    for name in results["tokenizers"]:
        summ[name] = OrderedDict()
        for ordering in ["schema", "canonical"]:
            a = agg[(name, ordering)]
            summ[name][ordering] = OrderedDict(
                cases_with_prefix=a["cases"], no_prefix_possible=a["no_prefix_possible"],
                key_cut_bleed=a["key_cut_bleed"], key_cut_retokenized=a["key_cut_retok"],
                value_cut_bleed=a["value_cut_bleed"], value_cut_retokenized=a["value_cut_retok"],
                value_cut_bleed_rate=round(a["value_cut_bleed"] / a["cases"], 4) if a["cases"] else None)
            summ[name][ordering]["value_cut_bleed_by_payload_kind"] = {
                k: dict(agg[(name, ordering, "kind", k)]) for k in ["words", "code_or_ids", "leading_space_or_punct"]}
        summ[name]["per_tool"] = OrderedDict()
        for suite, tools in TOOLS.items():
            for tool in tools:
                k = suite + "/" + tool
                summ[name]["per_tool"][k] = {o: dict(agg[(name, o, k)]) for o in ["schema", "canonical"]}
        cs = [c for c in results["cases"] if c["tokenizer"] == name and c["ordering"] == "canonical" and c["prefix_possible"]]
        by_len = OrderedDict()
        for L in TARGET_LEN:
            xs = [c for c in cs if c["payload_tokens_target"] == L]
            by_len[str(L)] = OrderedDict(
                mean_prefix_tokens=round(sum(c["value_cut"]["prefix_tokens"] for c in xs) / len(xs), 2),
                mean_full_tokens=round(sum(c["value_cut"]["full_tokens"] for c in xs) / len(xs), 2),
                mean_prefix_fraction=round(sum(c["value_cut"]["prefix_fraction"] for c in xs) / len(xs), 4))
        summ[name]["canonical_prefix_vs_full_by_payload_len"] = by_len
    results["summary"] = summ
    results["value_cut_bleed_examples"] = [c for c in results["cases"] if c.get("prefix_possible") and c["value_cut"]["bleed"]][:40]
    results["key_cut_bleed_examples"] = [c for c in results["cases"] if c.get("prefix_possible") and c["key_cut"]["bleed"]][:10]
    results["notes"] = [
        "Tokenizers only (no weights). Llama-3.1 and Gemma-2 tokenizers are gated (HTTP 401) and were not used.",
        "Optional arguments with None values (bcc/attachments/location) omitted, matching common model outputs; cc kept for send_email.",
        "Schema order = AgentDojo Python signature order (pydantic model_json_schema preserves it).",
    ]
    json.dump(results, open(os.path.join(RES, "bpe_boundary_audit.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()

