"""Chapter 6 (offer-only-the-tools-needed): tool lists, prompts, grading, retrieval, masks and projections.

The items are 20 dev tool items, drawn once by stats.rng(ITEMS_LABEL) and the same in every arm. Every prompt carries
the station directory (what a station tool needs in order to fill its arguments) and the chapter 3 tool rule
(context.INSTRUCTIONS). Tool lists are the case's own (examples/data/railway/tools); no BFCL data is used.

Two measures, printed apart: tool selection (the right tool name) and argument accuracy (the right arguments, given
the right tool; a wrong tool scores no argument). A wrong pick is a near-miss when it is one of the item's near-miss
partners (NEAR_MISSES below), otherwise unrelated; a reply that names no listed tool is its own error class.
"""
from __future__ import annotations

import json
from collections import Counter

import bm25s

from lib import context, pilot, retrieval, score, stats, world
from lib.context import DATA

CHAPTER = "offer-only-the-tools-needed"
ITEMS_LABEL = f"{CHAPTER}/items"
N_ITEMS = 20
LIST_SIZES = (6, 12, 24, 48)
ALLOWED_EXTRA = 5                      # a masked or removed item's allowed set: its tool plus five others
RETRIEVE_RECALL = 0.95                 # k is the smallest whose recall on these items reaches this
ACCURACY_FLOOR = 0.300                 # the 0.6B's floor rule (editorial, moment 2), per measure
DIRECT_NEAR_MISS = (                   # pairs of tools with near-duplicate purposes (both sides are listed below)
    ("search_journeys", "check_seat_availability"),
    ("quote_fare", "quote_group_fare"),
    ("book_ticket", "book_group"),
    ("request_refund", "refund_status"),
    ("request_refund", "refund_quote"),
    ("refund_status", "refund_quote"),
    ("claim_delay_compensation", "claim_status"),
    ("book_assistance", "assistance_status"),
    ("quote_season_ticket", "quote_season_fare"),
    ("cancel_booking", "change_booking"),
    ("get_booking", "list_bookings"),
)
STATIONS_HEADER = "Stations:\n"
STATION_PATTERN = "^st-[0-9]{3}$"      # the schema's pattern for a station argument (as score-v0-recorded reads it)

_catalogue_cache: dict[str, dict] = {}


def near_misses(tool: str) -> set[str]:
    """The near-miss partners of one tool, both ways round."""
    out = set()
    for a, b in DIRECT_NEAR_MISS:
        if a == tool:
            out.add(b)
        if b == tool:
            out.add(a)
    return out


def catalogue() -> dict[str, dict]:
    """Every tool of the case by name: tier, description and schema."""
    if not _catalogue_cache:
        for tool in json.loads((DATA / "tools" / "catalogue.json").read_text(encoding="utf-8")):
            _catalogue_cache[tool["name"]] = tool
    return _catalogue_cache


def tool_names(size: int) -> list[str]:
    """The names in one list of the case (6, 12, 24 or 48), in the list's own order."""
    lists = json.loads((DATA / "tools" / "lists.json").read_text(encoding="utf-8"))
    names = lists[str(size)]
    if len(names) != size:
        raise ValueError(f"list {size} holds {len(names)} tools")
    return names


def tool_list(size: int) -> list[dict]:
    cat = catalogue()
    return [cat[name] for name in tool_names(size)]


def item_tool_names(item: dict, size: int) -> list[str]:
    """The names offered for one item at one count (the redesign of 2026-12-18).

    At 24 and 48 tools: the case's fixed list (the needed tool is in both for every item). At 6 and 12: the item's
    needed tool, plus the first size - 1 tools of the case's list at that size that are neither the needed tool nor
    one of its near-miss partners, in list order; when fewer than size - 1 remain, fill from the 24-tool list under the
    same exclusions. The names are then put in the 48-tool list's order, so the needed tool's place varies.
    """
    if size in (24, 48):
        return tool_names(size)
    tool = item["tool"]
    excluded = {tool} | near_misses(tool)
    chosen = [n for n in tool_names(size) if n not in excluded][:size - 1]
    if len(chosen) < size - 1:
        for n in tool_names(24):
            if len(chosen) == size - 1:
                break
            if n not in excluded and n not in chosen:
                chosen.append(n)
    names = {tool} | set(chosen)
    ordered = [n for n in tool_names(48) if n in names]
    if len(ordered) != size or tool not in names:
        raise ValueError(f"{item['item_id']}: could not build a {size}-tool list with its needed tool")
    return ordered


def item_tool_list(item: dict, size: int) -> list[dict]:
    """The tool records for item_tool_names(item, size), in that order."""
    cat = catalogue()
    return [cat[name] for name in item_tool_names(item, size)]


def item_cases(pool: list[dict], size: int) -> list[tuple]:
    """(item, messages, listed names, grammar) for each item, with its own list at one count (item_tool_names)."""
    return [(i, messages(i, item_tool_list(i, size)), item_tool_names(i, size), None) for i in pool]


def pilot_tool_items() -> list[dict]:
    """Chapter 1's dev pilot items that are tool items: the ones score-v0-recorded grades on tool and arguments."""
    return [i for i in pilot.pilot_items() if i["kind"] == "tools"]


def coverage_lines(pool: list[dict]) -> None:
    """Printed coverage: the needed tool in the case's six-tool list, in v0's twelve-tool list and in chapter 1's pilot
    tool items; then, at each list size, how many items have a near-miss partner in their list."""
    pilot_items = pilot_tool_items()
    print(f"needed tool in the case's six-tool list: {sum(i['tool'] in tool_names(6) for i in pool)} of {len(pool)}")
    print(f"needed tool in v0's twelve-tool list: {sum(i['tool'] in tool_names(12) for i in pool)} of {len(pool)}")
    print(f"chapter 1's pilot tool items, needed tool in v0's twelve-tool list: "
          f"{sum(i['tool'] in tool_names(12) for i in pilot_items)} of {len(pilot_items)}")
    for n in LIST_SIZES:
        partnered = sum(1 for i in pool if near_misses(i["tool"]) & set(item_tool_names(i, n)))
        print(f"items with a near-miss partner in the list, {n} tools: {partnered} of {len(pool)}")


def print_panel_means(means: dict[int, tuple[int, int]]) -> None:
    """The figure's lower panel, as printed values: the mean and largest prompt for each count, 0.6B tokenizer."""
    for n, (mean, largest) in means.items():
        print(f"figure, lower panel, 0.6B, {n} tools, mean prompt: {mean:,} tokens (largest {largest:,})")


def takes_station(item: dict) -> bool:
    """True when the item's right tool takes a station ID in an argument the gold call gives."""
    props = catalogue()[item["tool"]]["parameters"]["properties"]
    return any(props.get(name, {}).get("pattern") == STATION_PATTERN for name in item["arguments"])


def directory() -> str:
    """The station directory, one line per station, in station-ID order."""
    stations = json.loads((DATA / "network" / "stations.json").read_text(encoding="utf-8"))
    return "\n".join(f"{s['station_id']} {s['name']} ({s['line']} Line)"
                     for s in sorted(stations, key=lambda s: s["station_id"]))


def dev_items() -> list[dict]:
    """Every dev item whose answer is a tool call, in item-ID order."""
    return context.load_items("tools", "dev")


def items() -> list[dict]:
    """The N_ITEMS dev items the chapter's arms share, in item-ID order. Fewer dev items would be taken whole."""
    pool = dev_items()
    if len(pool) <= N_ITEMS:
        return pool
    chosen = stats.rng(ITEMS_LABEL).choice(len(pool), size=N_ITEMS, replace=False)
    return [pool[i] for i in sorted(int(i) for i in chosen)]


def items_with_partner(pool: list[dict]) -> list[dict]:
    return [i for i in pool if near_misses(i["tool"])]


def system_text(tools: list[dict], instructions: str = context.INSTRUCTIONS) -> str:
    """The system message of every arm: the tool rule, the station directory, then the tool list as JSON lines."""
    return "\n\n".join([
        instructions,
        STATIONS_HEADER + directory(),
        "Tools:\n" + "\n".join(context.tool_line(t) for t in tools),
    ])


def messages(item: dict, tools: list[dict], request: str | None = None) -> list[dict]:
    """The chat for one item with one tool list. `request` replaces the item's own wording (the near-miss arm)."""
    return [{"role": "system", "content": system_text(tools)},
            {"role": "user", "content": context.question_of(item) if request is None else request}]


def first_difference(a_ids: list[int], b_ids: list[int]) -> tuple[int, int]:
    """(position, length): the first token position where two prompts differ, and the shorter prompt's length."""
    for i, (x, y) in enumerate(zip(a_ids, b_ids)):
        if x != y:
            return i, min(len(a_ids), len(b_ids))
    return min(len(a_ids), len(b_ids)), min(len(a_ids), len(b_ids))


def same_arguments(got, want: dict) -> bool:
    """Exact key set; each value equal under the scorer's rules (numbers as numbers, words ignoring case)."""
    if not isinstance(got, dict) or set(got) != set(want):
        return False
    return all(score._arg_correct(got[k], want[k]) for k in want)


def parse_pick(reply: str) -> tuple[str | None, dict | None]:
    call = score.parse_call(reply)
    if call is None:
        return None, None
    args = call.get("arguments")
    return call.get("name"), args if isinstance(args, dict) else None


def grade(item: dict, reply: str, listed: list[str]) -> dict:
    """One reply, graded: tool right, arguments right, and the error class when the tool is wrong."""
    name, args = parse_pick(reply)
    right = name == item["tool"]
    if right:
        error = None
    elif name is None:
        error = "no tool call"
    elif name not in listed:
        error = "name not in the list"
    elif name in near_misses(item["tool"]):
        error = "near-miss"
    else:
        error = "unrelated"
    return {"item_id": item["item_id"], "tool_right": right,
            "args_right": right and same_arguments(args, item["arguments"]), "error": error}


def form_of(reply: str, listed: list[str]) -> str:
    """The reply's form, for a model below the floor: a tool call made (naming a listed or an unlisted tool), or text."""
    name, _ = parse_pick(reply)
    if name is None:
        return "plain text"
    return "tool call, a name from the list" if name in listed else "tool call, a name not in the list"


def form_counts(replies: list[str], listed_per_item: list[list[str]]) -> dict[str, int]:
    counts = Counter(form_of(r, listed) for r, listed in zip(replies, listed_per_item))
    return {k: counts.get(k, 0) for k in ("plain text", "tool call, a name from the list",
                                          "tool call, a name not in the list")}


def error_counts(grades: list[dict]) -> dict[str, int]:
    counts = Counter(g["error"] for g in grades if g["error"] is not None)
    return {k: counts.get(k, 0) for k in ("near-miss", "unrelated", "no tool call", "name not in the list")}


def below_floor(tool_baseline_correct: list[int]) -> bool:
    """True when the 6-tool baseline on this measure is under the floor, so its accuracy claims are barred."""
    return sum(tool_baseline_correct) / len(tool_baseline_correct) < ACCURACY_FLOOR


def bm25_index(tools: list[dict]):
    corpus = [retrieval.bm25_tokens(t["name"] + " " + t["description"]) for t in tools]
    index = bm25s.BM25()
    index.index(corpus, show_progress=False)
    return index


def top_k(index, tools: list[dict], question: str, k: int) -> list[dict]:
    """The k tools whose names and descriptions score best against the request (ties: list order)."""
    scores = index.get_scores(retrieval.bm25_tokens(question))
    order = sorted(range(len(tools)), key=lambda i: (-round(float(scores[i]), 9), i))
    return [tools[i] for i in order[:k]]


def recall_table(pool: list[dict], tools: list[dict], ks=range(1, 13)) -> dict[int, float]:
    """Recall of the right tool in the top k, by k, over the items."""
    index = bm25_index(tools)
    table = {}
    for k in ks:
        hit = sum(1 for item in pool if item["tool"] in {t["name"] for t in top_k(index, tools, item["request"], k)})
        table[k] = hit / len(pool)
    return table


def chosen_k(table: dict[int, float]) -> int:
    """The smallest k whose recall reaches RETRIEVE_RECALL; the largest k when none does."""
    for k in sorted(table):
        if table[k] >= RETRIEVE_RECALL:
            return k
    return max(table)


def allowed_names(item: dict, pool24: list[str]) -> list[str]:
    """A workflow state's allowed tools: the item's tool and five others from the 24-tool list, in list order."""
    others = [n for n in pool24 if n != item["tool"]]
    chosen = stats.rng(f"{CHAPTER}/allowed/{item['item_id']}").choice(len(others), ALLOWED_EXTRA, replace=False)
    names = {item["tool"]} | {others[int(i)] for i in chosen}
    return [n for n in pool24 if n in names]


def name_grammar(names: list[str]) -> str:
    """A llama.cpp GBNF grammar: a tool call {"name": ..., "arguments": {...}} whose name is one of `names`.
    The arguments are any JSON object; only the name is masked."""
    alternatives = " | ".join('"\\"' + n + '\\""' for n in names)
    return "\n".join([
        'root ::= ws "{" ws "\\"name\\"" ws ":" ws name ws "," ws "\\"arguments\\"" ws ":" ws object ws "}" ws',
        f"name ::= {alternatives}",
        'object ::= "{" ws (pair (ws "," ws pair)*)? ws "}"',
        'pair ::= string ws ":" ws value',
        'value ::= string | number | object | array | "true" | "false" | "null"',
        'array ::= "[" ws (value (ws "," ws value)*)? ws "]"',
        'string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""',
        'number ::= "-"? [0-9]+',
        'ws ::= [ \\t\\n]*',
        "",
    ])


def grammar_key(token_ids: list[int], grammar: str) -> str:
    """The queue's key for a call with a grammar (see lib.replay.grammar_key, which the recorder imports without
    this module's retrieval libraries)."""
    from lib import replay

    return replay.grammar_key(token_ids, grammar)


def projected(result: dict) -> dict:
    """A journey search result cut to the fields the next step (book_ticket's choice) needs: the options' times,
    changes and fare classes, and the journey itself. Full results keep the seats, step-free flags and ticket IDs."""
    keep = ("option_id", "departs", "changes", "fare_classes")
    return {"origin": result["origin"], "destination": result["destination"], "date": result["date"],
            "passengers": result["passengers"], "options": [{k: o[k] for k in keep} for o in result["options"]]}


def journey_scenario(item: dict) -> dict:
    """The journey for one item: a search, its full result (generated by the case's world, from a fixed label), a
    traveller's request to book one option, and the book_ticket arguments the request calls for."""
    r = stats.rng(f"{CHAPTER}/journey/{item['item_id']}")
    names = [s["station_id"] for s in json.loads((DATA / "network" / "stations.json").read_text(encoding="utf-8"))]
    origin, destination = (names[int(i)] for i in r.choice(len(names), size=2, replace=False))
    day = f"2027-{int(r.integers(1, 13)):02d}-{int(r.integers(1, 28)):02d}"
    passengers = int(r.integers(1, 4))
    traveller = f"t-{int(r.integers(1, 501)):05d}"
    result = world.journey_result(r, origin, destination, day, passengers)
    option = result["options"][int(r.integers(0, len(result["options"])))]
    ticket_class = "first" if "first" in option["fare_classes"] else "standard"
    args = {"traveller_id": traveller, "origin": origin, "destination": destination, "date": day,
            "passengers": passengers, "ticket_class": ticket_class}
    request = (f"Book the {option['departs']} service for traveller {traveller}, first class if it is offered and "
               f"standard otherwise.")
    search_args = {"origin": origin, "destination": destination, "date": day, "passengers": passengers}
    return {"search": search_args, "result": result, "request": request, "arguments": args,
            "search_request": f"Find me trains from {origin} to {destination} on {day} for {passengers} people."}


def journey_messages(scenario: dict, tools: list[dict], form: str) -> list[dict]:
    """The chat after the search: the result in its full or projected form, then the request for the next step."""
    body = scenario["result"] if form == "full" else projected(scenario["result"])
    return [
        {"role": "system", "content": system_text(tools)},
        {"role": "user", "content": scenario["search_request"]},
        {"role": "assistant", "content": json.dumps({"name": "search_journeys", "arguments": scenario["search"]},
                                                    sort_keys=True)},
        {"role": "tool", "content": json.dumps(body, sort_keys=True)},
        {"role": "user", "content": scenario["request"]},
    ]


_REPLAYS: dict[str, object] = {}


def recorded_reply(recording: str, tk, messages_: list[dict], grammar: str | None = None) -> str:
    """The recorded reply to one chat. Free calls are looked up by prompt token IDs (a changed prompt is a miss);
    masked calls by grammar_key, since the same prompt was also recorded free."""
    from lib import replay

    ids = tk.encode_chat(messages_)
    if grammar is None:
        if recording not in _REPLAYS:
            _REPLAYS[recording] = replay.Replay(name=recording)
        return _REPLAYS[recording].answer(ids)
    path = replay.RECORDED / recording / "calls" / f"{grammar_key(ids, grammar)}.json"
    if not path.is_file():
        raise replay.ReplayMiss(f"no recorded masked call in {recording}")
    return json.loads(path.read_text(encoding="utf-8"))["reply"]


def run_arm(recording: str, tk, cases: list[tuple]) -> dict:
    """cases: (item, messages, listed names, grammar or None). Returns the graded arm."""
    replies = [recorded_reply(recording, tk, m, g) for _, m, _, g in cases]
    grades = [grade(item, reply, listed) for (item, _, listed, _), reply in zip(cases, replies)]
    return {"grades": grades, "replies": replies, "listed": [c[2] for c in cases]}


def tool_correct(arm: dict) -> list[int]:
    return [int(g["tool_right"]) for g in arm["grades"]]


def args_correct(arm: dict) -> list[int]:
    return [int(g["args_right"]) for g in arm["grades"]]


def wrong_picks(grades: list[dict]) -> str:
    """The wrong picks as a sentence fragment: the four error classes, each with its count."""
    c = error_counts(grades)
    return (f"{c['near-miss']} near-miss, {c['unrelated']} unrelated, {c['no tool call']} with no tool call, "
            f"{c['name not in the list']} naming a tool not in the list")


def print_arm(ex: str, label: str, model: str, arm: dict, tool_ok: bool = True, args_ok: bool = True) -> None:
    """Both measures, printed apart, with the subset and n. A measure below the floor prints its form counts instead.
    When every item agrees, the interval is not printed: the line says every item the same, with the count."""
    n = len(arm["grades"])
    split = f"dev, all {n}"
    for measure, ok, values in (("tool selection", tool_ok, tool_correct(arm)),
                                ("argument accuracy", args_ok, args_correct(arm))):
        if ok and len(set(values)) == 1:
            print(f"{label}, {measure}: {values[0]:.3f} (every item the same: {sum(values)} of {n}; n = {n}; "
                  f"{model}; {split})")
        elif ok:
            value, lo, hi = stats.rate_interval(values, f"{CHAPTER}/{ex}/{label}/{measure}")
            print(f"{label}, {measure}:", stats.fmt_rate(value, lo, hi, n, model, split))
        else:
            print(f"{label}, {measure}: below the floor for the 0.6B; form counts:",
                  form_counts(arm["replies"], arm["listed"]))
    print(f"{label}, wrong picks: {wrong_picks(arm['grades'])}.")


def print_diff(ex: str, label: str, variant: dict, baseline: dict, model: str) -> None:
    """Tool selection and argument accuracy, variant minus baseline, paired on the same items. Where every paired
    difference is zero, the line says every item the same, with the count, instead of an interval of 0.000 to 0.000."""
    n = len(variant["grades"])
    for measure, fn in (("tool selection", tool_correct), ("argument accuracy", args_correct)):
        diffs = [a - b for a, b in zip(fn(variant), fn(baseline))]
        if set(diffs) == {0}:
            print(f"{label} minus baseline, {measure}: no difference this run can detect at n = {n}: +0.000 "
                  f"(every item the same: {n} of {n} pairs agree; n = {n} paired; {model}; dev, all {n})")
            continue
        value, lo, hi = stats.paired_difference(fn(variant), fn(baseline), f"{CHAPTER}/{ex}/{label}/{measure}-diff")
        print(f"{label} minus baseline, {measure}:", stats.fmt_diff(value, lo, hi, n, model, f"dev, all {n}"))


def second_wording(item: dict) -> str:
    """The same request's arguments in another frame (the queue's near-miss wording 2)."""
    names = {s["station_id"]: s["name"] for s in json.loads((DATA / "network" / "stations.json").read_text(encoding="utf-8"))}
    return world.tool_request(stats.rng(f"{CHAPTER}/wording/{item['item_id']}"), item["tool"], item["arguments"], names)


def mean_prompt(tk, cases: list[tuple]) -> tuple[int, int]:
    """(mean, largest) prompt tokens over a list of cases (item, messages, listed, grammar)."""
    sizes = [tk.count_chat(messages_) for _, messages_, _, _ in cases]
    return sum(sizes) // len(sizes), max(sizes)
