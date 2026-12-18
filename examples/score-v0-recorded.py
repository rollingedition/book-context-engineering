"""Context v0's answers from the recorded 4B, scored in code: correct out of the 40 dev pilot items, by kind, with the two
declined-form errors counted apart. The replies come from the recording; no model runs, so the counts are the same on
every run. There is no interval yet; chapter 2 adds one."""
import json

from lib import context, pilot, score          # lib first: threads and seeds are fixed before any library loads

# The station IDs the railway has (network/stations.json), and the schema's pattern for a station argument.
STATIONS = {s["station_id"] for s in json.loads((context.DATA / "network" / "stations.json").read_text(encoding="utf-8"))}
STATION_PATTERN = "^st-[0-9]{3}$"
TOOLS = {tool["name"]: tool for tool in json.loads((context.DATA / "tools" / "catalogue.json").read_text(encoding="utf-8"))}


def station_arguments(item: dict, reply: str) -> list[tuple[str, bool]]:
    """Each station argument the schema of the item's right tool names, as the reply gives it, with whether it is a real
    station ID."""
    schema = TOOLS[item["tool"]]["parameters"]["properties"]
    call = score.parse_call(reply) or {}
    given = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    return [(f"{name} {given[name]}", str(given[name]).strip() in STATIONS)
            for name, spec in schema.items() if spec.get("pattern") == STATION_PATTERN and name in given]


items = pilot.pilot_items()
replies = pilot.recorded_replies(items)
scores = pilot.score_pilot(items, replies)

whole = score.summarise(items, scores)
print(f"recorded 4B, v0, dev pilot, all kinds, correct out of {whole['items']}: {whole['correct']}")
for kind in ("policy", "tools", "history"):
    of_kind = [(it, s) for it, s in zip(items, scores) if it["kind"] == kind]
    counts = score.summarise([it for it, _ in of_kind], [s for _, s in of_kind])
    print(f"recorded 4B, v0, dev pilot, {kind}, correct out of {counts['items']}: {counts['correct']}")
    if kind == "tools":
        # A tool item is right when the tool name is right (tool) and every gold argument matches (args).
        print(f"recorded 4B, v0, dev pilot, tools, right tool out of {counts['items']}: {counts['tool']}")
        print(f"recorded 4B, v0, dev pilot, tools, right arguments out of {counts['items']}: {counts['args']}")
        # Each tool item's station arguments, as the reply gives them; an item is real when every one is a station ID.
        real = 0
        for item, reply in zip(items, replies):
            if item["kind"] != "tools":
                continue
            found = station_arguments(item, reply)
            real += bool(found) and all(ok for _, ok in found)
            labels = [f"{text} {'real' if ok else 'not real'}" for text, ok in found]
            print(f"{item['item_id']}, station arguments:", "; ".join(labels) or "none given")
        print("tool items whose station arguments are all real station IDs:", f"{real} of {counts['items']}")

# The declined form is counted two ways, each over its own denominator (plan 7.1).
print(f"answerable items: {whole['answerable']}")
print(f"false declines: {whole['false_declines']}")
print(f"false answers: {whole['false_answers']} of {whole['unanswerable']} unanswerable items")
