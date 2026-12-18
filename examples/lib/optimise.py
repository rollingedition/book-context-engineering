"""Chapter 10's DSPy program, metric, item sets and runs: the hand-tuned program, GEPA and bootstrap on the 4B and 0.6B,
the adapter comparison, and the dev and held-out predictions. Every run takes a language model (replay_lm) and returns
what its example prints; none calls a model itself. The held-out items are defined here and read only by a run that
its example names (the held-out log is kept by the example, never by this module)."""
import contextlib
import io
import re

import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from dspy.utils.exceptions import AdapterParseError

from lib import context as tasks, cache, instructions, replay, score, spec as specs, stats  # lib first

SPEC = specs.check(specs.load())
INSTRUCTION = cache.PROSE  # the spec's instruction part for policy calls (chapter 3), checked by spec.check


class Policy(dspy.Module):
    """One policy question: the spec's context and the question in, the answer out."""

    def __init__(self, instruction: str = INSTRUCTION):
        super().__init__()
        self.answer = dspy.Predict(dspy.Signature("context, question -> answer", instruction))

    def forward(self, context, question):
        return self.answer(context=context, question=question)


def answerable(split: str) -> list[dict]:
    """Answerable policy items of one split that the eligibility rule keeps, in item-ID order (as cache.policy_pool)."""
    return [i for i in tasks.eligible(tasks.load_items("policy", split=split)) if not instructions.is_unanswerable(i)]


def train_items() -> list[dict]:
    return answerable("train")


def dev_items(n: int = 20) -> list[dict]:
    return answerable("dev")[:n]


HELDOUT_POOL_LABEL = "ch10/heldout-0-6b"  # the 0.6B's 40 held-out items: a fixed draw from the answerable held-out items
HELDOUT_4B_LABEL = "ch10/heldout-4b"      # the 4B's 20: a fixed draw from those 40


def heldout_pool() -> list[dict]:
    """The 40 held-out items the 0.6B reads (heldout-0-6b), drawn with stats.rng(HELDOUT_POOL_LABEL) from the answerable
    held-out policy items, in item-ID order. Reading this list is a held-out read: only a run an example names does it."""
    pool = answerable("held-out")
    picks = sorted(stats.rng(HELDOUT_POOL_LABEL).choice(len(pool), size=40, replace=False).tolist())
    return [pool[i] for i in picks]


def heldout_items(n: int = 20) -> list[dict]:
    """The 4B's held-out items (heldout-4b): n drawn with stats.rng(HELDOUT_4B_LABEL) from heldout_pool(), in item-ID
    order. Only a run named by an example reads these; this module never reads them by itself."""
    pool = heldout_pool()
    picks = sorted(stats.rng(HELDOUT_4B_LABEL).choice(len(pool), size=n, replace=False).tolist())
    return [pool[i] for i in picks]


def open_recording(name: str) -> replay.Replay:
    """The book's recording `name`, or a ReplayMiss saying it has no calls yet (the round that makes it has not run)."""
    rep = replay.Replay(name=name)
    if not rep.calls_dir.is_dir() or len(rep) == 0:
        raise replay.ReplayMiss(f"recording {name} has no calls yet; its queue round has not been run")
    return rep


def to_examples(items: list[dict]) -> list[dspy.Example]:
    rows = []
    for item in items:
        inputs = specs.program_inputs(SPEC, item)
        rows.append(dspy.Example(**inputs, answer=item["answer"], answer_type=item["answer_type"],
                                 item_id=item["item_id"]).with_inputs("context", "question"))
    return rows


def metric(example, pred, trace=None) -> bool:
    """Chapter 1's check for the answer's type (score.answer_correct)."""
    return score.answer_correct(example.answer, pred.answer, example.answer_type)


def feedback_metric(gold, pred, trace=None, pred_name=None, pred_trace=None) -> ScoreWithFeedback:
    """GEPA's metric: the same check, with one line of feedback for its reflection."""
    ok = metric(gold, pred)
    text = "Correct." if ok else f"Expected {gold.answer!r} for this {gold.answer_type} question, got {pred.answer!r}."
    return ScoreWithFeedback(score=float(ok), feedback=text, objective_scores=None)


def is_miss(exc: BaseException) -> bool:
    """True if a recording's miss is at the root of exc. DSPy wraps an engine's errors in its own error class, with the
    original as the cause, so the miss is found by walking the causes."""
    while exc is not None:
        if isinstance(exc, replay.ReplayMiss):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def last_tokens(lm):
    """Prompt tokens of the most recent call on a replay LM, or None for a model with no replay engine."""
    engine = getattr(lm, "engine", None)
    return getattr(engine, "last_tokens", None)


def predict_all(program, examples: list[dspy.Example], lm, tag: dict, adapter=None) -> list[dict]:
    """Each item in turn. Each row holds the item's prompt tokens and whether its reply parsed. A recording's miss ends
    that item only (collect mode): its row holds None for correct and reply. An unparsed reply is wrong, not a miss."""
    rows = []
    with dspy.context(lm=lm, adapter=adapter):
        for ex in examples:
            lm.engine.tag = dict(tag, item_id=ex.item_id, kind="policy")
            try:
                pred = program(context=ex.context, question=ex.question)
            except AdapterParseError as exc:
                rows.append({"item_id": ex.item_id, "parsed": False, "correct": False, "reply": None,
                             "tokens": last_tokens(lm)})
                continue
            except Exception as exc:
                if not is_miss(exc):
                    raise
                rows.append({"item_id": ex.item_id, "parsed": None, "correct": None, "reply": None,
                             "tokens": last_tokens(lm)})
                continue
            rows.append({"item_id": ex.item_id, "parsed": True, "correct": metric(ex, pred), "reply": pred.answer,
                         "tokens": last_tokens(lm)})
    return rows


def run_bootstrap(lm, trainset: list[dspy.Example]):
    """BootstrapFewShot on the train items: its demonstrations are a trace, not a claim. Adaptive."""
    with dspy.context(lm=lm):
        return dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=2, max_labeled_demos=0,
                                     max_rounds=1).compile(Policy(), trainset=trainset)


def run_gepa(lm, reflection_lm, trainset: list[dspy.Example], valset: list[dspy.Example]):
    """GEPA on the 4B: train for its trainset, dev for its valset, 40 metric calls, one thread, seed 0. Adaptive."""
    with dspy.context(lm=lm):
        optimiser = dspy.GEPA(metric=feedback_metric, max_metric_calls=40, reflection_lm=reflection_lm,
                              num_threads=1, seed=0, track_stats=True)  # track_stats keeps GEPA's log; no prompt changes
        bars = io.StringIO()
        try:
            with contextlib.redirect_stdout(bars):  # GEPA's evaluator draws progress bars on stdout; they would print into .out files
                return optimiser.compile(Policy(), trainset=trainset, valset=valset)
        finally:
            for line in re.split(r"[\r\n]+", bars.getvalue()):
                if line.strip() and "it/s]" not in line and "Average Metric" not in line:
                    print(line)  # anything else GEPA printed is kept


def no_fallback(adapter):
    """The adapter with DSPy's JSON fallback off, so a parse failure is raised rather than retried as a second call."""
    adapter.use_json_adapter_fallback = False
    return adapter


def run_adapter_swap(lm, dev: list[dspy.Example], tag: dict) -> dict:
    """The hand-tuned program under ChatAdapter and under XMLAdapter, on the same dev items."""
    # No JSON fallback in either arm: a reply the adapter cannot parse is a parse failure (counted), not a second call.
    return {"chat": predict_all(Policy(), dev, lm, dict(tag, setting="chat"), no_fallback(dspy.ChatAdapter())),
            "xml": predict_all(Policy(), dev, lm, dict(tag, setting="xml"), no_fallback(dspy.XMLAdapter()))}


def run_dev(lm, dev: list[dspy.Example], program, tag: dict) -> list[dict]:
    """One program on the dev items (dev-4b runs it for the hand-tuned program and the optimised one)."""
    return predict_all(program, dev, lm, tag)


def spec_messages(item: dict, tool_request: bool) -> list[dict]:
    """The final spec's messages for one item, built by lib.spec (policy and tool requests)."""
    return specs.messages(SPEC, item, tool_request=tool_request)


def replay_gepa(recording: str = "gepa-4b"):
    """GEPA on the 4B, replayed from its recording: (program, engine). Deterministic (seed 0, one thread), so a run gives
    the same program each time. Raises ReplayMiss if any call the run makes is missing from the recording."""
    from lib import dspylm  # the replay engine is needed only here
    lm = dspylm.replay_lm("4b", open_recording(recording))
    program = run_gepa(lm, lm, to_examples(train_items()), to_examples(dev_items()))
    if lm.engine.misses:
        raise replay.ReplayMiss(f"{lm.engine.misses} call(s) missing from {recording}; its queue round is not complete")
    return program, lm.engine


def draw_by_context(points: dict, name: str = "dev-and-held-out-by-context"):
    """Chapter 10's figure: accuracy with its 95% interval, by context (one point per context), for dev and held-out.
    points maps each context to {"dev": (0/1 correct, label), "held-out": (0/1 correct, label)}. The interval is drawn
    under the label the example prints it under, so the figure and the printed line show the same interval. Each
    context's n is on its axis label. The 0.6B has no point here (it is below the floor)."""
    from lib import figures, stats  # the figure library is needed only for drawing
    fig, ax = figures.new_figure()
    names = list(points)
    for offset, split in ((-0.04, "dev"), (0.04, "held-out")):
        rates, los, his = [], [], []
        for context_name in names:
            correct, label = points[context_name][split]
            rate, lo, hi = stats.rate_interval(correct, label)
            rates.append(rate), los.append(lo), his.append(hi)
        ax.errorbar([x + offset for x in range(len(names))], rates,
                    yerr=[[r - lo for r, lo in zip(rates, los)], [hi - r for r, hi in zip(rates, his)]],
                    fmt="o", capsize=3, label=split)
    ax.set_xticks(range(len(names)), [f"{c} (dev n = {len(points[c]['dev'][0])}, held-out n = {len(points[c]['held-out'][0])})"
                                      for c in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy, 4B")
    ax.legend(title="split")
    figures.save(fig, name)
    return fig


def _value_of(reply: str):
    """The first number in a reply, as a Decimal (None if the reply has no number)."""
    from decimal import Decimal
    found = re.search(r"-?\d+(?:\.\d+)?", reply or "")
    return Decimal(found.group(0)) if found else None


def held_out_lines(held: list[dict], final_scores: list[dict], final_replies: list[str], hand_rows: list[dict],
                   hand_calls: int) -> list[str]:
    """Chapter 10's held-out lines beyond the accuracies, printed from the same recorded replies as the one read: each
    arm's false declines, the declines both arms share, the hand-tuned arm's calls, and the items where the arms disagree
    (each with its gold value, both replies, whether the value is the same, and whether the final spec added words).
    Every held-out item is answerable, so a decline is a false decline. No model runs."""
    n = len(held)
    final_ok = [s["correct"] for s in final_scores]
    hand_ok = [r["correct"] for r in hand_rows]
    f_dec = [bool(s["false_decline"]) for s in final_scores]
    h_dec = [score.declined(row["reply"] or "") for row in hand_rows]
    lines = [f"final spec, false declines over these {n} answerable items: {sum(f_dec)}",
             f"hand-tuned, false declines over these {n} answerable items: {sum(h_dec)}",
             f"held-out items both arms declined: {sum(a and b for a, b in zip(f_dec, h_dec))} of {n}",
             f"hand-tuned, calls answered from the recording: {hand_calls} for {n} items; "
             f"{hand_calls - n} extra calls (JSON fallback after a reply XML did not parse)"]
    disagree = [(item, f, h, fo, ho) for item, f, h, fo, ho in zip(held, final_replies, hand_rows, final_ok, hand_ok)
                if fo != ho]
    lines.append(f"held-out items where the arms disagree: {len(disagree)} of {n}")
    for item, f, row, fo, ho in disagree:
        h = row["reply"] or ""
        same = _value_of(f) is not None and _value_of(f) == _value_of(h)
        words = re.fullmatch(r"-?\d+(?:\.\d+)?", f.strip()) is None
        lines.append(f"disagreeing item {item['item_id']}: gold {item['answer']}; final spec {f!r}; hand-tuned {h!r}; "
                     f"same value {'yes' if same else 'no'}; final spec reply has words {'yes' if words else 'no'}")
    lines.append(f"disagreeing items that favour the final spec: {sum(fo and not ho for _, _, _, fo, ho in disagree)}")
    lines.append(f"disagreeing items that favour the hand-tuned program: {sum(ho and not fo for _, _, _, fo, ho in disagree)}")
    return lines


def rendered_lines(item) -> list[str]:
    """The default adapter with no adapter set, and the first lines of the prompt each adapter renders for one example
    (rendered locally by the adapter's format; no model is called)."""
    from dspy.adapters.utils import _get_adapter  # DSPy's implicit default when no adapter is set, at the pinned version
    inputs = {"context": item.context, "question": item.question}
    sig = Policy().answer.signature
    default = _get_adapter()
    lines = [f"default adapter with no adapter set: {type(default).__name__}, "
             f"use_native_function_calling = {default.use_native_function_calling}"]
    for label, adapter in (("ChatAdapter", dspy.ChatAdapter()), ("XMLAdapter", dspy.XMLAdapter())):
        prompt = adapter.format(sig, [], inputs)
        system = prompt.system.splitlines()
        where = next(n for n, line in enumerate(system, 1) if "You are the travel" in line)
        user = prompt.messages[-1].parts[0].text.splitlines()
        lines += [f"{label}, system message lines: {len(system)}",
                  f"{label}, instruction starts at system line: {where}",
                  f"{label}, system message first lines: " + " | ".join(line[:40] for line in system[:3]),
                  f"{label}, user message first line: {user[0][:40]!r}",
                  f"{label}, user message last line: {user[-1][:60]!r}"]
    return lines


def dev_points(tk) -> tuple[list[bool], list[bool]]:
    """Chapter 10's figure, dev points: the hand-tuned program (dev-4b) and the final spec (final-dev-4b), correct or not
    on the same 20 dev policy items. Raises ReplayMiss if either recording lacks a call the run makes (no model runs)."""
    from lib import dspylm, pilot  # needed only here
    dev = dev_items()
    lm = dspylm.replay_lm("4b", open_recording("dev-4b"))
    hand = run_dev(lm, to_examples(dev), Policy(), {"run": "dev-4b", "split": "dev", "setting": "hand-tuned"})
    if lm.engine.misses:
        raise replay.ReplayMiss(f"dev-4b is missing {lm.engine.misses} call(s) for the hand-tuned arm")
    final_rep = open_recording("final-dev-4b")
    final = pilot.score_pilot(dev, [final_rep.answer(tk.encode(tk.render(spec_messages(i, False)))) for i in dev])
    return [r["correct"] for r in hand], [s["correct"] for s in final]
