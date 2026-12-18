"""Chapter 10's DSPy program and its metric, shown on the dev items with no model: what the program's inputs are, how
many tokens they take, and the metric on three checked answers. Counts and checks only; nothing is called."""
from lib import optimise, stats  # lib first: threads and seeds are fixed before any library loads
import dspy

from lib.tokens import Tokens

tk = Tokens("4b")
program = optimise.Policy()
sig = program.answer.signature
print("inputs:", ", ".join(sig.input_fields), "| output:", ", ".join(sig.output_fields))
print("instruction (chapter 3's prose, the one policy calls carry):", sig.instructions[:70] + "...")
dev = optimise.to_examples(optimise.dev_items())
print("dev subset: 20 answerable policy items of split dev, in item-ID order, n =", len(dev))
sizes = sorted(tk.count(ex.context) for ex in dev)
print("context tokens over the dev subset: median", sizes[len(sizes) // 2], "largest", sizes[-1])
print("question tokens over the dev subset: largest", max(tk.count(ex.question) for ex in dev))

# The metric on three answers whose correctness is settled by hand: a number that matches in value, a number that does
# not, and a declined answer against a gold number.
cases = [(dspy.Example(answer="4.50", answer_type="number"), "4.5", True),
         (dspy.Example(answer="4.50", answer_type="number"), "45", False),
         (dspy.Example(answer="4.50", answer_type="number"), "I cannot say", False)]
for gold, reply, want in cases:
    got = optimise.metric(gold, dspy.Prediction(answer=reply))
    print(f"metric: gold {gold.answer!r}, reply {reply!r} -> {got} (checked by hand: {want})")
    assert got == want
print("metric checks passed:", len(cases), "of", len(cases))
