"""The 4B's two errors on the same 20 dev items: false answers on the 10 unanswerable items, with the decline rule and without
it, and false declines on the 10 answerable items. Each rate is over its own denominator, with its interval; each
difference is paired on the same items and prints as no difference where its interval covers zero. Accuracy is over all 20.
The unanswerable items are five underlying questions asked on different dates; the printed counts say which replies the
false answers were, and whether the gold clause of each false decline was in the top five clauses the prompt held."""
from lib import instructions, stats   # lib first: threads and seeds are fixed before any library loads

CH, EX = instructions.CHAPTER, "decline-both-errors"
items = instructions.items()
arms = {name: instructions.arm_scores("instructions-4b", "4b", text, items) for name, text in instructions.ARMS_4B.items()}
prose, bare = arms["prose"], arms["prose-no-decline"]


instructions.print_error_counts(items, prose, bare)
rate, diff = instructions.printers(f"{CH}/{EX}", "recorded 4B")
rate("false answers, unanswerable, with the decline rule", "unanswerable-false-answers-prose",
     instructions.subset(prose["false_answer"], items, True), "dev, unanswerable")
rate("false answers, unanswerable, without the decline rule", "unanswerable-false-answers-bare",
     instructions.subset(bare["false_answer"], items, True), "dev, unanswerable")
diff("false answers, without the rule minus with it", "unanswerable-false-answers-difference",
     instructions.subset(bare["false_answer"], items, True), instructions.subset(prose["false_answer"], items, True),
     "dev, unanswerable")
rate("false declines, answerable, with the decline rule", "answerable-false-declines-prose",
     instructions.subset(prose["false_decline"], items, False), "dev, answerable")
rate("false declines, answerable, without the decline rule", "answerable-false-declines-bare",
     instructions.subset(bare["false_decline"], items, False), "dev, answerable")
diff("false declines, without the rule minus with it", "answerable-false-declines-difference",
     instructions.subset(bare["false_decline"], items, False), instructions.subset(prose["false_decline"], items, False),
     "dev, answerable")
rate("accuracy, prose with the decline rule", "accuracy-prose", prose["correct"], "dev, all 20")
rate("accuracy, JSON with the decline rule", "accuracy-json", arms["json"]["correct"], "dev, all 20")
rate("accuracy, without the decline rule", "accuracy-bare", bare["correct"], "dev, all 20")
diff("accuracy, JSON minus prose", "accuracy-json-difference", arms["json"]["correct"], prose["correct"], "dev, all 20")
diff("accuracy, without the rule minus prose", "accuracy-bare-difference", bare["correct"], prose["correct"], "dev, all 20")
