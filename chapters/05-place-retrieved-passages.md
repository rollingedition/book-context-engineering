---
chapter_id: place-retrieved-passages
---

# Place retrieved passages within a budget

BM25 ranks a tariff's clauses for a question; from that ranking this chapter works out how many of them fit the recording window, and decides where the right clause goes in the prompt. You'll also see what trimming a clause changes, what the whole tariff gives against its top five, and what one recorded case with a stale version did.

Chapter 4 settled the parts of the prompt that stay fixed: the instruction and the shots. What's left is the passages, the tariff clauses that the assistant reads for one traveller's question. A tariff runs to far more clauses than a question needs, and the prompt holds a fixed number of tokens. So four choices set what the model reads: which clauses to send, how many, where each goes, and whether a clause is sent whole. Three sections read the replies of the recorded 4B (Qwen3-4B-Instruct-2507): how many clauses help, where the right clause sits, and the whole tariff. The stale case reads one reply from the same model. Ranking, the budget and trimming use no model.

## Rank the clauses with BM25 {#rank-the-clauses}

BM25 is a scoring function for keyword search. It ranks documents by the query words they contain, giving rarer words more weight, counting each repeat of a word for less, and marking down long documents. Here the documents are the tariff's clauses and the query is the traveller's question. [Chapter 3](#where-a-rule-goes) used its top five, and [Robertson and Zaragoza's survey of the probabilistic relevance framework (2009)](https://doi.org/10.1561/1500000019) gives the score in full. The ranking is fixed: the same settings on every run, and tied scores sorted by clause ID, so the order never depends on the index's internal order. The 20 items used throughout are a fixed draw from the dev split, all with gold version `tariff-2027-01`.

The first test of a ranking is whether it puts the right clauses near the top at all. Recall at k is the share of all the documents relevant to a query that appear in its first k results, usually averaged over queries. It measures how much was found, while precision at k measures how much of what came back is relevant. For this chapter, the relevant documents are an item's [gold clauses](#what-the-assistant-answers), and the average is over items; [the Primer's chapter on counting relevant results in the top k](https://rollingedition.com/primer-on-search-relevance/s/count-relevant-in-top-k) gives the measure in full. This book's example scores the 20 dev items at three values of k:

[Example: recall-at-k](../examples/recall-at-k.py)

Recall at one clause is {{out:recall-at-k:recall at 1}}, and recall at five is {{out:recall-at-k:recall at 5}}. The rate rises with each step, and at five the ranking still leaves some items without all their gold clauses, so the rest of this chapter works with a ranking that misses. The same ranking returns later in the book, for tools and for [memory](#what-memory-keeps), in chapters 6 and 7.

## How many passages fit {#how-many-passages-fit}

A ranking says which clauses come first; the budget says how far down it the prompt can go. [Chapter 2](#a-budget-belongs-to-a-model) set out what a window holds. The windows here are the recording windows this book sets for each model in `recordings/queue.py`, because the recorded runs used them. They are not limits the models have. The passage budget is the recording window less the reply's output limit and less the prompt with no passages, all counted on that model's own tokenizer and chat template. This script works out each budget, and counts how many clauses from the top of each ranking fit with the full prompt counted once:

[Example: how-many-fit](../examples/how-many-fit.py)

For the recorded 4B the recording window is {{out:how-many-fit:4B recording window, tokens}} tokens, and the passage budget runs from {{out:how-many-fit:4B passage budget, tokens}} tokens across the 20 items. The clauses from the top of each ranking that fit are {{out:how-many-fit:4B top-ranked clauses that fit, per item}}.

The 0.6B (Qwen3-0.6B) is below the accuracy floor this book sets for a small model, as [chapter 3](#where-a-rule-goes) showed, so it appears here for its window alone. Its recording window is {{out:how-many-fit:0.6B recording window, tokens}} tokens and its passage budget is {{out:how-many-fit:0.6B passage budget, tokens}} tokens. Counted per item, its top-ranked clauses that fit come to {{out:how-many-fit:0.6B top-ranked clauses that fit, per item}}.

In this case the budget never binds. The top five clauses use {{out:top-k-sweep:prompt tokens, top 5, mean}} tokens, and the 4B's budget is far larger. The budget binds for the whole tariff, below.

A budget with that much room leaves open how many clauses help. For that, the recorded 4B answered the same 20 items with the top one, three and five clauses:

[Example: top-k-sweep](../examples/top-k-sweep.py)

Accuracy at the top clause is {{out:top-k-sweep:accuracy, top 1}}. Over the items where every gold clause is in the top k, it is {{out:top-k-sweep:accuracy, top 1, every gold clause in the top k}} at one clause and {{out:top-k-sweep:accuracy, top 5, every gold clause in the top k}} at five. Those are different sets of items, so the difference between them is not a trend, and this chapter does not read one into it.

Recall rose over the same steps. The paired differences in accuracy from the top one are these. Top three minus top one: {{out:top-k-sweep:accuracy, top 3 minus top 1}}. Top five minus top one: {{out:top-k-sweep:accuracy, top 5 minus top 1}}. One reason accuracy might not follow recall is that each added clause is more for the model to read past.

The top five is the default for this case, on recall and on token cost. Recall is highest there, and the budget leaves room for it. Accuracy at five showed no difference this run can detect from the top one, so the run shows no accuracy gain.

**Working rule:** Send the top five clauses by BM25, and count the full prompt against the window's room for its model. If the prompt runs over, drop clauses from the bottom of the ranking, whole clauses only. Measure accuracy on your own items before you change k.

## Where the right clause sits {#where-the-right-clause-sits}

The run holds the length and moves the gold block. The block is the gold clauses for one item, in their gold version: one clause for most items, and two for the comparison items, which compare two fares or rules and move together. The block goes first, in the middle or last. The rest of the prompt is filler: whole clauses that BM25 ranks for the same question, with the gold clauses left out. The filler keeps one version of each clause ID, whichever ranks first, and the middle is the midpoint by clause count, not by tokens. Every clause in the filler is whole, so a middle placement can't be blamed on a clause cut short. The full prompt is {{out:gold-position-sweep:full prompt tokens at every position}} tokens in all three places, so the places differ only in order, and each of the 20 items appears once in each place.

The best-known result on position comes from [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) (Liu and colleagues, *Transactions of the ACL*, 2024). It reports that a model answers best when the relevant passage starts or ends a long input, and answers worst when it sits in the middle. Its models are from 2023. A 2026 paper by Gabín, Perez and Parapar, accepted at SIGIR 2026, [reports a reproducibility study](https://arxiv.org/abs/2605.27105): earlier findings are hard to reproduce, and results from idealised setups do not always carry over to a real retrieval pipeline. A claim about the 4B therefore needs a measurement of its own.

[Example: gold-position-sweep](../examples/gold-position-sweep.py)

| Gold block placed | Accuracy, recorded 4B |
| --- | --- |
| First | {{out:gold-position-sweep:accuracy, gold first}} |
| Middle | {{out:gold-position-sweep:accuracy, gold middle}} |
| Last | {{out:gold-position-sweep:accuracy, gold last}} |

The middle scored lowest. Its paired difference from the first place is {{out:gold-position-sweep:accuracy, gold middle minus first}}, so this run separates the middle from the first and nothing else. Last minus first: {{out:gold-position-sweep:accuracy, gold last minus first}}. Middle minus last: {{out:gold-position-sweep:accuracy, gold middle minus last}}. The middle's drop is the only one clear of zero, and the middle may fare worse for the reason the literature gives: a model's use of a long input is uneven across its positions, which Liu and colleagues reported in [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/) (TACL, 2024).

This is one length, and the prompts were 2,048 tokens. The recommended top-five prompt, at {{out:top-k-sweep:prompt tokens, top 5, mean}} tokens, is shorter than that. So the result says nothing about where a clause sits in a five-clause prompt, and the placement advice is a recommendation the run supports at 2,048 tokens, not a measured effect at the shorter length. The run did not measure 4,096 or 8,192 tokens on the 4B, and no run here compared orders.

**Working rule:** Put the highest-ranked clause first. The first place beat the middle, and the ranking puts the likeliest clause there. This run compared places for one gold block, not ranked orders, so check the order on your own items before you rely on it.

## Trimming clauses {#trimming-clauses}

A clause can be long while its answer sits in one sentence, so a prompt could keep the sentence that best matches the question and drop the rest. The two arms take the top five by BM25 on the same 20 items, with near-duplicates removed in both: whole clauses, and each clause cut to its best sentence.

[Example: trim-clauses](../examples/trim-clauses.py)

Recall at five is {{out:trim-clauses:recall at 5, whole clauses}} for whole clauses and {{out:trim-clauses:recall at 5, extracted clauses}} for sentences. Recall is the same in both arms by construction, because each sentence keeps its clause's ID. It shows only that removing near-duplicates dropped no gold clause. Near-duplicate removal also picks different five clauses from the plain top five above, which has recall of {{out:recall-at-k:recall at 5}}.

The measure that can differ is whether the gold answer's value appears in the kept text. This check covers the items with a number answer; the yes/no answers are words that the clauses do not carry as a value, so those items are left out. On those items, the value is in the sent text for {{out:trim-clauses:number answer in the sent text, whole clauses}} whole clauses and for {{out:trim-clauses:number answer in the sent text, extracted clauses}} sentences. The paired difference is {{out:trim-clauses:number answer in the sent text, extracted minus whole}}, and the two arms agree on every number item.

The prompts shrink a good deal. A prompt averages {{out:trim-clauses:prompt tokens, whole clauses, mean}} tokens with whole clauses, against {{out:trim-clauses:prompt tokens, extracted clauses, mean}} with sentences. No model reads the sentences here, so this section makes no accuracy claim. A sentence can keep the clause's ID while losing the condition the answer rests on, and the value check does not see that loss. A token-level compressor, [LLMLingua](https://arxiv.org/abs/2310.05736) (Jiang and colleagues, EMNLP 2023), reports up to 20 times compression with little loss on four datasets. Its unit is the token rather than the clause, so it could cut through a clause's header. This book names it and does not measure it.

**Working rule:** Keep whole clauses until a model run on the extracted sentences gives the same answers. The saving is in tokens, and the answers are not yet measured.

## The whole tariff {#the-whole-tariff}

The other way to fill the window is to send all of one tariff version. The run sends it to the recorded 4B and sets the result against the 4B's own top-five run on the same 20 items. The whole tariff is one prefix, the instruction and every clause in clause-ID order, and each item's question follows it. The prefix is {{out:whole-tariff-against-top-five:whole tariff prefix, tokens}} tokens. That is past the 0.6B's recording window, so only the 4B runs this arm.

[Example: whole-tariff-against-top-five](../examples/whole-tariff-against-top-five.py)

The first call read all {{out:whole-tariff-against-top-five:whole tariff prefix, tokens}} tokens. Each later call reused them and evaluated at most {{out:whole-tariff-against-top-five:evaluated tokens, calls 2 to 20, max}} tokens of its own. No recorded file holds the time of that first read, so this chapter gives no figure for it. The reuse is the runtime's in-process cache: a new process reads the prefix again, so the cold read is paid once per process, and each question after it costs only its own tokens.

Accuracy with the whole tariff is {{out:whole-tariff-against-top-five:accuracy, whole tariff}}, and with the top five it is {{out:whole-tariff-against-top-five:accuracy, top five}}. The paired difference is {{out:whole-tariff-against-top-five:accuracy, whole tariff minus top five}}. The point estimate leans toward the whole tariff. This arm also sends one tariff version, while the top five are drawn from both versions, so the comparison is partly one version against two.

**Working rule:** Send the top five. Send the whole tariff only when a larger run shows it ahead, and count the cold read and the room the prefix leaves in the window before you commit to it.

## Stale and current versions {#stale-and-current-versions}

A tariff changes by amendment, so a question can have two versions of one clause in play: the one in force on the date asked and the one it replaced. If retrieval returns both, the model has to read the date, so each passage has to carry its own. A passage header is a short label at the start of each retrieved passage in a prompt, giving details such as its source, version and date. It lets a model cite the passage and tell current text from outdated text. Each clause in this book opens with one, `[ID, version, in force from date]`, which [chapter 1](#build-the-first-context) showed. This section looks at one recorded case with both versions in the prompt.

The risk is measured elsewhere, on other facts. A 2025 preprint by Ouyang and colleagues, [HoH](https://arxiv.org/abs/2503.04800), found that outdated passages in retrieval lowered answer accuracy on a benchmark of general facts. It does not test tariff versions, so this book states the risk and does not claim the preprint's result.

The dev split holds one amendment-dependent item, so the example is one recorded case, not a measurement, and no rate follows from it. The example sends both versions in one prompt, and gives the reply a kind from a fixed set:

[Example: stale-versions](../examples/stale-versions.py)

The reply was the clause ID {{out:stale-versions:reply}}. That is the ID of the clause that both versions carry, so the reply names neither version. The current version gives {{out:stale-versions:current version's answer}}, and the superseded version gives {{out:stale-versions:superseded version's answer}}.

The scorer counts a reply as stale only when it gives the superseded figure, and as current only when it gives the current one, so a clause ID falls into other. The counts for the case are {{out:stale-versions:current answers}} current, {{out:stale-versions:stale answers, superseded version}} stale and {{out:stale-versions:other replies}} other.

In this one case, two versions of one clause in one prompt gave a reply that matched neither. That shows a reply can name a clause without saying which version it read. It does not show how often a model picks the stale version. Keep the header in every prompt, and where the question's date is known, choose the current version in code before the prompt is built. This run does not test that choice.

## Which passages to send {#which-passages-to-send}

For this case the default is the top five clauses by BM25, whole, each with its header, highest-ranked first, kept within the model's passage budget. Recall is highest at five. Accuracy at five showed no difference this run can detect from the top one, and the whole tariff showed no difference this run can detect from the top five. The default therefore rests on recall and on token cost, not on an accuracy gain. For the 0.6B the chapter measured only the window, because it is below the floor.

### What goes wrong in production {#production-failures}

A ranking can put a gold clause in the middle of the prompt. In this run the middle placement scored lowest, so watch where the right clause sits, not only whether it was retrieved.

A passage budget is counted on one tokenizer and one template. The 4B and the 0.6B share Qwen3's tokenizer and template; their prompts differ by a few tokens here, so their budgets differ mainly by the window. Change the model and its budget changes with it, and a figure carried over from one model is wrong for the other. Count with the model in use.

A shorter prompt can drop the condition that the answer rests on while the gold clause stays in reach. Trimming saves tokens, and no model run here shows what it does to answers.

### Passage decisions {#passage-decisions}

- The passage budget is set per model, on that model's own tokenizer and template.
- The passages are the top five by BM25, on fixed settings, with ties sorted by clause ID. The rank order was not measured.
- The highest-ranked clause goes first: a break at 2,048 tokens on this case, middle below first.
- Trimming stays at whole clauses for now.
- The top five is the default, and the whole tariff is not: no difference at n = 20, chosen on recall and tokens.
- The stale case is one recorded case with no rate. Choosing the current version in code is a recommendation this run does not test.
