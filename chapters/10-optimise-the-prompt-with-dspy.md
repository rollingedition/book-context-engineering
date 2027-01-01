---
chapter_id: optimise-the-prompt-with-dspy
---

# Optimise the prompt with DSPy, and check it on held-out items

The travel assistant's task can be written as a DSPy program with a metric, and a small optimiser run over train and dev items shows what the optimiser spends in tokens. You will also see what a library's default adapter does to the prompt's shape and to the replies the program can read.

The problem is the one that [chapter 1](#where-the-first-version-breaks) left open. Its instruction was written by hand and never measured. Each chapter since has changed one part of the context by a choice the book measured. This chapter tests whether an optimiser can make such choices instead. An optimiser, for prompts, is a program that searches for better instructions or examples by trying versions and scoring each with a metric on a set of sample items. The gain it reports is on the items it searched, so it needs confirming on others. So the chapter does three things in order. It writes the task as a program with a metric. It runs two optimisers on small budgets. It then compares the final spec with the hand-tuned program on held-out items, which are read once.

The held-out read does not test what the optimiser produced. At 40 metric calls GEPA made no change to the instruction, so its output is the hand-tuned program: DSPy's build of chapter 3's instruction and the same context, rendered by DSPy's default adapter. The held-out read therefore compares two builds of the same choices. One is the final spec, the book's build of them through `lib.spec`. The other is the hand-tuned program, DSPy's build. The read is reported as it came out, and it is the chapter's one held-out result.

Every accuracy figure here is the recorded 4B's (Qwen3-4B-Instruct-2507), on a stated subset. The 0.6B (Qwen3-0.6B) appears only as form or as a trace. It is below the book's [floor](#where-a-rule-goes) for accuracy, 0.3 on its baseline arm, so no 0.6B accuracy is claimed anywhere in this chapter.

## The task as a DSPy program {#the-task-as-a-dspy-program}

A DSPy program is Python code, written with the DSPy library, that calls a language model through declared modules instead of prompts assembled by hand. An optimiser can change the instructions and examples in those modules to raise the program's score on a chosen metric. [The DSPy paper](https://arxiv.org/abs/2310.03714) sets out the idea, and calls the part that makes those changes a compiler. For this book the program has one module. What the module does is set by its signature. A signature, in the DSPy library, is a short declaration of what a language model call takes in and gives back, by name, with an instruction in plain text. DSPy builds the prompt from it, so the prompt can change without rewriting the program. This module's signature names two inputs, `context` and `question`, and one output, `answer`. The module sends the prompt to the model, and the metric scores the reply.

The hand-tuned program is this module with chapter 3's instruction and the same context that the final spec sends. DSPy renders it with its default adapter, which [the adapters section](#adapters-and-library-updates) describes.

The metric is chapter 1's check for the answer's type. A number is correct when its value matches the gold value, so `4.5` is correct for `4.50`, and `45` is not. A declined answer is wrong against a gold number. The metric alone says what a good answer is, so it has to be right before anything is optimised against it.

Below, the program's inputs and the metric run on three answers whose correctness is settled by hand. Nothing in them calls a model, so they need no recording.

[Example: program-and-metric](../examples/program-and-metric.py)

The program's dev subset is {{out:program-and-metric:dev subset}}. The metric passes {{out:program-and-metric:metric checks passed}} hand-checked cases. Those checks are assertions, so a change to the metric fails the run instead of printing a different answer. The printed instruction is chapter 3's prose, the one the policy calls carry, cut to its first seventy characters.

**Working rule:** Write the metric before the optimiser, and check it on a few answers you have judged by hand. An optimiser raises the metric's score wherever the metric is wrong, so a metric that accepted `45` for `4.50` would reward the optimiser for writing `45`.

## What the optimisers changed {#what-the-optimiser-changed}

An optimiser proposes candidate instructions or demonstrations, scores them on a set of items, and keeps the best. MIPRO proposes free-form instructions and few-shot demonstrations for every module, and it selects among them with a surrogate model fitted to mini-batch scores (Opsahl-Ong and colleagues, [the MIPRO paper](https://arxiv.org/abs/2406.11695)). DSPy implements it as the class `MIPROv2`.

GEPA takes a different route. It reflects in natural language on traces of its own attempts, and it keeps a Pareto frontier of them (Agrawal and colleagues, [the GEPA paper](https://arxiv.org/abs/2507.19457), a 2025 preprint). Its authors report gains over GRPO and over the leading prompt optimiser of their comparison. This book has not reproduced those gains, and it does not repeat them as its own results.

This chapter runs GEPA and BootstrapFewShot. MIPROv2 is described and not run, and no hosted model is called anywhere in this chapter.

The run that matters here is GEPA on the recorded 4B, with a budget of 40 metric calls, seed 0 and one thread. It replays from the recording, so the reader sees what GEPA changed and what it scored without any model call.

[Example: gepa-replayed](../examples/gepa-replayed.py)

GEPA made no change at that budget. Its one candidate is the hand-tuned instruction, and it has {{out:gepa-replayed:candidate 0}}. The run used {{out:gepa-replayed:metric calls used}}. The count is over the budget because GEPA checks the budget before each step, so its last step runs past it. The pinned source shows this.

Read this as a small-budget result. Forty metric calls is one run of a small search. The result does not show that GEPA cannot improve a prompt, and a larger budget or a different seed might find a change. What the run shows is that, at this budget and on these items, the search found nothing better than the instruction the book measured. The recording answered {{out:gepa-replayed:calls answered from the recording}} of the run's calls. Those calls used {{out:gepa-replayed:prompt tokens spent by the optimiser}} prompt tokens, which is {{out:gepa-replayed:prompt tokens per call, mean over the calls answered}} on average. That is the optimiser's own bill, and this chapter counts it apart from the spec's prompts. The output does not split the calls into metric calls and others, so it does not show what the calls beyond the counted metric calls were.

The second optimiser run is a trace, not a result. `BootstrapFewShot` runs on the 0.6B over the train items. It keeps up to two demonstrations whose trace passes the metric.

[Example: bootstrap-replayed](../examples/bootstrap-replayed.py)

It searched {{out:bootstrap-replayed:bootstrap train items}}, and it kept one demonstration, {{out:bootstrap-replayed:item IDs of the kept demonstrations}}. Nothing printed here is an accuracy, and this chapter makes no accuracy claim for it, because the 0.6B is below [the floor](#where-a-rule-goes). The trace shows what the bootstrap kept with this model, and nothing about how well the model answers. The recording answered {{out:bootstrap-replayed:calls answered from the recording}} of its calls.

## Dev gain and held-out {#dev-gain-and-held-out}

Dev items are the items on which the book's choices were made. Chapters 3 to 9 set the instruction, the examples, the passages, the tools, the history policy and the layout by looking at dev results, as [chapter 6](#which-tools-to-offer) says of its own choice. So a gain on dev shows what the spec does on the items it was tuned against, and it is optimistic for any other items. Held-out items were kept out of every choice. Each is read once, for one claim, and the read is logged.

The dev comparison comes first. It runs the final spec and v0 on the same pilot items, from their recordings on the 4B. Five of the forty pilot items are history items, and no final-spec reply was recorded for them, so the comparison covers 35 items.

[Example: final-against-v0-dev](../examples/final-against-v0-dev.py)

On those 35 dev items, the final spec scored {{out:final-against-v0-dev:final spec, dev accuracy}}, and v0 scored {{out:final-against-v0-dev:v0, dev accuracy}}. The paired difference was {{out:final-against-v0-dev:final spec minus v0, accuracy}}. That is a dev result. v0 was not run on held-out, so this dev gain has no held-out test. The held-out read below compares the final spec with the hand-tuned program, not with v0.

The spec's prompts are also much smaller. Per call, the final spec's prompts had {{out:final-against-v0-dev:final spec, tokens per call}} tokens, and v0's had {{out:final-against-v0-dev:v0, tokens per call}} tokens.

Held-out is the test that counts for the spec, and it has one read. The 4B's read uses 20 answerable policy items, drawn for this read from the held-out policy items. The split holds these held-out items by kind: {{out:final-spec-against-v0:held-out items by kind}}. Only the policy kind was read on the 4B, so the held-out result below is a policy result.

v0 was not run on the 4B held-out, because its prompts are long. Its held-out cost appears only as tokens, further down this section.

[Example: final-spec-against-v0](../examples/final-spec-against-v0.py)

The held-out subset is {{out:final-spec-against-v0:held-out subset}}. On it, the final spec scored {{out:final-spec-against-v0:final spec, held-out accuracy}}, and the hand-tuned program scored {{out:final-spec-against-v0:hand-tuned, held-out accuracy}}. The final spec minus the hand-tuned program was {{out:final-spec-against-v0:final spec minus hand-tuned, accuracy}}. The interval lies below zero.

The run printed its expectation before the number: no difference this run can detect at n = 20. The result did not meet that expectation. On these 20 items the final spec scored below the hand-tuned program. The chapter reports that as the result, and it does not explain it away.

The declines do not explain the gap. The final spec declined {{out:final-spec-against-v0:final spec, false declines over these 20 answerable items}} of these answerable items, and the hand-tuned program declined {{out:final-spec-against-v0:hand-tuned, false declines over these 20 answerable items}}. The two arms declined together on {{out:final-spec-against-v0:held-out items both arms declined}} items; the hand-tuned program declined one more than the final spec. So every decline of the final spec is also a decline of the hand-tuned program, which declined more items than the final spec did.

The hand-tuned program ran under DSPy's default adapter with its JSON fallback on. A reply that XML did not parse was asked again in JSON, and the calls below include those retries. Its calls were {{out:final-spec-against-v0:hand-tuned, calls answered from the recording}}.

The two prompts carry the same instruction words, framed differently. The hand-tuned prompt puts them in a system message after a field list and an output template, and it wraps the context and the question in tags. The final spec's system message holds the instruction, the directory and the passages, and its user message is the question alone. The hand-tuned prompt is also the longer one: its prompt tokens were {{out:final-spec-against-v0:hand-tuned, prompt tokens (n = 20)}}, against {{out:final-spec-against-v0:final spec, prompt tokens (n = 20)}} for the final spec. The run does not show which of these differences produces the gap, and it does not show which prompt difference makes the final spec add units.

The arms disagree on {{out:final-spec-against-v0:held-out items where the arms disagree}} items. The run prints each one with its gold value and both replies:

- {{out:final-spec-against-v0:disagreeing item policy-0060}}
- {{out:final-spec-against-v0:disagreeing item policy-0070}}
- {{out:final-spec-against-v0:disagreeing item policy-0087}}
- {{out:final-spec-against-v0:disagreeing item policy-0189}}

On each of the four, the two arms gave the same value. The final spec added a unit word, which the number check of [the program's metric](#the-task-as-a-dspy-program) counts as wrong. The hand-tuned program gave the bare number. This is the exact-match break that [chapter 8](#form-against-accuracy) measures, and it is failure 8 in [chapter 1's table of breaks](#where-the-first-version-breaks). The result stands as scored: on these four items the final spec gave the gold value with a unit word, and the scorer counted the reply wrong. Of the disagreeing items, {{out:final-spec-against-v0:disagreeing items that favour the final spec}} favour the final spec, and {{out:final-spec-against-v0:disagreeing items that favour the hand-tuned program}} favour the hand-tuned program.

The read was made once, and the held-out log records it. The same claim cannot be read again on these items, and this chapter makes no second read. The lines above print more from the same recorded replies, which is part of that one logged read.

Dev is the other half of the comparison. The final spec and the hand-tuned program were also run on the same 20 dev policy items: the hand-tuned program from its recording on dev, and the final spec from its recording on those items.

[Example: final-against-hand-tuned-dev](../examples/final-against-hand-tuned-dev.py)

On these items the final spec scored {{out:final-against-hand-tuned-dev:final spec, dev accuracy}}, and the hand-tuned program scored {{out:final-against-hand-tuned-dev:hand-tuned, dev accuracy}}. The paired difference, final spec minus hand-tuned program, was {{out:final-against-hand-tuned-dev:final spec minus hand-tuned, accuracy}}.

Set beside the held-out difference, which was {{out:final-spec-against-v0:final spec minus hand-tuned, accuracy}}, the dev difference says the gap was not there to see on dev: on the items the hand choices were made on, the two builds could not be told apart, and on new items the book's own build lost four answers to a unit word. Both are paired differences on the same two contexts, but on different items, so read them side by side, never subtract one from the other. Dev could not have warned you; only the one held-out read did.

{{fig:dev-and-held-out-by-context}} draws the four accuracies in these two sections: the hand-tuned program and the final spec, each on dev and on held-out, with its 95% interval. Each context has 20 dev items and 20 held-out items, and the axis labels give those counts. The intervals are the printed ones, and the figure's dev points are the printed dev lines of the example that draws it: the hand-tuned program, {{out:final-spec-against-v0:hand-tuned, dev accuracy}}; the final spec, {{out:final-spec-against-v0:final spec, dev accuracy}}. The figure prints no values of its own.

![Accuracy with 95% intervals for the hand-tuned program and the final spec, on dev and on held-out; each context's dev and held-out counts are on its axis label](../examples/figures/dev-and-held-out-by-context.svg "Accuracy on the 4B, dev and held-out, for the hand-tuned program and the final spec")

The token bill needs no model, so it covers every held-out policy item and not only the 20 the 4B read.

[Example: token-bill-final-against-v0](../examples/token-bill-final-against-v0.py)

On every eligible held-out policy item ({{out:token-bill-final-against-v0:held-out policy items answerable and eligible (the set the final spec is billed on)}}), the final spec's whole prompt ran {{out:token-bill-final-against-v0:final spec, whole prompt}} tokens, and v0's ran {{out:token-bill-final-against-v0:v0, whole prompt}} tokens. Per item, the final spec's prompt was smaller than v0's on every item: {{out:token-bill-final-against-v0:final minus v0 per item}}. Each part's count is printed, and the two that differ most are v0's clauses and its tool list. The token difference is deterministic, and it is the largest difference this chapter measures in tokens. It is not an accuracy result.

**Working rule:** Read held-out items once, for one claim, and log the read before you report it. A dev gain is a claim on the items it was made on. If a dev lead reverses on held-out, report the held-out result as the result, and treat the dev lead as what the search or the comparison found on the items it used.

## Adapters and library updates {#adapters-and-library-updates}

An adapter, in the DSPy library, is the component that turns a signature, a declared set of inputs and outputs, into the prompt a model receives, then parses the reply back into those outputs. The prompt it writes is a list of chat messages. A reply the adapter cannot parse counts as wrong in this chapter's runs. `ChatAdapter` writes its output fields with field markers. `XMLAdapter` writes each output field as an XML-style element.

With no adapter set, DSPy's default adapter, at version {{version:dspy}}, is `XMLAdapter` with native function calling on. The pinned source shows this in its implicit default, in the adapter utilities, and DSPy's adapters may adjust that for the model they call. [The 3.5.0 release notes](https://github.com/stanfordnlp/dspy/releases/tag/3.5.0) record the same change. This is the default that [chapter 8](#format-decisions) names. The run below prints the default's name, and then the start of the prompt each of the two adapters renders for one dev item. Rendering is local, so no model is called.

[Example: adapter-swap](../examples/adapter-swap.py)

For the first dev item, the run prints the default as {{out:adapter-swap:default adapter with no adapter set}}, and the start of each adapter's prompt. In both adapters the system message lists the input fields first, `context` and `question`, and the instruction comes after the field list. The chat system message is the longer of the two; the output gives each one's length and the line where its instruction starts. The ChatAdapter's user message begins with a `[[ ## context ## ]]` marker. The XMLAdapter's user message begins with `<context>`, and its last line is the instruction to use the output format with field tags on separate lines. So for this case the default writes XML-style fields, the form that [chapter 8](#form-against-accuracy) measured only on the 0.6B.

The run puts the hand-tuned program under both adapters, on the same 20 dev policy items. Each adapter runs with DSPy's JSON fallback turned off, so a reply the adapter cannot parse is counted as a parse failure and is not retried as a second call.

The expectation is printed before the number: a paired difference on 20 items was not expected to show. The parse counts come first. ChatAdapter parsed {{out:adapter-swap:ChatAdapter, replies parsed}} replies, and XMLAdapter parsed {{out:adapter-swap:XMLAdapter, replies parsed}}. Each reply that did not parse counts as wrong.

Even so, both arms score the same. ChatAdapter scored {{out:adapter-swap:ChatAdapter, accuracy}}, and XMLAdapter scored {{out:adapter-swap:XMLAdapter, accuracy}}. The run detects no difference between them. Its paired line reads: {{out:adapter-swap:accuracy, XMLAdapter minus ChatAdapter}}.

Prompt sizes differ too. ChatAdapter prompts had {{out:adapter-swap:ChatAdapter, prompt tokens}}, and XMLAdapter prompts had {{out:adapter-swap:XMLAdapter, prompt tokens}}. Per item, the XMLAdapter prompt was shorter on every item: {{out:adapter-swap:prompt tokens, XMLAdapter minus ChatAdapter, per item}}. Its replies parsed less often, yet both arms scored the same on these 20 items. The parse count is the cost that the accuracy figure does not show.

Library updates need the same care. A release can change the default adapter, the engine that calls the model, or the tokens a prompt takes. At DSPy {{version:dspy}}, supported providers are called through the `lm15` engine by default, and LiteLLM and OpenAI's Python library are optional; [the 3.5.0 release notes](https://github.com/stanfordnlp/dspy/releases/tag/3.5.0) say so. Each printed value in this chapter is bound to its example's output, so an update that moves a value also moves its mention in the text. The binding does not check that the sentence still holds. A reader has to check that.

**Working rule:** Set the adapter in the program rather than relying on the library's default, and print its parse count beside its accuracy. A change of adapter changes the prompt, so it needs the same check as a change of instruction.

## The final context spec {#the-final-context-spec}

In this book, a context spec is one versioned file that says which parts go into a language model's prompt, in what order and within what token limit. Ours is `examples/spec/context-spec.toml`, version `spec-1`. The examples read it through `lib.spec`, whose check runs before any example uses the spec. The check compares five of the spec's values with the code: the tool allowance, the passage count, the number of examples, the layout and the output's short budget. Four more rows, the instruction for policy calls and for tool requests, the directory header and the output form, are compared only with a name written in `lib.spec`. So the check confirms that the file names those texts, not that the text is the same. A change to a value is a new version, with a note of what moved.

The file holds every choice the book made, and each part names the chapter where its value was measured. The table lists the parts and what the spec says for each.

| Part | What the spec says | Chapter that chose it |
| --- | --- | --- |
| Instruction | Prose, decline line last | [3](#which-instruction-to-keep), [6](#which-tools-to-offer) |
| Examples | None; no shot set kept | [4](#which-shots-to-keep) |
| Station directory | Carried in every call | [6](#which-tools-to-offer) |
| Tools | The request's tool and a few others | [6](#which-tools-to-offer) |
| Passages | Top five clauses by BM25 | [5](#which-passages-to-send) |
| State | Trip-state fields code overwrites | [7](#which-history-to-keep) |
| Output | One line for a person; JSON for a program | [8](#format-decisions) |
| Layout | Stable parts first, question last | [9](#which-layout-to-use) |
| Models | 4B for accuracy; 0.6B for form and cache | [1](#what-the-assistant-answers), [8](#form-against-accuracy) |
| Optimiser | Fixed seed; 4B as reflection model | this chapter |

Three rows need more than their cell. The tool rule is offered only when tools are. Passages take the model's passage budget, on policy calls only. State is sent by chapter 7's recorded runs when a conversation has history, and `lib.spec` does not build that part.

The held-out read tests only the policy kind. So the spec's choices for tools, history and memory are tested on dev, where [chapter 6](#which-tools-to-offer) and [chapter 7](#which-history-to-keep) measured them. The spec records those choices as they stand. It does not show that they hold on held-out items of those kinds, and this chapter does not claim it.

The hand-tuned program and the final spec share the instruction words and differ in how the prompt is built, as [the held-out section](#dev-gain-and-held-out) shows. The held-out comparison is the one test of that difference, and it came out below the hand-tuned program. So the spec is a record of the book's choices and a candidate for the next measured change, and the book does not claim it beats v0 or the hand-tuned program on held-out.

## A gate for the spec {#a-gate-for-the-spec}

A gate is an automated check that a change must pass before it can merge or be released. If the check fails, the change is blocked until someone fixes it or approves an exception. For the spec, a gate should stop a change only when the evidence says the change is measurably worse. That means reading the interval of the paired difference, not the point estimate. A gap of a few tenths on 20 items can come from chance, and the interval shows which gaps chance can explain.

The gate works in five steps. When a change to `spec-1` is proposed, it runs the old spec and the changed spec on the same dev items, with the same recording or the same live model. It pairs the answers item by item, and it computes the mean difference with its interval, using the bootstrap over items that the book's intervals use. The gate rejects the change only when the whole interval lies below zero. When the interval includes zero, it passes the change and prints the line the examples print: no difference this run can detect at the stated n. It never reads held-out items, because held-out is read once, for one claim, and logged. A change that passes is still a dev result until a fresh held-out read.

The book's checks already work this way for output. `re-check examples` fails a run whose printed output no longer matches its recording, and it does not judge whether a change is good. The gate applies the same idea to measured accuracy, with the interval as the test of a change.

No example in this chapter runs the gate. This chapter sets out its design, and the held-out read above is the only check it makes on the spec.

## What to keep from the book {#what-to-keep-from-the-book}

The book's argument is that a context is built from measured choices, and that a measured null is a choice made on cost. The token side carries the most weight. Every part of every prompt is counted on the pinned tokenizer, and the token bill is the book's most solid result. The accuracy side is weaker: its claims are on the 4B only, on subsets of 20 items, and most differences at that size show no difference this run can detect. That is a limit of the measurement, which is why each choice carries its interval and its n.

Three results from the book are clear enough to build on. The decline line is worth keeping: without the decline rule, [chapter 3](#saying-when-the-tariff-is-silent) found the recorded 4B answering all ten unanswerable items falsely, and with it, none. The difference is one, on {{out:decline-both-errors:recorded 4B, unanswerable items, distinct underlying questions, out of 10}} distinct questions, and the rule cost {{out:decline-both-errors:recorded 4B, false declines with the decline rule, answerable items, out of 10}} false declines in ten answerable items.

The gold clause's place matters too: [chapter 5](#where-the-right-clause-sits) found the gold clause in the middle of a 2,048-token prompt scoring below the same clause first. The middle-minus-first difference is {{out:gold-position-sweep:accuracy, gold middle minus first}}.

The cost is clear too: [chapter 2](#pack-a-context-to-its-budget) shows that packing v0 to 4,096 tokens lowered the 4B's score on the 40 pilot items, {{out:v0-with-interval:packed minus v0, paired}}, and that only {{out:v0-with-interval:items right only in v0, gold clause dropped by packing}} of the lost items had lost its gold clause, so a budget's price is paid in whatever it cuts.

This chapter changes what the book can claim. The final spec is a versioned set of choices with a measured token saving, and it is a candidate, not a proven winner. On its one held-out read, the book's build of its choices scored below DSPy's build of the same choices on 20 policy items, by {{out:final-spec-against-v0:final spec minus hand-tuned, accuracy}}. On every item where the two disagreed, the final spec gave the gold value with a unit word, which the number check counts wrong ([the held-out section](#dev-gain-and-held-out)). So the spec's dev gains are claims on the items they were made on, and a logged held-out read is what shows whether they reach others. The held-out log is the only record of that read.

### What goes wrong in production {#what-goes-wrong-with-the-optimiser}

An optimiser tunes to the items it sees. A gain on dev is a gain on those items, and only a held-out read says whether it reaches others. A team that reads held-out items more than once to pick the better arm has no test left for its claim.

A library default can change the prompt without a line of prose changing. At the pinned version, {{version:dspy}}, DSPy's default adapter is XML-style, so an upgrade can change the shape and the tokens of every prompt the program sends.

The optimiser's calls cost tokens. The GEPA run above answered its calls from a recording, but in production each of those calls is paid for. Count them with the spec's own prompts, not as an afterthought.

Determinism holds on one machine. The seed and the single thread fix the path here, in this environment and with these pins. A different thread count or a library update can change the path, and then the same seed gives a different result.

A held-out read can be wasted by accident. Replaying the same recording gives the same numbers on every run. The recording round's check in `lib.heldout` stops the same claim from being read twice on the same items; a new claim on those items is not stopped, and replays never run that check. The log is the only record of the read, and a team has to consult it.

### Decisions {#optimiser-decisions}

1. Keep the instruction the book measured. GEPA's run made no change, and a no-change result is not a reason to change the instruction.
2. Ship the final spec as one versioned file, with each choice recorded, and claim its held-out result only for the policy kind the read tested.
3. Do not claim that the final spec beats v0 or the hand-tuned program on held-out. On 20 items, the final spec scored below the hand-tuned program, as scored by the program's number check; each disagreement was a unit word.
4. Set the adapter in the program, and print its parse count beside its accuracy.
5. Read held-out once per claim, log the read, and draw fresh held-out items for any later claim.
6. Gate any change to the spec on the paired interval over dev, and never on held-out.

A search with a budget finds what the items it searched can show. The held-out read, made once and logged, is what tells a reader how far a claim reaches.
