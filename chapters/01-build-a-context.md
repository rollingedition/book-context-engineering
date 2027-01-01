---
chapter_id: build-a-context
---

# Build a context and score what it gets right

By the end of this chapter you can assemble a first context for a travel assistant, count what each part of it costs in tokens, and score its answers in code. You'll also see where that first version breaks, and which later chapter fixes each break.

The assistant works for Ostrell Rail, a railway that this book invents for its case. Every answer has to come from the tariff, from a tool the assistant can call, or from the conversation so far. Getting the answer right is half the job. The other half is what the model is given to read, and what that costs.

## What the travel assistant must answer {#what-the-assistant-answers}

Ostrell Rail is generated, not copied. Its data comes from one seed, and no real operator, station, fare or person appears in it. Its tariff holds {{out:load-the-railway:distinct clause IDs}} numbered clauses in {{out:load-the-railway:parts}} parts. Each clause has an ID such as `7.12`, which means clause 12 of part 7. Each clause also belongs to one of two versions: `tariff-2027-01`, in force from 2027-01-04, and `tariff-2027-07`, in force from 2027-07-05. The second version changes the values of some clauses, so the same question can have a different answer depending on the date of the trip.

The generator writes each clause from a template, with variation in its wording. It also plants near misses: pairs of clauses on the same topic under different conditions, such as delay compensation on day lines against night lines, or refunds before departure against refunds after it. A [context](#build-the-first-context) that holds the wrong member of a pair answers a question about the wrong conditions. The tariff is also large. Counted with the [tokenizer](#count-with-the-pinned-tokenizer) of the recorded 4B (Qwen3-4B-Instruct-2507), a model whose replies were recorded once, so the examples replay them and run no model, its text runs to {{out:load-the-railway:tokens in the tariff-2027-01 tariff text}} tokens in the first version and {{out:load-the-railway:tokens in the tariff-2027-07 tariff text}} in the second.

The items the chapter scores come in four kinds. A `policy` item is a question the tariff answers, given as a value, a yes or no, or a clause ID; its correct reply may be a [decline](#score-the-answers) when the tariff is silent. A `tools` item calls for the assistant to do something through one of its tools. A `history` item concerns something said earlier in the conversation. A `memory` item concerns facts kept across sessions. Chapter 1 uses the first three kinds.

A policy item that the tariff answers also names its evidence. A gold clause is a clause of a document marked, in a test set, as holding the evidence for a question's right answer. Search is scored by whether it finds the gold clauses. In the tariff, they are the clauses that the item's answer rests on: one for most items, and two for a question that compares two fares or rules.

The items are divided into three splits: train, dev and held-out. The train items supply [chapter 4's examples](#shots-and-what-they-cost), since the book trains no model. A dev split, or validation split, is the part of a dataset used to compare versions and choose settings while a system is being built. It's kept apart from the training data and from the test split, which gives the final score. So the dev items are the ones you may read while choosing a context, and they're the only ones this chapter scores. No reply to a held-out item is scored until [chapter 10](#dev-gain-and-held-out). A held-out set, also called a test split, is the part of a dataset kept out of training and every tuning decision, then scored once at the end. Because nothing was chosen on it, its score fairly estimates performance on new data.

Start with the case's counts: how many clauses each version holds, how long the tariff is in tokens, how many tools the first context offers, and how the items split. Every later example draws on these counts.

[Example: load-the-railway](../examples/load-the-railway.py)

The whole tariff, if it were sent, would be {{out:load-the-railway:tokens in the tariff-2027-01 tariff text}} tokens before any question is asked. The run also shows the context's tools: {{out:load-the-railway:tools in the v0 list}} of them, offered on every call. The tool list is part of the prompt, so it costs tokens on every question, whether or not a tool is needed.

## Build the first context by concatenation {#build-the-first-context}

A context, for a language model, is everything that the model reads on one call: the instructions, the descriptions of its tools, the conversation so far, any documents added and the question. Beyond its training, that's all it has to answer from. Here it runs from the system message to the question, rendered through the model's [chat template](#overhead-from-the-chat-template). The word means something narrower in one other Rolling Edition book, *A Primer on Search Relevance*, which uses it for the retrieved text placed in a prompt, one part of a context here. Anthropic's engineering post on context engineering, from Sep 29, 2025, describes the practice as choosing what goes into the tokens a model sees on each call, and treats context as a finite resource whose extra tokens earn less each time. [The post](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) is the framing this book starts from.

We call the first context v0. It's the only context this chapter builds, and it's built by concatenation: its parts are joined one after another, with nothing chosen beyond a simple rule. The system message holds three parts in this order: the instructions, the tariff clauses that a keyword filter keeps, and the list of all twelve tools. The conversation's turns follow as messages of their own. The question comes last, as the final user message, unless the last turn of the conversation already is the question, in which case it isn't asked twice.

The filter is deliberately simple. A clause is kept when one of its title's content words, lower-cased letters and digits without common English words, is also a content word of the question. Sixteen title words are left out as well: those that occur in more than a tenth of all clause titles, such as line, day, night, fee and refund. Kept clauses keep their ID order across both versions, so the order of the tariff, not the order of relevance, decides where each one lands. Each kept clause goes into the system message behind a header line in the form `[ID, version, in force from date]`, with its text after the header.

The instructions are short. They say what the assistant answers from, that a reply is the answer alone, in the form the question calls for, and that when the tariff is silent the reply is exactly `NOT IN TARIFF`. They also say when to call a tool. The text is written once and never compared with another version. Nothing in v0 tests it.

The chat template then turns those messages into the one string the model reads. The layout comes from the tokenizer files published with the recorded 4B's model, [Qwen3-4B-Instruct-2507 on the Hugging Face Hub](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Each message sits between role markers, and the reply opens with a marker of its own. Here is the shape of a prompt with a system message and one question:

```
<|im_start|>system
the instructions, the kept clauses and the tools<|im_end|>
<|im_start|>user
the question<|im_end|>
<|im_start|>assistant
```

The markers are tokens with fixed IDs in that tokenizer, so they count against the budget like any word of the text. The template adds them, so they never appear in any part that the code builds.

## Count what each part costs {#count-what-each-part-costs}

A [token](#what-a-token-is) is the unit a tokenizer cuts text into, and a count is how many of those units a text takes. Chapter 2 compares tokenizers; here a count is what the recorded 4B's tokenizer returns for a whole prompt, chat template included. In this book, the token bill is the number of tokens that each part of a prompt takes up, such as the instructions, the tools and the conversation, together with their total.

The pilot is the {{out:context-v0-token-bill:items in the pilot}} dev items that the recording covers: policy, tools and history items. The next example counts one item's prompt part by part, then the total for every item in the pilot. It runs no model, so its numbers are the same on every run.

[Example: context-v0-token-bill](../examples/context-v0-token-bill.py)

The clauses are most of the first policy item's prompt: {{out:context-v0-token-bill:clauses, tokens for policy-0001}} of its {{out:context-v0-token-bill:total prompt, tokens for policy-0001}} tokens. The instructions, the tools and the question make up most of the rest. The template and joins, the chat format's markers and the headings and line breaks that join the parts, take {{out:context-v0-token-bill:template and joins, tokens for policy-0001}}. The row is kept apart so that the markers stay visible as a cost of their own. A policy item has no conversation, so that row is empty.

The pilot shows that the size is not fixed. Across its forty items the median prompt holds {{out:context-v0-token-bill:median total prompt over the pilot, tokens}} tokens. Counted in tokens, the smallest prompt is {{out:context-v0-token-bill:smallest total prompt over the pilot, tokens}} and the largest is {{out:context-v0-token-bill:largest total prompt over the pilot, tokens}}, a history item. v0 sets no budget, so no rule caps how large one prompt may become.

## Score the answers in code {#score-the-answers}

A token count says what a context costs. It says nothing about whether the model answered well. For that, each reply is compared with the item's gold answer in code, and the matches are counted. A policy reply is right only when, trimmed of spaces and a final full stop, it equals the gold answer. Numbers are compared as numbers, and yes or no ignores case. A clause ID must match exactly (`examples/lib/score.py`). A tool item is right only when the tool name is right and every gold argument matches.

Some questions have no answer in the tariff, and the right reply says so. A decline is a reply in which a system says it can't answer from what it has, instead of guessing. Also called abstention, it's the right result for a question its data doesn't cover. The travel assistant has one fixed form for it, `NOT IN TARIFF`, and it is scored as an answer like any other.

An assistant that may decline can go wrong in two ways, and each is counted over its own denominator. A false decline, or false refusal, is a reply in which an assistant says it can't answer a question it should have answered. It's counted apart from false answers, because a change that makes one of them rarer often makes the other more common. Here a false decline is `NOT IN TARIFF` on an item the tariff does answer.

The opposite error is an answer where there is none to give. A false answer is a reply that gives an answer when the system should have declined, because its sources don't contain one. The rate of false answers shows how often a system answers anyway instead of declining. Here a false answer is any reply but the decline on an item the tariff doesn't answer.

The replies come from a recording made earlier. The recorded 4B was run on each exact prompt that [v0](#build-the-first-context) sends, and the example looks each prompt up, so it reads the replies and runs no model.

[Example: score-v0-recorded](../examples/score-v0-recorded.py)

The 4B answers a little over half of the policy items: {{out:score-v0-recorded:recorded 4B, v0, dev pilot, policy, correct out of 25}} of the 25 are right, and {{out:score-v0-recorded:recorded 4B, v0, dev pilot, history, correct out of 5}} of the five history items.

Tools are where v0 fails outright. Every item gets all twelve tools, and the model picks the right tool on {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right tool out of 10}} of the 10. It gets the arguments right {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right arguments out of 10}} times. Several tools take a station ID, and the tool schema requires one, such as `st-030`. v0 lists no stations, so the model has no list to copy from.

Only {{out:score-v0-recorded:tool items whose station arguments are all real station IDs}} tool items give station arguments that are all real IDs, and those four replies all give `st-002` and `st-001`.

The 4B declines {{out:score-v0-recorded:false declines}} of its {{out:score-v0-recorded:answerable items}} answerable items, and the count covers policy and history items. Not every decline is the model's miss: the filter dropped the gold clause on {{out:context-v0-token-bill:items with a gold clause whose kept clauses lack it}} policy items with a gold clause, so the context held no answer for them. A false decline is the error a traveller meets first: the tariff answers, and the assistant says it's silent. Of the unanswerable items, the model gives a value on {{out:score-v0-recorded:false answers}}, which is too few to show much.

One result needs its own reading, because it comes from a different model. The live 0.6B (Qwen3-0.6B) is not the recorded 4B. It's a much smaller model, run live in the example below on two threads, and it gets no tools. Its instructions drop the tool rule, the paragraph that tells the model when to call a tool and in what form, and its first sentence names only the clauses and the conversation. So the 0.6B gets `INSTRUCTIONS_NO_TOOLS`, and the clauses and the question are the same as the 4B's.

The four items are the four smallest dev policy items, by prompt size, whose kept clauses include the gold clause. A context without the gold clause gives the model nothing to answer from, so the example skips those items. It decodes greedily, so each run gives the same replies. The example runs four questions, because the run must finish in under 90 seconds on a small machine.

[Example: live-small-model](../examples/live-small-model.py)

The live 0.6B got {{out:live-small-model:live 0.6B, no tools, correct out of 4}} of its four right. That is the result, and this chapter didn't tune the four to change it. Two of the replies open with a clause's header, with its ID, version and date, and then add words, where only the value belongs. Two are a bare `yes`: one where the gold answer is `no`, and one where it is `46`. None of the four is right. The header replies can't match, because the scorer takes only the bare value. Each prompt held the gold clause, which favours the model, and the near ties count is {{out:live-small-model:near ties, first answer token under 0.2 logits apart, out of 4}}, so the model was not torn between answers either. The largest of the four prompts runs to {{out:live-small-model:largest of the four, prompt tokens}} tokens.

[Example: score-small-recorded](../examples/score-small-recorded.py)

The recorded 0.6B, given the instructions without the tool rule and no tools, gets {{out:score-small-recorded:recorded 0.6B, no tools, no tool rule, dev pilot, policy, correct out of 25}} of the 25 policy questions right. Of the 23 questions whose answer is a value rather than a clause ID, its replies name a clause ID or a clause header in {{out:score-small-recorded:recorded 0.6B, no tools, no tool rule, dev pilot, clause ID or header where a value is asked, out of 23}} of them. Most of its misses name the clause instead of reading it, so the instructions reach the form of its replies and not the value. The 4B carries the book's accuracy results, and the 0.6B shows what instructions, tools and examples do to a reply's form. A model too small to read the tariff is a finding about what a context requires of a model, not a flaw to hide.

Put the bill beside the scores. The next run takes the same forty items, counts each part's mean bill, and prints the means. Its figure follows the table.

[Example: rough-token-bill](../examples/rough-token-bill.py)

Averaged over the forty items, the parts of the bill come to these counts:

| Part | Mean tokens per prompt |
| --- | --- |
| instructions | {{out:rough-token-bill:mean tokens in instructions, over 40 items}} |
| clauses | {{out:rough-token-bill:mean tokens in clauses, over 40 items}} |
| tools | {{out:rough-token-bill:mean tokens in tools, over 40 items}} |
| conversation | {{out:rough-token-bill:mean tokens in conversation, over 40 items}} |
| question | {{out:rough-token-bill:mean tokens in question, over 40 items}} |
| template and joins | {{out:rough-token-bill:mean tokens in template and joins, over 40 items}} |

The clauses are the largest part on average, and the tools are the second. The figure draws the same bill as one stacked bar, and beside it the accuracy by kind from the same replay.

![Clauses are the tallest band of the mean token bill, and no tool item is answered right beside it](../examples/figures/token-bill-and-accuracy.svg "The mean token bill per prompt, and the recorded 4B's accuracy by kind")

Read {{fig:token-bill-and-accuracy}} from left to right. In the right-hand panel the tool bar is at zero, beside the tallest band of the bill, which matches the zero right-argument count above.

The bill is large, and a large bill doesn't make the 4B right. The tools cost {{out:rough-token-bill:mean tokens in tools, over 40 items}} tokens on average, a fraction of the clauses, and they still get no argument right. In production, two failures show first. The traveller is told the tariff is silent when it isn't, which is a false decline. And the assistant makes a tool call with a station ID the railway doesn't have, which the station check in this example marks as not real. Our working rule is to bill every part and score every kind before changing either.

## Where the first version breaks {#where-the-first-version-breaks}

Each number so far points at a part of v0 that a later chapter makes solid. The table below lists the breaks; each row names what chapter 1's numbers show and the chapter that fixes it. This chapter changes no part of v0. Its job is to show the failures plainly, so that each later chapter can fix one of them with evidence.

| Break | What chapter 1 shows | Fixed in |
| --- | --- | --- |
| v0's score has no interval | {{out:score-v0-recorded:recorded 4B, v0, dev pilot, all kinds, correct out of 40}} of forty correct, no range | Chapter 2 |
| v0 has no budget | Prompts from {{out:context-v0-token-bill:smallest total prompt over the pilot, tokens}} to {{out:context-v0-token-bill:largest total prompt over the pilot, tokens}} tokens | Chapter 2 |
| Instructions written once | One set, never compared | Chapter 3 |
| No examples in the prompt | The [live 0.6B](#score-the-answers) copies a clause header | Chapter 4 |
| Keyword filter misses the gold clause | Gold clause dropped on {{out:context-v0-token-bill:items with a gold clause whose kept clauses lack it}} items | Chapter 5 |
| Every tool on every call | Right tool {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right tool out of 10}} of ten | Chapter 6 |
| Whole conversation every time | {{out:rough-token-bill:mean tokens in conversation, over 40 items}} tokens on average | Chapter 7 |
| Free-text answers, exact match | A gold ID inside a header scores wrong | Chapter 8 |
| Nothing laid out for a cache | Tools sit after the changing clauses | Chapter 9 |
| Prompt tuned by hand | Instructions never measured | Chapter 10 |

The detail behind each row follows. The pilot's prompts run from {{out:context-v0-token-bill:smallest total prompt over the pilot, tokens}} tokens to {{out:context-v0-token-bill:largest total prompt over the pilot, tokens}}, with a median of {{out:context-v0-token-bill:median total prompt over the pilot, tokens}}. The filter drops the gold clause on {{out:context-v0-token-bill:items with a gold clause whose kept clauses lack it}} items with a gold clause, and both versions' clauses go in, so a question can sit beside the other version's value. The tools are the same on every call, so nothing after the instructions is shared between calls.

Chapter 1 made these decisions, and each one is open to challenge:

- v0 stays as it is: no station list, and its tool rule stays, because the tool items need that rule before any call can be right.
- The recorded 4B is the chapter's measuring instrument. The live 0.6B is reported as a separate, tiny-model result.
- The scores are counts. No interval is given until chapter 2 supplies one.
- The live four are the four smallest dev policy items, by prompt size, whose kept clauses include the gold clause, and each prompt is read as built.

A context is a set of choices about what the model reads. Every choice in v0 was made once, by hand, and none was checked against a number until this chapter counted it.
