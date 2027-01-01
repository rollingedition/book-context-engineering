---
chapter_id: offer-only-the-tools-needed
---

# Offer only the tools a request needs

A tool list is priced like any other part of the prompt: you can measure how tool choice changes as that list grows, and choose the tools each request is offered, or mask or remove the rest. You'll see why a fixed short list can leave out the one tool a request needs, and where the wrong picks land when a near-miss tool sits beside the right one.

[Chapter 1](#where-the-first-version-breaks) ended with v0's tools failing outright. v0 offered all twelve tools on every call. The recorded 4B (Qwen3-4B-Instruct-2507) picked the right tool on {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right tool out of 10}} of the 10 tool items, and got {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right arguments out of 10}} of 10 arguments right. Several tools take a station ID, and v0 listed no stations. Some of the IDs the model wrote are not real: chapter 1's per-item lines show which ones.

Without a station list, no argument that names a station can be right. {{out:tool-list-tokens:dev items whose needed tool takes a station ID}} need one, so chapter 1's argument count says what the context left out as well as what the model can do. In this book, the station directory is a list given to the model with one row for each station: its ID, its name and the railway line it is on. From here on, every arm carries it, so that a station argument can be right. The tool rule, which tells the model when to call a tool and in what form, is in every arm too. No arm in this chapter runs without the directory, and this chapter doesn't measure what the directory adds, because no arm runs without it.

The problem, then, is the size of the list: what it costs on every call, and what the model does with it.

## What a tool definition costs {#what-a-tool-definition-costs}

A tool definition is the text that tells a language model about a tool it can call: its name, what it does and which arguments it takes. It's sent with the prompt, so it uses tokens on every call. The model reads every definition on the list whether the request needs that tool or not, so the whole list is billed each time. The price is a token count, taken with the pinned tokenizer and the chat template, as [chapter 2](#overhead-from-the-chat-template) sets up. The template's wrapper and the list are counted together, because the model reads them together.

Pricing needs no model run. The code prices the directory and the tool rule with no tools, one definition on its own, and the whole prompt at each list size. The prices here are for the case's fixed lists at each size. The arms at six and twelve tools use a list per item, so their prices come later, with the figure.

[Example: tool-list-tokens](../examples/tool-list-tokens.py)

Read the output as a bill. With no tools offered, the prompt holds the directory and the rule, and comes to {{out:tool-list-tokens:station directory and tool rule, no tools}}. The directory alone is {{out:tool-list-tokens:station directory alone}}, so most of the fixed part is the station list. A single definition, averaged over the 48 tools, costs {{out:tool-list-tokens:one tool definition, mean over the 48 tools}}, and the definitions differ in size, so a list's price depends on which tools it holds.

The prompt grows with every count. On the 4B's tokenizer, over the case's fixed lists, the mean prompt at six tools is {{out:tool-list-tokens:6 tools, mean prompt}}, at twelve it is {{out:tool-list-tokens:12 tools, mean prompt}}, at 24 it is {{out:tool-list-tokens:24 tools, mean prompt}}, and at 48 it is {{out:tool-list-tokens:48 tools, mean prompt}}.

The 48-tool prompt is over the 4B ceiling this book sets, which is {{out:tool-list-tokens:prompt ceiling this book sets for the 4B}}. So the example runs no 4B arm at 48 tools, and the 4B comparisons in this chapter stop at 24.

**Working rule:** Count each tool list you plan to offer, with the template and any directory it needs, before the list reaches a call. A list you haven't counted is a bill you haven't seen, and the bill is paid on every question.

## Tool choice as the list grows {#tool-choice-as-the-list-grows}

Price is one side of the trade. The other is whether the model still picks the right tool. Vendors warn that long tool lists cost accuracy, and none of the pages we read shows the test behind its figure. Anthropic's documentation for its tool search feature states that Claude's ability to pick the right tool degrades once a list exceeds 30 to 50 tools ([Anthropic, "Tool search tool"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)). OpenAI's function-calling guide advises keeping the number of initially available functions small for higher accuracy, and evaluating with different numbers of functions ([OpenAI, "Function calling"](https://developers.openai.com/api/docs/guides/function-calling)). The second advice is one this chapter can follow. The page cites no test for the 30 to 50 figure, and this chapter doesn't test it either.

Our first version of this comparison couldn't measure the count at all, because the short list usually left out the tool the request needed. It used the case's six-tool list, which is the first six of the twelve tools v0 offers, and that list held the needed tool for {{out:choice-against-count:needed tool in the case's six-tool list}} of the dev tool items. v0's own twelve-tool list held it for {{out:choice-against-count:needed tool in v0's twelve-tool list}}. On chapter 1's pilot tool items, v0's list held it for {{out:choice-against-count:chapter 1's pilot tool items, needed tool in v0's twelve-tool list}}. Chapter 1's right picks, {{out:score-v0-recorded:recorded 4B, v0, dev pilot, tools, right tool out of 10}} of 10, are those same items. On the rest, v0's list did not hold the needed tool at all, so those misses came from the list, not from a choice among the tools it offered.

The redesigned example therefore gives each item its own list. At six and twelve tools, an item's list is its needed tool plus fillers from the case's list, with the item's [near-miss partner](#near-miss-and-unrelated-tools) left out. At 24 and 48 tools, the case's fixed lists stay. The partner is listed for {{out:choice-against-count:items with a near-miss partner in the list, 6 tools}} items at six tools and for {{out:choice-against-count:items with a near-miss partner in the list, 24 tools}} at 24.

That is the redesign, and it leads to the chapter's first recommendation: a list for a request must contain the tool that the request needs.

The main comparison runs the recorded 4B at six and at 24 tools, on the same dev tool items, with the directory in both arms. The 4B picked the right tool on every item at both counts. So the near-miss partner, listed at 24 and absent at six, drew no wrong pick, and the break this design was built to show didn't appear. Read the numbers with the size in mind. On 20 items a rate's interval is wide, and a paired difference needs several net wins before its interval leaves zero. So the 4B may show no difference here even if one exists; 20 items can't show a small one.

Each arm gets two scores, one for the tool and one for what the model passes to it. Tool-selection accuracy is the share of test cases in which a model picks the right tool for the request. It doesn't say whether the arguments were right. The results call it tool selection for short. Argument accuracy is the share of test cases in which a model calls the right tool and passes it the right arguments. It's stricter than tool-selection accuracy, which checks only which tool was called. In this chapter the argument set must match the gold exactly, so an extra argument counts as wrong, where chapter 1's scorer let it pass.

On the 4B, tool selection is {{out:choice-against-count:4B, 6 tools, tool selection}} at six tools and {{out:choice-against-count:4B, 24 tools, tool selection}} at 24. Argument accuracy is {{out:choice-against-count:4B, 6 tools, argument accuracy}} at six and {{out:choice-against-count:4B, 24 tools, argument accuracy}} at 24. Where every item agrees, the line says so, rather than printing an interval of 1.000 to 1.000, which would read as certainty.

Against the six-tool arm, the 24-tool arm's paired differences are {{out:choice-against-count:4B, 24 tools minus baseline, tool selection}}, and {{out:choice-against-count:4B, 24 tools minus baseline, argument accuracy}}.

At 24 tools the 4B's wrong picks were {{out:choice-against-count:4B, 24 tools, wrong picks}} So it made no near-miss pick there.

The recorded 0.6B (Qwen3-0.6B) is the arm to read for a count effect, since it has all four counts. Its six-tool baseline clears [the 0.3 floor](#where-a-rule-goes) on both measures, so its accuracy can be reported. Tool selection is {{out:choice-against-count:0.6B, 6 tools, tool selection}} at six tools, {{out:choice-against-count:0.6B, 12 tools, tool selection}} at twelve, {{out:choice-against-count:0.6B, 24 tools, tool selection}} at 24 and {{out:choice-against-count:0.6B, 48 tools, tool selection}} at 48.

Against six tools, the paired differences on tool selection print as follows. At twelve tools: {{out:choice-against-count:0.6B, 12 tools minus baseline, tool selection}}. At 24: {{out:choice-against-count:0.6B, 24 tools minus baseline, tool selection}}. At 48: {{out:choice-against-count:0.6B, 48 tools minus baseline, tool selection}}.

Argument accuracy is {{out:choice-against-count:0.6B, 6 tools, argument accuracy}} at six tools and {{out:choice-against-count:0.6B, 48 tools, argument accuracy}} at 48. Where the wrong picks land follows the partners. At 24 tools the 0.6B's wrong picks are {{out:choice-against-count:0.6B, 24 tools, wrong picks}} At 48 tools they are {{out:choice-against-count:0.6B, 48 tools, wrong picks}} At six and twelve tools the partner is absent, so no near-miss pick is possible there.

[Example: choice-against-count](../examples/choice-against-count.py)

No count effect was detected. Four points from one model make no trend, and the 4B's two points make none either. Nothing here shows that fewer tools helped either model, because no difference cleared zero.

{{fig:accuracy-and-tokens-by-tool-count}} draws the 0.6B's tool selection with its intervals in the upper panel, and the mean prompt in the lower. The lower panel uses each arm's own lists and the 0.6B's tokenizer, and its values are printed: at six tools {{out:choice-against-count:figure, lower panel, 0.6B, 6 tools, mean prompt}}, at twelve {{out:choice-against-count:figure, lower panel, 0.6B, 12 tools, mean prompt}}, at 24 {{out:choice-against-count:figure, lower panel, 0.6B, 24 tools, mean prompt}}, and at 48 {{out:choice-against-count:figure, lower panel, 0.6B, 48 tools, mean prompt}}.

![The 0.6B's tool selection with its intervals at six, twelve, 24 and 48 tools, where the intervals overlap, and the mean prompt at each count](../examples/figures/accuracy-and-tokens-by-tool-count.svg "The 0.6B's tool selection with its intervals, and the mean prompt tokens, by tool count, where the intervals overlap at every count")

## Near-miss and unrelated tools {#near-miss-and-unrelated-tools}

The wrong picks in the last section were of two kinds: near-miss and unrelated. A near-miss tool is one so like the right tool, in its name or description, that a model may pick it by mistake. A test set can include such pairs to see whether a model can tell similar tools apart. We judged which of our tools read alike and wrote them down by hand, as eleven pairs. The other tool of a pair is the right tool's partner, and a near-miss pick is a pick of that partner. Every other listed tool counts as unrelated, whatever its name. At 24 and 48 tools, the 0.6B's wrong picks were mostly near-miss partners. The split tells you what to fix. When the errors are partners, we would look first at the two descriptions, because the model is choosing between two tools that read alike.

We wrote the descriptions by hand and didn't tune them on any split. So this chapter makes no claim that better descriptions would close the gap. It claims only where the errors land. No source we checked measures near-miss confusion this way, and the counts are this chapter's own measurement.

Does the wording of a request move the pick when a partner is listed? A two-tool list answers that. Each dev item that has a partner is offered with its right tool and one partner, once for the request as drawn and once with the same arguments in another frame.

[Example: near-miss-wordings](../examples/near-miss-wordings.py)

The wording made no difference that this run can detect, on either measure, and that is the result to keep. The check covers {{out:near-miss-wordings:items with a near-miss partner}}. On the request as drawn, tool selection is {{out:near-miss-wordings:wording 1 (the request as drawn), tool selection}}, and argument accuracy is {{out:near-miss-wordings:wording 1 (the request as drawn), argument accuracy}}. Its wrong picks were {{out:near-miss-wordings:wording 1 (the request as drawn), wrong picks}}

In the other frame, tool selection is {{out:near-miss-wordings:wording 2 (same arguments, another frame), tool selection}}, and argument accuracy is {{out:near-miss-wordings:wording 2 (same arguments, another frame), argument accuracy}}. Its wrong picks were {{out:near-miss-wordings:wording 2 (same arguments, another frame), wrong picks}}

The paired differences of the second frame from the first are {{out:near-miss-wordings:wording 2 minus baseline, tool selection}} on tool selection and {{out:near-miss-wordings:wording 2 minus baseline, argument accuracy}} on arguments. Both intervals include zero. The second wording came out identical to the first on {{out:near-miss-wordings:wording 2 identical to wording 1}}, so that item adds no second frame to the comparison.

## Choosing tools per request {#choosing-tools-per-request}

A list of the needed tool plus fillers is what the last section measured, and building it takes the needed tool as known. A live system does not have that tool in hand. It has to choose the list from the request. A simple first step ranks each tool by BM25 over its name and description, and keeps the top k. BM25 is the standard keyword ranking. Anthropic's tool search has a BM25 variant that searches tool names, descriptions, argument names and argument descriptions. Ours ranks names and descriptions only. The same page offers embedding-based retrieval as the custom route ([Anthropic, "Tool search tool"](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)). The measure that matters here is recall: how often the needed tool is among the top k. BM25 is the ranking [chapter 5](#rank-the-clauses) uses for passages.

Each dev item's 48 tools are ranked by BM25, and the code reads the top k for k from one to eight, to show how recall rises. It then runs the 0.6B on the top five against all 48.

[Example: retrieve-tools](../examples/retrieve-tools.py)

Recall rises with k. The recall of the needed tool is {{out:retrieve-tools:recall of the right tool in the top 1}} in the top one and {{out:retrieve-tools:recall of the right tool in the top 5}} in the top five. The rule for k, as the example prints it, is {{out:retrieve-tools:k = 5}}.

That choice was made on the same 20 dev items that the arms are scored on. So k = 5 is tuned on dev, and the recall above, and the top-five accuracy below, are optimistic for any other set of items. Check them on a held-out split before anyone relies on them. The top five missed the needed tool on {{out:retrieve-tools:top 5 by BM25, items where the needed tool is missed}}.

Against all 48 tools, the top five give the 0.6B a tool selection of {{out:retrieve-tools:top 5 by BM25, tool selection}}, and the full list gives {{out:retrieve-tools:all 48 tools, tool selection}}.

On arguments, the top five give {{out:retrieve-tools:top 5 by BM25, argument accuracy}} and the full list {{out:retrieve-tools:all 48 tools, argument accuracy}}. The top-five arm's paired differences from the 48-tool baseline are {{out:retrieve-tools:top 5 minus baseline, tool selection}}, and {{out:retrieve-tools:top 5 minus baseline, argument accuracy}}.

Ranking also cuts the prompt. The mean prompt is {{out:retrieve-tools:top 5 by BM25, mean prompt}} against {{out:retrieve-tools:all 48 tools, mean prompt}} for the full list.

The six- and twelve-tool lists in the last section put the needed tool in by construction, so they don't test whether a router finds it, which is this section's question. A live router has to find that tool first. This section measures that step, and only on these items.

**Working rule:** Rank each request's tools by BM25 over names and descriptions, and offer the top k. Set k on the items you tune with, then measure the recall of the needed tool on held-out items before relying on it. The list is the only place the model can find the tool, so measure how often the needed tool is in it.

## Masking or removing a tool {#masking-or-removing-a-tool}

A list can also shrink in the middle of a conversation, after earlier calls have named some of its tools. Masking, in an agent, is keeping every tool's description in the prompt while stopping the model from choosing certain tools at a given step. The start of the prompt stays the same, so cached work on it can be reused. The stopping is done here by a grammar. A grammar, for a language model's output, is a set of rules for what a well-formed reply looks like, used to block each token that would break them, so that the reply keeps to a format such as JSON. It controls the form of the answer, not whether the answer is right. The decoder follows the rules as it writes, and the rules in this section let the reply name only an allowed tool. [Chapter 8](#four-output-formats) covers grammars for output formats.

Removing takes the tool out of the prompt altogether. Masking and removal differ in what they do to the prompt, and that difference settles which one a saved prefix can live with.

Three ways to offer the same 24 tools to the 0.6B are compared on the dev items. The first offers the list free. The second offers it with the reply's tool name masked to the item's six allowed names: its tool and five others. The third offers only those six names, with the rest removed. Each item's allowed set always contains its needed tool. That is an assumption about the state, not something the run tests, and it favours the masked and removed arms over the free one, since a free arm is never told which tools are allowed.

[Example: mask-or-remove](../examples/mask-or-remove.py)

Neither mask nor removal changed the 0.6B's tool selection in a way this run can detect. The free arm gets {{out:mask-or-remove:free, tool selection}}, the masked arm {{out:mask-or-remove:masked, tool selection}}, and the removed arm {{out:mask-or-remove:removed, tool selection}}.

Argument accuracy is {{out:mask-or-remove:free, argument accuracy}}, {{out:mask-or-remove:masked, argument accuracy}} and {{out:mask-or-remove:removed, argument accuracy}}.

Against the free arm, the masked arm's paired differences are {{out:mask-or-remove:masked minus baseline, tool selection}} and {{out:mask-or-remove:masked minus baseline, argument accuracy}}. The removed arm's are {{out:mask-or-remove:removed minus baseline, tool selection}} and {{out:mask-or-remove:removed minus baseline, argument accuracy}}.

Because the grammar also forces every reply to be a tool call, the masked arm can't answer in text. Of its replies, {{out:mask-or-remove:masked replies that parse as a tool call}} parse as a tool call.

Masking and removal cost differently, and which one is cheaper depends on whether a later call reuses the prompt's prefix. A mask keeps every listed definition on every call, and it leaves the prefix intact. Here the full prompt is {{out:mask-or-remove:full prompt, 24 tools, free and masked}}. Removal shrinks the prompt to {{out:mask-or-remove:removed prompt, six allowed names}}, but the prompt changes from the removed tool's place in the list onward. The removed prompt first differs at token {{out:mask-or-remove:removed prompt, first differing token}}, so a saved prefix ends there. [Chapter 9](#what-breaks-a-prefix) prices what that does to a saved prefix.

The team behind the Manus agent reports the same preference in a blog post from July 2025. Its author, Ji, advises against adding or removing tools in the middle of a task, and masks the token logits during decoding instead. The post gives two reasons: changing tool definitions near the front of the context invalidates the KV-cache, and earlier actions can refer to tools that are no longer defined ([Ji, "Context Engineering for AI Agents"](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)). That is one company's experience, with no benchmark behind it. This example doesn't test either reason, since every arm here is a single call, and no earlier call names a tool that the removal dropped.

**Working rule:** To keep a tool from being called now, mask it when earlier turns named it or later turns may need it; remove it only when no turn before or after refers to it. A removal changes every prompt from that tool's place in the list onward, so the saved prefix ends there.

## Tool results in the context {#tool-results-in-the-context}

The other part of a tool call that costs tokens is its result. A result goes into the prompt, and every later call in the conversation carries it. A search that returns full records pays for fields that the next step never reads. Each result goes in as a tool message, and the chat template ([chapter 2](#overhead-from-the-chat-template)) wraps it in `<tool_response>` and `</tool_response>`, the pair [chapter 3](#delimiters-and-untrusted-text) named, for every result in this book.

A journey search is the test case here. Each of the 20 journey searches is generated by the case's world from a label seeded with one dev item's ID, so they are generated journeys, not the dev items themselves. Each result's options carry times, changes and fare classes, and the full result also holds seats, step-free flags and ticket IDs. The 0.6B gets either the full result or a projection that keeps the options' option ID, departure, changes and fare classes, and the journey itself. Then comes a request to book one option. The booking's arguments are scored on the same 20 generated journeys.

[Example: project-tool-results](../examples/project-tool-results.py)

Projection changed the token count and left accuracy where it was. The full form's mean prompt is {{out:project-tool-results:full result, mean prompt}}, and the projected form's is {{out:project-tool-results:projected result, mean prompt}}.

Argument accuracy is {{out:project-tool-results:full result, argument accuracy}} in the full form and {{out:project-tool-results:projected result, argument accuracy}} in the projected one. Its paired difference is {{out:project-tool-results:projected minus baseline, argument accuracy}}.

This is a token result, not an accuracy one. The 0.6B gets the booking's arguments right on a low share of items in either form, and only that model is run. So the run shows what the projection saves, and cannot show whether a larger model would book better from the projected result.

**Working rule:** Project each tool result to the fields the next call reads, and keep the full result only where a later step reads a field the projection drops. Count the projection's tokens on every call that carries the result, since each of them is billed.

## Which tools to offer {#which-tools-to-offer}

We recommend offering each request the tools it needs, chosen before the call from a ranking you can measure, and checking that the list holds the needed tool. The first design failed on exactly that point. The case's six-tool list held the needed tool for {{out:choice-against-count:needed tool in the case's six-tool list}} of the items, and v0's own twelve-tool list held it for {{out:choice-against-count:needed tool in v0's twelve-tool list}}. The other recommendations follow from the measurements above. Price every list with its template and its directory. Mask a tool that a later call may name, and remove one only when nothing earlier can name it. Project each result to the fields the next step reads.

On the count itself, we don't recommend a number. No count effect was detected between six and 48 tools for the 0.6B, and the 4B was measured at six and 24 only. Before you fix a count, measure your own list at the counts you're considering, on items you haven't tuned on. The right count is a fact about your model and your items, and this chapter's data can't supply it.

### What goes wrong in production {#what-goes-wrong-with-tools}

- A fixed short list leaves out the tool that the request needs. The model then answers with another tool, or with none, and the cause is the list, not the model.
- A list that holds a near-miss partner draws the wrong picks onto it. At 24 and 48 tools most of the 0.6B's few wrong picks were partners, so the partner's description needs as much care as the right tool's.
- Without the IDs in the context, an argument can be right only by a guess. Every arm here carries the directory, and none measures what it adds.
- Removing a tool in the middle of a conversation changes every later prompt from that tool's place onward. Each call after it pays for the change, and [chapter 9](#what-breaks-a-prefix) measures what that does to a saved prefix.
- A full tool result rides along on every later call in the conversation, whether a later step reads it or not.

### Decisions {#tool-decisions}

- Every arm carries the station directory and the tool rule, so argument accuracy is measured on the same prompt.
- At six and twelve tools, each item's list holds its needed tool and leaves out its near-miss partner. At 24 and 48 tools, the case's fixed lists stay.
- The 0.6B's accuracy is reported only where its baseline clears [the 0.3 floor](#where-a-rule-goes) on that measure, which it does on both measures at six tools.
- Retrieval keeps the top five tools by BM25, the smallest k whose recall reaches 0.95 on the dev items, and that k is a dev choice.
- A tool is masked, not removed, when a later call in the conversation might name it.
- Tool results are projected to the fields the next step reads.

What these measurements add up to is one habit. A tool list is part of the prompt, it can leave out the one tool a request needs, and each change to it is paid on every call that follows. Count the list, check that the needed tool is in it, and change it only in ways that the calls after it can carry.
