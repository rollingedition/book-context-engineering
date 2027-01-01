---
chapter_id: count-tokens-and-set-a-budget
---

# Count every token and set a budget

Every budget starts from a count, taken with the tokenizer and chat template of the model that will read the prompt: this chapter counts a prompt's tokens that way, checks those counts against the runtime's own, and packs a context to a token budget by priority. You'll also measure what a budget costs. The first context gets an interval around its score, and the packed version is scored on the same items, so the two scores can be compared item by item.

Chapter 1 left two faults for this chapter. Its score has no range around it, and its first context, [v0](#build-the-first-context), has no budget. Without a budget, the size of a prompt depends on the question: over the [dev pilot items](#count-what-each-part-costs) the smallest prompt is {{out:pack-to-budget:v0 prompts over the pilot, smallest}}, and the largest is {{out:pack-to-budget:v0 prompts over the pilot, largest}}, both counted in tokens, and nothing caps the largest. The token bill in [chapter 1](#count-what-each-part-costs) was also counted with one model's tokenizer, which leaves open what the same prompt costs under another.

The travel assistant answers from Ostrell Rail's tariff, and every token of the tariff, the tools and the conversation it sends is paid for on each call. A budget is the limit on that payment. This chapter sets one for the recorded 4B (Qwen3-4B-Instruct-2507), the model whose replies the examples replay. A budget is a count of tokens, so the count has to be exact, and the first section starts with what a token is.

## What a token is, by hand {#what-a-token-is}

A token is the unit of text a language model reads and writes: a word, part of a word or a punctuation mark, as cut by the model's [tokenizer](#count-with-the-pinned-tokenizer). Model limits and prices are counted in tokens. A reader's first guess is that a token is a word. The guess holds for short, common words and fails for almost everything else. Each tokenizer cuts text into pieces, most of them learned from a large body of text, so a common word stays whole, while a rare word, a name or an ID comes apart into several pieces. Many tokenizers are built with byte-pair encoding, which Sennrich, Haddow and Birch introduced in 2016 for machine translation ([the paper](https://arxiv.org/abs/1508.07909)), and which encodes a rare or unknown word as a sequence of the units it learned.

To see the cut on something from the case, take one sentence that a traveller might send, with a traveller ID in it. Count its words the way a person would, by spaces, and then look at the pinned tokenizer's own pieces for the same sentence:

[Example: tokens-by-hand](../examples/tokens-by-hand.py)

The space rule gives {{out:tokens-by-hand:words by the space rule}} words, and the pinned tokenizer gives {{out:tokens-by-hand:pinned tokens}} tokens. The pieces don't follow the words. `Traveller` becomes `Tr`, `av` and `eller`, while the ID is cut into single digits. Its ID, `t-00042`, takes one token for each of its characters: this tokenizer splits every digit into a token of its own. Across the whole sentence the average is {{out:tokens-by-hand:tokens per word on average}} tokens per word.

A token count belongs to a tokenizer and a text, never to a word count. Every count in this book is made on the pieces, so a word count says nothing about a budget.

## Count with the pinned tokenizer {#count-with-the-pinned-tokenizer}

A tokenizer is the fixed procedure that cuts text into tokens, the units a language model reads, and turns the model's output back into text. Models use different ones, so the same text can give different token counts. A count of a prompt is therefore the count of the whole prompt under the tokenizer of the model that reads it, with the [chat template](#overhead-from-the-chat-template) around the text. Each model family has its own, so the two recorded Qwen3 models, the 4B and the 0.6B (Qwen3-0.6B, [chapter 1](#score-the-answers)), share one tokenizer and differ in template. The pinned tokenizer files are the original models' own files, so the count can be reproduced.

A count made in code is still a claim about what the runtime will charge, and the recorded replies let you test it. Each recorded reply carries the runtime's own count of its prompt, as `prompt_tokens`. To test the count, the next script rebuilds the prompts of the recorded runs it lists, counts each one with the model's tokenizer and template, and compares the count with the runtime's figure for the same call:

[Example: counts-match-recordings](../examples/counts-match-recordings.py)

The check covers {{out:counts-match-recordings:recorded calls checked}} recorded calls. The result is {{out:counts-match-recordings:mismatches against prompt_tokens (must be zero)}} mismatches. It also checks each prompt's key, the SHA-256 of its token IDs, so a prompt that differs from the recorded one by a single token is found, not counted as a match. The printed lines give the same result for each recorded run: the pilot runs, and the budget run whose prompts this chapter packs.

The check covers the recorded prompts of those runs only. A prompt that no checked recording sent is counted by the same code, but no runtime figure confirms its count. That limit is part of the check: it tests the code where a runtime's answer exists, and leaves the rest untested.

## Overhead from the chat template {#overhead-from-the-chat-template}

A chat model reads more than the text of its messages. A chat template is the text layout that a chat model was trained on: special tokens that mark where each system, user and assistant message begins and ends. Prompts that don't follow it tend to get worse replies. With the wrong special tokens the loss can be drastic, as Hugging Face's [guide to chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) warns. The template also opens the reply with a marker of its own, and it can render the tools a prompt offers as a separate block. Your code never writes these markers: the template adds them, and their tokens count against the budget like any word of the text, which is why chapter 1's token bill kept a template row apart.

The script counts an empty system and user pair first, then adds one part at a time, so most figures are what that part adds to the count before it. The empty pair's count already includes the reply opening, which is listed for reference and is not added again:

[Example: template-overhead](../examples/template-overhead.py)

The table gathers what it prints. The first rows are what the template adds to a prompt. The last rows cost the case's tools two ways, and the next paragraph says which one v0 uses:

| Part | Tokens |
| --- | --- |
| Empty pair, reply opening included | {{out:template-overhead:empty system and user pair, tokens}} |
| Each further message | {{out:template-overhead:one more message, tokens}} |
| Reply opening, already in the empty pair | {{out:template-overhead:reply opening, tokens}} |
| Tools block, template's tool argument | {{out:template-overhead:tools block through the template's tool argument, tokens}} |
| Marginal tool, template, tools 2 to 12 | {{out:template-overhead:marginal per tool, tools 2 to 12, tokens}} |
| Tools as v0 writes them, all of them | {{out:template-overhead:tools as v0 writes them, tokens}} |
| Per tool as v0 writes it, on average | {{out:template-overhead:per tool on average, tokens}} |
| Per tool, compact JSON, v0 does not use | {{out:template-overhead:compact JSON per tool on average, tokens}} |

The tools rows are the ones to read first. Passed through the template's tool argument, the tools cost the most, with a fixed part and a cost per tool, and a prompt that offers its tools that way pays that cost on every call, whether or not a tool is needed. The case doesn't offer them that way. v0 writes each tool as a line of JSON in its system message, which costs less than the template's block for the same tools, and that is the figure the token bill in [chapter 1](#count-what-each-part-costs) gives the tools. Compact JSON would cost less again, but v0 does not write its tools that way, so that row shows what another layout would cost, not what v0 pays. How a tool is offered changes what it costs, so the same tools cost different amounts in different prompts.

One template difference depends on a setting and not on a message. With the recorded 0.6B's thinking turned off, each prompt carries {{out:template-overhead:0.6B thinking off, extra tokens per prompt}} more tokens. A prompt pays those tokens on every call, whatever the message says.

## A budget belongs to a model {#a-budget-belongs-to-a-model}

Two models can read the same words and cut them differently, so the number of tokens a text costs depends on the model that reads it. The limit on those tokens belongs to the model too. A context window is the most text that a language model can work with at once, counted in tokens, with the prompt and the answer together. Anything that doesn't fit has to be shortened or left out.

A budget is a limit that you set inside that one. A token budget is the most tokens that one model call's prompt may use, after leaving room for the reply. It keeps a prompt within the model's context window and its cost in check, and forces a choice about what to include. Both the count and the window belong to one model, so a budget set as a token count is a budget for one tokenizer.

Here one text, the travel assistant's instructions, is counted under three tokenizers: Qwen3's, which both recorded Qwen3 models use, SmolLM2's and Phi-4-mini's.

[Example: three-tokenizers](../examples/three-tokenizers.py)

The instructions are {{out:three-tokenizers:characters}} characters long. Under Qwen3 they take {{out:three-tokenizers:tokens under Qwen3}} tokens, under SmolLM2 {{out:three-tokenizers:tokens under SmolLM2}}, and under Phi-4-mini {{out:three-tokenizers:tokens under Phi-4-mini}}. On this English text two of the tokenizers nearly agree, and the third is further off. Phi-4-mini's count is close to Qwen3's, and SmolLM2's is further from it. That is all one text can show. A count in one tokenizer is right for another only by luck, so each budget has to be counted again under the tokenizer of the model that reads it.

This chapter's budget counts the prompt alone and keeps no reserve for the reply. A budget for production keeps that reserve as well, and the reserve is part of what the budget means. This chapter's budget is counted with the recorded 4B's tokenizer and template, and the check above covers its packed prompts too, so each one is measured the way that model's runtime measures it.

**Working rule:** Count each prompt with the tokenizer and template of the model that will read it, and keep a separate budget for each model you call. A budget counted in one model's tokens is not a budget for another model, even when the text is the same.

## Pack a context to its budget {#pack-a-context-to-its-budget}

In building a prompt, packing is choosing what goes in when not everything fits the token limit. The most important parts are added first, and a part that would go over the limit is left out whole. This chapter's limit is the budget, and a part is a whole clause, turn or tool line. None is cut in half, because a half-clause is not a clause the model can use. To choose what goes in is also to choose what to leave out, and the same rule makes that choice for every item.

The packer used here ranks the parts in a fixed order. The instructions and the question always go in. Then come the clauses, in the order that chapter 1's keyword filter gives them. The clauses come first because the answer is taken from them. The conversation comes next, from its newest turn backwards, because the turns nearest the question are the ones it refers to. The tools come last, in the order of the list, because a tool is used only when the question calls for one.

A tier stops at the first unit that doesn't fit, so the units after it in that tier are dropped even when they are shorter. The alternative is to skip the unit that doesn't fit and keep going with the shorter ones. This packer doesn't, because a tier then stays a prefix of its order: a unit is kept only when every unit above it is kept, so no dropped unit is outranked by one that was kept. Each dev pilot item is packed to a budget of 4,096 tokens, and the counts show what each tier kept:

[Example: pack-to-budget](../examples/pack-to-budget.py)

The table gives what each tier kept, as printed:

| Part | Kept, as printed |
| --- | --- |
| Instructions and question, in items | {{out:pack-to-budget:instructions and question kept, items}} |
| Clauses | {{out:pack-to-budget:clauses kept}} |
| Conversation | {{out:pack-to-budget:conversation kept}} |
| Tools | {{out:pack-to-budget:tools kept}} |

The instructions and the question went in for every item, and the largest packed prompt is {{out:pack-to-budget:largest packed prompt, tokens}} tokens, under the limit. Everything else is what the budget left out. In proportion, the conversation lost the most: it kept {{out:pack-to-budget:conversation kept}} turns and dropped {{out:pack-to-budget:conversation dropped}}. The tools lost most of their lines too; the output gives both counts. The packing kept no tool at all for {{out:pack-to-budget:items with no tool kept}} items, so for those items the model could call none of them.

The gold clause matters most for the answers. An item's gold clauses are the clauses, at the version in force, that its reference answer comes from, and an item keeps them only if all of them are kept. v0 keeps them for {{out:pack-to-budget:v0 kept the gold clause, items}} items with a gold clause, and the packed prompts for {{out:pack-to-budget:packed to 4,096, kept the gold clause, items}}. The packing drops the gold clause that v0 kept for {{out:pack-to-budget:items whose gold clause the packing dropped}}. For the remaining items with a gold clause, v0 itself lacks one. The drops are counted here, and the next section measures what the packing as a whole costs in accuracy.

The budget is 4,096 tokens, a size chosen for this chapter. Each call's cost and time grow with its prompt, so a budget trades what a call costs against what the packing leaves out, and it must still sit under the context window, which is the hard limit. The packed prompts are held at or under the budget. The v0 baseline is the exception. Chapter 1 counted it at full length, and it stays at full length here, so the comparison is with the context that the travel assistant actually sends.

The failure this section answers is the one that the first version shows. Without a budget, the largest prompt is whatever the longest question brings with it; a budget caps it, and the price is what the packing leaves out.

**Working rule:** Before you set a budget, decide the order in which each part may be dropped, and keep the instructions and the question whole. Then count, on your evaluation items, the gold clauses that each budget you try drops. A budget that drops one answers fewer items from the text they depend on, and you should choose it knowing which items those are.

## Intervals over items {#intervals-over-items}

A score on a set of items is a rate with a margin. Rerun the same system on other items and the rate would move, so one rate tells you less than it seems to. You can estimate that margin from the items you have. A bootstrap interval is a confidence interval found by resampling: draw many samples from your own data with replacement, recompute the score on each, and keep the middle 95%. It shows how much a score could move by chance, without a formula. In this book the data is the items. Each draw takes as many as the set holds, so an item can appear twice and another can be left out, and the interval comes from the rates of 2,000 draws. The method is set out in [Evaluating LLM Applications, chapter 8](https://rollingedition.com/evaluating-llm-applications/s/bootstrap-over-items), and this chapter summarises it. This book seeds each figure from its label: each printed figure draws from its own generator, seeded by a fixed label that names the chapter, the example and the figure, so a rerun prints the same interval.

Two systems, each with its own interval, still leave open whether one is better. A paired comparison scores two systems on the same items and works on the difference for each item, not on two separate averages. Both face the same items, the hard ones included, so a real difference between them is easier to see. Each item's difference is the variant's verdict minus the baseline's, so the variation that both share through the items drops out. The interval on the mean difference resamples the items once and uses each resample for both systems, so every draw compares the two on the same items. The rates draw their own resamples.

From this chapter on, every score in the book carries its interval, and every difference is paired. Where a difference's interval covers zero, the book prints "no difference this run can detect at n = N", and says no more than that.

Next, the interval goes on v0's dev pilot items. The same items are then run with v0 packed to 4,096 tokens, as in [the previous section](#pack-a-context-to-its-budget), and measured against v0:

[Example: v0-with-interval](../examples/v0-with-interval.py)

| Run | Result |
| --- | --- |
| v0, all kinds | {{out:v0-with-interval:v0, all kinds}} |
| v0 packed to 4,096 tokens, all kinds | {{out:v0-with-interval:v0 packed to 4,096 tokens, all kinds}} |
| Packed minus v0, paired | {{out:v0-with-interval:packed minus v0, paired}} |

Packing v0 to 4,096 tokens lowered the recorded 4B's score on the 40 dev pilot items, all kinds. The paired difference is the drop itself: {{out:v0-with-interval:packed minus v0, paired}}. The interval stays below zero, but its upper end is close to zero, so this run shows a drop and measures its size loosely. The same run counts the items that moved. Of the items the two runs scored differently, {{out:v0-with-interval:items right only in v0}} were right only in v0, and {{out:v0-with-interval:items right only with the budget}} was right only with the budget.

Only {{out:v0-with-interval:items right only in v0, gold clause dropped by packing}} of those losses had its gold clause dropped by the packing. By kind, the losses are policy {{out:v0-with-interval:items right only in v0, policy}}, tools {{out:v0-with-interval:items right only in v0, tools}} and history {{out:v0-with-interval:items right only in v0, history}}. So the cost falls mostly on what the packing cut besides gold clauses, and the conversation above all, which the packing cut hardest in proportion. This run cannot say more, since its counts are per item and not per part that was cut.

The result has a scope, and the book states that scope with every figure. It is one model, the recorded 4B, on all 40 dev pilot items, a fixed sample of the dev split, with the interval those items allow. It does not cover the held-out items, other models, or budgets other than 4,096 tokens.

What the result means is that a budget is a cost, and the cost is paid in what it leaves out. Here the packing cost accuracy, and this run cannot separate which of the parts it cut did so. A budget sets a size and nothing more. Choosing what to keep within that size is the work of the later chapters, which test which parts earn their tokens.

A budget that is never counted goes unnoticed until a long prompt fails, and the failure then looks like a bad answer. A count taken from one model's tokenizer goes wrong silently when the model changes, because the number still looks like a token count. And a score reported without its interval gets compared with another score as if the gap were measured, when the two may differ only by the items that they drew.

The chapter made these decisions, and the later chapters inherit them:

- Keep the template as its own row in every token bill, because its markers cost tokens.
- Pack by priority, keep the instructions and the question whole, and never cut a unit in half.

A count belongs to a tokenizer, and a score belongs to the items it was drawn from. Each later budget in this book is a choice about what to leave out, and each number keeps the scope it was measured on.
