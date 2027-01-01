---
chapter_id: order-context-for-the-cache
---

# Order the context so the cache can reuse it

For any two prompts, you can work out how many leading tokens a prefix cache can reuse. You'll compare two layouts of the same prompt over a day of traffic, find the edit that ends reuse early, and check whether turning the cache on changes any answer. Each of these is a count you run in code on the book's own prompts and recordings.

Ostrell Rail's travel assistant sends each call with the same material: an instruction, the station directory, a tool list, the clauses that answer the question, and the question. The railway pays for every token of that prompt, and what it can save depends on how each prompt starts. A reusable prefix is the run of tokens at the start of two prompts that is identical in both. A model server can keep its work on that part in a cache, so the second prompt can cost less and its reply can start sooner. The match runs from the first token and stops at the first token that differs, so the order of the parts sets how much of a prompt can ever be reused. One part that changes on every call, placed near the top, ends the reuse for everything after it.

This chapter lays out the hand-tuned spec, the choices that chapters 3 to 8 made. The instruction is the one that [chapter 3](#which-instruction-to-keep) kept. The station directory is the one that chapter 6 carries in every call. The passages are the top five clauses that [chapter 5](#rank-the-clauses) ranks with BM25. There are no shots, because [chapter 4](#which-shots-to-keep) started without shots on the recorded 4B (Qwen3-4B-Instruct-2507). The tools are offered per request, so the tool block differs between requests. These replies are for a person, so the spec has no output schema. Counts use the 4B's tokenizer unless a line says otherwise.

## What a prefix cache reuses {#what-a-prefix-cache-reuses}

A prefix cache is a store of the work that a language model did on the start of a prompt. A later call that starts with exactly the same tokens can reuse it while it's still stored, which cuts the wait and often the cost. What the later call skips is part of its prefill. Prefill is the first phase of generating a reply, in which a language model processes the whole prompt before it writes the first new token. A long prompt makes prefill, and so the wait for that token, longer. With a cache, only the tokens after the reused part go through it.

The reused part is the longest common prefix of two prompts, counted in tokens: every token from the start up to the first place where the two differ. Tokens after that point are processed again, however alike the rest looks. On the book's runtime the reused part is exactly that prefix. A vendor's cache reuses at most that much, because it caches only up to a marked block or from a minimum length, as the vendor rules below set out.

The layouts are compared by one figure. In this book, the reused share is the fraction of all the prompt tokens sent that a prefix cache can reuse from an earlier call instead of processing again. It is the reused tokens, summed over the calls counted, divided by all the prompt tokens of those calls. This chapter counts it on its own calls, as the local counterpart of the cached input tokens that a vendor bills. [Chapter 5](#the-whole-tariff) showed a prefix reused in a run of its own; this chapter's counts are different ones.

Start with the first two calls of the day and the prefix they share. [Example: common-prefix-by-hand](../examples/common-prefix-by-hand.py) prints both prompts' lengths, the shared prefix and the token where the two part.

[Example: common-prefix-by-hand](../examples/common-prefix-by-hand.py)

A cache reuses the start of a prompt and nothing after the first difference, however much of the rest matches. The two calls share {{out:common-prefix-by-hand:longest common prefix}} of the second call's prompt, which is a reused share of {{out:common-prefix-by-hand:share of call B reusable}}. Reuse stops at {{out:common-prefix-by-hand:first differing token}}. The shared run covers the instruction, the directory and the start of the passages, up to the first clause's number.

Counts here are in tokens, not characters, because the cache works on tokens. A reader who copies the code should count with the tokenizer of the model that does the caching.

Before the book's counts go into any table, they are checked against the runtime's own. The pinned runtime's `usage` field does not show reuse: its `prompt_tokens` counts every prompt token, reused or not, as the recordings show. Reuse appears in the runtime's verbose log, in lines that say how many tokens a call matched and how many are left to evaluate. [Example: counters-agree](../examples/counters-agree.py) reads the recorded 0.6B calls with the cache on, and makes two checks.

[Example: counters-agree](../examples/counters-agree.py)

The recorded calls of `cache-0-6b` are {{out:counters-agree:0.6B cache record, recorded calls}}. On each one, reused plus evaluated tokens equal the prompt's tokens. The assertion stops the run if a call breaks that sum. The recorder checks the same sum before it writes a call, so this assertion holds by construction: it checks the files, and it does not test the arithmetic.

The second check is the one that ties the count to the runtime. On each warm call, the book's reuse is the common prefix with the call before, in the 0.6B's tokens, and the runtime's reuse is its reused count. Warm calls that have a call before them in their arm agree: {{out:counters-agree:warm calls with a call before them in the arm, where the book's count equals the runtime's}}. The first warm call has no call before it in its arm, so it is left out of that comparison: {{out:counters-agree:first warm call, no call before it in the arm}}. The totals are {{out:counters-agree:book's common-prefix total over the warm calls}} for the book and {{out:counters-agree:runtime's reused total over the warm calls}} for the runtime, and the difference between them is that first call. The rest of the chapter counts reuse from tokens, the way the book's count does, and on the warm chain that count matches what the runtime's log reports.

## How layouts differ {#how-layouts-differ}

A prompt is reused only as far as its parts come in the same order, so the place to start is which parts change. The spec has seven parts: the instruction, the shots, the station directory, the tool list, the passages, the trip state and the question. They fall in three tiers. Stable on every call: the chat template's opening tokens. Stable within a kind of request: the instruction and the directory. Per request: the tool list, the passages and the question. The instruction differs by kind: a policy call carries chapter 3's instruction without the tool rule, and a tool request carries it with the tool rule. Each tool request carries its own six tools from the allowed set, and a policy call carries none. So the tool block changes between requests, not only between kinds. The passages change with every policy call, because BM25 picks different clauses for each question. The shots part is empty in these arms, as chapter 4 recommends on the 4B, and the trip state is empty, since the day holds no conversation.

Two layouts put these parts in two orders. The first, `stable-first`, puts the instruction, the shots (`examples` in the code), the directory, the tool list, the passages and the trip state in the system message, and the question in the user message. The second, `changing-first`, puts the question, the tool list, the passages and the trip state first, then the instruction, the shots and the directory, and ends with a fixed closing line so that the question sits near the top. The two layouts hold the same parts, plus that one closing line in `changing-first`, which adds a few tokens to each call. Only the order differs.

The order matters for the reason that this section opens with: a prompt is reused only as far as its parts come in the same order. In `stable-first`, the first tokens of a call match the first tokens of the call before it, when both are of the same kind, so the cache can match them. In `changing-first`, the first tokens are the question, which differs on every call, so the match ends almost at once. Across kinds the match is shorter still, because the instruction differs between a policy call and a tool request. The two layouts differ by construction, which makes this the designed break: it shows the effect of order with the words held fixed.

[Example: layouts-compared](../examples/layouts-compared.py) prints the reused tokens of the first ten calls of the day, in both layouts, and two labelled lines for the two kinds of break.

[Example: layouts-compared](../examples/layouts-compared.py)

Read the output call by call. Each line gives the tokens a call reuses from the call before it, in each layout. The first call reuses nothing in either layout, and in each of the nine calls after it, `stable-first` reuses more. Across the ten calls, the totals are {{out:layouts-compared:changing-first, ten calls}}, and {{out:layouts-compared:stable-first, ten calls}}. Those two labelled lines hold the breaks. A policy call that follows a tool request, or a tool request that follows a policy call, changes the instruction, and the stable-first layout reuses only {{out:layouts-compared:stable-first, policy call then tool request}} at that switch. Two tool requests in a row share more, {{out:layouts-compared:stable-first, tool request then tool request}}, and their tool lists part partway through the tool block. These are counts over ten calls, not a sample, so they carry no interval. The day in the next section is the larger test.

## What breaks a prefix {#what-breaks-a-prefix}

A cache hit needs the prefix to match, so any edit near the start of a prompt ends the reuse there. In this book, a cache breaker is an edit, such as a timestamp added at the top of a prompt, that stops a cache from reusing the model's work on the text after it. That text is processed again even though it hasn't changed. This case has four edits to watch: a timestamp near the top, a traveller ID near the top, a reordered tool list and a removed tool. [Example: cache-breakers](../examples/cache-breakers.py) makes each edit to one tool request, in the `stable-first` layout, and prints how much of the prefix survives.

[Example: cache-breakers](../examples/cache-breakers.py)

The unedited request is {{out:cache-breakers:unedited call, prompt tokens}} prompt tokens, and its tool block starts at token {{out:cache-breakers:tool block starts at token}}. A timestamp near the top leaves {{out:cache-breakers:timestamp at the top, tokens reused}} tokens reused, and a traveller ID near the top does the same damage, leaving {{out:cache-breakers:traveller identifier at the top, tokens reused}}. The reuse ends after the third token, the chat template's opening, and the rest of the prompt is evaluated again on every call.

The second edit reorders the tool list. It keeps every tool and changes only their order, and the reuse runs through the instruction, the directory and the start of the tool block, up to {{out:cache-breakers:tools reordered, tokens reused}} tokens, where the first reordered tool begins. The third edit removes one tool. The tool removed was {{out:cache-breakers:tool removed}}. The reuse then runs to {{out:cache-breakers:one tool removed, tokens reused}} tokens, so the change starts partway through the tool list.

The change starts {{out:cache-breakers:tokens into the tool list where the removal's change starts}} tokens into the tool list. Everything after that point is evaluated again on every call that carries the removal: {{out:cache-breakers:tokens evaluated again after the removal}} tokens of this request.

Removing a tool changes the prompt from that tool's place onward, not from the start, so everything before it is still reused. Chapter 6 tests removing a tool in its own prompts; the figures here belong to this request and this layout, and they stand on their own.

Working rule: Keep the tool list in one fixed order, and keep per-call values such as a timestamp or a traveller ID out of the first tokens of the prompt. Put them in the question, which comes after everything that stays the same. Count the reuse again after any change to the tool list, because a change there moves the point where reuse stops.

## Reuse across a day {#reuse-across-a-day}

The book has no log of a railway's day, so the example generates one. [Example: day-of-traffic](../examples/day-of-traffic.py) draws the day in code from the case's own policy questions and tool requests. The draw is uniform over the 24 hours, one call in five is a tool request, which is the example's own choice, and items are drawn with replacement, so a repeated question reuses its whole prompt. Each draw is a single policy question or a single tool request, not a conversation. The day comes out as {{out:day-of-traffic:calls in the day}} calls, {{out:day-of-traffic:policy questions in the day}} policy questions and {{out:day-of-traffic:tool requests in the day}} tool requests, sorted into time order. Each call is built in both layouts, and a call's reuse is the tokens it shares with the call before it in the same layout. The first call of the day reuses nothing. A conversation's later turns would share their own earlier turns and change their trip state from turn to turn, and a day of single calls leaves that reuse out.

The count on the book's runtime ignores the cache's lifetime. [The fifth failure below](#layout-production-failures) is that case. It treats the call before as still cached, however long the gap. Anthropic's default lifetime is five minutes, refreshed each time the cached content is used, and the one-hour option costs more to write. Of the day's gaps between consecutive calls, {{out:day-of-traffic:gaps longer than five minutes}} are longer than five minutes, so the runtime's shares overstate what a cache with that lifetime would reuse. The vendor rules in the next section apply the lifetime and the minimum; the runtime's count does not. The day is the whole set the example generates, not a sample, so the shares are arithmetic over it and carry no interval.

[Example: day-of-traffic](../examples/day-of-traffic.py)

The result to read first is the gap between the two layouts. Over the day, the reused share in the changing-first layout is {{out:day-of-traffic:changing-first, reused share}}, and in the stable-first layout it is {{out:day-of-traffic:stable-first, reused share}}. That is the designed break from [the ten-call run](#how-layouts-differ), measured across a whole day rather than ten calls.

The tokens behind those shares are {{out:day-of-traffic:stable-first, reused tokens}} reused of {{out:day-of-traffic:stable-first, prompt tokens}} for stable-first, and {{out:day-of-traffic:changing-first, reused tokens}} of {{out:day-of-traffic:changing-first, prompt tokens}} for changing-first.

{{fig:reused-share-by-layout}} draws the reused share so far at each call of the day. The solid line is `stable-first` and the dashed line is `changing-first`. The printed shares at three points are these. After one hundred calls, stable-first is {{out:day-of-traffic:stable-first share so far after one hundred calls}} and changing-first is {{out:day-of-traffic:changing-first share so far after one hundred calls}}. After two hundred and fifty calls, stable-first is {{out:day-of-traffic:stable-first share so far after two hundred and fifty calls}} and changing-first is {{out:day-of-traffic:changing-first share so far after two hundred and fifty calls}}. After five hundred calls, the whole day, they are the two shares printed above. The solid line stays above the dashed line from the second call on.

![The reused share so far at each call of the day, under two layouts: the solid stable-first line lies above the dashed changing-first line from the second call to the 500th](../examples/figures/reused-share-by-layout.svg "The reused share so far, call by call")

## Vendors' rules, dated {#vendors-rules-dated}

The shares above count the book's runtime. The vendors' rules are narrower: a vendor reuses a call's common prefix with the call before only if that prefix is at least its minimum and the gap since the call before is within its lifetime, and even then it reuses at most that much. The research file read three vendors' pages on 2026-12-17. None of the pages carries a date of its own, so the read date is the one this book can state. The book quotes multipliers only. Each multiplies the base input price of a token. It gives no price in dollars and no price per call, because a per-call figure would be out of date as soon as prices changed.

Anthropic's [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) page covers the prefix in the order tools, then system, then messages, up to the block marked for caching. A hit needs identical content. The minimum is 512 tokens for Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5. A shorter prompt is not cached, and no error is returned. A write costs 1.25 times the base input rate for the five-minute lifetime and 2 times for the one-hour lifetime. A read costs 0.1 times, and 0.05 times on Opus 5.5 and Sonnet 5.5. The cost lines charge 0.1 for every read, so on those two models they are high. The default lifetime is five minutes, refreshed at no cost each time the content is used. The vendor orders tools before the system message whatever layout a caller uses, and the day's prompts are not in that order. Its Anthropic lines are therefore an estimate, and for tool requests an overestimate, because each tool request's tool list differs from the next one's.

OpenAI's [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) turns caching on by default for supported models, with no code change. Its minimum cacheable prompt is 1,024 tokens for GPT-5.6 and later. A hit needs the whole rendered prefix to match, and entries last about five to ten minutes of inactivity, up to one hour. The rule here takes the five-minute end. The quoted passages give no charge for writing, so the book prints no OpenAI cost line: a cost needs a write multiplier that the source does not quote. Its reuse share is printed, and it is small, because most of the day's shared prefixes are below the minimum.

Google's implicit caching is on by default for Gemini 2.5 and newer models. For Gemini 3 and 4 its minimum is 4,096 input tokens. The largest prompt in the day is {{out:day-of-traffic:largest prompt in the day, either layout}}, so no prompt reaches the minimum and the Google share is zero. Google's write charge of 1.25 times on Gemini 4 models starts on 12 January 2027. It is not in force on the book's date, so the book prints no Google cost line.

The day's cost lines apply these multipliers to Anthropic's rules only. Read each with its source and its date:

- Anthropic, five-minute cache, read 2026-12-17 (S1): stable-first {{out:day-of-traffic:Anthropic, five-minute cache, stable-first input cost (no cache is one)}}, changing-first {{out:day-of-traffic:Anthropic, five-minute cache, changing-first input cost (no cache is one)}}.
- Anthropic, one-hour cache, read 2026-12-17 (S1): stable-first {{out:day-of-traffic:Anthropic, one-hour cache, stable-first input cost (no cache is one)}}, changing-first {{out:day-of-traffic:Anthropic, one-hour cache, changing-first input cost (no cache is one)}}.

Read as a cost, one means a call with no cache at all, and a value above one costs more than no cache. At the five-minute rate, the stable-first day costs less than no cache, and the changing-first day costs more. At the one-hour rate, the stable-first day costs more than no cache too. The reason is the write charge. It is paid on every token the cache does not reuse, and a one-hour write costs 2 times, so a reused share must repay it on the rest of the prompt. Under the one-hour rule, stable-first reuses at most {{out:day-of-traffic:Anthropic, one-hour cache, stable-first reused share at most}} of its prompt tokens, and that does not repay the charge on the rest. The cost lines are an estimate that errs both ways: the write charge is high, because every token not reused is charged at the write rate, and the reuse is high, because the runtime's count ignores the lifetime and the rules above are only what a vendor may reuse. The cost also applies the vendor multipliers to the 4B's token counts. A vendor's own tokenizer would count the same prompts differently, so the shares are this book's, and the lines are estimates on that ground too.

## Does the cache change answers {#does-the-cache-change-answers}

A reused prefix is meant to leave the answer alone, but the runtime's documentation does not guarantee it. llama.cpp's server README, read at its `master` branch on Dec 17, 2026, says that enabling its prompt cache can cause nondeterministic results, and that logits are not guaranteed to be bit-for-bit identical across batch sizes. This book's runtime is a release whose commit the book has not confirmed, so the README describes the project and not that release. The test here is the book's own measurement at its own pins.

The test uses the recorded 0.6B (Qwen3-0.6B), run with llama.cpp's prompt cache off and on. Its prompts are counted on its own tokenizer, as the example's counts show. [Example: cache-on-off-answers](../examples/cache-on-off-answers.py) takes 20 dev policy items. With the cache off, each call starts cold. With it on, each call reuses the call before it, in the stable-first layout. A reply counts as changed when its text differs after trimming whitespace. That is a strict test: any change of wording counts, even one that means the same thing.

[Example: cache-on-off-answers](../examples/cache-on-off-answers.py)

The count of changed replies is {{out:cache-on-off-answers:changed answers at the pins}}. The cache-on calls reported {{out:cache-on-off-answers:reused tokens reported by the cache-on calls}} reused tokens, in prompts that totalled {{out:cache-on-off-answers:prompt tokens of the 20 cache-on calls}} tokens. The largest prompt was {{out:cache-on-off-answers:largest prompt}}.

That is a count at these pins, on these items. It is not a claim that a cache never changes an answer. The 0.6B's results in this book measure form, not accuracy. It is below the accuracy floor that [chapter 3](#where-a-rule-goes) sets for a small model on dev items, so the chapter makes no accuracy claim for it. The 4B has no row here, so nothing in this chapter says what its cache does to its answers.

Working rule: Before you rely on the cache, run the same items with it off and on at your own runtime pins, and count the changed answers. A count of zero at one pin, on 20 items, says only that the pin changed nothing on those items.

## Which layout to use {#which-layout-to-use}

We recommend `stable-first`. Its prompts start with the parts that stay the same within a kind of request, the instruction, the shots, the directory and the tool list, and end with the passages, the trip state and the question. It reuses the larger share of the day's prompt tokens, and it reuses more on each of the first ten calls after the first.

The recommendation holds for the case this chapter built. A different mix of per-call parts, or a runtime whose cache lives for less time, changes the reused share. A layout whose reuse does not repay the write charge costs more than no cache, and on this day, at Anthropic's one-hour rate, the recommended layout does exactly that: {{out:day-of-traffic:Anthropic, one-hour cache, stable-first input cost (no cache is one)}}.

Working rule: Put every part that stays the same before every part that changes, and measure the reused share on your own day of traffic before you commit to a cost. With the book's runtime, count the reuse from tokens and check the count against the runtime's log, as [counters-agree](../examples/counters-agree.py) does for the 0.6B.

### What goes wrong in production {#layout-production-failures}

The first failure is a per-call value near the top. A timestamp, a traveller ID or a request number at the start of the prompt ends the reuse there, and nothing after it is matched. No error appears. The bill rises, and only the reused share shows why.

The second is a tool list that changes order or loses a tool. The change starts at its place in the list, and every call after it pays for the rest of the prompt again. Keep the list in one fixed order, and treat any change to it as a change to the cache.

The third is a dashboard that reads the usage field and reports no saving. In the pinned runtime, `prompt_tokens` counts every prompt token, reused or not, so the field cannot show reuse. The saving is in the runtime's log, and the counters check above reads it there.

The fourth is a write charge on a prompt that is not reused. On Anthropic's rates, a layout whose reuse does not repay the write charge costs more than no cache. A cache is worth its write charge only where the reused share pays for it.

The fifth is a gap longer than the cache's lifetime. A call after a long gap reuses nothing, however similar its prompt is to the call before. The runtime's count does not model this, and the vendor lines do. A live count should record the gaps as well as the shares.

### Decisions {#layout-decisions}

- The layout is `stable-first`: the parts that stay the same within a kind of request come first, and the per-request parts and the question come after. Chapter 10's spec uses it.
- The 4B runs with an empty shots part, as chapter 4 recommends. Any shots kept for another model go in the same stable block, before the passages.
- A timestamp, a traveller ID or any other per-call value goes in the question, never at the top of the prompt.
- The tool list keeps one fixed order for each request, and a change to it is counted as a change to the cache.
- Reuse is counted in tokens on the book's runtime and checked against its log. A vendor line applies that vendor's minimum and lifetime. Shares and costs are reported with the date of their multipliers.
- The lifetime chosen matters as much as the layout. At the one-hour rate, the recommended layout costs more than no cache on this day.
- The 0.6B's cache is turned on only after a count of changed answers at the pins. The book makes no 4B cache claim.

A cache rewards a prompt that says the same things first, in the same order, on every call. The layout changes how much of a prompt the cache can skip. It does not change the question, and a reused part is no more correct than the same part evaluated again.
