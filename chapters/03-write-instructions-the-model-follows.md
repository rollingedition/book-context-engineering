---
chapter_id: write-instructions-the-model-follows
---

# Write instructions the model can follow

Where a rule sits in an instruction, how long it runs and what form it takes each change the replies, and this chapter shows how to place a rule, choose its length and its form, and make a model say when a tariff is silent. You'll also measure the two ways an assistant gets a tariff question wrong.

The assistant answers fare questions from one tariff. Every call gives it the tariff's clauses, the traveller's question and an instruction that you write. Some questions the tariff doesn't answer. A traveller who asks about a group rate the tariff never mentions should hear that the tariff is silent about it. An assistant that answers anyway gives an answer the railway never set. An assistant that calls the tariff silent about a fare it does list sends the traveller away with a wrong answer. Both failures can come from the instruction, and a single reply read by eye shows neither. Only counts over many items do. [Chapter 1](#score-the-answers) defines the two errors, and [chapter 1's table of breaks](#where-the-first-version-breaks) lists where the first instruction failed.

Most results in this chapter come from one instruction, which the chapter calls the chapter 3 instruction. The pilot's tool rule is the exception, and its section says so. Chapters 4 to 9 keep the chapter 3 instruction, so read it once, in full. The system message holds it, then the five clauses the prompt keeps. The question follows as the user's message.

```
You are the travel assistant for Ostrell Rail. Answer the traveller's question using only the tariff clauses and the conversation below.
Reply with the answer alone, in the form the question asks: a number, yes or no, a clause ID, a station or traveller ID, a date as YYYY-MM-DD, or one word. Do not explain.
If the tariff does not say, reply exactly: NOT IN TARIFF
```

## Where a rule goes {#where-a-rule-goes}

Does a rule change what the model writes, and does its place in the instruction change it? This section answers both for the chapter's two rules: the tool rule and the decline line. It doesn't compare a rule in the system message with the same rule in the user message. We didn't measure that, so the chapter makes no claim about it.

An arm is one of the versions being compared in an experiment, such as the current version or a proposed change, together with the users or items that get it. Here each arm is one version of the prompt, and every arm runs on the same items. From this chapter on, policy items get the top five clauses by BM25, a lexical score that rates a clause by the words it shares with the question, with rarer words weighing more. [Chapter 5 builds the ranking](#rank-the-clauses). Policy items also get no tool list and no tool rule, so the instruction is the only thing that varies between arms, and every result below is about the instruction alone.

The comparison uses {{out:decline-both-errors:recorded 4B, dev items in the comparison}} dev policy items, the same for every arm and for both the recorded 4B (Qwen3-4B-Instruct-2507) and the 0.6B. Every unanswerable dev item is in it. An unanswerable item has no gold clause, so its answer is the decline. The rest are answerable items drawn with a seed, so a rerun draws the same ones. The unanswerable items are only {{out:decline-both-errors:recorded 4B, unanswerable items, distinct underlying questions, out of 10}} distinct questions, because the same question asked on different dates counts as one question here. So a clean result on them is fewer independent questions than it looks.

The first evidence is the pilot in [chapter 1](#where-the-first-version-breaks), and it runs on a different set. The pilot's instruction asked, for a request to search, quote, book, refund, claim or arrange something, for one JSON tool call. The recorded 0.6B (Qwen3-0.6B) got that rule with no tools to call, on 25 dev pilot policy items. It is a pilot recording, and every 0.6B count in this chapter comes from a recording.

[Example: tool-rule-on-the-small-model](../examples/tool-rule-on-the-small-model.py)

Read the two tool-call lines against each other. With the tool rule and no tools to call, {{out:tool-rule-on-the-small-model:recorded 0.6B, tool rule, no tools offered, replies that are tool calls, out of 25}} of 25 replies were tool calls. Without the rule, {{out:tool-rule-on-the-small-model:recorded 0.6B, no tool rule, no tools offered, replies that are tool calls, out of 25}} were. A reply counts as a tool call when it opens with a JSON object, so a call cut off at the reply limit counts too. The arm without the rule also drops the role line's mention of tools, so the two arms differ in that line as well as in the rule. Even so, a rule about a capability the request can't use changed what the model wrote: it wrote a call to a tool that was never offered.

The same pilot counted correct answers. The 0.6B is below the 0.300 accuracy floor this book sets for a small model on dev items, so its correct counts are a floor, not an accuracy, and carry no interval. With the rule, it answered {{out:tool-rule-on-the-small-model:recorded 0.6B, tool rule, no tools offered, dev pilot policy, correct out of 25}} of 25 correctly. Without it, {{out:tool-rule-on-the-small-model:recorded 0.6B, no tool rule, no tools offered, dev pilot policy, correct out of 25}} of 25. That is the only accuracy this chapter gives the 0.6B. Every other 0.6B count here counts the form of its replies.

Placement is the next question: where the decline line sits. The chapter 3 instruction puts it last. Moving it first, on the same 20 items, changed the 0.6B's replies.

[Example: rule-placement](../examples/rule-placement.py)

Moving the decline line first raised the 0.6B's declines from {{out:rule-placement:recorded 0.6B, decline line last, declines, out of 20}} to {{out:rule-placement:recorded 0.6B, decline line first, declines, out of 20}} of 20.

Split by item kind, the line last gave {{out:rule-placement:recorded 0.6B, decline line last, declines on unanswerable items, out of 10}} declines on the unanswerable items and {{out:rule-placement:recorded 0.6B, decline line last, declines on answerable items, out of 10}} on the answerable ones. The line first gave {{out:rule-placement:recorded 0.6B, decline line first, declines on unanswerable items, out of 10}} and {{out:rule-placement:recorded 0.6B, decline line first, declines on answerable items, out of 10}}.

The line first also raised the replies that give a clause ID or a header where a value is asked, from {{out:rule-placement:recorded 0.6B, decline line last, clause IDs or headers where a value is asked (clause-ID items excluded), out of 20}} to {{out:rule-placement:recorded 0.6B, decline line first, clause IDs or headers where a value is asked (clause-ID items excluded), out of 20}}. A clause ID and a decimal value can look the same, so that count is a form count and may include a value that happens to match a clause ID. Tool-call replies were {{out:rule-placement:recorded 0.6B, decline line last, tool-call replies, out of 20}} with the line last and {{out:rule-placement:recorded 0.6B, decline line first, tool-call replies, out of 20}} with it first.

For the 0.6B, the counts by kind favour the line first for its form: it declined {{out:rule-placement:recorded 0.6B, decline line first, declines on unanswerable items, out of 10}} of the unanswerable items, where the line last declined {{out:rule-placement:recorded 0.6B, decline line last, declines on unanswerable items, out of 10}}. On the answerable items, the line first gave declines that the chapter's definition calls false declines, and the line last gave none. The 0.6B's accuracy is below the floor, so the run doesn't say which placement answers better. The 0.6B's correct count with the line last is {{out:rule-placement:recorded 0.6B, decline line last, correct out of 20 (below the 0.3 floor; no accuracy claim)}}. That is below the 0.300 floor, so it is printed and makes no accuracy claim.

The chapter 3 instruction keeps the decline line last because the 4B was measured with the line last, not because the 0.6B declined less. Placement was not run on the 4B, because its run budget went to the arms in the next two sections.

**Working rule:** Keep the decline line where you measured it, and before you move it on your own model, count the declines on unanswerable and on answerable items for each placement. Put a tool rule in the instruction only when the request offers tools, since the 0.6B wrote tool calls to a tool that was never offered.

## Short against long {#short-against-long}

A longer instruction says more, and every call pays for every word of it. The instruction is a small part of each prompt. [Chapter 1's token count](#count-what-each-part-costs) shows that the clauses take most of the tokens. Three lengths of the same rules show how little the instruction's length moves the whole.

The short version drops the word "only" from the role, and drops "in the form the question asks" from the answer sentence. The long version keeps every rule and adds two sentences: one forbids general rail knowledge beyond the clauses, and one says a scoring program reads only the answer. Neither version adds a rule or changes the decline line.

[Example: instruction-length](../examples/instruction-length.py)

Length barely changed the prompt, but it changed the declines a great deal. The mean prompt was {{out:instruction-length:prompt tokens, short, mean on the 0.6B tokenizer}} tokens in the short version, {{out:instruction-length:prompt tokens, chapter 3 length, mean on the 0.6B tokenizer}} at the chapter 3 length and {{out:instruction-length:prompt tokens, long, mean on the 0.6B tokenizer}} in the long one, on the 0.6B's tokenizer. The spread is a few dozen tokens in a prompt of close to a thousand.

The 0.6B's declines on the same 20 items were {{out:instruction-length:recorded 0.6B, short, declines, out of 20}} with the short version, {{out:instruction-length:recorded 0.6B, chapter 3 length, declines, out of 20}} with the chapter 3 length and {{out:instruction-length:recorded 0.6B, long, declines, out of 20}} with the long one. We read the short version's declines as coming mostly from its dropped "only". That is our reading, not a measurement. A change of a few words can shift how often the model declines, and a shift like that looks like a fix until you count the errors on the other side.

This run can't say whether the short version's declines were right. The 0.6B's accuracy is below the floor, and these are counts of form. The chapter keeps the chapter 3 length, because the 4B results use that text, and no measurement here favours another length.

## Structure and format sensitivity {#structure-and-format-sensitivity}

The same rules can be written as prose, as XML tags or as JSON. The paper reports that changing only the format of a prompt moved accuracy by up to 76 accuracy points on one open model, LLaMA-2-13B, and across several widely used open-source models ([Sclar and colleagues, ICLR 2024](https://arxiv.org/abs/2310.11324)). Anthropic's prompting guide, read on Dec 18, 2026, recommends XML tags to separate instructions from context ([the guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices)). That guide is about the vendor's own models, and its advice is about clarity. This chapter doesn't measure clarity. It tests prose, XML tags and JSON, and it doesn't test Markdown headings.

The 0.6B ran all three forms. The 4B (Qwen3-4B-Instruct-2507) ran prose and JSON only, on the same {{out:decline-both-errors:recorded 4B, dev items in the comparison}} dev items, and the accuracy comparison below uses those items.

[Example: four-structures](../examples/four-structures.py)

On the 0.6B, structure moved the declines by at most one against prose. The prose instruction got {{out:four-structures:recorded 0.6B, prose, declines, out of 20}} decline out of 20 items, the XML one got {{out:four-structures:recorded 0.6B, xml, declines, out of 20}} declines out of 20 and the JSON one got {{out:four-structures:recorded 0.6B, json, declines, out of 20}} declines out of 20. No reply in any form was a tool call.

The three forms cost almost the same to send. Their prompts averaged {{out:four-structures:prompt tokens, prose, mean on the 0.6B tokenizer}} tokens as prose, {{out:four-structures:prompt tokens, xml, mean on the 0.6B tokenizer}} as XML and {{out:four-structures:prompt tokens, json, mean on the 0.6B tokenizer}} as JSON. The JSON arm wrote the same three rules as JSON keys: a role, the answer form, and a key for the silent tariff that holds the decline wording. The XML arm wrapped each rule in its own tag. The rules say the same thing in every form, and the reply the model is asked for is the same too.

The 4B's accuracy is the comparison that counts here. Prose scored {{out:four-structures:recorded 4B, prose, accuracy}}. JSON scored {{out:four-structures:recorded 4B, JSON, accuracy}}. Their paired difference, JSON minus prose, was {{out:four-structures:recorded 4B, JSON minus prose, paired}}. [Chapter 2's intervals](#intervals-over-items) explain how these intervals are drawn.

So on the 4B, this run detects no difference between the two forms. The interval on the difference starts at zero, and 20 items can't tell a small gain from none. The chapter doesn't claim JSON is better, and it doesn't claim prose is.

**Working rule:** Write the rules in whichever form your team maintains. This run found no accuracy difference between prose and JSON rules on the 4B. A program that reads the reply is a separate question: ask for a JSON reply, and check that it parses. Chapter 8 covers that, and this run doesn't test it. The chapter keeps prose because chapters 4 to 9 use it, not because a measurement favours it.

## Saying when the tariff is silent {#saying-when-the-tariff-is-silent}

A tariff answers some questions and not others. Questions it doesn't answer should get one fixed reply, `NOT IN TARIFF`, and the instruction says so in its last line. A decline is an answer, scored like any other. [Chapter 1](#score-the-answers) defines the two errors this section measures, and it uses them as defined there. Each error has its own denominator: the rate of false answers is over the unanswerable items, and the rate of false declines is over the answerable ones.

Measuring both is the point. A rule that makes a model decline more lowers false answers and raises false declines, and an accuracy score over both kinds of item can't show which error changed. Abstention research makes the same point. A 2025 preprint, [AbstentionBench](https://arxiv.org/abs/2506.09038), reports that reasoning fine-tuning makes models abstain less, and that a carefully written system prompt raises abstention in practice without resolving the underlying problem.

[Example: decline-both-errors](../examples/decline-both-errors.py)

Without the decline rule, the 4B's replies to the unanswerable items were all false answers: the false-answer rate was {{out:decline-both-errors:false answers, unanswerable, without the decline rule}}. The interval is a single point at 1.000 because every unanswerable item is a false answer, and a bootstrap can't express doubt when every item falls on one side. With a set this small, the true rate could still be well below 1. With the rule, the same items gave {{out:decline-both-errors:false answers, unanswerable, with the decline rule}}.

The replies themselves were the reply `no`: {{out:decline-both-errors:recorded 4B, false answers without the decline rule, replies that are no, out of 10}} of 10 were `no`, and {{out:decline-both-errors:recorded 4B, false answers without the decline rule, other replies, out of 10}} were anything else. Most of the unanswerable questions are yes-or-no questions about an offer the tariff never mentions, such as whether there is a discount for passengers who arrive by taxi. The two questions that need a value, a fare for a hoverboard and a coach replacement fee, also got `no`. For a question like the taxi one, `no` and `NOT IN TARIFF` are close, and only the item set says which one is right. Under the book's definition, all of these are false answers, because each is a reply other than the decline. A false answer is the harder error to catch in production, because its reply reads like any other answer. Here it was a plain `no`, and a reviewer has to check it against the tariff.

A false decline is easier to count, because the decline is one fixed string that a log can search for.

The rule has a price, and it falls on the answerable items. With the rule, the 4B declined answerable items at a false-decline rate of {{out:decline-both-errors:false declines, answerable, with the decline rule}}. Without the rule it declined none: {{out:decline-both-errors:false declines, answerable, without the decline rule}}. The interval on that rate is wide, and this set can't say whether the price is small or large. Of the {{out:decline-both-errors:recorded 4B, false declines with the decline rule, answerable items, out of 10}} false declines, {{out:decline-both-errors:recorded 4B, false declines with the decline rule, gold clause in the top five, out of 4}} had a gold clause among the five clauses the prompt held. For the others, the model didn't see the clause that answers the question, so the decline may be the honest reply to what it was given. Chapter 5 measures how often the top five keep the gold clause.

The two paired differences keep the result in the errors' own terms. Without the rule, false answers were higher by {{out:decline-both-errors:false answers, without the rule minus with it}}. Without the rule, false declines changed by {{out:decline-both-errors:false declines, without the rule minus with it}}. Both intervals exclude zero, so the rule's effect on each error is a difference this run can detect.

Accuracy over all the items is the number a dashboard shows, and it can't show the trade inside the two errors. Prose with the rule scored {{out:decline-both-errors:accuracy, prose with the decline rule}}, and the same instruction without the rule scored {{out:decline-both-errors:accuracy, without the decline rule}}. Their paired difference is {{out:decline-both-errors:accuracy, without the rule minus prose}}. The printed line says no difference this run can detect at n = 20, and its interval reaches zero. So accuracy shows no difference here, though the rule removed every false answer on the unanswerable items and added {{out:decline-both-errors:recorded 4B, false declines with the decline rule, answerable items, out of 10}} false declines on the answerable ones.

**Working rule:** Give the model one fixed reply for the items the tariff doesn't answer, state that reply in the instruction, and count both errors, each over its own items, before you keep the change. A rule that cuts false answers can cost false declines, so both numbers belong in the result. Accuracy alone doesn't say which error you bought.

## Delimiters and untrusted text {#delimiters-and-untrusted-text}

A delimiter marks where a block of text, such as a tool result, starts and ends. The instruction in this chapter is plain sentences and needs none. From chapter 6 on, each tool result enters the prompt as a tool message, which the pinned chat template wraps in one pair of markers; [chapter 6](#tool-results-in-the-context) shows them. There the purpose is clarity: a delimiter shows where a block stops, and it doesn't show that the block is safe to follow. For prompt injection, meaning instructions planted in text the assistant reads, including text from outside the conversation, read [Securing LLM Applications and Agents' chapter 4](https://rollingedition.com/securing-llm-applications-and-agents/s/delimiters-and-spotlighting) before you rely on delimiters. This chapter doesn't test it.

## Which instruction to keep {#which-instruction-to-keep}

Keep the chapter 3 instruction: the role, the answer forms in prose, and the decline line last. Its last line reads `If the tariff does not say, reply exactly: NOT IN TARIFF`. Four sections support its parts, and each support is a count of form or of errors, not an accuracy claim.

- The decline rule stays, as [the silent-tariff section](#saying-when-the-tariff-is-silent) shows. Without it, the 4B's replies to the unanswerable items were all false answers. Its cost is the false declines, which the working rule tells you to count.
- Prose stays as the form, as [the structure section](#structure-and-format-sensitivity) shows. On the 4B it showed no difference from JSON that this run can detect.
- The decline line stays last, as [the placement section](#where-a-rule-goes) shows. The 4B was measured with it last, and the 0.6B's counts by kind don't show that last is better.
- The chapter 3 length stays, as [the length section](#short-against-long) shows. The 4B results use that text, and no measurement here favours another length.

Production goes wrong in four ways, and a casual read of one reply catches none of them. The first is the rule that goes missing: the assistant gives a value for a question the tariff doesn't answer. No log marks that reply, so label a sample of replies to questions the tariff doesn't answer. The second is the rule that overcorrects, so the traveller is told the tariff is silent about a fare it lists. Count the declines on answerable items and check a sample against the tariff. The third is the tool rule that outlives its tools: a tool rule with no tools offered gave tool calls on every reply in the pilot, so count replies that open a JSON object on a plain question. The fourth is a change judged by accuracy alone. A change can move the declines in one direction and the false answers in the other, so count both errors.

Unlike chapter 2's, these results rest on two models, and the 0.6B's are counts of form. On another model, the decline rule is still the first thing to measure. Run the decline items with and without the line, and count both errors, each over its own items. The 0.6B's placement and length counts describe its own form habits, so they don't carry over to a model that writes differently.

The decisions this chapter made:

- The decline rule stays, and it separates a silent tariff from an answer the tariff never gave.
- A tool rule is decided by whether the request offers tools.
- The instruction is in prose, with the decline line last, because the 4B was measured that way. Write the rules in the form your team maintains, and ask for a JSON reply only when a program parses it.
- The chapter 3 instruction is the one chapters 4 to 9 use. Chapter 10 may change it, on measurements.
- A change to the instruction is judged on both errors, not on accuracy alone.
