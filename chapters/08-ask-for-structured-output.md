---
chapter_id: ask-for-structured-output
---

# Ask for structured output and count what it costs

A program can use only an answer it can parse, so you can ask a model for its answer in a form a program can read, count how often each form comes back unreadable, and count what the form costs in tokens. You'll compare four output formats on the same items, keep validity apart from accuracy, see what a reasoning field does to the form of a reply, and count how many unreadable replies one retry repairs.

The travel assistant's answer doesn't stay in the chat window. The railway's code reads it. A scorer takes the value and compares it with the gold answer, and a program that stores a fare takes one field out of the reply. [Chapter 1](#where-the-first-version-breaks) showed how that goes wrong. The small model in chapter 1 sometimes opened a reply with a clause's header, its ID, version and date, where only the value belonged. The scorer marked those replies wrong.

So this chapter fixes the answer's form, and measures each form's validity and its cost. Validity, for structured output from a language model, is how often its replies can be parsed and have the format that was asked for, such as JSON with the right fields. It says nothing about whether the content is right. The cost is the schema the model reads on every call and the tokens each reply takes. Accuracy is a separate question, because a reply can parse and still be wrong, and the chapter keeps it apart from both.

## Four output formats {#four-output-formats}

The four forms differ in what the prompt requires and in what the decoder allows. In free text, the reply is one line that holds the answer. In JSON with the schema in the prompt, the reply is one object whose only key is `answer`, and the schema is printed in the prompt so the model can follow it. The grammar form requires the same object and also constrains decoding: llama.cpp takes a GBNF string and lets the model pick only tokens that keep the reply inside the object's shape. [Chapter 6](#masking-or-removing-a-tool) introduces grammars; here one constrains a whole reply. The XML-style form wraps the answer in `<answer>` and `</answer>`. It is the form that DSPy's implicit default adapter writes, at version {{version:dspy}}, the [adapter](#adapters-and-library-updates) used when none is configured; the adapter's source, at the pinned version, shows it. Chapter 10 introduces DSPy.

Every form runs on the same 20 answerable dev policy items, the same in every arm. Every arm states the same answer form: the answer alone, in the form the question calls for, a number, yes or no, a clause ID, a station or traveller ID, a date as YYYY-MM-DD, or one word. Each item gets the same question and the same five clauses, the five that BM25 ranks highest, with no tools offered. Because every arm uses the same answer form, a difference in validity or accuracy belongs to the wrapper, not to what the answer was asked to be. The items are shared too, so the arms are paired. The free-text arm's instruction has three extra words, "Do not explain.", and the JSON and XML arms' instructions say "and nothing else" in their place. Apart from that, only the wrapper changes. The recorded 0.6B (Qwen3-0.6B) ran all four forms. The recorded 4B (Qwen3-4B-Instruct-2507) ran the free, JSON and grammar forms.

Validity here is a count of form. A free-text reply is valid when it is one non-empty line. A JSON or grammar reply is valid when it parses as an object with the right key and a string answer, and an XML-style reply is valid when it holds exactly one `answer` element. A reply that stops at the token limit is counted as cut off in any form, and the example counts those apart. A cut-off JSON, grammar or XML reply is invalid. A cut-off free-text reply is still valid when it is one line, so the example counts it as stopped at the limit but valid. Running all four forms on the 0.6B, and the three on the 4B, over the same items, gives an invalid count and a cut-off count for each arm.

[Example: four-formats-validity](../examples/four-formats-validity.py)

The 0.6B is the arm to read first, because the forms differ there. Its unconstrained JSON arm had the most invalid replies: {{out:four-formats-validity:0.6B, json}}. Its grammar arm: {{out:four-formats-validity:0.6B, grammar}}. Free text: {{out:four-formats-validity:0.6B, free}}. The XML-style arm: {{out:four-formats-validity:0.6B, xml}}.

The failure looks like this. The example prints the first invalid JSON reply from the 0.6B as it was recorded, below its other lines: {{out:four-formats-validity:0.6B, json, first invalid reply}}. It parses as JSON, but beside `answer` the model wrote a key for each answer form the instruction lists, and one of them twice, so the check rejects it.

The paired comparison runs the two JSON arms on the same 20 items. The unconstrained JSON arm's invalid rate is {{out:four-formats-validity:0.6B, json, invalid rate}}, and the grammar arm's is {{out:four-formats-validity:0.6B, grammar, invalid rate}}. The paired difference, JSON minus grammar, is {{out:four-formats-validity:0.6B, invalid rate, JSON minus grammar}}. Its interval excludes zero, so in this run the unconstrained JSON arm had more invalid replies than the grammar arm on the same items.

A grammar reply that finishes parses by construction, so the grammar arm's zero is what the grammar guarantees, and it tells you little more. The count worth testing is the unconstrained JSON arm's, and the paired difference above tests it on the same items. Its unreadable replies are the ones a program would have had to handle, and the constraint removes exactly that case. On the 4B, no reply in any arm was invalid. Its counts were {{out:four-formats-validity:4B, free}}, {{out:four-formats-validity:4B, json}} and {{out:four-formats-validity:4B, grammar}}.

These are form results. The book sets a floor for accuracy on a small model, and the 0.6B is below it, so this chapter makes no accuracy claim for the 0.6B. Its form counts stand whatever its accuracy. [Chapter 3](#where-a-rule-goes) gives the floor and the reason for it.

## What the schema costs {#what-the-schema-costs}

A structured form costs in two places. The schema's text sits in every prompt, and every reply is charged for the tokens it takes. The next example counts both: the prompt on the 4B's tokenizer, with the chat template around it, and each arm's replies on that model's own tokenizer.

Start with the prompt. The schema text is one short line of JSON. On the 4B's tokenizer it counts {{out:schema-tokens:schema text, tokens, 4B tokenizer}} tokens. With the chat template around each prompt, the free-text prompt averages {{out:schema-tokens:prompt tokens, free text, mean, 4B tokenizer with chat template}} tokens, and the JSON prompt averages {{out:schema-tokens:prompt tokens, JSON with the schema, mean, 4B tokenizer with chat template}}. The JSON form adds {{out:schema-tokens:prompt tokens, JSON minus free text, mean, 4B tokenizer}} prompt tokens per call on average. That is the schema and its instruction, less the free-text line they replace.

Replies cost more or less depending on the form, and a budget has to reserve room for the reply as well as for the prompt.

On the 0.6B, a JSON reply averaged {{out:schema-tokens:output tokens, 0.6b, json, mean}} output tokens. Free text averaged {{out:schema-tokens:output tokens, 0.6b, free, mean}}, the grammar arm {{out:schema-tokens:output tokens, 0.6b, grammar, mean}} and the XML-style arm {{out:schema-tokens:output tokens, 0.6b, xml, mean}}.

On the 4B, free text averaged {{out:schema-tokens:output tokens, 4b, free, mean}} output tokens, JSON {{out:schema-tokens:output tokens, 4b, json, mean}} and grammar {{out:schema-tokens:output tokens, 4b, grammar, mean}}.

[Example: schema-tokens](../examples/schema-tokens.py)

The counts measure what each arm wrote, spacing included, and they don't separate spacing from content. So a gap between arms shows what each reply cost, not what a form requires. The 0.6B's unconstrained JSON arm also wrote extra keys in some replies, as the invalid reply above shows, and the grammar arm can't write them. Read the 4B's line first, where the JSON and grammar replies cost the same, before you read the 0.6B's gap as a property of the form.

For a budget, the two costs land in different places. The schema is part of the prompt, so it counts against the prompt's share of the window, as a row of its own in the token bill. The reply counts against the reserve that [chapter 2](#a-budget-belongs-to-a-model) keeps for the answer. Measure the reply's tokens on the model you will run, because the same form cost the 0.6B more than it cost the 4B.

## Validity against accuracy {#form-against-accuracy}

A reply that parses can still hold a wrong value, and a right value can sit in a reply that a program can't read. The two need separate measures. Validity measures whether the reply parses. Accuracy measures whether its value matches the gold answer.

The literature puts the question in a sharper form. A 2024 study, [Tam and colleagues](https://aclanthology.org/2024.emnlp-industry.91), reported a significant decline in reasoning under format restrictions, and found the decline larger under stricter formats. A rebuttal from dottxt, a company that sells structured generation, [argued](https://blog.dottxt.ai/say-what-you-mean.html) that structured generation does better once the prompts are matched, on a Last Letter task with Llama-3-8B-Instruct, scored by strict regex parsing where the paper used a model as its parser. The two differ in prompt and parser, and the rebuttal isn't peer-reviewed. This chapter tests a narrower question: on the 4B, does the wrapper change the accuracy of the same 20 items?

We expect this run to detect no difference at n = 20. Twenty items can't show a difference of a few items, so that is the result to expect, and it isn't a failure of the run. Accuracy here is the normalised match on the parsed value, and an invalid reply counts as wrong.

[Example: validity-against-accuracy](../examples/validity-against-accuracy.py)

Free text scored {{out:validity-against-accuracy:accuracy, free}}. JSON scored {{out:validity-against-accuracy:accuracy, json}}, and the grammar arm {{out:validity-against-accuracy:accuracy, grammar}}.

The paired differences, each against free text on the same items, read {{out:validity-against-accuracy:accuracy, json minus free text}} and {{out:validity-against-accuracy:accuracy, grammar minus free text}}.

So on the 4B, accuracy by format showed no difference this run can detect at n = 20. This run can't show that a wrapper raised the 4B's accuracy, and it can't show that one lowered it. The chapter doesn't claim that JSON or the grammar is more accurate than free text, and it doesn't claim the reverse. A form that parses every time leaves a wrong value as wrong as it was.

Chapter 3 ran a different comparison, and its result says nothing about this one. There, the instruction was written in prose or in JSON, and the 4B's accuracy showed no difference this run can detect. That compared the rules in the prompt, not the reply the model writes. [Chapter 3's structure section](#structure-and-format-sensitivity) says so. A JSON rule in the prompt tells you nothing about whether a JSON reply parses, and this section tests the reply.

Whatever counts as right is set by the scorer, so the scorer gets a check of its own. The next example scores the recorded 4B's replies to the dev policy items that chapter 1 scored, with two scorers. Exact match compares the parsed value with the gold answer character for character. Normalised match accepts a value that differs only in form, such as the case of a yes or no, or `2.0` for `2`. IDs and dates must still match exactly.

[Example: scorer-exact-against-parsed](../examples/scorer-exact-against-parsed.py)

Exact match scored {{out:scorer-exact-against-parsed:exact match}}. Normalised match scored {{out:scorer-exact-against-parsed:normalised match}}. The gap is a right value that exact match marks wrong, and the count is {{out:scorer-exact-against-parsed:recorded 4B, right values exact match marks wrong}}. The item is one of the dev items. Its gold answer is 'no' and its reply is capitalised 'NO', which only the normalised scorer reads as right. Compare the parsed value after the same normalising the gold answer gets (case and spacing), so that a reply's layout can't turn a right value into a wrong one.

Replies that open with a clause header are wrong on both scorers: {{out:scorer-exact-against-parsed:recorded 4B, replies that open with a clause header, wrong on both scorers}}. On clause-ID items, the two 4B replies hold the gold value inside the header: {{out:scorer-exact-against-parsed:recorded 4B, policy-0016}}, and {{out:scorer-exact-against-parsed:recorded 4B, policy-0063}}. A header is not the answer, so both are wrong. That is chapter 1's problem again. The 0.6B's reply to policy-0001 is the clause header 1.12 with no answer after it, so neither scorer marks it right.

## Reasoning before the answer {#reasoning-before-the-answer}

A reasoning field lets the model work from the clauses before it writes the answer, and the field's place in the object matters. Both reasoning arms are unconstrained JSON with the schema in the prompt, and no grammar constrains them. So the key order comes from the prompt, which lists the keys in order. Under the recommended grammar the answer must be a string, so this type failure can't occur; a grammar with a reasoning field was not run. Whether reasoning first raises accuracy is not measured in this chapter. This section measures what it does to the form of the 0.6B's replies, and what each reply costs in output tokens.

The 0.6B gets the same 20 items in two orders, once with the reasoning field first and once with the answer field first. The run counts each arm's invalid replies, the reason each one fails, and the mean output tokens. The reason comes from the same check the retry uses, so it names what the reply got wrong.

[Example: reason-then-answer](../examples/reason-then-answer.py)

Answer first broke the 0.6B's form. Its replies were invalid on {{out:reason-then-answer:answer-first, invalid replies}}. With the reasoning first, they were invalid on {{out:reason-then-answer:reason-first, invalid replies}}. The paired difference in invalid rate, answer first minus reason first, is {{out:reason-then-answer:invalid rate, answer-first minus reason-first, 0.6B}}.

The reason for every invalid reply is that the answer key didn't hold a string, and the output names it for each arm. The output also counts the invalid replies whose answer holds a number, int or float: For the reasoning-first arm that count is {{out:reason-then-answer:reason-first, invalid replies whose answer is a number (int or float)}}, and for the answer-first arm it is {{out:reason-then-answer:answer-first, invalid replies whose answer is a number (int or float)}}. A number where the schema requires a string is a wrong type, not a wrong value.

The reasoning costs output. The reasoning-first replies averaged {{out:reason-then-answer:reason-first, output tokens, mean}} output tokens, and the answer-first replies {{out:reason-then-answer:answer-first, output tokens, mean}}. The 0.6B's plain JSON replies, on the same items, averaged {{out:schema-tokens:output tokens, 0.6b, json, mean}}, so the reasoning adds roughly the difference between those figures. Both arms write their reasoning, so these figures are what each reply cost.

**Working rule:** When a small model has to reason and you ask for unconstrained JSON, put the reasoning field first, and check the form of every reply before you read its answer. Don't write the answer field first on a model this small. On the 0.6B it failed on every item here.

## Retry, and what it adds {#retry-and-what-it-adds}

A failed reply can sometimes be repaired by asking once more. A retry sends the bad reply back with its reason, so the model sees what it wrote wrong, and asks again. Each retry costs a second call whose prompt is longer than the first, because it holds the first prompt, the bad reply and the reason. Pricing comes first, before any retry runs, and then the run counts how many replies a retry made valid.

[Example: retry-counts](../examples/retry-counts.py)

The 0.6B's JSON replies were invalid on {{out:retry-counts:invalid JSON replies, 0.6B}}. Each invalid reply's reason is printed as a count: {{out:retry-counts:invalid JSON replies, 0.6B, because the object must have exactly the keys answer}}. Pricing one retry for each invalid reply gave {{out:retry-counts:retry calls to price}} calls, with {{out:retry-counts:retry prompt tokens, total}} prompt tokens in all. The output also gives the largest single retry prompt.

Then the retries ran, and they made {{out:retry-counts:invalid replies a retry made valid}} valid.

Those are counts of form. A repaired reply can still hold a wrong value, and this run didn't score the values the retries returned. Every retried reply failed on extra keys, so this run says nothing about whether a retry repairs a wrong type: none was tried.

The retry also has a cost the count above doesn't show. A repaired reply used one more call, and a reply that the retry didn't repair still used that call. Budget the retries before you turn them on, and keep the first reply's failure in the log, so a retry never hides how often the first reply was invalid.

**Working rule:** Retry a reply once, and only for a form error that the retry can fix: one that `invalid_reason` names, such as a wrong key set or an answer that isn't a string. Count the retry calls in the budget, and if the retried reply is still invalid, record it as invalid. Don't retry it again. In this run one retry made every invalid reply valid, so a second retry had nothing left to repair; it was not measured.

## Which format to ask for {#which-format-to-ask-for}

We recommend a grammar-constrained JSON reply when a program reads the answer. The grammar arm had no invalid reply on either model in this run, and the unconstrained JSON arm had invalid replies on the 0.6B. On the 4B, accuracy by format showed no difference this run can detect at n = 20, so the choice rests on form, not on accuracy.

For a person who reads the answer, one line of free text is enough. It parsed on both models in this run, and on the 4B its accuracy showed no difference this run can detect from the JSON form's.

When the model has to reason and you ask for unconstrained JSON, put the reasoning field first, and check every reply's form before you use its answer. The XML-style form has a 0.6B count above and no 4B result, so the chapter makes no claim for it beyond that count. [Chapter 10](#adapters-and-library-updates) shows what DSPy's default adapter writes for this case, which is why the form is named here at all.

Before you choose a format for accuracy, measure accuracy on your own items.

### What goes wrong in production {#what-goes-wrong-with-a-format}

The first failure is a reply that parses and holds a wrong value. A constrained reply has the right shape, and the shape says nothing about the value. A schema check wouldn't catch a wrong fare that arrives in the right place.

The second is a reply cut off at the token limit. A cut-off JSON, grammar or XML reply doesn't parse. A free-text reply cut off mid-line can still parse, as the 0.6B's free reply did, so the cut-off count is kept apart from the invalid count above. A longer question or a longer answer can reach the limit, so count cut-offs in production as their own line.

The third is a value of the wrong type. The small model wrote a number where the schema requires a string, in both reasoning arms. The retry section retried only extra-key errors, and this run never retried a wrong-type reply, so it doesn't show whether a retry repairs one. A retry is a second call and a second place to go wrong.

The fourth is the header. A reply that opens with a clause header fails the scorer. Chapter 1 showed the scorer reading one wrong. Every arm here already states that the answer is the value alone, so when a header comes anyway it is a model failure, not a prompt gap, and no example here shows an instruction that removes it.

### Decisions {#format-decisions}

- A reply a program reads is a grammar-constrained JSON reply, with the schema in the prompt. On the 0.6B, the unconstrained JSON arm had invalid replies and the grammar arm had none.
- A reply a person reads is one line of free text.
- When the model reasons in unconstrained JSON, the reasoning field comes first, and every reply's form is checked before its answer is used.
- Validity and accuracy are counted apart. Accuracy is claimed for the 4B only. The 0.6B's results are form results.
- A retry is counted as a repair of form, not of accuracy.
- The XML-style form is compared on the 0.6B only. DSPy's implicit default adapter writes it, which its source shows at the pinned version, and [chapter 10](#adapters-and-library-updates) shows what it writes for this case.

A reply's form and the accuracy of its value are separate results. This chapter measured the form on both models and the accuracy on one, and only the accuracy says whether the answer is right.
