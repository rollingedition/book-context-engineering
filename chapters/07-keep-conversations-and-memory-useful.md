---
chapter_id: keep-conversations-and-memory-useful
---

# Keep long conversations and memories useful

A fact a traveller changes mid-conversation has to reach the model at its current value, and you can measure whether a model still gives it. You can compare three history policies, on recall and on prompt size: the whole transcript, a running summary and a structured trip state. And you can decide how a memory store should handle a value that changes.

In this book, a history policy is a rule for how much of a conversation goes into each new prompt, such as all of it, a summary or a few facts. A language model sees only its prompt, so it can't use what the policy leaves out. [Chapter 1](#where-the-first-version-breaks) left nothing out. It sent the whole conversation with every prompt, and that choice has two costs. A conversation grows, so every prompt grows with it. And a fact the traveller changed has to be the one the model reads, among everything said after the change. The assistant must answer with the value the traveller holds now, and a long conversation puts that value among its own history.

This chapter uses one model, the recorded 4B (Qwen3-4B-Instruct-2507). Every prompt in it is at or under 4,096 tokens, the ceiling this book sets for the 4B.

## Facts that change later {#facts-that-change-later}

A conversation holds two kinds of statement. Some stay true until someone revises them, such as a railcard or a preference for a window seat. Others change within a single conversation, such as a travel date that the traveller moves to another day. Nothing in a transcript marks which statement is current. The model reads the changed statement and the one it replaced as text, and it has to work out which one the question means.

No rule settles that for the model. What the book uses is a rule for the code: the most recent statement of a fact is the one that counts. Enforcing that rule is a job for the code that writes the history or the [memory](#what-memory-keeps), and the model only sees what that code gives it. So the narrower question this chapter answers is: when the transcript or the store holds both values, how often does the model answer with the newer one, and how much does each way of keeping history change that answer?

The rest of the chapter takes the question in order of cost. The first test looks at a short conversation where the change comes early. The policy comparison moves the change later and sets three history policies against one another. The memory sections then put the same question to facts stored across sessions.

## Recall at two history lengths {#recall-against-history-length}

The first test checks whether the 4B loses an early change as the conversation grows, and it keeps every prompt under the 4,096-token ceiling. The probe builds five dev conversations at two lengths, 2,048 and 4,096 tokens of full prompt. The traveller changes a fact in the second turn, so every later turn sits between the change and the question.

[Example: history-probe](../examples/history-probe.py)

The 4B missed conversations at both lengths, and every miss was a stale answer, as the table shows.

| Length | Missed | Date items missed | Railcard items missed | Stale answers |
| --- | --- | --- | --- | --- |
| 2,048 tokens | {{out:history-probe:missed at 2,048}} | {{out:history-probe:missed at 2,048, date items}} | {{out:history-probe:missed at 2,048, railcard items}} | {{out:history-probe:stale answers at 2,048}} |
| 4,096 tokens | {{out:history-probe:missed at 4,096}} | {{out:history-probe:missed at 4,096, date items}} | {{out:history-probe:missed at 4,096, railcard items}} | {{out:history-probe:stale answers at 4,096}} |

The same item was missed at both lengths: {{out:history-probe:missed at 4,096, by item}}. The largest prompt was {{out:history-probe:prompt tokens at 4,096, largest}} tokens.

The first wording of the date question was ambiguous: the 4B read "now" as today's date and declined to give the travel date. The question was reworded once, before the measured run, and the chapter reports only that run.

Five conversations are a probe, not a measurement. The chapter reports the counts only, as n = 5, and it claims nothing about a rate.

The effect that the probe looked for has been measured elsewhere. Context rot is the drop in a language model's accuracy as its input gets longer, even when the task stays the same and the input fits the context window. A long prompt can get a worse answer than a short one with the same facts. Within the 4,096-token ceiling this book sets for the 4B, this case showed no context rot: no more items were missed at 4,096 than at 2,048. Longer histories were not tested on the 4B here. Chroma's *Context Rot* report, from Jul 2025, is a vendor study of 18 models that found performance varies with input length, even on simple tasks ([Chroma's Context Rot report](https://www.trychroma.com/research/context-rot)). That is what the report found. This book did not measure it.

## How the policies compare {#how-the-policies-compare}

[The probe](#recall-against-history-length) read a change that came early. This section moves the change late, after a summary has been written, and compares three history policies on the same conversations. In the probe, the new date appeared a mean of {{out:history-probe:new value after the change, string count, date items, mean at 4,096}} times after the change in its date conversations, and the new railcard appeared a mean of {{out:history-probe:new value after the change, string count, railcard items, mean at 4,096}} times after the change in its railcard conversations.

Each policy trades a cost against a loss. The full policy sends the whole transcript and the question. It keeps every value, the current one included, but the newest value has to stand out among older ones.

The running summary policy is a form of compaction. Compaction, in a language model application, is replacing the older part of a conversation with something shorter, such as a summary. It keeps the whole within the model's context window and makes each call cheaper. In this policy the prompt holds the summary and the question, with no transcript at all, and the 4B writes the summary once, at a checkpoint of 2,048 tokens. A summary is short, but lossy and dated: it holds what its writer kept when it was written, so a change after that moment is missing from it.

The trip state policy drops the transcript too, and keeps named fields instead of prose. In this book, the structured trip state is a short record of a trip's details, sent to the model with each question in place of the whole conversation. It is the shortest of the three, and it holds only the fields it names, so it holds a changed fact only when code has recorded that change.

The traveller changes the fact after the checkpoint, and one chat exchange follows the change, before the question. All three policies answer the same 20 late dev conversations, and each difference is paired with the full policy.

[Example: history-policies](../examples/history-policies.py)

Full history recalled the current value on {{out:history-policies:recall of the current value, full}}. The trip state recalled it on {{out:history-policies:recall of the current value, state}}, and the difference from full is {{out:history-policies:recall, state minus full}}, an interval that excludes zero.

The running summary recalled it on {{out:history-policies:recall of the current value, summary}}, and the difference from full is {{out:history-policies:recall, summary minus full}}.

The table shows how often each policy gave a stale answer and how many prompt tokens it sent.

| Policy | Stale answers | Prompt tokens, mean and largest |
| --- | --- | --- |
| Full history | {{out:history-policies:stale answers, full}} | {{out:history-policies:mean prompt tokens, full (95% interval 4,078 to 4,086; n = 20; dev, late conversations)}} |
| Running summary | {{out:history-policies:stale answers, summary}} | {{out:history-policies:mean prompt tokens, summary (95% interval 205 to 228; n = 20; dev, late conversations)}} |
| Structured trip state | {{out:history-policies:stale answers, state}} | {{out:history-policies:mean prompt tokens, state (95% interval 162 to 163; n = 20; dev, late conversations)}} |

Against the full policy, the prompt difference is {{out:history-policies:prompt tokens, summary minus full}} for the summary and {{out:history-policies:prompt tokens, state minus full}} for the trip state. Every full-history prompt stayed under the ceiling, and the largest is in the table.

By fact, full history recalled the current date on {{out:history-policies:recall of the current value, full, date items}} and the current railcard on {{out:history-policies:recall of the current value, full, railcard items}}. The trip state recalled the current date on {{out:history-policies:recall of the current value, state, date items}} and the current railcard on {{out:history-policies:recall of the current value, state, railcard items}}.

The full history's failure differs by fact, and this chapter did not test which difference produces it. For dates, search results quote the old date before the change, and the new date is said once, near the end. Before the question, the old date appears a mean of {{out:history-policies:string count, old value, date items, mean before the question}} times and the new date {{out:history-policies:string count, new value, date items, mean before the question}} times. The old date appears more often in {{out:history-policies:string count, old value more often than new, date items}} date conversations, which is a likely cause for the date misses.

The railcards do not fit that account. The old and new railcards appear a mean of {{out:history-policies:string count, old value, railcard items, mean before the question}} and {{out:history-policies:string count, new value, railcard items, mean before the question}} times, and the old appears more often in {{out:history-policies:string count, old value more often than new, railcard items}} railcard conversations. Yet every wrong answer under full history was the old value, so this run does not explain the railcard misses. These are string counts: they show how often each value's text appears, not whether a reply quoted it. There is no 2,048-token arm among the late conversations, so nothing here is a length result.

The trip state's perfect score is a ceiling, not a tracker's result. Its fields come from the generator's own record of each change, not from parsing the assistant's tool calls. So this arm measures the 4B reading a correct state. It is an upper bound on any tracker, and it says nothing about how to keep such a state correct.

## A summary written before the change {#summaries-lose-facts}

This section takes apart the running summary's result, which the [policy comparison](#how-the-policies-compare) reports. The 4B wrote one summary per conversation, at the 2,048-token checkpoint, from an instruction to give the current value of the date, the passengers, the stations, the ticket class and the railcard in at most 120 words. The checkpoint comes before the change, so the summary carries the old value by design. A running summary that the assistant rewrote as the conversation grew would be a different arm, and this chapter did not build it. The break in this arm is constructed, not found in use.

The design predicts stale answers, and the result matches it: the summary gave a stale answer on {{out:history-policies:stale answers, summary}} conversations. The summary holds no new value, so a right answer from it cannot be recall; it can only be a pick from the question's listed options or a guess. Against full history, the difference is {{out:history-policies:recall, summary minus full}}.

This section measures one planted change per conversation. It does not count what else a summary drops, so it makes no claim about a summary's losses in general. Refreshing the summary at each change would take another 4B call at every change, which this chapter did not build or measure.

## What memory keeps across sessions {#what-memory-keeps}

Memory, in an AI assistant, is information kept outside the model and carried from one conversation to the next, such as a user's stated preferences. The assistant saves it and adds the relevant parts to later prompts. For the travel assistant, it is the facts that a traveller stated in one session and that the assistant should read in the next. It is not the notes a harness keeps within one run. The store here holds three keys: the seat, the railcard and whether the traveller travels with a bicycle. In the second session, ten of the twenty dev travellers change the key their question names.

The store keeps one value for each key, the value written last, and the prompt holds one line per key. Each traveller's question names one key.

[Example: memory-across-sessions](../examples/memory-across-sessions.py)

Read by key, the 4B recalled the current value on {{out:memory-across-sessions:recall of the current value, read by key}}. On the ten keys changed in the second session it recalled the current value on {{out:memory-across-sessions:recall, on the keys changed in session 2}}, and it gave the old value on {{out:memory-across-sessions:old value given, on the keys changed in session 2}}. The old value is not in the prompt at all, because the store holds only the last value written. The example shows that the model answers from what the store holds.

This is one arm and a rate on ten changed keys. Nothing here compares it with a second memory design, so the chapter claims the rate and no difference. An all-correct sample gives a bootstrap interval of zero width; that does not mean the rate is certain.

A store that keeps one value per key is not the only design. Some stores keep every statement a traveller made, and then the question is which statement to read. Ranking every statement against the question with BM25, and no model, shows where the statement that states the current value lands.

[Example: retrieve-memories](../examples/retrieve-memories.py)

The statement that states the current value ranked first for {{out:retrieve-memories:recall at 1, the statement that states the current value}}, and within the top three for {{out:retrieve-memories:recall at 3, the statement that states the current value}}. The top statement is a stale one for {{out:retrieve-memories:top statement is a stale one}} travellers, all of them among the ten whose key changed. A top statement counts as stale when it is the highest-ranked statement and it holds the same key with the old value.

Two things put the stale statement first, and neither is a model's doing. Of the stale-first rankings, {{out:retrieve-memories:stale-first rankings that are exact score ties with the current statement}} are exact score ties: the stale and current statements score the same, and the example keeps the earlier statement first on a tie, so the old one comes first. A store that broke ties by recency would have put the current statement first on those. The stale statement scores higher on wording in {{out:retrieve-memories:stale-first rankings where the stale statement outscores the current one}} stale-first rankings, because the session-one statement shares its wording with a question that names both answer options. These counts are a property of these question templates, not a rate, and a different wording could change them.

The 4B's recall by key and BM25's recall at 1 are not a comparison of memories. The first reads a store by key with a model. The second ranks statements with no model. Neither number says which memory design is better.

**Working rule:** Store one value per key for any fact that can change, and keep older statements only as history that the assistant reads when the traveller requests it. A store that keeps every statement needs a rule for which statement wins, and a tie rule is part of it: on these templates the earliest-first rule put the stale statement on top, so ties should go to the more recent statement.

## Consent for stored personal data {#consent-for-stored-personal-data}

A memory store holds personal data, in the GDPR's sense. A traveller's seat, railcard and bicycle are the kind of statement the store keeps, and a store that keeps a fact can return it in a later session. So consent has to be checked where the fact is written, and again where it is read. Consent can also be withdrawn or limited after a fact is stored, so it has to be checked at use, not only at write. Data Governance as Code's [chapter 7](https://rollingedition.com/data-governance-as-code/s/consent-at-query-time) treats consent at query time for that reason.

This chapter's code does one thing about consent that can be checked. The one sensitive field in the case, a traveller's step-free access, never enters a memory store or a prompt, and a test checks that. The search results carry a flag for each journey, which describes the journey and not the traveller. The chapter measures nothing about consent itself and gives no legal advice: which consent a service must obtain depends on where it runs.

A statement saved from one conversation comes back as text in a later prompt, so a store can carry an instruction in the same way it carries a railcard. The store has to treat that text as data. The claim here is only that stored text can carry instructions, and no defence against that is measured, so none is claimed.

Vendor memory and compaction features exist, and this chapter measured none of them.

## Which history to keep {#which-history-to-keep}

The [policy comparison](#how-the-policies-compare) supports one policy for facts that change, for this case and this model only. For a fact the traveller can change, a structured trip state, which code updates at each change, gave the current value on {{out:history-policies:recall of the current value, state}}. The full transcript gave it on {{out:history-policies:recall of the current value, full}}. The running summary gave it on {{out:history-policies:recall of the current value, summary}}, because its summary predates the change.

**Working rule:** Keep each fact that can change in a field that code sets at each change, and send those fields with the question. Do not rely on a running summary for a fact that can change after the summary is written. Before you rely on a trip-state field, measure the tracker that fills it on your own conversations, because this chapter measured the model reading a correct state, not the keeping of one.

### What goes wrong in production {#what-goes-wrong-with-history}

The failure this chapter saw most is a full transcript that buries a change. A change said once, near the end, sits among older values that search results and earlier turns repeat, and the 4B gave a stale answer in {{out:history-policies:stale answers, full}} late conversations. To catch it, compare each answer with the last change in the transcript.

A summary written before a change carries the old value, and a summary that is never refreshed keeps it. To catch that, date-stamp each summary and compare its date with the most recent change. The summary policy here is built that way by design, so its result is a warning about the design, not a measure of how often a running summary fails in use.

A trip state fails when the code that updates it misses a change. The state then holds the old value, and the 4B answers from it. Log the state with each answer, and compare it with the changes in the transcript. This chapter's trip state was filled from the generator's own record of each change, so a missed change is a risk it did not measure.

A memory store that keeps every statement ranks old statements first when a question shares their wording, as it did on these templates. Watch for answers that match a superseded value. Writing one value per key removes the question, but a store that must keep history still needs the rule that picks the current statement.

Personal fields in a store outlive the conversation that wrote them. Check consent when a field is written, and again when it is read.

### Decisions about history {#history-decisions}

- For a fact that can change in a conversation, the history policy chosen is the structured trip state: a field that code overwrites at each change, sent with the question. The [policy comparison](#how-the-policies-compare) names it and gives its caveat. The running summary is not used for those facts.
- The full transcript stays as the baseline. It does not recommend itself for a late change.
- Memory stores one value per key. The chapter makes no accuracy claim for ranking every statement with no model.
- Consent is checked at write and at read for any personal field.
- No vendor memory or compaction feature is measured or recommended.

A fact that can change belongs in a field that code overwrites. A summary is only as current as the moment it was written.
