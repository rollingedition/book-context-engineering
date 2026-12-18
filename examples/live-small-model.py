"""The live 0.6B answers four dev policy questions with no tools offered and the one-line instructions. Each reply is
printed beside its gold answer, then the count correct and the near ties: replies whose first answer token led the
runner-up by less than 0.2 logits. A tiny model's answers, not chapter 3's recorded 0.6B: expect about one right."""
from lib import SEED, context, score                        # lib first: threads and seeds are fixed before torch loads
import torch
from transformers import AutoModelForCausalLM

from lib.tokens import MODELS, Tokens, hf_file

NEAR_TIE = 0.2      # logits; provisional, set in the plan (6.3)
SHORT = 32          # new tokens at most: the pilot's limit for a short answer
torch.set_num_threads(2)                            # the live 0.6B runs at two threads, as the probe measured
torch.manual_seed(SEED)

tok = Tokens("0.6b")  # the 0.6B's own chat template, with thinking off
pool = context.eligible(context.load_items("policy", split="dev"))


def no_tools(item: dict) -> list[dict]:
    return context.build(item, tools=[], instructions=context.INSTRUCTIONS_NO_TOOLS).messages


# The four smallest prompts whose kept clauses include the gold clause: a context without it gives the model nothing
# to answer from. Sorted by prompt tokens, then item ID so ties come out the same on every run.
answerable = [item for item in pool if context.gold_present(item, context.build(item, tools=[]))]
sized = sorted(((tok.count_chat(no_tools(item)), item["item_id"], item) for item in answerable),
               key=lambda t: (t[0], t[1]))
chosen = sized[:4]
# Four, not six: six answerable prompts took over 90 s on this machine (2 threads), the gate for a live example.
print("largest of the four, prompt tokens:", f"{chosen[-1][0]:,}")

# Snapshot directory of the pinned 0.6B, read offline; the weights were fetched when the runtime was built.
revision = MODELS["0.6b"]["template_revision"]
weights = hf_file("Qwen/Qwen3-0.6B", revision, "model.safetensors").parent
model = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.float32, local_files_only=True)
model.eval()

correct, near_ties = 0, 0
for count, item_id, item in chosen:
    ids = tok.encode_chat(no_tools(item))
    with torch.no_grad():
        # Greedy decoding: the same reply each run. Scores are kept so the margin of the first answer token can be read.
        out = model.generate(torch.tensor([ids]), max_new_tokens=SHORT, do_sample=False,
                             output_scores=True, return_dict_in_generate=True)
    reply = tok.tokenizer.decode(out.sequences[0][len(ids):].tolist(), skip_special_tokens=True)
    top_two = torch.topk(out.scores[0][0], 2).values
    margin = float(top_two[0] - top_two[1])
    near = margin < NEAR_TIE
    near_ties += near
    right = score.score_item(item, reply)["correct"]
    correct += right
    print(f"{item_id}, reply {reply.strip()!r}, gold {item['answer']!r}, "
          f"{'right' if right else 'wrong'}, prompt tokens {count:,}, {'near tie' if near else 'clear'}")

print("live 0.6B, no tools, correct out of 4:", correct)
print("near ties, first answer token under 0.2 logits apart, out of 4:", near_ties)
