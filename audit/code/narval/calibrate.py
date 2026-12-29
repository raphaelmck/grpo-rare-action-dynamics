"""Short Narval throughput and initialization check. No confirmatory seeds."""
import argparse
import itertools
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TRAIN = 256
EVAL = 128
GROUP = 8
SEED = 63071
LETTERS = "ABC"


def make_prompts():
    rng = random.Random(SEED)
    pairs = rng.sample(list(itertools.combinations(range(10, 90), 2)), TRAIN + EVAL)
    rows = []
    for a, b in pairs:
        answers = [a + b, a + b + rng.choice([-1, 1]), a + b + rng.choice([-20, 20])]
        positions = rng.sample(range(3), 3)
        choices = " ".join(f"{LETTERS[i]}) {answers[role]}" for i, role in enumerate(positions))
        prompt = f"Choose the correct sum. Answer A, B or C.\n{a} + {b} = ?\n{choices}\nAnswer:"
        rows.append(dict(prompt=prompt, role_to_letter=[positions.index(i) for i in range(3)]))
    return rows


@torch.no_grad()
def screen(model, tokenizer, choices, out):
    """Look for naturally suitable prompts using only the frozen reference."""
    rng = random.Random(SEED + 3)
    pairs = list(itertools.combinations(range(10, 90), 2))
    rng.shuffle(pairs)
    permutations = list(itertools.permutations(range(3)))
    head = model.get_output_embeddings().weight[choices].float()
    with (out / "screen.jsonl").open("w") as output:
        for task in ("sum", "far", "maximum"):
            for start in range(0, len(pairs), 96):
                rows = []
                texts = []
                for j, (a, b) in enumerate(pairs[start:start+96], start):
                    order = permutations[j % 6]
                    if task == "maximum":
                        question = "Which number is largest?"
                        answers = [b, b - 1, a - 1]
                    else:
                        question = f"What is {a} + {b}?"
                        shift = 20 if task == "sum" else 500
                        answers = [a + b, a + b + rng.choice([-1, 1]), a + b + shift]
                    options = "\n".join(f"{LETTERS[k]}. {answers[r]}" for k, r in enumerate(order))
                    prompt = f"{question}\n{options}\nReply with just the correct letter (A, B or C)."
                    text = tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False)
                    texts.append(text)
                    rows.append(dict(task=task, prompt=text, role_to_letter=[order.index(k) for k in range(3)]))
                inputs = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")
                batch_ids = inputs.input_ids.cuda()
                mask = inputs.attention_mask.cuda()
                hidden = model.model(input_ids=batch_ids, attention_mask=mask, use_cache=False).last_hidden_state
                last = hidden[torch.arange(len(texts), device="cuda"), mask.sum(1)-1]
                positions = torch.tensor([r["role_to_letter"] for r in rows], device="cuda")
                scores = (last.float() @ head.T).gather(1, positions)
                for row, logits in zip(rows, scores.tolist()):
                    output.write(json.dumps(dict(row, logits=logits), allow_nan=False) + "\n")
            output.flush()
            print(task, len(pairs))


def select_prompts(path, temperature):
    """Balance letter assignments, then stratify the split by reference fit."""
    groups = {order: [] for order in itertools.permutations(range(3))}
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if row["task"] != "maximum":
                continue
            scores = [math.exp(z / temperature) for z in row["logits"]]
            p, q = [x / sum(scores) for x in scores[1:]]
            if p > .5 or q > .01:
                continue
            distance = math.hypot(math.log(p / .10), math.log(q / .001))
            groups[tuple(row["role_to_letter"])].append((distance, row))
    train, evaluation = [], []
    for offset, group in enumerate(groups.values()):
        assert len(group) >= 64
        for i, (_, row) in enumerate(sorted(group, key=lambda x: x[0])[:64]):
            (evaluation if (i + offset) % 3 == 0 else train).append(row)
    assert len(train) == TRAIN and len(evaluation) == EVAL
    assert len({row["prompt"] for row in train + evaluation}) == TRAIN + EVAL
    return train + evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--copy-screen", action="store_true")
    parser.add_argument("--selection", type=Path)
    jobs = parser.add_mutually_exclusive_group()
    jobs.add_argument("--pilot-index", type=int, choices=range(24))
    jobs.add_argument("--sweep-index", type=int, choices=range(24))
    jobs.add_argument("--replication-index", type=int, choices=range(60))
    jobs.add_argument("--mechanism-index", type=int, choices=range(80))
    jobs.add_argument("--action-index", type=int, choices=range(20))
    jobs.add_argument("--onpolicy-index", type=int, choices=range(60))
    jobs.add_argument("--transfer-index", type=int, choices=range(60))
    jobs.add_argument("--anchor-index", type=int, choices=range(80))
    jobs.add_argument("--copy-anchor-index", type=int, choices=range(80))
    jobs.add_argument("--measure-index", type=int, choices=range(80))
    parser.add_argument("--technical", action="store_true")
    args = parser.parse_args()
    measuring = args.measure_index is not None
    assert not args.technical or measuring
    copying = args.transfer_index is not None or args.copy_anchor_index is not None or (
        measuring and args.measure_index % 4 >= 2)
    assert args.steps > 10
    training = any(i is not None for i in (args.pilot_index, args.sweep_index,
                                         args.replication_index, args.mechanism_index, args.action_index,
                                         args.onpolicy_index, args.transfer_index, args.anchor_index,
                                         args.copy_anchor_index, args.measure_index))
    if training:
        import pilot
        assert args.selection and not args.screen and args.steps == (
            (200 if args.technical else 600) if measuring else 2400)
        if measuring:
            import measurement, copy_task
            config = measurement.config(args.measure_index, args.technical)
            assert "2g.10gb" in torch.cuda.get_device_name() and args.lr == 1.e-5
        elif args.anchor_index is not None:
            import anchor
            config = anchor.condition(args.anchor_index)
            assert "2g.10gb" in torch.cuda.get_device_name()
        elif copying:
            import copy_task
            if args.copy_anchor_index is not None:
                import copy_anchor
                config = copy_anchor.condition(args.copy_anchor_index)
            else:
                config = copy_task.condition(args.transfer_index)
            assert "2g.10gb" in torch.cuda.get_device_name()
        elif args.onpolicy_index is not None:
            config = pilot.onpolicy_condition(args.onpolicy_index)
            assert "2g.10gb" in torch.cuda.get_device_name()
        elif args.action_index is not None:
            import mechanism
            config = mechanism.condition(4 * args.action_index)
        elif args.mechanism_index is not None:
            import mechanism
            config = mechanism.condition(args.mechanism_index)
        elif args.replication_index is not None:
            config = pilot.replication_condition(args.replication_index)
        elif args.sweep_index is not None:
            config = pilot.sweep_condition(args.sweep_index)
        else:
            config = pilot.condition(args.pilot_index)
        torch.manual_seed(config["seed"])
    else:
        torch.manual_seed(SEED)
    print("torch", torch.__version__, "GPU", torch.cuda.get_device_name())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "right"
    temperature = 2.5 if args.selection else 1.
    if copying:
        temperature = config["temperature"]
        rows = copy_task.select(args.selection, temperature)
    else:
        rows = select_prompts(args.selection, temperature) if args.selection else make_prompts()
    encoded = tokenizer([r["prompt"] for r in rows], add_special_tokens=False,
                        padding=True, return_tensors="pt")
    ids = encoded.input_ids.cuda()
    mask = encoded.attention_mask.cuda()
    ends = mask.sum(1) - 1
    assert tokenizer.padding_side == "right"
    letter_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
    assert all(len(tokens) == 1 for tokens in letter_ids)
    choices = torch.tensor(letter_ids, device="cuda").flatten()
    order = torch.tensor([r["role_to_letter"] for r in rows], device="cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    ).cuda()
    if args.copy_screen:
        import copy_task
        copy_task.screen(model.eval(), tokenizer, choices, args.out)
        return
    if args.screen:
        screen(model.eval(), tokenizer, choices, args.out)
        return
    lora = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.)
    policy = get_peft_model(model, lora)
    policy.print_trainable_parameters()
    policy.eval()  # Disable stochastic layers. Gradients stay enabled for LoRA.
    params = [p for p in policy.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params)
    optimizer = torch.optim.AdamW(params, lr=args.lr, eps=1e-8, weight_decay=0.)
    base = policy.get_base_model()
    head = base.get_output_embeddings()
    assert not head.weight.requires_grad and head.bias is None
    weights = head.weight[choices].detach().float()

    adjustment = None

    def logits(index):
        hidden = base.model(input_ids=ids[index], attention_mask=mask[index],
                            use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(index), device="cuda"), ends[index]]
        scores = (last.float() @ weights.T).gather(1, order[index]) / temperature
        return scores if adjustment is None else scores + adjustment[index]

    train = torch.arange(TRAIN, device="cuda")
    evaluation = torch.arange(TRAIN, TRAIN + EVAL, device="cuda")
    with torch.no_grad():
        # Match the forward batch size to avoid BF16 differences at initialization.
        train_initial = torch.cat([logits(i) for i in train.split(1)])
        eval_initial = logits(evaluation)
        raw = torch.cat([train_initial, eval_initial])
        natural = raw.softmax(1)
        if training and "odds_multiplier" in config:
            adjustment = pilot.sweep_adjustment(raw, config["odds_multiplier"])
            raw = raw + adjustment
            shifted = raw.softmax(1)
            torch.testing.assert_close(shifted[:, 1], natural[:, 1], atol=2e-6, rtol=0)
            assert abs(shifted[train, 2].mean().item() - config["target"]) < 1e-5
            for row, probabilities in zip(rows, shifted.tolist()):
                row["initial_probabilities"] = probabilities
            print("Adjusted train/eval means", shifted[train].mean(0).tolist(),
                  shifted[evaluation].mean(0).tolist())
        for row, probabilities in zip(rows, natural.tolist()):
            row["raw_probabilities"] = probabilities
            if copying:
                assert adjustment is None
                row["initial_probabilities"] = probabilities
        (args.out / "prompts.json").write_text(json.dumps(rows, indent=2))
        print("Unadjusted train/eval means", natural[train].mean(0).tolist(),
              natural[evaluation].mean(0).tolist())

    # The original speed test uses a synthetic reference. Selected prompts
    # use the frozen model itself, at the same temperature as sampling.
    if args.selection:
        reference_logits = raw
    else:
        reference_logits = torch.tensor([.899, .100, .001], device="cuda").log().expand_as(raw)
    offsets = reference_logits - raw
    reference = reference_logits.log_softmax(1)
    if training:
        if measuring:
            measurement.run(args, config, policy, optimizer, logits, train, evaluation, raw,
                            order, ids, mask, adjustment)
            return
        if args.action_index is not None:
            import action
            action.run(args, config, policy, optimizer, logits, train, evaluation, raw)
            return
        if copying:
            targets, evaluate_extra = copy_task.panel_fn(args.selection, rows, tokenizer, base, weights)
            extra = dict(targets=targets, start=evaluate_extra())
        pilot.run(args, config, policy, optimizer, logits, train, evaluation, raw)
        if copying:
            extra["end"] = evaluate_extra()
            tmp = args.out / "generalization.tmp"
            tmp.write_text(json.dumps(extra, allow_nan=False))
            tmp.replace(args.out / "generalization.json")
        return
    rewards = torch.tensor([0., -1.7, .3], device="cuda")
    rng = random.Random(SEED + 1)
    generator = torch.Generator(device="cuda").manual_seed(SEED + 2)
    history = []
    for step in range(1, args.steps + 1):
        if step == 11:
            torch.cuda.synchronize()
            start = time.perf_counter()
        i = rng.randrange(TRAIN)
        index = train[i:i+1]
        delta = logits(index)[0] + offsets[i]
        logp = delta.log_softmax(0)
        log_ref = reference[i]
        ref = log_ref.exp()
        if step == 1:
            torch.testing.assert_close(logp.exp(), ref, atol=1e-6, rtol=0)
        draws = torch.multinomial(logp.detach().exp(), GROUP, replacement=True, generator=generator)
        scores = rewards[draws]
        advantages = (scores - scores.mean()) / (scores.std(correction=1) + 1e-4)
        selected = logp[draws]
        diff = log_ref[draws] - selected
        loss = (-advantages * selected + .1 * (diff.expm1() - diff)).mean()
        if step <= 10:
            grad = torch.autograd.grad(loss, delta, retain_graph=True)[0]
            w = advantages + .1 * diff.detach().expm1()
            direct = torch.zeros_like(ref).scatter_add_(0, draws, w) / GROUP
            expected = logp.detach().exp() * w.mean() - direct
            torch.testing.assert_close(grad, expected, atol=1e-6, rtol=1e-5)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            eval_logp = (logits(evaluation) + offsets[evaluation]).log_softmax(1)
            probs = eval_logp.exp()
            kl = (probs * (eval_logp - reference[evaluation])).sum(1).mean()
            history.append(dict(step=step, prompt=i, draws=draws.tolist(),
                                train_probs=logp.detach().exp().tolist(),
                                eval_probs=probs.mean(0).tolist(), kl=kl.item()))
        if step % 25 == 0:
            print(history[-1])
    torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / (args.steps - 10)
    assert any(r["kl"] > 1e-7 for r in history), "No measurable adapter effect"
    (args.out / "history.json").write_text(json.dumps(history, allow_nan=False))
    save_start = time.perf_counter()
    checkpoint = dict(adapter={k: v.detach() for k, v in policy.named_parameters() if v.requires_grad},
                      optimizer=optimizer.state_dict(), rng=rng.getstate(),
                      sampling=generator.get_state(), raw=raw, step=args.steps)
    torch.save(checkpoint, args.out / "checkpoint.pt")
    summary = dict(steps=args.steps, lr=args.lr, seconds_per_update=seconds,
                   temperature=temperature, synthetic_offsets=args.selection is None,
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                   checkpoint_seconds=time.perf_counter() - save_start,
                   train_raw=natural[train].mean(0).tolist(),
                   eval_raw=natural[evaluation].mean(0).tolist(),
                   final=history[-1], seed=SEED)
    print(summary)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
