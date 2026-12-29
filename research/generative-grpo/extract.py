"""Read-only, offline Qwen3 inference. Pack a prefix tree using an ancestor mask."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from tasks import strings, prompt, panel


def verify(model):
    manifest = Path(__file__).with_name("model.sha256")
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == "62fd3e59e0b4b3571ebc6cfe2a81aea2630d27992a17d359f24ae8040fe50889"
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        with (model / Path(name).name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise RuntimeError(name)


def pack(tokenizer, task, x, alphabet):
    tokens = tokenizer.apply_chat_template(
        [{"role":"user","content":prompt(task, x)}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=False)
    tokens = list(tokens)
    ids = {c: tokenizer.encode(c, add_special_tokens=False) for c in alphabet}
    assert all(len(v) == 1 for v in ids.values())
    start = len(tokens)
    nodes = {"":start-1}
    pos = list(range(start))
    for k in range(1,len(x)):
        for s in strings(alphabet,k):
            nodes[s] = len(tokens)
            tokens.append(ids[s[-1]][0])
            pos.append(start+k-1)
    n = len(tokens)
    mask = torch.zeros((n,n),dtype=torch.bool)
    mask[:start,:start] = torch.ones(start,start,dtype=torch.bool).tril()
    mask[start:,:start] = True
    for s,i in nodes.items():
        for j in range(1,len(s)+1):
            mask[i,nodes[s[:j]]] = True
    return tokens, pos, mask, nodes, [v[0] for v in ids.values()]


@torch.inference_mode()
def run(a):
    t = time.monotonic()
    torch.set_num_threads(a.threads)
    verify(a.model)
    device = a.device
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True,
        dtype=dtype, attn_implementation="eager").eval().to(device)
    print("loaded", time.monotonic()-t, flush=True)
    xs = panel(a.count, a.length, a.seed)
    for task in a.tasks:
        filename = a.out / (task + ".npz")
        if filename.exists():
            raise FileExistsError(filename)
        hs, zs, alphas, checks = [], [], [], []
        for i,x in enumerate(xs):
            alphabet = "0123456789" if a.full else "".join(sorted(x))
            tokens,pos,mask,nodes,digits = pack(tokenizer,task,x,alphabet)
            bias = torch.zeros_like(mask,dtype=dtype).masked_fill_(~mask,torch.finfo(dtype).min)
            hid = net.model(input_ids=torch.tensor([tokens],device=device),
                 position_ids=torch.tensor([pos],device=device),
                 attention_mask=bias[None,None].to(device),use_cache=False).last_hidden_state[0]
            w = net.lm_head.weight[digits].float()
            z = hid.float() @ w.T
            if i == 0:
                for s in [x[:-1], alphabet[-1]*(a.length-1)]:
                    path = [nodes[s[:j]] for j in range(len(s)+1)]
                    plain = tokens[:nodes[""]] + [tokens[k] for k in path]
                    direct = net.model(input_ids=torch.tensor([plain],device=device),
                                 use_cache=False).last_hidden_state[0,-len(path):].float() @ w.T
                    err = float((direct-z[path]).abs().max())
                    print("serial logit check",s,err,flush=True)
                    assert err < (0.005 if device=="cpu" else 1.0)
                    checks.append(err)
            hs.append(hid[nodes[""]:].float().cpu().numpy())
            zs.append(z[nodes[""]:].cpu().numpy())
            alphas.append(alphabet)
            print(task,i,x,len(tokens),round(time.monotonic()-t,2),flush=True)
        meta = dict(vars(a), torch=torch.__version__, transformers=transformers.__version__,
                    checks=checks, dtype=str(dtype))
        with filename.open("xb") as f:
            np.savez(f,task=task,xs=xs,alphabets=alphas,h=hs,z=zs,
                     meta=json.dumps(meta,default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--model",type=Path,default=Path("../../../local-inputs/measure1-preserved/Qwen3-1.7B"))
    p.add_argument("--tasks",nargs="+",default=["sort","reverse","copy"])
    p.add_argument("--length",type=int,default=3)
    p.add_argument("--count",type=int,default=16)
    p.add_argument("--seed",type=int,default=639011)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--full",action="store_true")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = p.parse_args()
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    run(args)
