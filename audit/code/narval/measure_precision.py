"""Precision sentinels. No training. Replay the unscored t=200 state, fixed displacements."""
from pathlib import Path
import sys
import torch
import json
from transformers import AutoModelForCausalLM
from peft import LoraConfig,get_peft_model
from measurement import Fork,flat,read

path,model_path,output=sys.argv[1:]
root=Path(path)
src=torch.load(root/"base.pt",map_location="cuda",weights_only=True)
snap=torch.load(root/"pre-200.pt",map_location="cpu",weights_only=True)
cfg=src["config"]
assert cfg["technical"]
base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,
                                         attn_implementation="sdpa").cuda()
net=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,target_modules=["q_proj","v_proj"],lora_dropout=0.))
net.eval()
names=[n for n,p in net.named_parameters() if p.requires_grad]
assert names==src["names"]
params=[p for p in net.parameters() if p.requires_grad]
opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0.)
opt.load_state_dict(snap["optimizer"])
with torch.no_grad(): torch._foreach_copy_(params,[v.cuda() for v in snap["params"]])
sets=[v.cuda() for v in snap["sets"]]
ids,mask=src["ids"],src["mask"]
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
choices=[tok.encode(c,add_special_tokens=False)[0] for c in "ABC"]
weights=base.get_output_embeddings().weight[choices].detach().float()
def logits(idx):
    h=base.model(input_ids=ids[idx],attention_mask=mask[idx],use_cache=False).last_hidden_state
    z=(h[torch.arange(len(idx),device="cuda"),mask[idx].sum(1)-1].float()@weights.T).gather(1,src["roles"][idx])/cfg["temperature"]
    return z if src["adjustment"] is None else z+src["adjustment"][idx]

fork=Fork(params,opt,logits,sets,src["roles"],src["raw"][sets[0][0]],cfg,200,snap["draws"].cuda(),root)
for a,b in zip(fork.z,snap["logits"]): assert torch.equal(a.cpu(),b)
fork.prepare()
from measure_math import IND
a=fork.one("M",IND[7,0,1])
b=fork.one("minusM",IND[7,0,1],"minusM")
fork.restore(True)
out={"task":cfg["task"],"bf16_full":(a["post"]-b["post"]).tolist()}
start=fork.bases
ls=fork.shadow.L
def pair():
    res=[]
    with torch.no_grad():
        for d in [a["delta"],b["delta"],torch.zeros_like(start)]:
            for p,v in zip(params,(start+d).float().split([p.numel() for p in params])):
                p.copy_(v.view_as(p))
            res.append(torch.cat([read(logits(i)) for i in sets[2].split(4)]))
    return torch.stack(res)
z=pair()
out["bf16_chunk"]=(z[0]-z[1]).mean(0).tolist()
out["bf16_max_gap_by_batch"]=(z[2]-read(fork.z[2])).abs().amax(0).tolist()
out["bf16_grad"]=(ls[6:]@(a["delta"]-b["delta"])).tolist()
torch.cuda.empty_cache()
net.float()
torch.cuda.empty_cache()
alt=fork.panel_grad(sets[2],4)
local=fork.panel_grad(sets[0])
out["fp32_grad"]=(alt@(a["delta"]-b["delta"])).tolist()
out["fp32_local_rel"]=((local-ls[:3]).norm(dim=1)/local.norm(dim=1)).tolist()
out["fp32_panel_rel"]=((alt-ls[6:]).norm(dim=1)/alt.norm(dim=1)).tolist()
x=pair()
out["fp32_chunk"]=(x[0]-x[1]).mean(0).tolist()
out["peak"]=torch.cuda.max_memory_allocated()
Path(output).write_text(json.dumps(out,indent=2,allow_nan=False))
print(out)
