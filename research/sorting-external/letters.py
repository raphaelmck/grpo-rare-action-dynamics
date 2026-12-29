import os,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from extract import verify
from panels import choice
import diagnostics
from tree import softmax

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model=Path(os.environ['MODEL'])
    verify(model)
    net=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    ids=[tok.encode(v,add_special_tokens=False) for v in 'ABC']
    assert all(len(v)==1 for v in ids)
    w=net.lm_head.weight[[v[0] for v in ids]]
    for key in ['three','five']:
        if key=='three':
            rows=choice()
            temp=3
        else:
            pop,data,report=diagnostics.load('../../../local-inputs/1644705')
            s=report['selection']
            rows=[pop[i] for i in s['train']+s['test']]
            temp=2
        roles=np.array([v['roles'] for v in rows])
        states=[]
        for i in range(0,len(rows),4):
            texts=[tok.apply_chat_template([dict(role='user',content=r['content'])],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in rows[i:i+4]]
            inp=tok(texts,add_special_tokens=False,padding=True,return_tensors='pt')
            h=net.model(**inp,use_cache=False).last_hidden_state
            states.append(h[torch.arange(len(texts)),inp.attention_mask.sum(1)-1])
            if i%40==0:print(key,i,time.time())
        h=torch.cat(states)
        raw=(h@w.T).numpy()
        orig=np.take_along_axis(raw,roles,1)
        if key=='five':
            orig=np.concatenate([data['train'],data['test']])
            print('historical logits MAD',np.mean(abs(orig-np.take_along_axis(raw,roles,1))))
        print(key,softmax(orig.astype(float)/temp).mean(0))
        with open('private/'+key+'.npz','xb') as f:
            np.savez(f,h=h.numpy(),raw=raw,orig=orig,roles=roles,temp=temp)
if __name__=='__main__': main()
