"""Shared H100 setup. Model files must already exist locally."""
import hashlib
import os
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from task import BATCH, REWARDS


class Engine:
    def __init__(self, rows, seed):
        assert __debug__ and torch.cuda.device_count() == 1
        assert "H100" in torch.cuda.get_device_name()
        torch.manual_seed(seed)
        path = os.environ["SORT_MODEL"]
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tok.padding_side = "right"
        fmt = tok.apply_chat_template([dict(role="user", content="PLACEHOLDER")],
                                      tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
        assert fmt.count("PLACEHOLDER") == 1
        prompts = [fmt.replace("PLACEHOLDER", r["content"]) for r in rows]
        for i in [0, -1]:
            assert prompts[i] == tok.apply_chat_template([dict(role="user", content=rows[i]["content"])],
                             tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        self.lengths = enc.attention_mask.sum(1).numpy()
        self.ends = enc.attention_mask.sum(1).cuda() - 1
        self.token_hash = hashlib.sha256(enc.input_ids.numpy().astype("<i8").tobytes()).hexdigest()
        self.ids = enc.input_ids.cuda()
        self.mask = enc.attention_mask.cuda()
        self.roles = torch.tensor([r["roles"] for r in rows], device="cuda")
        labels = [tok.encode(c, add_special_tokens=False) for c in "ABC"]
        assert all(len(t) == 1 for t in labels)
        self.letters = [a[0] for a in labels]
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").cuda()
        self.net = get_peft_model(model, LoraConfig(r=8, lora_alpha=16,
                     target_modules=["q_proj", "v_proj"], lora_dropout=0.)).eval()
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        assert sum(p.numel() for p in self.params) == 1605632
        assert all(p.dtype == torch.float32 for p in self.params)
        self.base = self.net.get_base_model()
        head = self.base.get_output_embeddings()
        assert not head.weight.requires_grad and head.bias is None
        self.weights = head.weight[self.letters].detach().float()
        self.rewards = self.weights.new_tensor(REWARDS)

    def optimizer(self):
        return torch.optim.AdamW(self.params, lr=1e-5, eps=1e-8, weight_decay=0.)

    def raw(self, ids):
        hidden = self.base.model(input_ids=self.ids[ids], attention_mask=self.mask[ids],
                                 use_cache=False).last_hidden_state
        return (hidden[torch.arange(len(ids), device="cuda"), self.ends[ids]].float() @ self.weights.T).gather(1, self.roles[ids])

    @torch.no_grad()
    def read(self, indices, batch=BATCH):
        ids = torch.as_tensor(indices, dtype=torch.long, device="cuda")
        return torch.cat([self.raw(b) for b in ids.split(batch)])
