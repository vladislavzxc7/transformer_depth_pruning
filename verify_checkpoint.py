"""Cross-check one real article with the standard Transformers forward and a separate mask algorithm."""
import csv
import json
from tokenizers import Tokenizer
from contextlib import ExitStack
import numpy as np
import torch
from safetensors import safe_open
from transformers import Qwen2Config,Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
from experiment import CACHE,OUT,DEV,DT,MODULES,prepare,select_articles,write_table


def histogram_mask(tensor):
    raw=tensor.contiguous().view(torch.uint16).numpy().reshape(-1)
    counts=np.zeros(32768,dtype=np.int64)
    for chunk in np.array_split(raw,64):
        counts+=np.bincount(chunk & 32767,minlength=32768)
    cumulative=counts.cumsum()
    k=len(raw)//2
    threshold=int(cumulative.searchsorted(k))
    ties=k-int(cumulative[threshold]-counts[threshold])
    copy=raw.copy()
    for chunk in np.array_split(copy,64):
        mag=chunk & 32767
        chunk[mag<threshold]=0
        idx=np.flatnonzero(mag==threshold)[:ties]
        chunk[idx]=0
        ties-=len(idx)
    assert ties==0
    return torch.from_numpy(copy.view(np.int16)).view(torch.bfloat16).reshape_as(tensor)


@torch.inference_mode()
def verify():
    keys=prepare()
    cfg=Qwen2Config.from_json_file(str(CACHE/"config.json"))
    cfg._attn_implementation="eager"
    count=json.loads((OUT/"run.json").read_text())["articles_per_split"]
    _,title,seq=select_articles("validation",count)[0]
    ids=torch.tensor([seq],device=DEV)
    with (OUT/"articles.csv").open() as f:
        target={r["variant"]:float(r["loss"]) for r in csv.DictReader(f)
                if r["article"]==title and r["split"]=="validation" and float(r["rate"]) in (0.,.5)}
    checks, example = [], []
    tok=Tokenizer.from_file(str(CACHE/"tokenizer.json"))
    position=15  # fixed prefix length in the first selected validation article
    with ExitStack() as stack:
        files={f:stack.enter_context(safe_open(str(CACHE/f),framework="pt",device="cpu"))
               for f in set(keys.values())}
        for variant in ("Baseline","Early","Late"):
            with torch.device("meta"):
                model=Qwen2ForCausalLM(cfg)
            model.model.rotary_emb=Qwen2RotaryEmbedding(cfg,device=DEV)
            def attach(module,prefix,pruned=False):
                names=[key for key in keys if key.startswith(prefix+".")]
                def load(mod,args):
                    params={}
                    for key in names:
                        local=key[len(prefix)+1:]
                        val=files[keys[key]].get_tensor(key)
                        if pruned and local in [s+".weight" for s in MODULES]:
                            val=histogram_mask(val)
                        params[local]=val.to(DEV,DT)
                    mod.load_state_dict(params,assign=True)
                def release(mod,args,output):
                    mod.to_empty(device="meta")
                module.register_forward_pre_hook(load)
                module.register_forward_hook(release)
            attach(model.model.embed_tokens,"model.embed_tokens")
            for i,layer in enumerate(model.model.layers):
                active=(variant=="Early" and i<14) or (variant=="Late" and i>=14)
                attach(layer,f"model.layers.{i}",active)
            attach(model.model.norm,"model.norm")
            attach(model.lm_head,"lm_head")
            official=model.eval()(ids,labels=ids,use_cache=False)
            actual=official.loss.item()
            probs=official.logits[0,position-1].float().softmax(-1)
            gold=int(ids[0,position])
            best=int(probs.argmax())
            checks.append(dict(variant=variant,article=title,official_loss=actual,
                               streamed_loss=target[variant],absolute_error=abs(actual-target[variant])))
            example.append(dict(variant=variant,article=title,prefix_tokens=position,
                                prefix=tok.decode(seq[:position]),target=tok.decode([gold]),
                                target_probability=probs[gold].item(),top_token=tok.decode([best]),
                                top_probability=probs[best].item()))
            print(variant,title,actual,target[variant],flush=True)
            # Single-article vs batched BF16 kernels may round differently on other devices.
            assert abs(actual-target[variant])<.06
            del model,official
    directory=OUT/"checks"
    directory.mkdir(exist_ok=True)
    write_table(directory/"official_forward.csv",checks)
    write_table(directory/"token_example.csv",example)
if __name__=="__main__":
    verify()
