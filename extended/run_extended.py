from contextlib import ExitStack
from pathlib import Path
import csv
import json
import math
import os
import tempfile
import time
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2DecoderLayer, Qwen2RMSNorm, Qwen2RotaryEmbedding,
)

MODEL = "Qwen/Qwen2.5-7B"
REV = "d149729398750b98c0af14eb82c78cfe92750796"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
CACHE = Path(os.environ.get("PRUNING_CACHE", ".qwen_cache"))
OUT = Path(os.environ.get("PRUNING_OUT", "results_extended"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = (torch.float32 if DEV.type == "cuda" and not torch.cuda.is_bf16_supported()
      else torch.bfloat16)
torch.set_num_threads(min(int(os.environ.get("PRUNING_THREADS", "8")), os.cpu_count() or 1))
MODULES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
SEED = 2026
LENGTH = 128
REQUESTED_COUNT = 64
RATES = tuple(i / 100 for i in range(10, 71, 10))

def download(name, url):
    dest = CACHE / name
    if dest.exists():
        return
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
        tmp = Path(f.name)
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def prepare():
    CACHE.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        download(name, base+name)
    index = json.loads((CACHE/"model.safetensors.index.json").read_text())
    for shard in sorted(set(index["weight_map"].values())):
        download(shard, base+shard)
    for split in ("validation", "test"):
        download(split+".parquet", f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
                 f"{DATA_REV}/wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
    return index["weight_map"]


def eligible_articles(split):
    tok = Tokenizer.from_file(str(CACHE/"tokenizer.json"))
    docs = []
    for line in pq.read_table(CACHE/(split+".parquet")).column("text").to_pylist():
        s = line.strip()
        if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
            docs.append((s[2:-2], []))
        elif docs and s and not s.startswith("="):
            docs[-1][1].append(s)
    eligible = []
    for title, lines in docs:
        ids = tok.encode(" ".join(lines), add_special_tokens=False).ids
        if len(ids) >= LENGTH:
            eligible.append((split,title,ids[:LENGTH]))
    return eligible


def select_articles(split, count, eligible=None):
    if eligible is None:
        eligible = eligible_articles(split)
    if not 1 <= count <= len(eligible):
        raise ValueError(f"{split}: requested {count}, available {len(eligible)}")
    rng = np.random.default_rng(SEED if split == "validation" else SEED+1)
    order = sorted(rng.choice(len(eligible), count, replace=False))
    return [eligible[i] for i in order]


def masked_weight(w, rate):
    """BF16 absolute values have monotonically increasing unsigned bit patterns."""
    if w.dtype != torch.bfloat16 or not 0 < rate < 1:
        raise ValueError("Expected BF16 weights and a fraction between zero and one.")
    raw = w.detach().cpu().contiguous().view(torch.uint16).numpy().reshape(-1)
    k = int(len(raw)*rate)
    if k == 0:
        return w.clone(), 0, 0
    bits = np.bitwise_and(raw, 0x7fff)
    bits.partition(k-1)
    cutoff = bits[k-1]
    below = int(np.count_nonzero(bits < cutoff))
    del bits
    out = raw.copy()
    zeros = 0
    remaining = k-below
    for start in range(0,len(out),1<<20):
        part = out[start:start+(1<<20)]
        mag = np.bitwise_and(part,0x7fff)
        zeros += int(np.count_nonzero(mag == 0))
        mask = mag < cutoff
        if remaining:
            ties = np.flatnonzero(mag == cutoff)[:remaining]
            mask[ties] = True
            remaining -= len(ties)
        part[mask] = 0
    assert remaining == 0
    result = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).reshape_as(w)
    return result, k, min(zeros,k)


def apply_mask(layer, originals, rate):
    counts = []
    for name in MODULES:
        w = originals[name+".weight"]
        masked,k,z = masked_weight(w,rate)
        layer.get_submodule(name).weight = torch.nn.Parameter(masked.to(DEV,DT),requires_grad=False)
        counts.append((name,k,z))
    return counts

def positions(cfg,x):
    length = x.shape[1]
    pos = torch.arange(length,device=DEV)[None,:]
    mask = torch.full((length,length),torch.finfo(DT).min,device=DEV,dtype=DT).triu(1)
    rotary = Qwen2RotaryEmbedding(cfg,device=DEV)
    return mask[None,None],pos,rotary(x[:1],pos)


def advance(layer,states,mask,pos,rot,batch=4):
    return torch.cat([layer(part, attention_mask=mask, position_ids=pos,
                            position_embeddings=rot, use_cache=False)[0]
                      for part in states.split(batch)])


def write_table(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows,rates):
    summary,paired=[],[]
    for split in dict.fromkeys(r["split"] for r in rows):
        group=[r for r in rows if r["split"]==split]
        for variant,rate in dict.fromkeys((r["variant"],r["rate"]) for r in group):
            part=[r for r in group if (r["variant"],r["rate"])==(variant,rate)]
            loss=float(np.mean([r["loss"] for r in part]))
            n=sum(r["n"] for r in part)
            summary.append(dict(split=split,variant=variant,rate=rate,articles=len(part),
                                targets=n,loss=loss,ppl=math.exp(loss),
                                accuracy=sum(r["hits"] for r in part)/n))
        for rate in rates:
            data={v:{r["article"]:r["loss"] for r in group if r["variant"]==v and r["rate"]==rate}
                  for v in ("Early","Late")}
            if not data["Early"]:
                continue
            assert data["Early"].keys()==data["Late"].keys()
            gaps=np.array([x-data["Late"][k] for k,x in data["Early"].items()])
            boot=np.random.default_rng(SEED).choice(gaps,(10000,len(gaps)),replace=True).mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            paired.append(dict(split=split,rate=rate,mean=float(gaps.mean()),low=float(lo),
                               high=float(hi),early_worse=int((gaps>0).sum()),articles=len(gaps)))
    return summary,paired

@torch.inference_mode()
def run(count=REQUESTED_COUNT,rates=RATES,include_test=True,out=OUT):
    if not 1<=count or len(set(rates))!=len(rates) or any(not 0<r<1 for r in rates):
        raise ValueError("Invalid experiment size or pruning rate.")
    mapping=prepare()
    started=time.perf_counter()
    cfg=Qwen2Config.from_json_file(str(CACHE/"config.json"))
    cfg._attn_implementation="eager"
    assert cfg.num_hidden_layers==28 and cfg.hidden_size==3584
    splits = ("validation", "test") if include_test else ("validation",)
    eligible = {split: eligible_articles(split) for split in splits}
    requested_count = count
    count = min(count, *(len(v) for v in eligible.values()))
    if count < 2:
        raise ValueError("Too few eligible articles")
    print("Eligible:", {k: len(v) for k,v in eligible.items()}, "selected per split:", count, flush=True)
    docs = [doc for split in splits for doc in select_articles(split, count, eligible[split])]
    assert len({(split,name) for split,name,_ in docs})==len(docs)
    ids=torch.tensor([seq for _,_,seq in docs])
    out.mkdir(parents=True,exist_ok=True)
    masks,rows=[],[]
    with ExitStack() as stack:
        files={s:stack.enter_context(safe_open(str(CACHE/s),framework="pt",device="cpu"))
               for s in set(mapping.values())}
        def weight(key):
            return files[mapping[key]].get_tensor(key)
        embed=weight("model.embed_tokens.weight")
        base=F.embedding(ids[:,:-1],embed).to(DEV,DT)
        del embed
        mask,pos,rot=positions(cfg,base)
        # Until block 15 the Late paths and Baseline share exactly the same states.
        early={r:base for r in rates}
        late={}
        checkpoint_root = os.environ.get("PRUNING_RESUME_DIR")
        checkpoint = Path(checkpoint_root)/"depth_progress.pt" if checkpoint_root else None
        signature = (REV, DATA_REV, [name for _,name,_ in docs], list(rates),
                     LENGTH, str(DEV), str(DT), torch.__version__.__str__(), torch.get_num_threads())
        first_layer = 0
        if checkpoint and checkpoint.is_file():
            saved = torch.load(checkpoint, map_location=DEV, weights_only=True)
            if saved["signature"] != signature:
                raise ValueError("Checkpoint parameters differ; use a separate PRUNING_RESUME_DIR.")
            first_layer, base = saved["next_layer"], saved["base"]
            early, late, masks = saved["early"], saved["late"], saved["masks"]
            del saved
        for i in range(first_layer, 28):
            prefix=f"model.layers.{i}."
            orig={k[len(prefix):]:weight(k) for k in mapping if k.startswith(prefix)}
            with torch.device("meta"):
                layer=Qwen2DecoderLayer(cfg,layer_idx=i)
            layer.load_state_dict({k:v.to(DEV,DT) for k,v in orig.items()},assign=True)
            layer.eval()
            if i==14:
                late={r:base for r in rates}
            base=advance(layer,base,mask,pos,rot)
            if i>=14:
                for r in rates:
                    early[r] = advance(layer, early[r], mask, pos, rot)
            group=early if i<14 else late
            for rate in rates:
                log=apply_mask(layer,orig,rate)
                masks.extend(dict(variant="Early" if i<14 else "Late",rate=rate,block=i,
                                  matrix=name,selected=k,already_zero=z) for name,k,z in log)
                group[rate]=advance(layer,group[rate],mask,pos,rot)
            del layer,orig
            if checkpoint and (i in (6,13) or i >= 14):
                checkpoint.parent.mkdir(parents=True,exist_ok=True)
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(dict(signature=signature, next_layer=i+1, base=base,
                                early=early, late=late, masks=masks),temporary)
                temporary.replace(checkpoint)
            print(f"Блок {i+1}/28, {time.perf_counter()-started:.0f} с",flush=True)
        norm=Qwen2RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps).to(DEV,DT)
        norm.weight.copy_(weight("model.norm.weight"))
        head=weight("lm_head.weight").to(DEV,DT)
        variants=[("Baseline",0.,base)]+[(v,r,x) for v,d in (("Early",early),("Late",late))
                                        for r,x in d.items()]
        for variant,rate,x in variants:
            for j,state in enumerate(x):
                logits=F.linear(norm(state),head).float()
                target=ids[j,1:].to(DEV)
                losses=F.cross_entropy(logits,target,reduction="none")
                split,title,_=docs[j]
                rows.append(dict(split=split,variant=variant,rate=rate,article=title,n=len(target),
                                 loss=losses.double().mean().item(),hits=(logits.argmax(1)==target).sum().item()))
    for rate in rates:
        budgets=[sum(r["selected"] for r in masks if r["variant"]==v and r["rate"]==rate)
                 for v in ("Early","Late")]
        assert budgets[0]==budgets[1]>0
    summary,pairs=aggregate(rows,rates)
    for name,table in [('articles',rows),('masks',masks),('summary',summary),('paired',pairs)]:
        write_table(out/(name+".csv"),table)
    (out/"run.json").write_text(json.dumps(dict(checkpoint=MODEL,revision=REV,data_revision=DATA_REV,
        length=LENGTH,requested_count=requested_count,articles_per_split=count,eligible_counts={k:len(v) for k,v in eligible.items()},rates=list(rates),splits=list(splits),device=str(DEV),dtype=str(DT),seconds=time.perf_counter()-started,
        torch=torch.__version__,threads=torch.get_num_threads()),indent=2))
    return summary,pairs





from transformers import Qwen2ForCausalLM

@torch.inference_mode()
def checks():
    w=torch.tensor([2,-1,1,0,1,8],dtype=torch.bfloat16)
    out,k,z=masked_weight(w,.5)
    assert (k,z)==(3,1) and out.tolist()==[2,0,0,0,1,8]
    assert w.tolist()==[2,-1,1,0,1,8]
    # A small instance of the identical architecture allows a full reference forward in RAM.
    torch.manual_seed(7)
    cfg=Qwen2Config(vocab_size=96,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                    num_attention_heads=4,num_key_value_heads=2,use_sliding_window=False)
    cfg._attn_implementation="eager"
    model=Qwen2ForCausalLM(cfg).to(DEV,DT).eval()
    ids=torch.tensor([[3,9,12,7,2,8],[1,4,6,11,13,2]],device=DEV)
    for i in [None,0,1]:
        if i is not None:
            layer=model.model.layers[i]
            originals={k:v.cpu().to(torch.bfloat16).clone() for k,v in layer.state_dict().items()}
            untouched={k:v.clone() for k,v in layer.named_parameters() if k not in
                       {n+".weight" for n in MODULES}}
            log=apply_mask(layer,originals,.5)
            assert sum(k for _,k,_ in log)==sum(originals[n+".weight"].numel()//2 for n in MODULES)
            assert all(torch.equal(layer.get_parameter(k),v) for k,v in untouched.items())
        reference=model(ids,use_cache=False,labels=ids)
        x=model.model.embed_tokens(ids)
        mask,pos,rot=positions(cfg,x)
        for layer in model.model.layers:
            x=advance(layer,x,mask,pos,rot)
        logits=model.lm_head(model.model.norm(x)).float()
        torch.testing.assert_close(logits,reference.logits.float(),atol=.003,rtol=.02)
        loss=F.cross_entropy(logits[:,:-1].reshape(-1,96),ids[:,1:].reshape(-1))
        torch.testing.assert_close(loss,reference.loss,atol=.001,rtol=.001)
    altered=ids.clone()
    altered[:,-1]=77
    a=model(altered,use_cache=False).logits[:,:-1]
    torch.testing.assert_close(a,reference.logits[:,:-1],atol=0,rtol=0)
    print("Пройдены проверки маски, исходных весов, смещений, причинности, logits и loss.")





"""Measure absolute and relative Frobenius norms for the exact saved pruning masks."""
import csv
import json
import math
import os
import struct
from pathlib import Path

import numpy as np


def squared_norms(histogram, counts):
    # For finite BF16, unsigned magnitude codes have the same order as |weight|.
    codes = np.arange(len(histogram), dtype=np.uint32)
    codes[0x7f80:] = 0  # unused encodings for infinity and NaN
    values = (codes << 16).view(np.float32).astype(np.float64)
    if histogram[0x7f80:].any():
        raise ValueError("Non-finite BF16 checkpoint weights")
    values[0x7f80:] = 0
    squares = values ** 2
    prefix_n = histogram.cumsum()
    prefix_ss = (histogram * squares).cumsum()
    result = {}
    for k in counts:
        if k < 0 or k > prefix_n[-1]:
            raise ValueError("Mask budget outside matrix")
        i = int(prefix_n.searchsorted(k))
        # Ties at the threshold have equal squared weight, irrespective of index.
        result[k] = float(prefix_ss[i] - (prefix_n[i] - k) * squares[i])
    return float(prefix_ss[-1]), result


def check_norms():
    w = np.array([-2, -1, 0, 1, 4], dtype=np.float32)
    codes = (abs(w).view(np.uint32) >> 16)
    hist = np.bincount(codes.astype(int), minlength=32768)
    total, removed = squared_norms(hist, range(len(w) + 1))
    np.testing.assert_allclose(total, w @ w)
    order = np.argsort(abs(w), kind="stable")
    for k in removed:
        delta = np.zeros_like(w)
        delta[order[:k]] = w[order[:k]]
        np.testing.assert_allclose(removed[k], delta @ delta)


def measure_weight_norms(cache, out):
    cache, out = Path(cache), Path(out)
    with (out / "masks.csv").open() as f:
        masks = list(csv.DictReader(f))
    groups = {}
    for row in masks:
        key = f"model.layers.{row['block']}.{row['matrix']}.weight"
        groups.setdefault(key, []).append(row)
    if len(groups) != 196:
        raise ValueError("Expected seven matrices in each of the 28 Qwen blocks")
    totals, details, found = {}, [], set()
    for shard in sorted(cache.glob("model-*-of-*.safetensors")):
        with shard.open("rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        for key in sorted(groups.keys() & header.keys()):
            entry = header[key]
            if key in found or entry["dtype"] != "BF16":
                raise ValueError(key)
            found.add(key)
            start, end = entry["data_offsets"]
            raw = np.memmap(shard, dtype="<u2", mode="r", offset=8+length+start,
                            shape=((end-start)//2,))
            hist = np.zeros(32768, dtype=np.int64)
            for j in range(0, raw.size, 1 << 20):
                hist += np.bincount(raw[j:j+(1 << 20)] & 32767, minlength=32768)
            rows = groups[key]
            total, removed = squared_norms(hist, [int(r["selected"]) for r in rows])
            for r in rows:
                n = int(r["selected"])
                if n != int(raw.size * float(r["rate"])) or int(r["already_zero"]) != min(n,hist[0]):
                    raise ValueError(f"Mask log mismatch for {key}")
                details.append(dict(variant=r["variant"], rate=r["rate"], matrix=key,
                                    selected=n, original_sq=total, removed_sq=removed[n]))
                a = totals.setdefault((float(r["rate"]), r["variant"]), [0,0.,0.])
                a[0] += n
                a[1] += total
                a[2] += removed[n]
            del raw
    if found != groups.keys():
        raise ValueError("Missing checkpoint matrices; run checkpoint preparation first")
    summary = []
    for (rate, variant), (count, original, removed) in sorted(totals.items()):
        summary.append(dict(rate=rate, variant=variant, selected=count,
                            original_norm=math.sqrt(original), removed_norm=math.sqrt(removed),
                            relative_norm=math.sqrt(removed/original)))
    for name, rows in [("weight_norms.csv",summary), ("weight_norms_by_matrix.csv",details)]:
        with (out/name).open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    return summary



def plot_weight_norms(summary, out):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
    for variant, color in [("Early", "#21658a"), ("Late", "#b8522d")]:
        rows = [r for r in summary if r["variant"] == variant]
        x = [0] + [float(r["rate"])*100 for r in rows]
        for ax, key, scale in zip(axes, ["removed_norm","relative_norm"], [1,100]):
            ax.plot(x, [0] + [float(r[key])*scale for r in rows], "o-",label=variant,color=color)
            ax.set_xlabel("Доля выбранных весов, %")
            ax.set_xticks(range(0,71,10))
    for ax, label in zip(axes, ["Удалённая норма Фробениуса","Доля исходной нормы, %"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    directory = Path(out)/"figures"
    directory.mkdir(exist_ok=True)
    for ext in ["png","svg"]:
        fig.savefig(directory/("weight_norms."+ext),dpi=200,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    checks()
    run()

    check_norms()
    norms = measure_weight_norms(CACHE, OUT)
    plot_weight_norms(norms, OUT)
