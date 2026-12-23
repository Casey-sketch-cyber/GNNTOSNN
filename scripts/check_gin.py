"""独立核验原图 MNIST-SP GIN，CPU 双精度、显式线性层与分组。"""
import argparse
import json
from pathlib import Path
import torch
from torch.nn.functional import linear, batch_norm
from torch_geometric.data import Batch, Data
from gnn2snn.stage1 import graphs
from gnn2snn.teachers.state import sha256, revision, versions


def infer(w, batch, theta=None, group=None, steps=4):
    def fc(x, key):
        return linear(x, w[key+".weight"], w[key+".bias"])
    src, dst = batch.edge_index
    x0 = fc(batch.x.double(), "embed")
    def score(x, j):
        pooled = x.new_zeros(batch.num_graphs, x.shape[1]).index_add_(0, batch.batch, x)
        return fc(pooled, f"heads.{j}")
    membrane, acts, outputs = {}, {}, []
    for _ in range(steps if theta else 1):
        x = x0
        out = score(x, 0)
        for j in range(4):
            prefix = f"blocks.{j}."
            h = x * (1 + w[prefix+"eps"]) + torch.zeros_like(x).index_add_(0, dst, x[src])
            for i in (0, 3):
                h = fc(h, prefix+f"mlp.{i}")
                k = prefix+f"mlp.{i+1}."
                h = batch_norm(h, w[k+"running_mean"], w[k+"running_var"], w[k+"weight"], w[k+"bias"])
                if theta:
                    v = theta[k] if group is None else theta[k][group]
                    u = membrane.get(k, v/2) + h
                    h = torch.where(u >= v, v, 0.)
                    membrane[k] = u - h
                else:
                    h = acts[k] = h.relu()
            x = x + h
            out = out + score(x, j+1)
        outputs.append(out)
    return torch.stack(outputs).mean(0), acts


def make(ds, ids, offset):
    items, groups, random = [], [], []
    for i in ids:
        g = ds[int(i)]
        items.append(Data(x=g.x, edge_index=g.edge_index))
        d = torch.bincount(g.edge_index[1], minlength=len(g.x))
        group = (d > 6).long() + (d > 8).long() + (d > 10).long()
        groups.append(group)
        order = torch.randperm(len(d), generator=torch.Generator().manual_seed(int(i)+offset))
        random.append(group[order])
    return Batch.from_data_list(items), [None, torch.cat(groups), torch.cat(random)]


def run(a):
    torch.set_num_threads(2)
    record = json.loads(Path("results/stage0/teachers/mnist-sp/gin/seed41.json").read_text())
    path = a.teachers / record["weights_file"]
    assert sha256(path) == record["weights_sha256"]
    w = {k:v.double() for k,v in torch.load(path,map_location="cpu",weights_only=True).items()}
    train = graphs(a.data,"mnist-sp","train")
    ids = torch.randperm(len(train),generator=torch.Generator().manual_seed(0))[:256]
    cal, labels = make(train, ids, 0)
    val = graphs(a.data,"mnist-sp","val")
    ref, acts = infer(w, cal)
    result = dict(commit=revision(), versions=versions(), gpu=None, seed=41, c=0,
                  weights_sha256=sha256(path))
    import hashlib
    result["calibration_sha256"] = hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    def thresholds(q, group):
        def level(x):
            return torch.quantile(x, q, dim=0).clamp_min(.001)
        return {k:level(x) if group is None else torch.stack([level(x[group == j]) for j in range(4)])
                for k,x in acts.items()}
    def error(q):
        out = infer(w,cal,thresholds(q,None))[0]
        return (ref-out-(ref-out).mean(0)).square().sum().item()
    q = result["q"] = min([1.,.999,.995,.99,.98,.95,.9],key=error)
    tables = [thresholds(q,g) for g in labels]
    shifts = [(ref-infer(w,cal,t,g)[0]).mean(0) for t,g in zip(tables,labels)]
    denom, num = 0., torch.zeros(3,dtype=torch.double)
    for chunk in torch.arange(len(val)).split(128):
        b, groups = make(val,chunk,100000)
        target = infer(w,b)[0]
        denom += target.square().sum()
        for i in range(3):
            diff = target - infer(w,b,tables[i],groups[i])[0] - shifts[i]
            num[i] += diff.square().sum()
    result["errors"] = dict(zip(["channel","degree","random"],(num/denom).tolist()))
    # 独立重算 C2 的两份超限 GIN。按原 U7 处理激活全零的通道。
    ds = graphs(a.data, "cifar10-sp", "val")
    batch, _ = make(ds, range(64), 0)
    result["c2"] = []
    for seed in (41, 12):
        p = Path(f"results/stage0/teachers/cifar10-sp/gin/seed{seed}.json")
        teacher = json.loads(p.read_text())
        file = a.teachers / teacher["weights_file"]
        assert sha256(file) == teacher["weights_sha256"]
        w = {k:v.double() for k,v in torch.load(file,map_location="cpu",weights_only=True).items()}
        ref, acts = infer(w, batch)
        theta = {k:torch.where(x.amax(0)>0, x.amax(0), .001) for k,x in acts.items()}
        z = infer(w, batch, theta, steps=1024)[0]
        result["c2"].append(dict(seed=seed, weights_sha256=teacher["weights_sha256"],
                                 error=((z-ref).square().sum()/ref.square().sum()).item()))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("teachers",type=Path)
    run(p.parse_args())
