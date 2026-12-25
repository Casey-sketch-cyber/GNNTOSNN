"""04f 仅定位第 11 个锚点的验证整数差异，不用于选模型。"""
import subprocess
import sys

import numpy as np
import torch

import direct_guard as guard
from direct_export import read
from gin_fair import EVIDENCE, inputs
from gin_inputs import devdata, make_loader, packed
from gin_mech_repeat import FIRST, ORIGINALS, PRIOR_CODE, repeat
from gin_mech_run import build, cases, parameters, row_for, weights
from gin_mechanism import Steps
from gin_mech_probe import unpack_bits
from gin_study import validation_count
from gnn2snn.teachers.state import seed_all, sha256, revision, versions


@torch.no_grad()
def batch_trace(model, case, data, disputed):
    """只查首张对错异动图所在原始批，先记录、最后才比较，钩子不参与十遍主复核。"""
    size = case.config().batch_size
    first = int(disputed[0]) if len(disputed) else 0
    idx = first//size
    batch = next(b for i, b in enumerate(make_loader(data, size)) if i == idx).to("cuda")
    start, end = batch.ptr[first % size:first % size+2].tolist()
    chosen = slice(start, end)
    traces, current, handles = [], {}, []

    def watch(name, kind):
        def save(mod, args, out):
            if kind != "embed":
                current[name+".input"] = args[0][..., chosen, :].detach().clone()
            if kind != "aggregate":
                current[name] = out[..., chosen, :].detach().clone()
        return save

    handles.append(model.embed.register_forward_hook(watch("embed", "embed")))
    for name, mod in model.named_modules():
        if name.endswith(".mlp.0"):
            handles.append(mod.register_forward_hook(watch(name, "aggregate")))
        if isinstance(mod, Steps):
            handles.append(mod.register_forward_hook(watch(name, "IF")))
    try:
        for _ in range(10):
            current = {}
            y = model(batch)[first % size]
            current["logits"] = y.detach().clone()
            traces.append({k: v.cpu() for k, v in current.items()})
    finally:
        for h in handles:
            h.remove()
    comparisons = [compare_trace(traces[0], other, case.params.threshold) for other in traces[1:]]
    return dict(graph=first, batch=idx, comparisons=comparisons,
                predictions_changed=sum(not equal_prediction(traces[0], z) for z in traces[1:]))


def equal_prediction(a, b):
    return a["logits"].argmax().item() == b["logits"].argmax().item()


def compare_trace(a, b, theta):
    changed = [k for k in a if not torch.equal(a[k], b[k])]
    spikes = [k for k in changed if k.startswith("blocks.") and not k.endswith(".input")]
    record = dict(first=changed[0] if changed else None, same_class=equal_prediction(a, b),
                  max_first=float((a[changed[0]]-b[changed[0]]).abs().max()) if changed else 0.,
                  max_logit=float((a["logits"]-b["logits"]).abs().max()), first_if=None)
    if spikes:
        k = spikes[0]
        t, i, j = (a[k] != b[k]).nonzero()[0].tolist()
        potential = []
        for trace in (a, b):
            x = trace[k+".input"]
            x = x.expand_as(trace[k]) if x.ndim == 2 else x
            v = torch.zeros(())
            for s in range(t+1):
                u = v + x[s, i, j]
                v = u - theta * trace[k][s, i, j]
            potential.append(float(u))
        record["first_if"] = dict(module=k, step=t+1, potential=potential,
                                  spikes=[int(trace[k][t, i, j]) for trace in (a, b)])
    return record


def main():
    mode, = sys.argv[1:]
    if mode not in ("original", "deterministic"):
        raise ValueError(mode)
    torch.set_num_threads(1)
    guard.thread_counts()
    guard.check_sources()
    if guard.check_card(timing=True)["card"] != 0:
        raise ValueError("仅限原 0 号卡")
    subprocess.run(["git", "diff", "--quiet", PRIOR_CODE, "--", "src", "configs", "requirements",
                    "scripts/gin_learn.py", "scripts/gin_inputs.py", "scripts/gin_mechanism.py",
                    "scripts/gin_mech_probe.py"], check=True)
    base = guard.personal_dir()
    data, root = base / "cache/gnntosnn-stage0/graphs", base / "gnntosnn-04f-mechanism"
    target = root / "diagnostic" / f"{mode}.json"
    if target.exists() or target.with_suffix(".pending").exists():
        raise FileExistsError(target)
    inputs(data)
    if versions() != read(EVIDENCE)["versions"]:
        raise ValueError("环境变化")
    case = next(c for c in cases() if c.key == FIRST)
    probe = root / "probes" / (FIRST+".json")
    if sha256(probe) != ORIGINALS[FIRST]:
        raise ValueError("原件变动")
    row = row_for(root, case, PRIOR_CODE)
    state, last = weights(base, root, case, row)
    initial = read(probe)
    if last != initial["last_sha256"] or row["weights_sha256"] != initial["weights_sha256"]:
        raise ValueError("权重或断点变动")
    seed_all(case.seed)
    model = build(case, case.config())
    if parameters(model) != (row["parameters"], row["init"]):
        raise ValueError("初值不同")
    model.load_state_dict(state, strict=True)
    model.to("cuda").eval()
    ds = packed(devdata(data, "val"))
    result = dict(mode=mode, commit=revision(), card=0, probe=sha256(probe), last_sha256=last,
                  weights_sha256=row["weights_sha256"], key=FIRST)
    try:
        torch.use_deterministic_algorithms(mode == "deterministic")
        records = repeat(model, case, ds, torch.device("cuda"), 2 if mode == "deterministic" else 10)
        result["passes"] = records
        ref = validation_count(row["val_score"])
        print(mode, "deltas", [r["correct"]-ref for r in records],
              "distinct inputs / outputs", len({r["inputs"] for r in records}),
              len({r["logits"] for r in records}), flush=True)
        if mode == "original":
            first = unpack_bits(initial["val"]["bits"])
            indices = np.flatnonzero(np.any([unpack_bits(r["bits"]) != first for r in records], axis=0))
            result["disputed"] = indices.tolist()
            result["trace"] = batch_trace(model, case, ds, indices)
            print("disputed", len(indices), "class flips", result["trace"]["predictions_changed"])
    except RuntimeError as exc:
        if mode != "deterministic":
            raise
        result["error"] = str(exc).splitlines()[0][:250]
    result["state_unchanged"] = all(torch.equal(v.cpu(), state[k]) for k, v in model.state_dict().items())
    guard.write_record(target, result)


if __name__ == "__main__":
    main()
