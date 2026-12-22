"""用两个固定版本的官方仓库生成小图 JSON。使用方法见 docs/STAGE0.md。"""

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from fixed import fill, inputs
from torch import nn

DGL_REPO = "b6c407712fa576e9699555e1e035d1e327ccae6c"
PLUS_REPO = "0e02ad9acc2f1e54b5ad71c051bf5dfb1fcb4f28"


def standard_key(name):
    name = re.sub(r"^(ginlayers|layers)\.", "blocks.", name)
    name = re.sub(r"^pseudo_proj\.(\d+)\.", r"blocks.\1.proj.", name)
    name = re.sub(r"^feat_mlp\.(\d+)\.", lambda m: f"embed.{int(m[1]) // 3 * 2}.", name)
    name = re.sub(
        r"^(MLP_layer|readout_mlp)\.FC_layers\.(\d+)\.", lambda m: f"head.{2 * int(m[2])}.", name
    )
    for old, new in [
        ("embedding_h", "embed"),
        ("linears_prediction", "heads"),
        ("conv.weight", "linear.weight.T"),
        ("conv.bias", "linear.bias"),
        ("batchnorm_h", "bn"),
        ("apply_func.mlp.linears.0", "mlp.0"),
        ("apply_func.mlp.batch_norms.0", "mlp.1"),
        ("apply_func.mlp.linears.1", "mlp.3"),
        ("bn_node_h", "bn"),
    ]:
        name = name.replace(old, new)
    return name


def standard(root):
    import dgl

    sys.path.insert(0, str(root))
    from nets.superpixels_graph_classification.gcn_net import GCNNet
    from nets.superpixels_graph_classification.gin_net import GINNet
    from nets.superpixels_graph_classification.mlp_net import MLPNet
    from nets.superpixels_graph_classification.mo_net import MoNet

    graph = dgl.batch([dgl.graph((e[0], e[1]), num_nodes=len(x)) for x, e in inputs(3)])
    x = torch.cat([a for a, _ in inputs(3)])
    out = {}
    for name, cls in [("GCN", GCNNet), ("GIN", GINNet), ("MoNet", MoNet), ("MLP", MLPNet)]:
        path = root / "configs" / f"superpixels_graph_classification_{name}_MNIST_100k.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))["net_params"]
        model = cls(dict(cfg, in_dim=3, n_classes=10, device="cpu")).double().eval()
        if name == "MoNet":
            # 官方代码强制将度数伪坐标转成 float。只在投影入口恢复 double。
            for proj in model.pseudo_proj:
                proj.register_forward_pre_hook(lambda _, args: (args[0].double(),))
        key = standard_key
        if name == "GIN":

            def key(k):
                return standard_key(k).replace(".bn.", ".mlp.4.")

        fill(model, key)
        out[name.lower()] = model(graph.local_var(), x, None).tolist()
    return {"torch": torch.__version__, "dgl": dgl.__version__, "commit": DGL_REPO, "outputs": out}


def plus_key(name):
    prefix, rest = name.split(".", 1)
    mapping = {
        "model": "conv",
        "bn_node_x": "pre",
        "norm1_local": "norm1",
        "norm2": "norm2",
        "ff_linear1": "ff.0",
        "ff_linear2": "ff.3",
    }
    return f"{mapping[prefix]}.{rest}"


def plus(root):
    import torch_geometric
    from torch_geometric import nn as pyg_nn
    from torch_geometric.data import Batch, Data

    # 只加载目标类，跳过未使用的 torch_scatter 导入与 GraphGym 全局注册。
    path = root / "GNNPlus/layer/gcn_conv_layer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GCNConvLayer"]
    ns = {
        "nn": nn,
        "pyg_nn": pyg_nn,
        "register": SimpleNamespace(act_dict={"relu": nn.ReLU}),
        "cfg": SimpleNamespace(gnn=SimpleNamespace(act="relu")),
    }
    exec(compile(tree, str(path), "exec"), ns)
    layer = ns["GCNConvLayer"](60, 60, 0.15, True, True).double().eval()
    fill(layer, plus_key)
    batch = Batch.from_data_list([Data(x=x, edge_index=e) for x, e in inputs(60)])
    return {
        "torch": torch.__version__,
        "pyg": torch_geometric.__version__,
        "commit": PLUS_REPO,
        "output": layer(batch).x.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["standard", "plus"])
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
    if commit.strip() != (DGL_REPO if args.kind == "standard" else PLUS_REPO):
        raise ValueError("官方源码版本不符")
    torch.set_num_threads(1)
    with torch.no_grad():
        result = (standard if args.kind == "standard" else plus)(root)
    Path(__file__).with_name(args.kind + ".json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
