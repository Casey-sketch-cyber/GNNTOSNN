from pathlib import Path

import pytest
import torch
from reference.fixed import inputs
from torch_geometric.data import Batch, Data

from gnn2snn.config import INPUT_DIMS, Config
from gnn2snn.teachers import Teacher

ROOT = Path(__file__).resolve().parents[1]


def make_model(dataset, name):
    return Teacher(Config.load(ROOT / "configs" / dataset / f"{name}.json"))


def small_batch(dataset, dtype=torch.float64):
    return Batch.from_data_list(
        [Data(x=x.to(dtype), edge_index=edges) for x, edges in inputs(INPUT_DIMS[dataset])]
    )


@pytest.fixture(autouse=True)
def fixed_seed():
    torch.set_num_threads(1)
    torch.manual_seed(42)
