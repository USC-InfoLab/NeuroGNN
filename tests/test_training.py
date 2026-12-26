"""Training and evaluation tests on CPU with random inputs"""
import json
import math
import os
import sys

import numpy as np
import pytest
import torch

import train
import train_ssl
import utils
from args import get_args
from constants import META_NODE_INDICES
from data.data_utils import REPO_ROOT


class Loader(list):
    dataset = range(4)


def make_args(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["train.py", *map(str, argv)])
    return get_args()


def make_loader(num_nodes=25, ssl=False):
    x = torch.randn(4, 12, num_nodes, 100)
    y = torch.randn(4, 12, num_nodes, 100) if ssl else torch.tensor([[0.], [1.], [0.], [1.]])
    supports = [torch.eye(19).repeat(4, 1, 1)] * 2
    return Loader([(x, y, torch.full((4, 1), 12), supports, [], list("abcd"))])


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(utils, "get_semantic_embeds", lambda: np.ones((25, 768), dtype=np.float32))


class Constant(torch.nn.Module):
    def forward(self, x):
        return torch.full((len(x), 1), self.value)


def test_eval_loss_does_not_depend_on_earlier_evaluations(monkeypatch):
    args = make_args(monkeypatch, "--do_train")
    model, meter, loader = Constant(), utils.AverageMeter(), make_loader()
    model.value = 5.
    train.evaluate(model, loader, args, "", "cpu", nll_meter=meter)
    model.value = 0.
    loss = train.evaluate(model, loader, args, "", "cpu", nll_meter=meter)["loss"]
    assert loss == pytest.approx(math.log(2))


def test_eval_loss_covers_all_batches(monkeypatch):
    args = make_args(monkeypatch, "--do_train")
    model = Constant()
    model.value = 3.
    x, _, *rest = make_loader()[0]
    loader = Loader([(x, torch.zeros(4, 1), *rest), (x, torch.ones(4, 1), *rest)])
    loss = train.evaluate(model, loader, args, "", "cpu")["loss"]
    expected = (math.log(1 + math.exp(3)) + math.log(1 + math.exp(-3))) / 2
    assert loss == pytest.approx(expected)


def run_main(monkeypatch, tmp_path, *argv):
    """Run train.main and return the state dicts that were evaluated"""
    loader = make_loader()
    monkeypatch.setattr(train, "load_dataset_detection",
                        lambda **kw: (dict.fromkeys(("train", "dev", "test"), loader), None, None))
    evaluated = []
    evaluate = train.evaluate

    def spy(model, *a, **kw):
        evaluated.append({k: v.clone() for k, v in model.state_dict().items()})
        return evaluate(model, *a, **kw)
    monkeypatch.setattr(train, "evaluate", spy)
    train.main(make_args(monkeypatch, "--save_dir", tmp_path, "--max_seq_len", 12, *argv))
    return evaluated


def test_train_then_evaluate_only(monkeypatch, tmp_path):
    run_main(monkeypatch, tmp_path, "--do_train", "--num_epochs", 1)
    best = tmp_path / "neurognn/train/train-01/best.pth.tar"
    saved = torch.load(best, map_location="cpu")["model_state"]

    evaluated = run_main(monkeypatch, tmp_path, "--load_model_path", best, "--rand_seed", 7)
    assert len(evaluated) == 2  # dev and test
    for state in evaluated:
        assert all(torch.equal(saved[k], state[k]) for k in saved)


@pytest.mark.parametrize("model_name", ["dcrnn", "neurognn"])
def test_ssl_training(monkeypatch, tmp_path, model_name):
    loader = make_loader(25 if model_name == "neurognn" else 19, ssl=True)
    monkeypatch.setattr(train_ssl, "load_dataset_ssl",
                        lambda **kw: (dict.fromkeys(("train", "dev", "test"), loader), None, None))
    train_ssl.main(make_args(monkeypatch, "--do_train", "--num_epochs", 1, "--metric_name", "loss",
                             "--save_dir", tmp_path, "--max_seq_len", 12, "--model_name", model_name))


def test_densecnn_input_keeps_channels(monkeypatch):
    """Inputs of dataloader_densecnn_classification are (batch, time, nodes) already"""
    args = make_args(monkeypatch, "--do_train", "--model_name", "densecnn")
    _, y, *rest = make_loader()[0]
    x = torch.arange(19.).repeat(4, 1200, 1)
    seen = []

    class Record(torch.nn.Module):
        def forward(self, x):
            seen.append(x)
            return torch.zeros(len(x), 1)
    train.evaluate(Record(), Loader([(x, y, *rest)]), args, "", "cpu")
    assert torch.equal(seen[0], x)


@pytest.mark.parametrize("task", ["detection", "classification"])
def test_released_checkpoints_load(monkeypatch, task):
    args = make_args(monkeypatch, "--do_train")
    with open("neurognn_checkpoints/{}/args.json".format(task)) as f:
        vars(args).update(json.load(f))
    model = train.NeuroGNN_Classification(
        args, args.num_classes, "cpu", np.eye(25), utils.get_semantic_embeds(),
        meta_node_indices=META_NODE_INDICES)
    path = os.path.join("neurognn_checkpoints", task, "neurognn_{}_best.pth.tar".format(task))
    model = utils.load_model_checkpoint(path, model).eval()
    assert model(torch.randn(2, 12, 25, 100)).shape == (2, args.num_classes)
