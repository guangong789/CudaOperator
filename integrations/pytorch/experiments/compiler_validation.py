"""M06 fullgraph validation. No eager fallback on backend errors."""
import argparse
import importlib
import json
import operator
import traceback

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from integrations.pytorch.load_extension import BUILD, load_extension
from integrations.testing.attention_reference import make_inputs
from integrations.testing.numerical import ATOL, RTOL, SEED, metrics
from integrations.testing.tensor_metadata import abstract_metadata as metadata

ROOT = BUILD / "m06"
LENGTHS = (1, 16, 17, 33, 128, 257)


def f(q, k, v, causal):
    x = q * 2
    y = torch.ops.cudaoperator.flash_attention(x, k, v, causal)
    return y + 1


def negative_check(x, direct, result):
    # Negative dispatch may materialize the view before the adapter sees it.
    bad = torch._neg_view(x)
    result["is_neg"] = bad.is_neg()
    assert bad.is_neg()
    for name, fn in (("direct", direct), ("dispatcher", torch.ops.cudaoperator.flash_attention)):
        try:
            out = fn(bad, bad, bad, False)
        except RuntimeError as exc:
            result[name] = str(exc).splitlines()[0]
        else:
            result[name] = "accepted"
            if not isinstance(x, FakeTensor):
                plain = -x
                torch.testing.assert_close(out, torch.ops.cudaoperator.flash_attention(plain, plain, plain, False),
                                           atol=ATOL, rtol=RTOL)
    assert result["direct"] != "accepted"


def fake_checks(result):
    from .. import fake_registration
    importlib.reload(fake_registration)
    result.update(valid=[], rejected={})
    with FakeTensorMode(allow_fallback_kernels=False):
        def make(shape=(2, 4, 33, 64), **kw):
            return torch.empty(shape, device="cuda:0", **kw)

        for offset in (False, True):
            xs = [make((3, 4, 33, 64))[1:] if offset else make() for _ in range(3)]
            for causal in (False, True):
                y = torch.ops.cudaoperator.flash_attention(*xs, causal)
                assert isinstance(y, FakeTensor)
                assert metadata(y) == metadata(torch.empty_like(xs[0]))
                assert bool(xs[0].storage_offset()) == offset and y.storage_offset() == 0
                assert all(not torch._C._is_alias_of(x, y) for x in xs)
                result["valid"].append(dict(q=metadata(xs[0]), output=metadata(y), causal=causal,
                                            aliases_input=False))
        x = make()
        invalid = dict(cpu=x.cpu(), double=x.double(), rank=x[0], shape=make((2, 4, 32, 64)),
                       noncontiguous=make((2, 4, 64, 33)).transpose(-1, -2),
                       grad=make(requires_grad=True),
                       sparse=make(layout=torch.sparse_coo), head_dim=make((2, 4, 33, 32)),
                       empty_b=make((0, 4, 33, 64)), empty_h=make((2, 0, 33, 64)),
                       empty_n=make((2, 4, 0, 64)), int_range=make((1, 1, 2**31, 64)),
                       product=make((65536, 65536, 1, 64)),
                       mixed_device=x.cpu())
        for name, bad in invalid.items():
            args = (x, bad, x) if name in ("shape", "mixed_device") else (bad,) * 3
            try:
                torch.ops.cudaoperator.flash_attention(*args, False)
            except RuntimeError as exc:
                result["rejected"][name] = str(exc).splitlines()[0]
            else:
                raise AssertionError(f"Accepted {name}")
        result["fake_negative"] = {}
        negative_check(x, fake_registration.flash_attention_fake, result["fake_negative"])
    result["real_negative"] = {}
    negative_check(make_inputs((2, 4, 33, 64), "random", SEED)[0],
                   load_extension().flash_attention, result["real_negative"])
    assert (result["fake_negative"]["dispatcher"] == "accepted") == (
        result["real_negative"]["dispatcher"] == "accepted")


def inspect_graph(gm, examples, graphs, label):
    nodes = list(gm.graph.nodes)
    custom, = [n for n in nodes if n.target in (torch.ops.cudaoperator.flash_attention, torch.ops.cudaoperator.flash_attention.default)]
    mul, k, v, causal = custom.args
    add, = custom.users
    assert mul.target == operator.mul and mul.args[1] == 2
    assert (mul.args[0].target, k.target, v.target) == ("L_q_", "L_k_", "L_v_")
    assert k.op == v.op == mul.args[0].op == "placeholder"
    assert add.target == operator.add and add.args == (custom, 1)
    assert nodes[-1].op == "output" and nodes[-1].all_input_nodes == [add]
    text = str(gm.graph) + "\n" + gm.code
    entry = dict(fx=text, causal=causal, output_shape=str(custom.meta["example_value"].shape),
                 symbols=[str(x) for x in examples if isinstance(x, torch.SymInt)])
    graphs.append(entry)
    (ROOT / f"{label}_{len(graphs)}.txt").write_text(text)
    print(label, entry["output_shape"], text)
    return gm.forward


def validate(label, result):
    torch._dynamo.reset()
    graphs, rows = [], []
    result.update(graphs=graphs, rows=rows)
    dynamic = label == "dynamic"
    def backend(gm, example_inputs):
        return inspect_graph(gm, example_inputs, graphs, label)

    if dynamic or label == "inspection":
        compiled = torch.compile(f, backend=backend, fullgraph=True, dynamic=dynamic)
    else:
        compiled = torch.compile(f, backend=label, fullgraph=True)
    if dynamic:
        cases = [(n, False) for n in (16, 17, 33, 128, 257, 1, 33, 1)]
    elif label == "inspection":
        cases = [(33, False)]
    else:
        cases = [(n, causal) for n in LENGTHS for causal in (False, True)]
    for n, causal in cases:
        offset = label in ("eager", "inductor") and n in (33, 257)
        xs = make_inputs((2, 4, n, 64), "offset" if offset else "random", SEED)
        row = dict(n=n, causal=causal, offsets=[x.storage_offset() for x in xs])
        rows.append(row)
        if offset:
            assert all(row["offsets"])
            row["offset_native_output"] = metadata(torch.ops.cudaoperator.flash_attention(*xs, causal))
            assert row["offset_native_output"]["offset"] == 0
        ref = f(*xs, causal)
        out = compiled(*xs, causal)
        assert metadata(out) == metadata(ref)
        row.update(metrics(out, ref))
        if dynamic or label == "inspection":
            row["captures"] = len(graphs)
        print(label, n, causal, row["status"], row["max_abs"], row.get("captures"))
    if dynamic:
        assert any(g["symbols"] for g in graphs)
    if label == "inspection":
        assert len(graphs) == 1
    assert all(r["status"] == "PASS" for r in rows)


@torch.no_grad()
def main():
    load_extension()
    ROOT.mkdir(parents=True, exist_ok=True)
    torch._dynamo.config.suppress_errors = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch._logging.set_logs(recompiles=True, output_code=True)
    report = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), seed=SEED,
                  cuda=torch.version.cuda, atol=ATOL, rtol=RTOL,
                  schema=str(torch.ops.cudaoperator.flash_attention.default._schema), stages={})
    for label in ("fake", "inspection", "eager", "inductor", "dynamic"):
        result = report["stages"][label] = {}
        print("Stage", label, flush=True)
        try:
            if label == "fake":
                fake_checks(result)
            else:
                validate(label, result)
            result["status"] = "PASS"
        except Exception:
            result.update(status="FAIL", error=traceback.format_exc())
            print(result["error"])
        (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    if any(s["status"] != "PASS" for s in report["stages"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
