"""M05-D.2. Capture K calls on a side stream, validate static storage, then time replay."""
import argparse
import math
from time import perf_counter_ns as clock

import torch

if __package__:
    from . import device_benchmark as dev
else:
    import device_benchmark as dev

host = dev.host


def pointers(tensors):
    return [t.data_ptr() for t in tensors]


def validate(row, actual, ref, label):
    check = host.metrics(actual, ref)
    row["checks"][label] = check
    if check["status"] != "PASS":
        raise RuntimeError(f"{label}: {check}")


def amortization(setup_us, base_us, replay_us):
    # One setup, repeated steady-state rounds, excluding first-use transients.
    saving = base_us - replay_us
    return dict(break_even_rounds=math.ceil(setup_us / saving) if saving > 0 else None,
                ordinary_total_us={n: base_us * n for n in (1, 100, 1000)},
                graph_total_us={n: setup_us + replay_us * n for n in (1, 100, 1000)})


def measure_case(row, fn, stream, event, source, other, references):
    k, causal = row["k"], row["causal"]
    static = tuple(t.clone() for t in source)
    args = (*static, causal)
    eager = dev.ordinary(fn, args, k)
    sync = stream.synchronize
    row["stage"] = "warmup"
    for _ in range(dev.WARMUP):
        warm = fn(*args)
    sync()
    row["before_capture"] = dict(inputs=pointers(static), warmup_output=warm.data_ptr())
    row["stage"] = "capture_begin"
    torch.cuda.reset_peak_memory_stats()
    row["allocated_before"] = torch.cuda.memory_allocated()
    start = clock()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        row["stage"] = "capture_body"
        output = eager()
        row["stage"] = "capture_end"
    sync()
    row["setup_us"] = (clock() - start) / 1000
    row["pool"] = graph.pool()
    row["allocated_after"] = torch.cuda.memory_allocated()
    row["reserved_after"] = torch.cuda.memory_reserved()
    row["after_capture"] = dict(inputs=pointers(static), output=output.data_ptr())
    if row["before_capture"]["inputs"] != pointers(static):
        raise RuntimeError("Input addresses changed during capture")

    replay = graph.replay

    def update(inputs):
        for dest, src in zip(static, inputs):
            dest.copy_(src)

    def replay_check(label, ref):
        row["stage"] = label
        replay()
        sync()
        ptrs = dict(inputs=pointers(static), output=output.data_ptr())
        row["replay_ptrs"][label] = ptrs
        if ptrs != row["after_capture"]:
            raise RuntimeError("Static addresses changed")
        validate(row, output, ref, label)

    row["checks"], row["replay_ptrs"] = {}, {}
    replay_check("first", references[0])
    result_a = output
    saved = output.clone()
    row["stage"] = "copy_B"
    update(other)
    replay_check("updated", references[1])
    validate(row, result_a, references[1], "alias_after_update")
    validate(row, saved, references[0], "clone_after_update")
    row["alias"] = dict(alias_ptr=result_a.data_ptr(), clone_ptr=saved.data_ptr(),
                        max_change=(result_a - saved).abs().max().item(),
                        shared=result_a.untyped_storage().data_ptr() == output.untyped_storage().data_ptr(),
                        independent=saved.untyped_storage().data_ptr() != output.untyped_storage().data_ptr())
    if not row["alias"]["shared"] or not row["alias"]["independent"] or row["alias"]["max_change"] < 0.01:
        raise RuntimeError(f"Ambiguous alias test: {row['alias']}")
    replay_check("repeat_B", references[1])
    update(source)
    replay_check("restored_A", references[0])
    if not torch.equal(output, saved):
        raise RuntimeError("Restored replay differs from saved output")
    validate(row, eager(), references[0], "ordinary")

    def copied():
        update(source)
        replay()

    def preserved():
        copied()
        return output.clone()

    def submit_us(call):
        sync()
        t = clock()
        call()
        elapsed = clock() - t
        sync()
        return elapsed / 1000

    def complete_us(call):
        sync()
        t = clock()
        call()
        sync()
        return (clock() - t) / 1000

    row["stage"] = "steady_state"
    pair = dict(ordinary=eager, replay=replay)
    variants = dict(**pair, copy_replay=copied, copy_replay_clone=preserved)
    for _ in range(5):
        for run in variants.values():
            run()
    sync()
    row["host"] = dev.interleave(pair, submit_us, k)
    row["event"] = dev.interleave(pair, event, k)
    row["e2e"] = dev.interleave(variants, complete_us, k)
    base = row["e2e"]["ordinary"]["round_us"]["median"]
    row["model"] = {name: amortization(row["setup_us"], base, data["round_us"]["median"])
                    for name, data in row["e2e"].items() if name != "ordinary"}
    row["peak_allocated"] = torch.cuda.max_memory_allocated()
    row["peak_reserved"] = torch.cuda.max_memory_reserved()
    replay_check("after_timing", references[0])
    if not torch.equal(saved, output):
        raise RuntimeError("Saved result changed")
    row["stage"] = "passed"


def graph_suite(report, paths, current):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reverse", action="store_true", help="Reverse shape and capture path order")
    reverse = parser.parse_args().reverse
    side = torch.cuda.Stream()
    side.wait_stream(current)
    report.update(side_stream=side.cuda_stream, reverse=reverse,
                  setup="CUDAGraph creation + torch.cuda.graph context incl. GC/cache cleanup + stream sync",
                  warmup="20 calls on side stream before capture, 5 rounds per variant before timing",
                  order="alternate forward/reverse variant order, 30 rounds each",
                  copies="3 D2D input updates per round, optional clone of last output",
                  model="ceil(setup_us / difference of median synchronized round times), null if no gain",
                  inputs="CUDA FP32 randn, A seed 2026, B seed 2027, static input copies outside pure replay")
    shapes = host.SHAPES[:3]
    names = list(paths)
    with torch.cuda.stream(side):
        event = dev.event_timer(side)
        for shape in (shapes[::-1] if reverse else shapes):
            inputs = [host.make_inputs(shape, "random", host.SEED + i) for i in (0, 1)]
            for causal in (False, True):
                refs = [host.reference_attention(*xs, causal, torch.float64) for xs in inputs]
                for k in (1, 10, 50):
                    for name in (names[::-1] if reverse else names):
                        row = dict(shape=shape, causal=causal, k=k, path=name, stage="prepare")
                        report["cases"].append(row)
                        measure_case(row, paths[name], side, event, *inputs, refs)
                        print(shape, causal, k, name, row["stage"], flush=True)
    current.wait_stream(side)


if __name__ == "__main__":
    with torch.autocast("cuda", enabled=False):
        dev.execute(graph_suite)
