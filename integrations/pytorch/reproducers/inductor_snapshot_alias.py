"""Standalone PyTorch 2.6.0 CUDA snapshot alias reproducer."""
import argparse

import torch


@torch.library.custom_op("snaptest::inc", mutates_args={"w"})
def inc(w: torch.Tensor) -> None:
    w.add_(1)


@inc.register_fake
def fake(w):
    return None


def fn(w):
    inc(w)
    return w.clone()


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to enable snapshot assertions")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, GPU {torch.cuda.get_device_name()}")
    print("Expected independent storage and a snapshot of ones after w.fill_(99)")
    with torch.no_grad():
        for backend in ("eager", "inductor"):
            w = torch.zeros(8448, device="cuda", dtype=torch.float32)
            run = fn if backend == "eager" else torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=False
            )
            s = run(w)
            golden = s.detach().cpu().clone()
            assert torch.equal(golden, torch.ones_like(golden)) and torch.equal(s, w)
            alias = torch._C._is_alias_of(s, w)
            w.fill_(99)
            stable = torch.equal(s.cpu(), golden)
            print(f"{backend} actual alias={alias}, snapshot[0]={s[0].item()}, stable={stable}")
            assert stable and not alias, f"{backend}: snapshot lost independence"
