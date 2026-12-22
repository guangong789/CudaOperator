"""Verify direct and dispatcher calls, rejection and stream ordering."""
import argparse

import torch

from ..load_extension import load_extension


def main():
    torch.manual_seed(2026)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    native_ops = load_extension()
    print("Extension loaded:", native_ops.__file__)

    print("\n=== Dispatcher Execution Validation ===")

    q = torch.randn(2, 4, 33, 64, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    for causal in (False, True):
        out_direct = native_ops.flash_attention(q, k, v, causal)

        out_dispatch = torch.ops.cudaoperator.flash_attention(
            q, k, v, causal
        )

        max_error = (out_direct - out_dispatch).abs().max().item()

        print(f"Causal={causal} | Max error={max_error:.3e}")

        torch.testing.assert_close(
            out_direct,
            out_dispatch,
            rtol=1e-4,
            atol=1e-5
        )

    print("Dispatcher Execution Validation: PASS")

    print("\n=== Dispatcher Registration ===")

    op = torch.ops.cudaoperator.flash_attention

    print("Operator:", op)
    print("Schema:", op.default._schema)

    print(torch._C._dispatch_dump_table("cudaoperator::flash_attention"))

    print("\n=== Dispatcher Exception Validation ===")

    cases = [
        ("CPU Tensor", "cpu", torch.float32),
        ("CUDA FP64", "cuda", torch.float64),
    ]

    paths = [
        ("Direct", native_ops.flash_attention),
        ("Dispatcher", torch.ops.cudaoperator.flash_attention),
    ]

    for name, device, dtype in cases:
        q = torch.randn(
            2, 4, 33, 64,
            device=device,
            dtype=dtype
        )
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        for path_name, fn in paths:
            try:
                fn(q, k, v, False)
            except RuntimeError as e:
                print(f"{name} | {path_name} | PASS")
                print(f"  {type(e).__name__}: {str(e).splitlines()[0]}")
            else:
                raise AssertionError(
                    f"{name} | {path_name} unexpectedly succeeded"
                )

    print("\n=== Dispatcher Non-default Stream Validation ===")

    stream = torch.cuda.Stream()

    for causal in (False, True):
        with torch.cuda.stream(stream):
            q = torch.randn(2, 4, 257, 64, device="cuda")
            k = torch.randn_like(q)
            v = torch.randn_like(q)

            out = torch.ops.cudaoperator.flash_attention(
                q, k, v, causal
            )

            actual = 2 * out + 1

            ref = native_ops.flash_attention(q, k, v, causal)
            expected = 2 * ref + 1

        stream.synchronize()

        max_error = (actual - expected).abs().max().item()

        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-4,
            atol=1e-5
        )

        print(f"Causal={causal} | Max error={max_error:.3e} | PASS")

    print("Default stream:", torch.cuda.default_stream().cuda_stream)
    print("Custom stream :", stream.cuda_stream)

    print("Dispatcher Non-default Stream Validation: PASS")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
