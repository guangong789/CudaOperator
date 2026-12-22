def run():
    from integrations.inference.experiments.ablation import setup, call
    from integrations.testing.inference_support import tokens
    import torch, json
    from torch.profiler import profile, ProfilerActivity
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        paths = setup()
        ids = tokens(1792)
        for (v, n) in zip('ABCD', [33, 18, 17, 2]):
            fn = call(paths['s32'][v], v, ids, 16)
            fn()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                fn()
            counts = {x.key: x.count for x in prof.key_averages() if any((k in x.key for k in ('item', 'scalar', 'Synchronize', 'nonzero', 'Memcpy', 'LaunchKernel')))}
            print(json.dumps([v, counts]), flush=True)
            assert counts['aten::_local_scalar_dense'] == n
