"""Nsight Systems single-process, single-context, single-stream capture contract.
CUPTI timestamps in ns. Active union and gaps in us. Gaps can include copies.
"""
import bisect
import sqlite3
from pathlib import Path

KNOWN = set("""
unrolled_elementwise_kernel vectorized_elementwise_kernel indexSelectSmallIndex
indexSelectLargeIndex reduce_kernel elementwise_kernel gemv2T_kernel_val kernel
CatArrayBatchedCopy_aligned16_contig CatArrayBatchedCopy decode partial_attention
merge_attention flash_attention_cached fmha_cutlassF_f32_aligned_64x64_rf_sm80
ampere_sgemm_128x64_tn ampere_sgemm_64x64_tn
""".split())


def union(intervals):
    last = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(last, a))
        last = max(last, b)
    return total / 1000


def outstanding(ends, index, returned):
    """Submission ordinal minus completions at API return, not hardware queue depth."""
    return index + 1 - bisect.bisect_right(ends, returned)


def capture(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    common = 'start end globalPid deviceId contextId streamId correlationId '
    schema = {'StringIds': 'id value', 'NVTX_EVENTS': 'start end text globalTid',
              'CUPTI_ACTIVITY_KIND_KERNEL': common + 'shortName',
              'CUPTI_ACTIVITY_KIND_MEMCPY': common + 'copyKind bytes',
              'CUPTI_ACTIVITY_KIND_RUNTIME': 'start end globalTid correlationId nameId'}
    for table, fields in schema.items():
        missing = set(fields.split()) - {r[1] for r in db.execute(f'pragma table_info({table})')}
        if missing:
            raise ValueError(f'Incompatible Nsight schema: {table} missing {sorted(missing)}')
    tids = list(db.execute('select distinct globalTid from CUPTI_ACTIVITY_KIND_RUNTIME'))
    if len(tids) != 1:
        raise ValueError('Expected one CUDA Runtime host thread')
    tid = tids[0][0]
    if db.execute("select count(*) from NVTX_EVENTS where globalTid != ?", (tid,)).fetchone()[0]:
        raise ValueError('Unexpected NVTX thread')
    scopes = set()
    seen = set()
    for table in ('RUNTIME', 'KERNEL', 'MEMCPY'):
        source = 'CUPTI_ACTIVITY_KIND_' + table
        ids = [r[0] for r in db.execute(f'select correlationId from {source}')]
        if len(set(ids)) != len(ids):
            raise ValueError(f'Ambiguous correlationId in {source}')
        if table == 'RUNTIME':
            api = set(ids)
        else:
            if seen.intersection(ids) or not set(ids) <= api:
                raise ValueError('Ambiguous or missing CUDA correlation')
            seen.update(ids)
            scopes.update(db.execute(f'select distinct globalPid,deviceId,contextId,streamId from {source}'))
    if len(scopes) != 1 or next(iter(scopes))[0] != tid & ~0xffffff:
        raise ValueError(f'Unexpected process/context/stream scope: {scopes}')
    names = {x[0] for x in db.execute('select distinct value from CUPTI_ACTIVITY_KIND_KERNEL '
                                      'left join StringIds on shortName=id')}
    if not names or names - KNOWN:
        raise ValueError(f'Check kernel classification: {names - KNOWN}')
    return db
