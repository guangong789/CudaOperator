"""Storage identity and view metadata for validation only."""


def storage(x):
    return x.untyped_storage().data_ptr()


def metadata(x):
    return dict(shape=list(x.shape), stride=list(x.stride()), offset=x.storage_offset(),
                storage=storage(x), ptr=x.data_ptr(), contiguous=x.is_contiguous())


def abstract_metadata(t):
    return dict(shape=list(t.shape), stride=list(t.stride()), device=str(t.device),
                dtype=str(t.dtype), offset=t.storage_offset(), type=type(t).__name__)
