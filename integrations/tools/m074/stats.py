"""Fixed M07.4 estimands. B uses circular blocks, C uses non-wrapping blocks."""
def indices(rng, n, size, circular):
    starts = rng.choices(range(n if circular else n-size+1), k=(n+size-1)//size)
    return [(s+j)%n for s in starts for j in range(size)][:n]


def interaction(a, b, c, d):
    return b+c-a-d


def recovery(diff):
    return diff['D']-diff['A']


def complete(actual, expected):
    actual,expected = list(actual),list(expected)
    if len(actual)!=len(expected) or set(actual) != set(expected):
        raise ValueError(f'Invalid pairs: missing {set(expected)-set(actual)}, extra {set(actual)-set(expected)}')
