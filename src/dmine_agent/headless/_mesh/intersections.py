"""Count coincident faces without expanding their quadratic Cartesian product."""

from itertools import combinations, islice, product


_DETAIL_LIMIT = 4096


def intersections(canonical, valid, pairs, nonmanifold):
    """Keep complete lists for ordinary meshes, including intersecting thin shells."""
    if not nonmanifold or len(canonical) * (len(canonical) - 1) <= 2 * _DETAIL_LIMIT:
        return sorted(pairs(valid)), None

    groups = {}
    representatives = valid.copy()
    for index, face in enumerate(canonical.tolist()):
        if valid[index]:
            ids = groups.setdefault(tuple(face), [])
            representatives[index] = not ids
            ids.append(index)
    if all(len(ids) == 1 for ids in groups.values()):
        return sorted(pairs(valid)), None

    # All members of a group have exactly the same geometric and topological
    # contacts. A single narrow-phase test accounts for every cross-group pair.
    by_id = {ids[0]: ids for ids in groups.values()}
    total = 0
    preview = []
    for ids in by_id.values():
        total += len(ids) * (len(ids) - 1) // 2
        preview.extend(islice(combinations(ids, 2), _DETAIL_LIMIT - len(preview)))
    for first, second in pairs(representatives):
        left, right = by_id[first], by_id[second]
        total += len(left) * len(right)
        preview.extend((min(i, j), max(i, j)) for i, j in
                       islice(product(left, right), _DETAIL_LIMIT - len(preview)))
    return sorted(preview), total if total > len(preview) else None
