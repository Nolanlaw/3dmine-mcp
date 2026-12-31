"""MapGIS ASCII point, line and region records."""

MAPGIS = {"points.wat": "WMAP9022", "lines.wal": "WMAP9021", "regions.wap": "WMAP9023"}
LINE_STYLE = "1,0,1,0.2,1,1,0,0,0"


def _map_group(kind):
    return {"point": "points.wat", "polygon": "regions.wap"}.get(kind, "lines.wal")


def write_mapgis(features, encoding):
    by_group = {name: [] for name in MAPGIS}
    for feature in features:
        by_group[_map_group(feature["kind"])].append(feature)
    files = {}
    for name, group in by_group.items():
        rows = [MAPGIS[name], str(len(group))]
        for index, feature in enumerate(group, 1):
            if name == "points.wat":
                x, y, _ = feature["coordinates"][0]
                rows.append(f"{x},{y},{index},1,1,1,1,0,0,1,0.2,0,0")
                continue
            rows.append(LINE_STYLE)
            if name == "regions.wap":
                rows += [f"{index},{index}", f"{index},0"]
            coords = feature["coordinates"]
            rows += [str(len(coords)), *[f"{x},{y}" for x, y, _ in coords], "0,0"]
        files[name] = ("\r\n".join(rows) + "\r\n").encode(encoding)
    return files


def _decode_mapgis(raw, name, encoding, labels):
    rows = iter(raw.decode(encoding, errors="strict").splitlines())
    if next(rows, "") != MAPGIS[name] or int(next(rows, "-1")) != len(labels):
        raise ValueError("invalid MapGIS record header or count")
    result = []
    for index, label in enumerate(labels, 1):
        first = next(rows, "").split(",")
        if name == "points.wat":
            if len(first) != 13 or first[2:4] != [str(index), "1"]:
                raise ValueError("invalid MapGIS point record")
            xy = [first[:2]]
        else:
            if len(first) != 9:
                raise ValueError("invalid MapGIS line style")
            if name == "regions.wap":
                if next(rows, "") != f"{index},{index}" or next(rows, "") != f"{index},0":
                    raise ValueError("MapGIS region topology differs from sidecar")
            n = int(next(rows, "-1"))
            if n != label["vertex_count"]:
                raise ValueError("MapGIS vertex count differs from sidecar")
            xy = [next(rows, "").split(",") for _ in range(n)]
            if next(rows, "") != "0,0":
                raise ValueError("unsupported MapGIS terminal record")
        result.append([[float(x), float(y), z] for (x, y), z in zip(xy, label["z"], strict=True)])
    if next(rows, None) is not None:
        raise ValueError("unexpected trailing MapGIS data")
    return iter(result)


def read_mapgis(files, labels, encoding):
    decoded = {name: _decode_mapgis(files[name], name, encoding, [label for label in labels
                if _map_group(label["kind"]) == name]) for name in MAPGIS}
    return [next(decoded[_map_group(label["kind"])]) for label in labels]
