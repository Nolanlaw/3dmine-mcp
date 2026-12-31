#pragma once

// Read the active document through the vendor's Python bindings. All Python
// object ownership and VC10 containers stay within the vendor runtime.
const char geometry_procedure[] = R"PY(
import mine
from mine_enum import EntityType

entities = mine.ViewportEntityIter(mine.GetActiveDbDatabase(), EntityType.kSolidsObject)
if not 0 < entities.size() <= 64:
    raise ValueError('expected active solid entities')
solids = []
for index in xrange(entities.size()):
    face = mine.pyDbFace(entities.at(index))
    if not face.isClosed():
        raise ValueError('active solid has an open surface')
    points, indices = mine.ListPoint3d(), mine.ListInt()
    face.showVertexData(points)
    face.showFaceList(indices)
    count = face.getTriCount()
    if not (3 <= points.size() <= 20000 and 1 <= count <= 12000 and indices.size() == 4 * count):
        raise ValueError('unsupported native solid topology')
    triangles = []
    for offset in xrange(0, indices.size(), 4):
        if indices.at(offset) != 3:
            raise ValueError('expected native triangle list')
        triangles.append([indices.at(offset + j) for j in (1, 2, 3)])
    vertices = [[point.x, point.y, point.z] for point in (points.at(i) for i in xrange(points.size()))]
    solids.append({'native_volume_m3': abs(face.getGtsVolume()), 'vertices': vertices, 'faces': triangles})
report = {'schema': 'dmine-solid-geometry/v1', 'solids': solids}
)PY";

const char topic_geometry_procedure[] = R"PY(
import mine
from mine_enum import EntityType

db = mine.GetActiveDbDatabase()
counts = {}
surfaces = []
polylines = []
budget = 5000000
seen = set()
for kind in (EntityType.kSolidsObject, EntityType.kStringsObject, EntityType.kUnkownObject):
    entities = mine.ViewportEntityIter(db, kind)
    if entities.size() > 4096:
        raise ValueError('topic entity count exceeds audit limit')
    for index in xrange(entities.size()):
        obj = entities.at(index)
        object_id = obj.GetObjectID()
        if object_id in seen:
            continue
        seen.add(object_id)
        entity_type = obj.GetType()
        name = obj.GetName().decode('mbcs', 'replace')
        if not name.startswith('AcDb'):
            name = str(entity_type)
        counts[name] = counts.get(name, 0) + 1
        if entity_type == 4 and kind == EntityType.kSolidsObject:
            face = mine.pyDbFace(obj)
            points, indices = mine.ListPoint3d(), mine.ListInt()
            face.showVertexData(points)
            face.showFaceList(indices)
            count = face.getTriCount()
            budget -= points.size() + 4 * count
            if budget < 0 or indices.size() != 4 * count:
                raise ValueError('topic mesh exceeds audit limit or is not triangulated')
            triangles = []
            for offset in xrange(0, indices.size(), 4):
                if indices.at(offset) != 3:
                    raise ValueError('expected native triangle list')
                triangles.append([indices.at(offset + j) for j in (1, 2, 3)])
            vertices = [[p.x, p.y, p.z] for p in (points.at(i) for i in xrange(points.size()))]
            closed = face.isClosed()
            surfaces.append({'closed': closed, 'volume_m3': abs(face.getGtsVolume()) if closed else None,
                             'layer': face.getLayerName().decode('mbcs', 'replace'),
                             'sublayer': face.getSubLayerName().decode('mbcs', 'replace'),
                             'vertices': vertices, 'faces': triangles})
        elif entity_type == 1 and kind == EntityType.kStringsObject:
            line = mine.pyDb3DPolyline(obj)
            budget -= line.getCount()
            if budget < 0:
                raise ValueError('topic polylines exceed audit limit')
            points = [[p.x, p.y, p.z] for p in (line.getAt(i) for i in xrange(line.getCount()))]
            polylines.append({'closed': line.isClosed(), 'length_m': line.get3DLength(), 'vertices': points})
report = {'schema': 'dmine-topic-geometry/v1', 'entities': counts, 'surfaces': surfaces, 'polylines': polylines}
)PY";

const char block_report_procedure[] = R"PY(
import mine
from mine_enum import Block_Select_Sample_Type

stem = output_path[:-5]
model = mine.GetActiveDbDatabase().getBlockModel()
model_path = model.getBlockModelPath().decode('mbcs')
if not model.getConnect() or os.path.normcase(os.path.abspath(model_path)) != os.path.normcase(stem + u'.blk'):
    raise ValueError('expected the staged block model in the active drawing')
def totals(blocks):
    count = blocks.size()
    if not 0 < count <= 400000:
        raise ValueError('block list is empty or exceeds audit limit')
    report = mine.BlocksReport(model)
    if not report.runIt(blocks):
        raise ValueError('vendor could not summarize block model')
    sizes = {}
    for i in xrange(count):
        p = blocks.getBlockSize(i)
        size = (p.x, p.y, p.z)
        sizes[size] = sizes.get(size, 0) + 1
    return {'volume_m3': report.getTotalVolume(), 'block_count': count,
            'size_counts': [list(size) + [quantity] for size, quantity in sorted(sizes.items())]}
blocks = mine.ListBlocks(model, True)
full = totals(blocks)
selected = mine.ListBlocks(model, False)
constraint_ok = selected.addSolidsConstraintByFile((stem + u'.3dm').encode('mbcs'), True,
                                                    Block_Select_Sample_Type.kSelectSampleInsideSolid)
inside = totals(selected) if constraint_ok and selected.size() else None
report = {'schema': 'dmine-block-report/v1', 'full_model': full, 'inside_solid': inside,
          'constraint_accepted': bool(constraint_ok)}
)PY";

const char reserve_cells_procedure[] = R"PY(
import mine

db = mine.GetActiveDbDatabase()
model = db.getBlockModel()
if not model.getConnect():
    raise ValueError('no active block model')
cells = mine.ListBlocks(model, True)
if not 0 < cells.size() <= 400000:
    raise ValueError('block count invalid')
rows = []
for i in xrange(cells.size()):
    size, center = cells.getBlockSize(i), cells.getBlockCenter(i)
    rows.append([center.x, center.y, center.z, size.x, size.y, size.z,
                 cells.getBlockValueAt(i, 'TFe'), cells.getBlockValueAt(i, u'\u6bd4\u91cd'.encode('mbcs')),
                 cells.getBlockStringAt(i, u'\u7c7b\u578b'.encode('mbcs'), 0).decode('mbcs', 'replace')])
report = {'schema': 'dmine-reserve-cells/v1', 'rows': rows}
)PY";

const char save_strings_procedure[] = R"PY(
import mine
from mine_enum import EntityType

db = mine.GetActiveDbDatabase()
iterators = [mine.ViewportEntityIter(db, kind) for kind in (EntityType.kStringsObject, EntityType.kUnkownObject)]
selected = {}
for entities in iterators:
    if entities.size() > 4096:
        raise ValueError('topic entity count exceeds audit limit')
    for i in xrange(entities.size()):
        obj = entities.at(i)
        if obj.GetType() in (13, 31):
            selected[obj.GetObjectID()] = obj
types = set(obj.GetType() for obj in selected.values())
if types not in ({13}, {31}):
    raise ValueError('unsupported entity types for topic export')
target = output_path[:-5] + u'.3ds'
if os.path.lexists(target):
    raise ValueError('topic output already exists')
objects = mine.ListDb()
for object_id in sorted(selected):
    objects.push_back(selected[object_id])
saved = mine.pyFileSave(target.encode('mbcs')).writeFile(db, objects)
report = {'schema': 'dmine-topic-strings/v1', 'entity_count': objects.size(),
          'entity_type': min(types), 'saved': bool(saved) and os.path.isfile(target)}
)PY";

const char active_procedure[] = R"PY(
import mine
from mine_enum import EntityType

db = mine.GetActiveDbDatabase()
records = {}
objects = mine.ListDb()
for kind in sorted(set(value for key, value in vars(EntityType).items()
                       if key.startswith('k') and isinstance(value, (int, long)))):
    entities = mine.ViewportEntityIter(db, kind)
    if entities.size() > 100000:
        raise ValueError('active drawing exceeds entity limit')
    for i in xrange(entities.size()):
        obj = entities.at(i)
        identity = obj.GetObjectID()
        if identity in records:
            continue
        records[identity] = obj
        objects.push_back(obj)

suffix = os.path.splitext(output_path)[1].lower()
if suffix == '.json':
    model = db.getBlockModel()
    connected = model.getConnect()
    drillholes = db.getDrillHoleManage()
    paper = db.getPaperLayoutManager()
    fields = [{'name': model.getAttriNameAt(i).decode('mbcs'), 'type': model.getAttriTypeAt(i)}
              for i in xrange(model.getAttriCount())] if connected else []
    report = {'schema': 'dmine-active-entities/v1', 'entities': [
        {'id': str(identity), 'type': int(obj.GetType()), 'class': obj.GetName().decode('mbcs', 'replace')}
        for identity, obj in sorted(records.items())],
        'block_model': {'connected': bool(connected), 'fields': fields},
        'drillhole_databases': drillholes.getCount() if drillholes is not None else 0,
        'paper_layouts': paper.getLayoutCount() if paper is not None else 0}
else:
    target = output_path
    output_path += u'.json'
    if os.path.lexists(target) or os.path.lexists(output_path):
        raise ValueError('active drawing output already exists')
    if suffix == '.blk':
        model = db.getBlockModel()
        saved = model.getConnect() and model.write3DMineBlkFile(target.encode('mbcs'))
    elif suffix == '.dxf':
        saved = mine.pyFileSaveCad(target.encode('mbcs')).writeFile(db, objects)
    else:
        saved = mine.pyFileSave(target.encode('mbcs')).writeFile(db, objects)
    if not saved or not os.path.isfile(target) or not os.path.getsize(target):
        raise ValueError('vendor did not write the drawing')
    report = {'schema': 'dmine-active-export/v1', 'entities': objects.size(), 'bytes': os.path.getsize(target)}
)PY";

const char report_footer[] = R"PY(
data = json.dumps(report, allow_nan=False)
partial = output_path + u'.part'
fd = os.open(partial, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_BINARY)
try:
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.rename(partial, output_path)
finally:
    if os.path.isfile(partial):
        os.remove(partial)
)PY";

// The fixed VC10 header has no model identifier. For bound requests verify
// the file backing the active database immediately before calling ordinal 45.
const char check_block_model[] = R"PY(
import hashlib
import mine
model = mine.GetActiveDbDatabase().getBlockModel()
if not model.getConnect():
    raise ValueError('no connected block model')
with open(os.path.splitext(output_path)[0] + u'.model', 'rb') as binding:
    expected = binding.read(65)
digest = hashlib.sha256()
with open(model.getBlockModelPath().decode('mbcs'), 'rb') as source:
    for chunk in iter(lambda: source.read(1048576), ''):
        digest.update(chunk)
if digest.hexdigest() != expected:
    raise ValueError('active block model differs from the registered asset')
report = {'block_model_sha256': digest.hexdigest()}
output_path += u'.verified'
)PY";

Status export_report(const wchar_t* path, const char* procedure) {
    HMODULE py = GetModuleHandleW(L"python27.dll");
    if (!py || !GetModuleHandleW(L"Module_40_Python.dll")) return Unsupported;
    auto initialized_py = lookup<int (*)()>(py, "Py_IsInitialized");
    auto ensure = lookup<int (*)()>(py, "PyGILState_Ensure");
    auto release_gil = lookup<void (*)(int)>(py, "PyGILState_Release");
    auto new_dict = lookup<void* (*)()>(py, "PyDict_New");
    auto builtins = lookup<void* (*)()>(py, "PyEval_GetBuiltins");
    auto put = lookup<int (*)(void*, const char*, void*)>(py, "PyDict_SetItemString");
    auto unicode = lookup<void* (*)(const wchar_t*, ptrdiff_t)>(py, "PyUnicodeUCS2_FromWideChar");
    auto run = lookup<void* (*)(const char*, int, void*, void*, void*)>(py, "PyRun_StringFlags");
    auto decref = lookup<void (*)(void*)>(py, "Py_DecRef");
    auto clear_error = lookup<void (*)()>(py, "PyErr_Clear");
    if (!initialized_py || !initialized_py() || !ensure || !release_gil || !new_dict || !builtins ||
        !put || !unicode || !run || !decref || !clear_error) return Unsupported;
    int gil = ensure();
    void* scope = new_dict();
    void* filename = unicode(path, static_cast<ptrdiff_t>(wcslen(path)));
    void* result = nullptr;
    std::string source = std::string("import json\nimport os\n") + procedure + report_footer;
    if (scope && filename && put(scope, "__builtins__", builtins()) == 0 && put(scope, "output_path", filename) == 0)
        result = run(source.c_str(), 257, scope, scope, nullptr);  // Py_file_input
    const bool ok = result != nullptr;
    if (result) decref(result);
    if (filename) decref(filename);
    if (scope) decref(scope);
    if (!ok) clear_error();
    release_gil(gil);
    return ok ? Ok : Failed;
}
