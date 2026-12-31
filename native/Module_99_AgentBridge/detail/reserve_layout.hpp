#pragma once

// Frozen VC10 representation. Memory for vectors passed across the boundary
// must be allocated and released using the vendor runtime.
struct Vc10Point { double x, y, z; };
template<class T> struct Vc10Vector { T* first; T* last; T* capacity; };
struct ReserveHeader {
    uint32_t magic, vertices, triangles;
    int method;
    double nominal_density;
    char density[64], category[64], ore[64], grade[64];
};
static_assert(sizeof(Vc10Point) == 24 && sizeof(Vc10Vector<Vc10Point>) == 24 && sizeof(ReserveHeader) == 280,
              "frozen VC10 data layout");
using ReserveCall = bool (*)(void*, const Vc10Vector<Vc10Point>&, const Vc10Vector<int>&, const int&,
                            const double&, const void*, const void*, const void*, const void*,
                            double&, double&, double&, Vc10Vector<double>&);
using Vc10Alloc = void* (*)(size_t);
using Vc10Free = void (*)(void*);
using ArraySetAtGrow = void (*)(void*, ptrdiff_t, const void*);

struct LegacyString {
    void* instance = nullptr;
    explicit LegacyString(const char* value) {
        make_string(&instance);
        format_string(&instance, "%s", value);
    }
    ~LegacyString() { destroy_string(&instance); }
};

bool read_exact(HANDLE handle, void* bytes, DWORD length) {
    DWORD read = 0;
    return ReadFile(handle, bytes, length, &read, nullptr) && read == length;
}

bool read_reserve_header(HANDLE file, ReserveHeader& header) {
    LARGE_INTEGER length = {};
    if (!GetFileSizeEx(file, &length) || !read_exact(file, &header, sizeof(header)) ||
        header.magic != 0x31535244 || header.vertices < 4 || header.vertices > 100000 ||
        header.triangles < 4 || header.triangles > 100000 || header.method < 0 || header.method > 2 ||
        !std::isfinite(header.nominal_density) || header.nominal_density <= 0 || header.nominal_density > 30) return false;
    for (auto* field : {header.density, header.category, header.ore, header.grade})
        if (!field[0] || strnlen_s(field, 64) == 64) return false;
    const auto point_bytes = header.vertices * sizeof(Vc10Point), face_bytes = header.triangles * 4 * sizeof(int);
    return length.QuadPart == static_cast<LONGLONG>(sizeof(header) + point_bytes + face_bytes);
}

bool read_reserve_geometry(HANDLE file, const ReserveHeader& header, Vc10Point* points, int* faces) {
    const auto point_bytes = header.vertices * sizeof(Vc10Point), face_bytes = header.triangles * 4 * sizeof(int);
    if (!points || !faces || !read_exact(file, points, static_cast<DWORD>(point_bytes)) ||
        !read_exact(file, faces, static_cast<DWORD>(face_bytes))) return false;
    for (auto* p = points; p < points + header.vertices; ++p)
        if (!std::isfinite(p->x) || !std::isfinite(p->y) || !std::isfinite(p->z)) return false;
    for (uint32_t i = 0; i < header.triangles * 4; ++i)
        if (i % 4 == 0 ? faces[i] != 3 : faces[i] < 0 || static_cast<uint32_t>(faces[i]) >= header.vertices) return false;
    return true;
}

bool write_reserves(const wchar_t* output, double volume, double ore, double waste, double grade) {
    if (!std::isfinite(volume) || !std::isfinite(ore) || !std::isfinite(waste) || volume <= 0 || ore < 0 || waste < 0)
        return false;
    if (grade < 0 || grade > 100 || !std::isfinite(ore * grade)) return false;
    char json[512];
    const int bytes = sprintf_s(json, "{\"schema\":\"dmine-reserves/v1\",\"volume_m3\":%.17g,"
        "\"ore_tonnes\":%.17g,\"other_tonnes\":%.17g,\"grade_percent\":%.17g,\"metal_tonnes\":%.17g}",
        volume, ore, waste, grade, ore * grade / 100);
    if (bytes <= 0) return false;
    auto result = CreateFileW(output, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (result == INVALID_HANDLE_VALUE) return false;
    bool written = emit(result, json, bytes) && FlushFileBuffers(result);
    CloseHandle(result);
    return written;
}
