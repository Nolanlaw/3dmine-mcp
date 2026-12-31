#pragma once

const char* topic_command(const char* name) {
    if (strnlen_s(name, 64) == 64) return nullptr;
    if (strcmp(name, "pit") == 0) return "AppServerM14::PitOptimise";
    if (strcmp(name, "schedule") == 0) return "AppServerM16::SchedularSetup";
    if (strcmp(name, "vent") == 0) return "AppServerM9::VentSimulate";
    if (strcmp(name, "block") == 0) return "AppServerM6::BlockReportSortBySolid";
    return nullptr;
}

const CommandEntry* lookup_command(const char* key) {
    if (strnlen_s(key, 64) == 64) return nullptr;
    for (const auto& entry : command_entries)
        if (strcmp(key, entry.key) == 0) return &entry;
    return nullptr;
}

Status probe_runtime(uint32_t& flags) {
    if (get_database()) flags |= 4u;
    if (get_view()) flags |= 8u;
    if (GetModuleHandleW(L"Module_40_Python.dll")) flags |= 16u;
    HMODULE python = GetModuleHandleW(L"python27.dll");
    auto initialized_py = python ? lookup<int (*)()>(python, "Py_IsInitialized") : nullptr;
    if (initialized_py && initialized_py()) flags |= 32u;
    if (GetModuleHandleW(L"mine.pyd")) flags |= 64u;
    return Ok;
}

struct PreparedAction {
    wchar_t path[MAX_PATH] = {};
    char ansi[MAX_PATH] = {};
    const char* text = "AppServerM0::ZoomBack";
};

bool drawing_extension(const wchar_t* extension) {
    return _wcsicmp(extension, L".3dm") == 0 || _wcsicmp(extension, L".3ds") == 0 ||
           _wcsicmp(extension, L".dxf") == 0 || _wcsicmp(extension, L".blk") == 0;
}

Status prepare_path(const Request& request, PreparedAction& prepared) {
    auto& path = prepared.path;
    if (!work_file(request.argument, path) || !vendor_path(path, prepared.ansi)) return Invalid;
    auto extension = wcsrchr(path, L'.');
    if (!extension) return Invalid;
    switch (request.action) {
    case Capture:
        return _wcsicmp(extension, L".bmp") == 0 ? Ok : Invalid;
    case SaveActive:
        return drawing_extension(extension) && GetFileAttributesW(path) == INVALID_FILE_ATTRIBUTES ? Ok : Invalid;
    case Open:
        if (!drawing_extension(extension) || !physical_file(path)) return Invalid;
        prepared.text = prepared.ansi;
        return Ok;
    default:
        if (_wcsicmp(extension, L".json") != 0) return Invalid;
        if (request.action == BlockReport) {
            std::wstring stem(path, extension);
            if (!physical_file((stem + L".blk").c_str()) || !physical_file((stem + L".3dm").c_str())) return Invalid;
        }
        return Ok;
    }
}

Status prepare_action(const Request& request, PreparedAction& prepared) {
    switch (request.action) {
    case TopicCommand:
        prepared.text = topic_command(request.argument);
        return prepared.text ? Ok : Invalid;
    case RunCommand:
    case RunDraftCommand: {
        const auto* entry = lookup_command(request.argument);
        if (!entry) return Invalid;
        // The two actions admit disjoint sets of commands.
        if (entry->restricted != (request.action == RunDraftCommand)) return PolicyRestricted;
        prepared.text = entry->command;
        return Ok;
    }
    case Open: case Capture: case SolidGeometry: case TopicGeometry: case BlockReport:
    case SaveTopicStrings: case Inventory: case SaveActive: case DirectReserves: case ReserveCells:
        return prepare_path(request, prepared);
    case ZoomBack: case ShortZoom: case TestModal: case FitWorld:
        return Ok;
    default:
        return Unsupported;
    }
}

void run_vendor_command(const Request& request, const char* vendor_text) {
    // CString's sole instance field is its VC10-owned character pointer.
    // By-value RunCommand owns destruction. OpenFile borrows the string.
    alignas(16) void* legacy = nullptr;
    make_string(&legacy);
    format_string(&legacy, "%s", request.action == ShortZoom ? "ZoomBack" : vendor_text);
    if (request.action == Open) {
        open_file(&legacy, get_database());
        destroy_string(&legacy);
    } else if (request.action == ZoomBack || request.action == TopicCommand ||
               request.action == RunCommand || request.action == RunDraftCommand) {
        command(&legacy);
    } else {
        short_command(&legacy);
    }
}

Status perform_action(const Request& request, const PreparedAction& prepared, uint32_t& flags) {
    const auto& path = prepared.path;
    switch (request.action) {
    case TestModal:
        MessageBoxW(frame, L"Private-desktop bridge verification", L"DMine bridge modal test", MB_OK);
        return Ok;
    case FitWorld: {
        auto* view = get_view();
        if (!view || !fit_world || !force_update) return Unsupported;
        fit_world(view, nullptr);
        force_update(view);
        return Ok;
    }
    case Capture: return capture(path) ? Ok : Failed;
    case SolidGeometry: return export_report(path, geometry_procedure);
    case TopicGeometry: return export_report(path, topic_geometry_procedure);
    case BlockReport: return export_report(path, block_report_procedure);
    case SaveTopicStrings: return export_report(path, save_strings_procedure);
    case SaveActive: case Inventory: return export_report(path, active_procedure);
    case ReserveCells: return export_report(path, reserve_cells_procedure);
    case DirectReserves:
        if (strncmp(request.argument, "bound-", 6) == 0) {
            const auto verified = export_report(path, check_block_model);
            if (verified != Ok) return verified;
        }
        return direct_reserves(path, flags) ? Ok : Failed;
    case Open: case ZoomBack: case ShortZoom: case TopicCommand: case RunCommand: case RunDraftCommand:
        run_vendor_command(request, prepared.text);
        return Ok;
    default:
        return Unsupported;
    }
}
