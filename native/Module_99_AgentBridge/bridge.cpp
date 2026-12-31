#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commctrl.h>
#include <sddl.h>
#include <strsafe.h>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cwchar>
#include <cstring>
#include <string>
#include <memory>
#include <new>

namespace {
constexpr uint32_t magic = 0x324d4441;
enum Action : uint32_t { Inspect = 1, Probe = 2, Open = 3, ZoomBack = 4,
                         TestModal = 5, CloseTestModal = 6, Capture = 7, ShortZoom = 8,
                         FitWorld = 9, SolidGeometry = 10, TopicCommand = 11,
                         TopicGeometry = 12, BlockReport = 13, SaveTopicStrings = 14,
                         RunCommand = 15, SaveActive = 16, Inventory = 17,
                         DirectReserves = 18, ReserveCells = 19, RunDraftCommand = 20 };
enum Status : uint32_t { Ok, Invalid, Busy, Stale, Modal, Unsupported, Failed, Unknown, PolicyRestricted };
struct CommandEntry { const char* key; const char* command; bool restricted; };
constexpr CommandEntry command_entries[] = {
#include "build/commands.inc"
};
struct Request {
    uint32_t signature, action;
    uint64_t revision;
    char argument[64];
};
struct Reply {
    uint32_t signature, status;
    uint64_t revision, window;
    uint32_t ui_thread, flags;
    wchar_t title[256];
};
static_assert(sizeof(Request) == 80 && sizeof(Reply) == 544, "pipe wire layout");
struct Job {
    const Request input;
    const bool draft_dispatch;
    Reply output;
    HANDLE ready;
    volatile LONG references, started;
};

HMODULE self;
DWORD load_thread;
UINT initialize_message, execute_message;
HANDLE initialized;
HHOOK cbt;
struct Dialog {
    HWND window;
    wchar_t title[256];
};
HWND frame;
Dialog modal_windows[32];
unsigned int modal_count;
bool modal_overflow;
HWND test_modal;
uint64_t revision = 1;
wchar_t work_path[MAX_PATH], frame_title[256];
SRWLOCK state = SRWLOCK_INIT;
Job* active_job;
Job* queued;
using FrameGetter = HWND (*)();
using ObjectGetter = void* (*)();
using ViewWindowGetter = HWND (*)(void*);
using ViewUpdate = void (*)(void*);
using ViewFit = void (*)(void*, void*);
using StringConstructor = void* (*)(void*);
using StringFormat = void (*)(void*, const char*, ...);
using StringDestructor = void (*)(void*);
using Command = void (*)(void*);
using FileOpen = void (*)(const void*, void*);
FrameGetter get_frame;
ObjectGetter get_view, get_database;
ViewWindowGetter get_view_window;
ViewUpdate force_update;
ViewFit fit_world;
StringConstructor make_string;
StringFormat format_string;
StringDestructor destroy_string;
Command command, short_command;
FileOpen open_file;
bool block_report_symbol;

template<class T> T lookup(HMODULE module, const char* name) {
    return reinterpret_cast<T>(GetProcAddress(module, name));
}

bool image_is(HMODULE module, DWORD stamp, DWORD size) {
    if (!module) return false;
    const auto* base = reinterpret_cast<const BYTE*>(module);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    const auto* pe = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return pe->Signature == IMAGE_NT_SIGNATURE && pe->FileHeader.TimeDateStamp == stamp &&
           pe->OptionalHeader.SizeOfImage == size;
}

bool bind_vendor() {
    HMODULE mine = GetModuleHandleW(L"MineApi.dll"), mfc = GetModuleHandleW(L"mfc100.dll");
    if (!image_is(mine, 0x59fffd26, 0xd000) || !image_is(mfc, 0x4d5f1435, 0x55d000)) return false;
    HMODULE hoops = GetModuleHandleW(L"MineHoops.dll");
    if (image_is(hoops, 0x5a00015f, 0x170000)) {
        get_view_window = lookup<ViewWindowGetter>(hoops, "?GetWindowHandle@HBaseView@@QEAAPEAXXZ");
        force_update = lookup<ViewUpdate>(hoops, "?ForceUpdate@HBaseView@@UEAAXXZ");
        fit_world = lookup<ViewFit>(hoops, "?FitWorld@HBaseView@@UEAAXPEAVHPoint@@@Z");
    }
    get_frame = lookup<FrameGetter>(mine, "?GetMainFrameHandle@AppClient@@SAPEAUHWND__@@XZ");
    get_view = lookup<ObjectGetter>(mine, "?GetActiveHView@AppClient@@SAPEAVHBaseView@@XZ");
    get_database = lookup<ObjectGetter>(mine, "?GetActiveDbDatabase@AppClient@@SAPEAVAcDatabase@@XZ");
    // VisualMine's ANSI CString default constructor, Format and destructor.
    make_string = lookup<StringConstructor>(mfc, MAKEINTRESOURCEA(316));
    format_string = lookup<StringFormat>(mfc, MAKEINTRESOURCEA(4124));
    destroy_string = lookup<StringDestructor>(mfc, MAKEINTRESOURCEA(889));
    command = lookup<Command>(mine, "?RunCommand@AppClient@@SAXV?$CStringT@DV?$StrTraitMFC_DLL@DV?$ChTraitsCRT@D@ATL@@@@@ATL@@@Z");
    short_command = lookup<Command>(mine, "?RunCommandByShortName@AppClient@@SAXV?$CStringT@DV?$StrTraitMFC_DLL@DV?$ChTraitsCRT@D@ATL@@@@@ATL@@@Z");
    open_file = lookup<FileOpen>(mine, "?OpenFile@AppClient@@SAXAEBV?$CStringT@DV?$StrTraitMFC_DLL@DV?$ChTraitsCRT@D@ATL@@@@@ATL@@PEAVAcDatabase@@@Z");
    block_report_symbol = GetProcAddress(mine, MAKEINTRESOURCEA(45)) != nullptr;
    return get_frame && get_view && get_database && make_string && format_string && destroy_string && command && short_command && open_file;
}

void snapshot(Reply& reply, Status status) {
    AcquireSRWLockShared(&state);
    reply.signature = magic;
    reply.status = status;
    reply.revision = revision;
    reply.window = reinterpret_cast<uint64_t>(modal_count ? modal_windows[modal_count - 1].window : frame);
    reply.ui_thread = load_thread;
    reply.flags = modal_count || modal_overflow ? 1u : 0u;
    if (block_report_symbol) reply.flags |= 2u;
    if (modal_count) StringCchCopyW(reply.title, ARRAYSIZE(reply.title), modal_windows[modal_count - 1].title);
    else StringCchCopyW(reply.title, ARRAYSIZE(reply.title), frame_title);
    ReleaseSRWLockShared(&state);
}

void complete(Job* job, Status status, uint32_t flags = 0) {
    if (WaitForSingleObject(job->ready, 0) == WAIT_OBJECT_0) return;
    snapshot(job->output, status);
    job->output.flags |= flags;
    // A modal hook may complete the admitted job before execute returns.
    // A pre-existing modal or policy rejection is never an acknowledgement.
    if (job->draft_dispatch && (status == Ok || active_job == job)) job->output.flags |= 4u;
    SetEvent(job->ready);
}

void release(Job* job) {
    if (InterlockedDecrement(&job->references) == 0) {
        CloseHandle(job->ready);
        delete job;
    }
}

LRESULT CALLBACK watch_modal(int code, WPARAM wparam, LPARAM lparam) {
    HWND window = reinterpret_cast<HWND>(wparam);
    if (code == HCBT_CREATEWND) {
        auto* create = reinterpret_cast<CBT_CREATEWNDW*>(lparam)->lpcs;
        auto kind = create->lpszClass;
        bool dialog = kind && (IS_INTRESOURCE(kind) ? reinterpret_cast<ULONG_PTR>(kind) == 32770 : wcscmp(kind, L"#32770") == 0);
        if (dialog && !(create->style & WS_CHILD)) {
            AcquireSRWLockExclusive(&state);
            if (modal_count < ARRAYSIZE(modal_windows)) {
                auto& modal = modal_windows[modal_count++];
                modal.window = window;
                if (create->lpszName && !IS_INTRESOURCE(create->lpszName))
                    StringCchCopyW(modal.title, ARRAYSIZE(modal.title), create->lpszName);
                else modal.title[0] = 0;
            } else {
                modal_overflow = true;
            }
            ++revision;
            if (active_job && active_job->input.action == TestModal) test_modal = window;
            ReleaseSRWLockExclusive(&state);
            if (active_job) complete(active_job, Modal);
        }
    } else if (code == HCBT_DESTROYWND) {
        AcquireSRWLockExclusive(&state);
        for (unsigned int index = 0; index < modal_count; ++index) {
            if (modal_windows[index].window != window) continue;
            for (unsigned int next = index + 1; next < modal_count; ++next)
                modal_windows[next - 1] = modal_windows[next];
            --modal_count;
            ++revision;
            if (window == test_modal) test_modal = nullptr;
            break;
        }
        ReleaseSRWLockExclusive(&state);
    }
    return CallNextHookEx(cbt, code, wparam, lparam);
}

bool work_file(const char* name, wchar_t (&path)[MAX_PATH]) {
    const auto size = strnlen_s(name, 64);
    if (!size || size == 64 || name[0] == '.') return false;
    wchar_t leaf[64] = {};
    for (size_t i = 0; i < size; ++i) {
        const char ch = name[i];
        if (!(ch >= 'a' && ch <= 'z') && !(ch >= 'A' && ch <= 'Z') && !(ch >= '0' && ch <= '9') &&
            ch != '_' && ch != '-' && ch != '.') return false;
        leaf[i] = static_cast<wchar_t>(ch);
    }
    const std::wstring stem(leaf, wcscspn(leaf, L"."));
    for (const wchar_t* device : {L"CON", L"PRN", L"AUX", L"NUL"})
        if (_wcsicmp(stem.c_str(), device) == 0) return false;
    if (stem.size() == 4 && stem[3] >= L'1' && stem[3] <= L'9' &&
        (_wcsnicmp(stem.c_str(), L"COM", 3) == 0 || _wcsnicmp(stem.c_str(), L"LPT", 3) == 0)) return false;
    return SUCCEEDED(StringCchPrintfW(path, ARRAYSIZE(path), L"%s\\%s", work_path, leaf));
}

bool emit(HANDLE handle, const void* data, DWORD size) {
    DWORD written = 0;
    return WriteFile(handle, data, size, &written, nullptr) && written == size;
}

#include "detail/reserve_layout.hpp"
#include "detail/capture.hpp"
#include "detail/reports.hpp"

bool physical_file(const wchar_t* path) {
    auto attributes = GetFileAttributesW(path);
    return attributes != INVALID_FILE_ATTRIBUTES && !(attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT));
}

bool vendor_path(const wchar_t* path, char (&ansi)[MAX_PATH]) {
    const UINT page = GetACP();
    const bool unicode_page = page == CP_UTF8 || page == 54936;
    const DWORD flags = unicode_page ? WC_ERR_INVALID_CHARS : WC_NO_BEST_FIT_CHARS;
    BOOL lossy = FALSE;
    int bytes = WideCharToMultiByte(page, flags, path, -1, ansi, ARRAYSIZE(ansi),
                                    nullptr, unicode_page ? nullptr : &lossy);
    if (bytes <= 0 || lossy || ansi[bytes - 1] != '\0') return false;
    wchar_t decoded[MAX_PATH];
    return MultiByteToWideChar(page, 0, ansi, bytes, decoded, ARRAYSIZE(decoded)) > 0 &&
           wcscmp(decoded, path) == 0;
}

bool direct_reserves(const wchar_t* output, uint32_t& flags) {
    flags = 0x100;
    auto mine = GetModuleHandleW(L"MineApi.dll");
    auto mfc = GetModuleHandleW(L"mfc100.dll");
    if (!image_is(GetModuleHandleW(nullptr), 0x5a000d27, 0xc1000) ||
        !image_is(GetModuleHandleW(L"MineBlock.dll"), 0x5a000cc8, 0x155000) ||
        !image_is(GetModuleHandleW(L"msvcr100.dll"), 0x4df2bcac, 0xd2000)) return false;
    auto call = lookup<ReserveCall>(mine, MAKEINTRESOURCEA(45));
    auto alloc = lookup<Vc10Alloc>(mfc, MAKEINTRESOURCEA(1272));
    auto free = lookup<Vc10Free>(mfc, MAKEINTRESOURCEA(1274));
    auto make_array = lookup<StringConstructor>(mfc, MAKEINTRESOURCEA(857));
    auto set_at_grow = lookup<ArraySetAtGrow>(mfc, MAKEINTRESOURCEA(11775));
    auto destroy_array = lookup<StringDestructor>(mfc, MAKEINTRESOURCEA(1245));
    auto database = get_database();
    if (!call || !alloc || !free || !make_array || !set_at_grow || !destroy_array || !database) return false;
    flags = 0x200;
    std::wstring input(output, wcsrchr(output, L'.'));
    input += L".res";
    if (!physical_file(input.c_str())) return false;
    auto file = CreateFileW(input.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    auto close_handle = [](void* ptr) { CloseHandle(ptr); };
    std::unique_ptr<void, decltype(close_handle)> owned_file(file, close_handle);
    ReserveHeader header = {};
    if (!read_reserve_header(file, header)) return false;
    const auto point_bytes = header.vertices * sizeof(Vc10Point), face_bytes = header.triangles * 4 * sizeof(int);
    std::unique_ptr<void, Vc10Free> point_memory(alloc(point_bytes), free), face_memory(alloc(face_bytes), free);
    auto points = static_cast<Vc10Point*>(point_memory.get());
    auto faces = static_cast<int*>(face_memory.get());
    if (!read_reserve_geometry(file, header, points, faces)) return false;

    flags = 0x300;
    Vc10Vector<Vc10Point> vertices = {points, points + header.vertices, points + header.vertices};
    Vc10Vector<int> topology = {faces, faces + header.triangles * 4, faces + header.triangles * 4};
    Vc10Vector<double> grades = {};
    double volume = 0, ore = 0, waste = 0, grade = 0;
    try {
        LegacyString density_field(header.density), category_field(header.category), ore_label(header.ore);
        LegacyString grade_field(header.grade);
        alignas(8) unsigned char fields[40] = {};
        make_array(fields);
        std::unique_ptr<void, StringDestructor> owned_fields(fields, destroy_array);
        set_at_grow(fields, 0, &grade_field.instance);
        flags = 0x400;
        const bool ok = call(database, vertices, topology, header.method, header.nominal_density,
                             &density_field.instance, &category_field.instance, &ore_label.instance, fields,
                             volume, ore, waste, grades);
        std::unique_ptr<void, Vc10Free> owned_grades(grades.first, free);
        if (!ok) return false;
        flags = 0x500;
        if (!grades.first || grades.last != grades.first + 1 || !std::isfinite(*grades.first)) return false;
        grade = *grades.first;
    } catch (...) {
        if (grades.first) free(grades.first);
        return false;
    }
    flags = 0x600;
    return write_reserves(output, volume, ore, waste, grade);
}

#include "detail/actions.hpp"

Status execute(Job* job, uint32_t& flags) {
    const Request& request = job->input;
    if (request.action == CloseTestModal) {
        if (!test_modal || request.revision != revision) return Stale;
        return PostMessageW(test_modal, WM_CLOSE, 0, 0) ? Ok : Failed;
    }
    if (modal_count || modal_overflow) return Modal;
    if (request.revision != revision) return Stale;
    if (active_job) return Busy;
    if (request.action == Probe) return probe_runtime(flags);

    PreparedAction prepared;
    const auto admission = prepare_action(request, prepared);
    if (admission != Ok) return admission;
    AcquireSRWLockExclusive(&state);
    ++revision;
    ReleaseSRWLockExclusive(&state);
    active_job = job;
    const auto status = perform_action(request, prepared, flags);
    active_job = nullptr;
    return status;
}

void refresh_title(HWND hwnd) {
    wchar_t title[ARRAYSIZE(frame_title)] = {};
    GetWindowTextW(hwnd, title, ARRAYSIZE(title));
    AcquireSRWLockExclusive(&state);
    if (wcscmp(frame_title, title) != 0) {
        StringCchCopyW(frame_title, ARRAYSIZE(frame_title), title);
        ++revision;
    }
    ReleaseSRWLockExclusive(&state);
}

LRESULT CALLBACK dispatch(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR, DWORD_PTR) {
    if (message == WM_SETTEXT) {
        auto result = DefSubclassProc(hwnd, message, wparam, lparam);
        refresh_title(hwnd);
        return result;
    }
    if (message != execute_message) return DefSubclassProc(hwnd, message, wparam, lparam);
    // The job pointer is taken from process-private storage, never from a window message.
    AcquireSRWLockExclusive(&state);
    Job* job = queued;
    queued = nullptr;
    if (job) InterlockedExchange(&job->started, 1);
    ReleaseSRWLockExclusive(&state);
    if (job) {
        uint32_t flags = 0;
        refresh_title(hwnd);
        auto result = execute(job, flags);
        refresh_title(hwnd);
        complete(job, result, flags);
        release(job);
    }
    return 0;
}

LRESULT CALLBACK attach_on_ui(int code, WPARAM wparam, LPARAM lparam) {
    auto* msg = reinterpret_cast<MSG*>(lparam);
    if (code >= 0 && wparam == PM_REMOVE && msg->message == initialize_message) {
        HWND candidate = get_frame();
        if (candidate && GetWindowThreadProcessId(candidate, nullptr) == GetCurrentThreadId() &&
            SetWindowSubclass(candidate, dispatch, 99, 0)) {
            cbt = SetWindowsHookExW(WH_CBT, watch_modal, nullptr, load_thread);
            if (cbt) {
                wchar_t title[ARRAYSIZE(frame_title)] = {};
                GetWindowTextW(candidate, title, ARRAYSIZE(title));
                AcquireSRWLockExclusive(&state);
                frame = candidate;
                StringCchCopyW(frame_title, ARRAYSIZE(frame_title), title);
                ReleaseSRWLockExclusive(&state);
                SetEvent(initialized);
            }
        }
    }
    return CallNextHookEx(nullptr, code, wparam, lparam);
}

void handle_request(const Request& input, Reply& output) {
    if (input.signature != magic) return snapshot(output, Invalid);
    if (input.action == Inspect) return snapshot(output, Ok);
    auto* job = new (std::nothrow) Job{input, input.action == RunDraftCommand, {}, nullptr, 2, 0};
    if (!job) return snapshot(output, Failed);
    job->ready = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!job->ready) {
        delete job;
        return snapshot(output, Failed);
    }
    AcquireSRWLockExclusive(&state);
    queued = job;
    ReleaseSRWLockExclusive(&state);
    if (PostMessageW(frame, execute_message, 0, 0) && WaitForSingleObject(job->ready, 12000) == WAIT_OBJECT_0) {
        output = job->output;
    } else {
        AcquireSRWLockExclusive(&state);
        bool unstarted = queued == job;
        if (unstarted) queued = nullptr;
        ReleaseSRWLockExclusive(&state);
        if (unstarted) release(job);
        snapshot(output, unstarted ? Busy : Unknown);
    }
    release(job);
}

PSECURITY_DESCRIPTOR owner_only() {
    HANDLE token;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return nullptr;
    DWORD length = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &length);
    auto* user = static_cast<TOKEN_USER*>(HeapAlloc(GetProcessHeap(), 0, length));
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    LPWSTR sid = nullptr;
    if (user && GetTokenInformation(token, TokenUser, user, length, &length) && ConvertSidToStringSidW(user->User.Sid, &sid)) {
        wchar_t sddl[256];
        if (SUCCEEDED(StringCchPrintfW(sddl, ARRAYSIZE(sddl), L"D:P(A;;GRGW;;;%s)", sid)))
            ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, &descriptor, nullptr);
        LocalFree(sid);
    }
    if (user) HeapFree(GetProcessHeap(), 0, user);
    CloseHandle(token);
    return descriptor;
}

DWORD WINAPI serve(void*) {
    if (!bind_vendor()) return 1;
    const DWORD length = GetModuleFileNameW(nullptr, work_path, ARRAYSIZE(work_path));
    if (!length || length >= ARRAYSIZE(work_path)) return 2;
    for (int depth = 0; depth < 3; ++depth) {
        auto* last = wcsrchr(work_path, L'\\');
        if (!last) return 2;
        *last = 0;
    }
    if (FAILED(StringCchCatW(work_path, ARRAYSIZE(work_path), L"\\work"))) return 2;
    initialize_message = RegisterWindowMessageW(L"DmineAgent.Initialize.v2");
    execute_message = RegisterWindowMessageW(L"DmineAgent.Execute.v2");
    initialized = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!initialized || !initialize_message || !execute_message) return 3;
    HHOOK bootstrap = SetWindowsHookExW(WH_GETMESSAGE, attach_on_ui, self, load_thread);
    if (!bootstrap) return 4;
    bool ready = false;
    for (unsigned attempt = 0; attempt < 80 && !ready; ++attempt) {
        PostThreadMessageW(load_thread, initialize_message, 0, 0);
        ready = WaitForSingleObject(initialized, 125) == WAIT_OBJECT_0;
    }
    UnhookWindowsHookEx(bootstrap);
    CloseHandle(initialized);
    if (!ready) return 5;
    PSECURITY_DESCRIPTOR descriptor = owner_only();
    if (!descriptor) return 6;
    wchar_t name[96];
    StringCchPrintfW(name, ARRAYSIZE(name), L"\\\\.\\pipe\\dmine_bridge_%lu", GetCurrentProcessId());
    SECURITY_ATTRIBUTES security = {sizeof(security), descriptor, FALSE};
    HANDLE pipe = CreateNamedPipeW(name, PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS, 1, sizeof(Reply), sizeof(Request), 0, &security);
    LocalFree(descriptor);
    if (pipe == INVALID_HANDLE_VALUE) return 7;
    while (true) {
        if (ConnectNamedPipe(pipe, nullptr) || GetLastError() == ERROR_PIPE_CONNECTED) {
            Request request = {};
            DWORD received = 0;
            if (ReadFile(pipe, &request, sizeof(request), &received, nullptr) && received == sizeof(request)) {
                Reply reply = {};
                handle_request(request, reply);
                if (emit(pipe, &reply, sizeof(reply))) FlushFileBuffers(pipe);
            }
        }
        DisconnectNamedPipe(pipe);
    }
}
}

BOOL WINAPI DllMain(HINSTANCE module, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(module);
        self = module;
        load_thread = GetCurrentThreadId();
        // No waits or vendor calls while the process loader lock is held.
        if (HANDLE thread = CreateThread(nullptr, 0, serve, nullptr, 0, nullptr)) CloseHandle(thread);
    }
    return TRUE;
}
