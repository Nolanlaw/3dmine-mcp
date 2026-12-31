#pragma once

struct CaptureSurface {
    HWND window;
    HDC src, copy;
    HBITMAP bitmap = nullptr;
    HGDIOBJ previous = nullptr;

    explicit CaptureSurface(HWND target)
        : window(target), src(GetDC(window)), copy(src ? CreateCompatibleDC(src) : nullptr) {}
    CaptureSurface(const CaptureSurface&) = delete;
    CaptureSurface& operator=(const CaptureSurface&) = delete;
    ~CaptureSurface() {
        if (previous) SelectObject(copy, previous);
        if (bitmap) DeleteObject(bitmap);
        if (copy) DeleteDC(copy);
        if (src) ReleaseDC(window, src);
    }

    bool read(BITMAPINFO& info, void*& pixels) {
        if (!copy) return false;
        bitmap = CreateDIBSection(src, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
        if (!bitmap) return false;
        previous = SelectObject(copy, bitmap);
        const auto& header = info.bmiHeader;
        if (!previous || !BitBlt(copy, 0, 0, header.biWidth, -header.biHeight, src, 0, 0, SRCCOPY)) return false;
        GdiFlush();
        return true;
    }
};

bool save_capture(const wchar_t* path, const BITMAPINFOHEADER& header, const void* pixels, DWORD bytes) {
    auto* data = static_cast<const DWORD*>(pixels);
    bool varied = false;
    for (DWORD index = 1; index < bytes / 4 && !varied; ++index)
        varied = ((data[index] ^ data[0]) & 0xffffff) != 0;
    wchar_t partial[MAX_PATH];
    if (!varied || FAILED(StringCchPrintfW(partial, ARRAYSIZE(partial), L"%s.part", path))) return false;
    HANDLE file = CreateFileW(partial, GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return false;
    const DWORD offset = sizeof(BITMAPFILEHEADER) + sizeof(header);
    BITMAPFILEHEADER bmp = {0x4d42, offset + bytes, 0, 0, offset};
    bool ok = emit(file, &bmp, sizeof(bmp)) && emit(file, &header, sizeof(header)) &&
              emit(file, pixels, bytes) && FlushFileBuffers(file);
    CloseHandle(file);
    ok = ok && MoveFileExW(partial, path, MOVEFILE_WRITE_THROUGH);
    if (!ok) DeleteFileW(partial);
    return ok;
}

bool capture(const wchar_t* path) {
    auto* view = get_view();
    if (!view || !get_view_window || !force_update) return false;
    HWND window = get_view_window(view);
    if (!IsChild(frame, window) || !IsWindowVisible(window)) return false;
    force_update(view);
    RECT rect;
    if (!GetClientRect(window, &rect) || rect.right < 16 || rect.bottom < 16 ||
        rect.right > 4096 || rect.bottom > 4096) return false;
    CaptureSurface surface(window);
    BITMAPINFO info = {};
    auto& header = info.bmiHeader;
    header.biSize = sizeof(header);
    header.biWidth = rect.right;
    header.biHeight = -rect.bottom;
    header.biPlanes = 1;
    header.biBitCount = 32;
    DWORD bytes = static_cast<DWORD>(rect.right * rect.bottom * 4);
    void* pixels = nullptr;
    return surface.read(info, pixels) && save_capture(path, header, pixels, bytes);
}
