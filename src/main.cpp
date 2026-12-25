#include "core/Application.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

bool isHeadlessMode() {
#ifdef _WIN32
    if (__argc > 1 && __argv != nullptr) {
        for (int i = 1; i < __argc; ++i) {
            if (__argv[i] != nullptr && std::strcmp(__argv[i], "--headless-verify") == 0) {
                return true;
            }
        }
    }
#endif
    return false;
}

} // namespace

int main() {
    try {
        wt::Application app;
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
#ifdef _WIN32
        if (!isHeadlessMode()) {
            MessageBoxA(nullptr, e.what(), "WindTunnel - Fatal Error", MB_OK | MB_ICONERROR);
        }
#endif
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
