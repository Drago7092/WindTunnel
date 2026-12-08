#include "core/Application.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>

int main() {
    try {
        wt::Application app;
        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Fatal error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
