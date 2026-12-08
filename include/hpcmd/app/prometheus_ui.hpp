#pragma once

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <ostream>
#include <sstream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace hpcmd::app::PrometheusUI {

inline bool& console_configured() {
    static bool value = false;
    return value;
}

inline bool& progress_line_active() {
    static bool value = false;
    return value;
}

inline std::chrono::steady_clock::time_point& last_progress_render_time() {
    static std::chrono::steady_clock::time_point value{};
    return value;
}

inline void ensure_console_ready() {
#if defined(_WIN32)
    if (console_configured()) {
        return;
    }

    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    const HANDLE stdout_handle = GetStdHandle(STD_OUTPUT_HANDLE);
    if (stdout_handle != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(stdout_handle, &mode) != 0) {
            SetConsoleMode(stdout_handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }

    const HANDLE stderr_handle = GetStdHandle(STD_ERROR_HANDLE);
    if (stderr_handle != INVALID_HANDLE_VALUE) {
        DWORD mode = 0;
        if (GetConsoleMode(stderr_handle, &mode) != 0) {
            SetConsoleMode(stderr_handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
        }
    }

    console_configured() = true;
#endif
}

inline bool should_render_progress(bool force = false) {
    using clock = std::chrono::steady_clock;
    constexpr auto kProgressRefresh = std::chrono::milliseconds(500);

    auto& last = last_progress_render_time();
    const auto now = clock::now();
    if (force || last.time_since_epoch().count() == 0 || now - last >= kProgressRefresh) {
        last = now;
        return true;
    }
    return false;
}

inline void prepare_message_line(std::ostream& out) {
    ensure_console_ready();
    if (!progress_line_active()) {
        return;
    }
    out << "\n\r\033[K";
    progress_line_active() = false;
}

inline std::string clamp_display_text(const std::string& text, std::size_t max_width) {
    if (text.size() <= max_width) {
        return text;
    }
    if (max_width <= 3) {
        return text.substr(0, max_width);
    }
    return text.substr(0, max_width - 3) + "...";
}

inline void write_logo_art(std::ostream& out) {
    out << "\033[1;33m"
        << "  ██████╗ ██████╗  ██████╗ ███╗   ███╗███████╗████████╗██╗  ██╗███████╗██╗   ██╗███████╗\n"
        << "  ██╔══██╗██╔══██╗██╔═══██╗████╗ ████║██╔════╝╚══██╔══╝██║  ██║██╔════╝██║   ██║██╔════╝\n"
        << "\033[1;31m"
        << "  ██████╔╝██████╔╝██║   ██║██╔████╔██║█████╗     ██║   ███████║█████╗  ██║   ██║███████╗\n"
        << "  ██╔═══╝ ██╔══██╗██║   ██║██║╚██╔╝██║██╔══╝     ██║   ██╔══██║██╔══╝  ██║   ██║╚════██║\n"
        << "\033[0;31m"
        << "  ██║     ██║  ██║╚██████╔╝██║ ╚═╝ ██║███████╗   ██║   ██║  ██║███████╗╚██████╔╝███████║\n"
        << "  ╚═╝     ╚═╝  ╚═╝ ╚═════╝ ╚═╝     ╚═╝╚══════╝   ╚═╝   ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚══════╝\n"
        << "\033[1;36m"
        << "                                                    ██████╗  ██████╗ ██████╗  ██████╗\n"
        << "                                                    ╚════██╗██╔═████╗╚════██╗██╔════╝\n"
        << "                                                     █████╔╝██║██╔██║ █████╔╝███████╗\n"
        << "                                                    ██╔═══╝ ████╔╝██║██╔═══╝ ██╔═══██╗\n"
        << "                                                    ███████╗╚██████╔╝███████╗╚██████╔╝\n"
        << "                                                    ╚══════╝ ╚═════╝ ╚══════╝ ╚═════╝\n"
        << "\033[0m";
}

inline void write_logo_art_log(std::ostream& out) {
    out << "  _____  _____   ____  __  __ ______ _______ _    _ ______ _    _  _____          ___   ___   ___   __ \n";
    out << " |  __ \\|  __ \\ / __ \\|  \\/  |  ____|__   __| |  | |  ____| |  | |/ ____|        |__ \\ / _ \\ |__ \\ / / \n";
    out << " | |__) | |__) | |  | | \\  / | |__     | |  | |__| | |__  | |  | | (___             ) | | | |   ) / /_ \n";
    out << " |  ___/|  _  /| |  | | |\\/| |  __|    | |  |  __  |  __| | |  | |\\___ \\           / /| | | |  / / '_ \\ \n";
    out << " | |    | | \\ \\| |__| | |  | | |____   | |  | |  | | |____| |__| |____) |        / /_| |_| | / /| (_) |\n";
    out << " |_|    |_|  \\_\\\\____/|_|  |_|______|  |_|  |_|  |_|______|\\____/|_____/        |____|\\___/ |____|\\___/\n";
}

inline void print_logo() {
    prepare_message_line(std::cout);
    std::cout << "\n";
    write_logo_art(std::cout);
    std::cout << "  \033[1;33mParallel Replica-exchange Optimized Molecular Engine for THErmodynamics of Unstructured Systems\033[0m\n";
    std::cout << "  \033[1;32m========================================================================================\033[0m\n\n";
}

inline void print_module_header(const std::string& header_name) {
    prepare_message_line(std::cout);
    std::cout << "\n\033[1;35m>>> " << header_name << " <<<\033[0m\n";
}

inline void print_info(const std::string& message) {
    prepare_message_line(std::cout);
    std::cout << "\033[1;36m[PROMETHEUS]\033[0m " << message << '\n';
}

inline void print_warning(const std::string& message) {
    prepare_message_line(std::cout);
    std::cout << "\033[1;33m[PROMETHEUS warning]\033[0m " << message << '\n';
}

inline void print_error(const std::string& message) {
    prepare_message_line(std::cerr);
    std::cerr << "\033[1;31m[PROMETHEUS error]\033[0m " << message << '\n';
}

inline void show_progress_exact(
    const std::string& module_name,
    std::size_t completed,
    std::size_t total,
    const std::string& status_text = {},
    bool force_render = false) {
    ensure_console_ready();
    if (total == 0 || !should_render_progress(force_render || completed >= total)) {
        return;
    }

    progress_line_active() = true;
    const float progress =
        static_cast<float>(std::min(completed, total)) / static_cast<float>(total);
    const int bar_width = 28;
    const std::string display_name = clamp_display_text(module_name, 18);
    const std::string display_status = clamp_display_text(status_text, 40);

    std::cout << "\r\033[1;36m[PROMETHEUS]\033[0m \033[1;33m" << std::setw(18) << std::left
              << display_name << "\033[0m [";

    const int pos = static_cast<int>(bar_width * progress);
    for (int i = 0; i < bar_width; ++i) {
        if (i < pos) {
            std::cout << "\033[1;32m█\033[0m";
        } else if (i == pos && completed < total) {
            std::cout << "\033[1;32m▒\033[0m";
        } else {
            std::cout << ' ';
        }
    }

    std::ostringstream percent_text;
    percent_text << std::fixed << std::setprecision(1) << (static_cast<double>(progress) * 100.0);
    std::cout << "] " << std::setw(5) << std::right << percent_text.str();
    if (!display_status.empty()) {
        std::cout << "% | " << display_status;
    } else {
        std::cout << "%";
    }
    std::cout << "\033[K" << std::flush;

    if (completed >= total) {
        std::cout << '\n';
        progress_line_active() = false;
    }
}

}  // namespace hpcmd::app::PrometheusUI
