#include "hpcmd/app/prometheus_logger.hpp"

#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "hpcmd/app/prometheus_ui.hpp"
#include "hpcmd/core/version.hpp"

namespace hpcmd::app {
namespace {

[[nodiscard]] std::string level_name(LogLevel level) {
    switch (level) {
        case LogLevel::kWarning:
            return "WARN";
        case LogLevel::kError:
            return "ERROR";
        case LogLevel::kDebug:
            return "DEBUG";
        case LogLevel::kInfo:
        default:
            return "INFO";
    }
}

}  // namespace

void PrometheusLogger::attach_file(const std::filesystem::path& path) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (path.empty()) {
        return;
    }

    const std::filesystem::path resolved = std::filesystem::absolute(path).lexically_normal();
    const auto parent = resolved.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }

    file_.open(resolved, std::ios::out | std::ios::trunc);
    if (!file_.is_open()) {
        throw std::runtime_error("Unable to open log file: " + resolved.string());
    }
    log_path_ = resolved;
}

bool PrometheusLogger::has_file() const noexcept {
    return file_.is_open();
}

const std::filesystem::path& PrometheusLogger::log_path() const noexcept {
    return log_path_;
}

void PrometheusLogger::begin_session(std::string_view command_name, std::string_view build_number) {
    const std::string_view selected_build =
        build_number.empty() ? hpcmd::core::kProjectBuildNumber : build_number;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (file_.is_open()) {
            PrometheusUI::write_logo_art_log(file_);
            file_ << "  " << hpcmd::core::kProjectTagline << "\n";
            file_ << "  ====================================\n\n";
            file_ << "[" << now_string() << "] [INFO ] Session started\n";
            file_ << "[" << now_string() << "] [INFO ] Command: " << command_name << "\n";
            file_ << "[" << now_string() << "] [INFO ] Version: " << hpcmd::core::kProjectVersion
                  << "\n";
            file_ << "[" << now_string() << "] [INFO ] Build: " << selected_build << "\n";
            file_.flush();
        }
    }

    info(std::string(hpcmd::core::kProjectName) + " " +
         std::string(hpcmd::core::kProjectVersion) + " build=" +
         std::string(selected_build) + " | command=" +
         std::string(command_name));
    if (has_file()) {
        info("Log file: " + log_path_.string());
    }
}

void PrometheusLogger::section(std::string_view title) {
    PrometheusUI::print_module_header(std::string(title));
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_ << "\n============================================================\n";
        file_ << "[ " << title << " ]\n";
        file_ << "============================================================\n";
        file_.flush();
    }
}

void PrometheusLogger::info(std::string_view message) {
    log(LogLevel::kInfo, message);
}

void PrometheusLogger::warning(std::string_view message) {
    log(LogLevel::kWarning, message);
}

void PrometheusLogger::error(std::string_view message) {
    log(LogLevel::kError, message);
}

void PrometheusLogger::debug(std::string_view message) {
    log(LogLevel::kDebug, message);
}

void PrometheusLogger::status(std::string_view message) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        std::ostringstream line;
        line << "[" << now_string() << "] [STATUS] " << message;
        write_file_line(line.str());
    }
}

void PrometheusLogger::blank() {
    std::lock_guard<std::mutex> lock(mutex_);
    std::cout << '\n';
    if (file_.is_open()) {
        file_ << '\n';
        file_.flush();
    }
}

void PrometheusLogger::key_value_string(std::string_view key, std::string_view value) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::cout << "  " << std::left << std::setw(20) << key << " : " << value << '\n';
        if (file_.is_open()) {
            file_ << "  " << std::left << std::setw(20) << key << " : " << value << '\n';
            file_.flush();
        }
    }
}

void PrometheusLogger::log(LogLevel level, std::string_view message) {
    std::lock_guard<std::mutex> lock(mutex_);
    write_console(level, message);
    if (file_.is_open()) {
        std::ostringstream line;
        line << "[" << now_string() << "] [" << std::setw(5) << std::left << level_name(level)
             << "] " << message;
        write_file_line(line.str());
    }
}

void PrometheusLogger::write_console(LogLevel level, std::string_view message) {
    switch (level) {
        case LogLevel::kWarning:
            PrometheusUI::print_warning(std::string(message));
            break;
        case LogLevel::kError:
            PrometheusUI::print_error(std::string(message));
            break;
        case LogLevel::kDebug:
            PrometheusUI::print_info(std::string("[debug] ") + std::string(message));
            break;
        case LogLevel::kInfo:
        default:
            PrometheusUI::print_info(std::string(message));
            break;
    }
}

void PrometheusLogger::write_file_line(std::string_view line) {
    if (!file_.is_open()) {
        return;
    }
    file_ << line << '\n';
    file_.flush();
}

std::string PrometheusLogger::now_string() const {
    const auto now = std::chrono::system_clock::now();
    const std::time_t clock = std::chrono::system_clock::to_time_t(now);
    std::tm tm_value{};
#if defined(_WIN32)
    localtime_s(&tm_value, &clock);
#else
    localtime_r(&clock, &tm_value);
#endif
    std::ostringstream stream;
    stream << std::put_time(&tm_value, "%Y-%m-%d %H:%M:%S");
    return stream.str();
}

}  // namespace hpcmd::app
