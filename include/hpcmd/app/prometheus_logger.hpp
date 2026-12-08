#pragma once

#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>

namespace hpcmd::app {

enum class LogLevel {
    kInfo,
    kWarning,
    kError,
    kDebug,
};

class PrometheusLogger {
public:
    PrometheusLogger() = default;

    void attach_file(const std::filesystem::path& path);
    [[nodiscard]] bool has_file() const noexcept;
    [[nodiscard]] const std::filesystem::path& log_path() const noexcept;

    void begin_session(std::string_view command_name, std::string_view build_number);
    void section(std::string_view title);
    void info(std::string_view message);
    void warning(std::string_view message);
    void error(std::string_view message);
    void debug(std::string_view message);
    void status(std::string_view message);
    void blank();

    template <typename T>
    void key_value(std::string_view key, const T& value) {
        key_value_string(key, to_string(value));
    }

    void key_value_string(std::string_view key, std::string_view value);

private:
    void log(LogLevel level, std::string_view message);
    void write_console(LogLevel level, std::string_view message);
    void write_file_line(std::string_view line);
    [[nodiscard]] std::string now_string() const;

    template <typename T>
    static std::string to_string(const T& value) {
        std::ostringstream stream;
        stream << value;
        return stream.str();
    }

    std::ofstream file_;
    std::filesystem::path log_path_{};
    std::mutex mutex_{};
};

}  // namespace hpcmd::app
