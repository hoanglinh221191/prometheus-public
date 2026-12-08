#include <exception>
#include <iostream>
#include <filesystem>

#include "hpcmd/app/arguments.hpp"
#include "hpcmd/app/cli.hpp"
#include "hpcmd/app/prometheus_logger.hpp"
#include "hpcmd/app/prometheus_ui.hpp"

int main(int argc, char** argv) {
    try {
        hpcmd::app::Arguments arguments{};
        auto effective_log_path = [&arguments]() {
            if (arguments.command == hpcmd::app::CommandKind::kResume &&
                !arguments.interop.restart_path.empty()) {
                const std::filesystem::path restart_input(arguments.interop.restart_path);
                const std::filesystem::path output_dir =
                    restart_input.parent_path().empty() ? std::filesystem::path(".") : restart_input.parent_path();
                return output_dir / arguments.output.log_name;
            }
            return arguments.default_log_path();
        };
        if (argc != 1) {
            const int parse_code = arguments.parse_arguments(argc, argv);
            if (parse_code == 2) {
                hpcmd::app::PrometheusUI::print_logo();
                std::cout << arguments.usage();
                return 0;
            }
            if (parse_code != 0) {
                return parse_code;
            }
            hpcmd::app::PrometheusLogger logger;
            logger.attach_file(effective_log_path());
            return hpcmd::app::run_cli(arguments, logger);
        }

        const int file_code = arguments.parse_arg_file();
        if (file_code == 0) {
            hpcmd::app::PrometheusLogger logger;
            logger.attach_file(effective_log_path());
            return hpcmd::app::run_cli(arguments, logger);
        }
        if (file_code == 2) {
            hpcmd::app::PrometheusUI::print_logo();
            std::cout << arguments.usage();
            return 0;
        }

        hpcmd::app::PrometheusUI::print_logo();
        std::cout << arguments.usage();
        return 0;
    } catch (const std::exception& exception) {
        hpcmd::app::PrometheusUI::print_error(exception.what());
        return 1;
    }
}
