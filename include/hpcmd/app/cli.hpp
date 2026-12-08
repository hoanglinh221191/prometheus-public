#pragma once

#include <string>

#include "hpcmd/app/arguments.hpp"
#include "hpcmd/app/prometheus_logger.hpp"

namespace hpcmd::app {

[[nodiscard]] std::string usage();
int run_cli(const Arguments& arguments, PrometheusLogger& logger);

}  // namespace hpcmd::app
