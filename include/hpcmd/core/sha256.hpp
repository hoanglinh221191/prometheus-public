#pragma once

#include <string>
#include <string_view>

namespace hpcmd::core {

[[nodiscard]] std::string sha256_hex(std::string_view input);

}  // namespace hpcmd::core
