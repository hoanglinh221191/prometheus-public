#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace hpcmd::core {
namespace detail {

consteval std::array<char, 2> build_month_digits(std::string_view month) {
    if (month == "Jan") {
        return {'0', '1'};
    }
    if (month == "Feb") {
        return {'0', '2'};
    }
    if (month == "Mar") {
        return {'0', '3'};
    }
    if (month == "Apr") {
        return {'0', '4'};
    }
    if (month == "May") {
        return {'0', '5'};
    }
    if (month == "Jun") {
        return {'0', '6'};
    }
    if (month == "Jul") {
        return {'0', '7'};
    }
    if (month == "Aug") {
        return {'0', '8'};
    }
    if (month == "Sep") {
        return {'0', '9'};
    }
    if (month == "Oct") {
        return {'1', '0'};
    }
    if (month == "Nov") {
        return {'1', '1'};
    }
    return {'1', '2'};
}

consteval std::array<char, 9> make_build_number(std::string_view build_date) {
    const auto month = build_month_digits(build_date.substr(0, 3));
    return {
        build_date[7],
        build_date[8],
        build_date[9],
        build_date[10],
        month[0],
        month[1],
        build_date[4] == ' ' ? '0' : build_date[4],
        build_date[5],
        '\0'};
}

inline constexpr auto kProjectBuildNumberStorage = make_build_number(__DATE__);

}  // namespace detail

inline constexpr std::string_view kProjectName = "PROMETHEUS";
inline constexpr std::string_view kExecutableName = "prometheus";
inline constexpr std::string_view kProjectTagline =
    "Parallel Replica-exchange Optimized Molecular Engine for THErmodynamics of Unstructured Systems";
inline constexpr std::string_view kProjectVersion = "0.1.0";
inline constexpr std::string_view kProjectBuildNumber{
    detail::kProjectBuildNumberStorage.data(),
    detail::kProjectBuildNumberStorage.size() - 1};
inline constexpr std::size_t kAlignmentBytes = 32;
inline constexpr std::size_t kAvx2DoubleLaneCount = 4;
inline constexpr std::size_t kAvx512DoubleLaneCount = 8;
inline constexpr std::size_t kMaxSimdDoubleLaneCount = kAvx512DoubleLaneCount;

}  // namespace hpcmd::core
