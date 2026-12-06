#pragma once

#include <string>
#include <vector>

#include "STCC/csr.hpp"
#include "STCC/dual_bittcf.hpp"

namespace STCC {

enum class FormatVersion : uint32_t {
  V1 = 1,
  V2 = 2,
};

struct FormatValidationResult {
  bool ok = true;
  std::vector<std::string> errors;

  std::string message() const;
};

FormatValidationResult validate_dual_bittcf(const DualBitTCF& format,
                                            const CSRMatrix* source = nullptr,
                                            bool require_exact_coverage = false);

void save_dual_bittcf(const DualBitTCF& format, const std::string& path,
                      FormatVersion version = FormatVersion::V2);
DualBitTCF load_dual_bittcf(const std::string& path);

}  // namespace STCC
