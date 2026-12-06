#include <cmath>
#include <fstream>
#include <iostream>
#include <string>

#include "STCC/csr.hpp"

namespace {

bool same_csr(const STCC::CSRMatrix& lhs, const STCC::CSRMatrix& rhs) {
  if (lhs.rows != rhs.rows || lhs.cols != rhs.cols || lhs.nnz != rhs.nnz ||
      lhs.row_ptr != rhs.row_ptr || lhs.col_idx != rhs.col_idx ||
      lhs.values.size() != rhs.values.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.values.size(); ++i) {
    if (std::abs(lhs.values[i] - rhs.values[i]) > 1.0e-6F) {
      return false;
    }
  }
  return true;
}

bool write_file(const std::string& path, const std::string& text) {
  std::ofstream out(path);
  out << text;
  return static_cast<bool>(out);
}

}  // namespace

int main() {
  const std::string general_path = "/tmp/STCC_mmio_fast_general.mtx";
  const std::string symmetric_path = "/tmp/STCC_mmio_fast_symmetric.mtx";

  if (!write_file(general_path,
                  "%%MatrixMarket matrix coordinate real general\n"
                  "% general reader equivalence fixture\n"
                  "3 4 4\n"
                  "3 4 -2.5\n"
                  "1 2 1.25\n"
                  "2 1 3\n"
                  "1 4 0.5\n")) {
    std::cerr << "failed to write " << general_path << "\n";
    return 1;
  }
  if (!write_file(symmetric_path,
                  "%%MatrixMarket matrix coordinate integer symmetric\n"
                  "% symmetric reader equivalence fixture\n"
                  "4 4 4\n"
                  "3 1 2\n"
                  "1 1 7\n"
                  "4 2 -3\n"
                  "2 2 5\n")) {
    std::cerr << "failed to write " << symmetric_path << "\n";
    return 1;
  }

  const STCC::CSRMatrix general_default = STCC::read_matrix_market(general_path);
  const STCC::CSRMatrix general_fast = STCC::read_matrix_market_fast(general_path);
  if (!same_csr(general_default, general_fast)) {
    std::cerr << "fast MatrixMarket reader differs on general fixture\n";
    return 1;
  }

  const STCC::CSRMatrix symmetric_default = STCC::read_matrix_market(symmetric_path);
  const STCC::CSRMatrix symmetric_fast = STCC::read_matrix_market_fast(symmetric_path);
  if (!same_csr(symmetric_default, symmetric_fast)) {
    std::cerr << "fast MatrixMarket reader differs on symmetric fixture\n";
    return 1;
  }

  return 0;
}
