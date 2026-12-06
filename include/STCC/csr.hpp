#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace STCC {

struct CSRMatrix {
  int rows = 0;
  int cols = 0;
  int64_t nnz = 0;
  std::vector<int> row_ptr;
  std::vector<int> col_idx;
  std::vector<float> values;
  std::string name = "unnamed";
};

struct DenseMatrix {
  int rows = 0;
  int cols = 0;
  std::vector<float> values;

  float operator()(int row, int col) const {
    return values[static_cast<size_t>(row) * cols + col];
  }
};

CSRMatrix make_toy_matrix(const std::string& kind);
DenseMatrix make_deterministic_dense(int rows, int cols);
CSRMatrix read_matrix_market(const std::string& path);
CSRMatrix read_matrix_market_fast(const std::string& path);

}  // namespace STCC
