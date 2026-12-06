#include "STCC/csr.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace STCC {
namespace {

std::string lower_copy(std::string text) {
  for (char& ch : text) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return text;
}

struct Entry {
  int row = 0;
  int col = 0;
  float value = 0.0F;
};

struct ColValue {
  int col = 0;
  float value = 0.0F;
};

CSRMatrix entries_to_csr(int rows, int cols, std::vector<Entry> entries, std::string name) {
  std::sort(entries.begin(), entries.end(), [](const Entry& lhs, const Entry& rhs) {
    return std::tie(lhs.row, lhs.col) < std::tie(rhs.row, rhs.col);
  });

  std::vector<Entry> coalesced;
  coalesced.reserve(entries.size());
  for (const Entry& entry : entries) {
    if (!coalesced.empty() && coalesced.back().row == entry.row &&
        coalesced.back().col == entry.col) {
      coalesced.back().value += entry.value;
    } else {
      coalesced.push_back(entry);
    }
  }

  CSRMatrix csr;
  csr.rows = rows;
  csr.cols = cols;
  csr.nnz = static_cast<int64_t>(coalesced.size());
  csr.name = std::move(name);
  csr.row_ptr.assign(static_cast<size_t>(rows) + 1, 0);
  csr.col_idx.resize(coalesced.size());
  csr.values.resize(coalesced.size());

  for (const Entry& entry : coalesced) {
    ++csr.row_ptr[static_cast<size_t>(entry.row) + 1];
  }
  for (int row = 0; row < rows; ++row) {
    csr.row_ptr[static_cast<size_t>(row) + 1] += csr.row_ptr[static_cast<size_t>(row)];
  }

  std::vector<int> cursor = csr.row_ptr;
  for (const Entry& entry : coalesced) {
    const int offset = cursor[entry.row]++;
    csr.col_idx[offset] = entry.col;
    csr.values[offset] = entry.value;
  }
  return csr;
}

void parse_matrix_market_header(std::ifstream& input, const std::string& path, bool* pattern,
                                bool* symmetric, int* rows, int* cols, int64_t* declared_nnz) {
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("empty MatrixMarket file: " + path);
  }

  std::istringstream banner(line);
  std::string magic;
  std::string object;
  std::string format;
  std::string field;
  std::string symmetry;
  banner >> magic >> object >> format >> field >> symmetry;
  if (lower_copy(magic) != "%%matrixmarket" || lower_copy(object) != "matrix" ||
      lower_copy(format) != "coordinate") {
    throw std::runtime_error("only MatrixMarket coordinate matrices are supported: " + path);
  }

  field = lower_copy(field);
  symmetry = lower_copy(symmetry);
  *pattern = field == "pattern";
  *symmetric = symmetry == "symmetric" || symmetry == "hermitian";

  do {
    if (!std::getline(input, line)) {
      throw std::runtime_error("missing MatrixMarket size line: " + path);
    }
  } while (line.empty() || line[0] == '%');

  std::istringstream size_line(line);
  size_line >> *rows >> *cols >> *declared_nnz;
  if (*rows <= 0 || *cols <= 0 || *declared_nnz < 0) {
    throw std::runtime_error("invalid MatrixMarket dimensions: " + path);
  }
}

}  // namespace

CSRMatrix make_toy_matrix(const std::string& kind) {
  if (kind == "powerlaw") {
    return entries_to_csr(
        6, 12,
        {{0, 0, 1.0F}, {0, 1, 2.0F}, {0, 2, 3.0F}, {0, 5, 1.0F},
         {0, 8, 2.0F}, {0, 11, 1.0F}, {1, 3, 1.0F}, {2, 4, 1.0F},
         {3, 0, 1.0F}, {3, 7, 2.0F}, {4, 9, 1.0F}, {5, 10, 1.0F}},
        "toy_powerlaw");
  }

  if (kind == "regular") {
    return entries_to_csr(
        6, 8,
        {{0, 0, 1.0F}, {0, 3, 2.0F}, {1, 1, 1.0F}, {1, 4, 2.0F},
         {2, 2, 1.0F}, {2, 5, 2.0F}, {3, 3, 1.0F}, {3, 6, 2.0F},
         {4, 0, 1.0F}, {4, 7, 2.0F}, {5, 1, 1.0F}, {5, 6, 2.0F}},
        "toy_regular");
  }

  if (kind == "matching") {
    return entries_to_csr(
        40, 16,
        {{0, 0, 1.0F},   {0, 3, 1.0F},   {1, 1, 1.0F},   {1, 5, 1.0F},
         {2, 2, 1.0F},   {2, 6, 1.0F},   {3, 4, 1.0F},   {3, 7, 1.0F},
         {16, 0, 1.0F},  {16, 4, 1.0F},  {17, 1, 1.0F},  {17, 5, 1.0F},
         {18, 2, 1.0F},  {18, 6, 1.0F},  {19, 3, 1.0F},  {19, 7, 1.0F},
         {32, 8, 1.0F},  {32, 10, 1.0F}, {33, 9, 1.0F},  {33, 11, 1.0F},
         {34, 12, 1.0F}, {34, 14, 1.0F}, {35, 13, 1.0F}, {35, 15, 1.0F}},
        "toy_matching");
  }

  if (kind == "sptc") {
    std::vector<Entry> entries;
    for (int row = 0; row < 16; ++row) {
      for (int group = 0; group < 4; ++group) {
        const int col_base = group * 4;
        entries.push_back({row, col_base + ((row + group) % 4), 1.0F});
        entries.push_back({row, col_base + ((row + group + 2) % 4), -0.5F});
      }
    }
    return entries_to_csr(16, 16, std::move(entries), "toy_sptc");
  }

  if (kind == "balance") {
    return entries_to_csr(
        12, 32,
        {{0, 0, 1.0F},   {0, 1, 1.0F},   {0, 2, 1.0F},   {0, 3, 1.0F},
         {0, 4, 1.0F},   {0, 5, 1.0F},   {0, 6, 1.0F},   {0, 7, 1.0F},
         {0, 8, 1.0F},   {0, 9, 1.0F},   {0, 10, 1.0F},  {0, 11, 1.0F},
         {0, 12, 1.0F},  {0, 13, 1.0F},  {0, 14, 1.0F},  {0, 15, 1.0F},
         {0, 16, 1.0F},  {0, 17, 1.0F},  {0, 18, 1.0F},  {0, 19, 1.0F},
         {0, 20, 1.0F},  {0, 21, 1.0F},  {0, 22, 1.0F},  {0, 23, 1.0F},
         {1, 0, 1.0F},   {1, 1, 1.0F},   {1, 2, 1.0F},   {1, 3, 1.0F},
         {1, 4, 1.0F},   {1, 5, 1.0F},   {1, 6, 1.0F},   {1, 7, 1.0F},
         {1, 8, 1.0F},   {1, 9, 1.0F},   {1, 10, 1.0F},  {1, 11, 1.0F},
         {2, 0, 1.0F},   {2, 1, 1.0F},   {2, 2, 1.0F},   {2, 3, 1.0F},
         {2, 4, 1.0F},   {2, 5, 1.0F},   {2, 6, 1.0F},   {2, 7, 1.0F},
         {3, 0, 1.0F},   {3, 1, 1.0F},   {3, 2, 1.0F},   {3, 3, 1.0F},
         {4, 4, 1.0F},   {4, 5, 1.0F},   {4, 6, 1.0F},   {4, 7, 1.0F},
         {5, 8, 1.0F},   {5, 9, 1.0F},   {6, 10, 1.0F},  {7, 11, 1.0F},
         {8, 12, 1.0F},  {9, 13, 1.0F},  {10, 14, 1.0F}, {11, 15, 1.0F}},
        "toy_balance");
  }

  return entries_to_csr(
      5, 10,
      {{0, 0, 1.0F}, {0, 3, -2.0F}, {1, 2, 0.5F}, {1, 9, 1.0F},
       {2, 4, 3.0F}, {3, 1, 1.5F}, {3, 5, -1.0F}, {3, 7, 2.0F},
       {4, 8, 1.0F}},
      "toy_irregular");
}

DenseMatrix make_deterministic_dense(int rows, int cols) {
  DenseMatrix dense;
  dense.rows = rows;
  dense.cols = cols;
  dense.values.resize(static_cast<size_t>(rows) * cols);
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int hash = (row * 131 + col * 17 + 7) % 29;
      dense.values[static_cast<size_t>(row) * cols + col] =
          static_cast<float>(hash - 14) / 13.0F;
    }
  }
  return dense;
}

CSRMatrix read_matrix_market(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to open MatrixMarket file: " + path);
  }

  bool pattern = false;
  bool symmetric = false;
  int rows = 0;
  int cols = 0;
  int64_t declared_nnz = 0;
  parse_matrix_market_header(input, path, &pattern, &symmetric, &rows, &cols, &declared_nnz);

  std::string line;
  std::vector<Entry> entries;
  entries.reserve(static_cast<size_t>(declared_nnz) * (symmetric ? 2 : 1));
  for (int64_t i = 0; i < declared_nnz; ++i) {
    if (!std::getline(input, line)) {
      throw std::runtime_error("MatrixMarket ended before all entries were read: " + path);
    }
    if (line.empty() || line[0] == '%') {
      --i;
      continue;
    }

    std::istringstream entry_line(line);
    int row = 0;
    int col = 0;
    float value = 1.0F;
    entry_line >> row >> col;
    if (!pattern) {
      entry_line >> value;
    }
    --row;
    --col;
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
      throw std::runtime_error("MatrixMarket entry out of bounds: " + path);
    }
    entries.push_back({row, col, value});
    if (symmetric && row != col) {
      entries.push_back({col, row, value});
    }
  }

  return entries_to_csr(rows, cols, std::move(entries), path);
}

CSRMatrix read_matrix_market_fast(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to open MatrixMarket file: " + path);
  }

  bool pattern = false;
  bool symmetric = false;
  int rows = 0;
  int cols = 0;
  int64_t declared_nnz = 0;
  parse_matrix_market_header(input, path, &pattern, &symmetric, &rows, &cols, &declared_nnz);
  const int64_t max_expanded_nnz = declared_nnz * (symmetric ? 2 : 1);
  if (max_expanded_nnz > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("fast MatrixMarket reader requires nnz to fit int offsets: " + path);
  }

  std::vector<int> row_ids;
  row_ids.reserve(static_cast<size_t>(max_expanded_nnz));
  std::vector<int> col_idx;
  col_idx.reserve(static_cast<size_t>(max_expanded_nnz));
  std::vector<float> values;
  values.reserve(static_cast<size_t>(max_expanded_nnz));

  std::string line;
  for (int64_t i = 0; i < declared_nnz; ++i) {
    if (!std::getline(input, line)) {
      throw std::runtime_error("MatrixMarket ended before all entries were read: " + path);
    }
    if (line.empty() || line[0] == '%') {
      --i;
      continue;
    }

    std::istringstream entry_line(line);
    int row = 0;
    int col = 0;
    float value = 1.0F;
    entry_line >> row >> col;
    if (!pattern) {
      entry_line >> value;
    }
    --row;
    --col;
    if (row < 0 || row >= rows || col < 0 || col >= cols) {
      throw std::runtime_error("MatrixMarket entry out of bounds: " + path);
    }
    row_ids.push_back(row);
    col_idx.push_back(col);
    values.push_back(value);
    if (symmetric && row != col) {
      row_ids.push_back(col);
      col_idx.push_back(row);
      values.push_back(value);
    }
  }

  CSRMatrix csr;
  csr.rows = rows;
  csr.cols = cols;
  csr.name = path;
  csr.row_ptr.assign(static_cast<size_t>(rows) + 1, 0);
  const int64_t expanded_nnz = static_cast<int64_t>(row_ids.size());
  csr.col_idx.resize(static_cast<size_t>(expanded_nnz));
  csr.values.resize(static_cast<size_t>(expanded_nnz));

  for (const int row : row_ids) {
    ++csr.row_ptr[static_cast<size_t>(row) + 1];
  }
  for (int row = 0; row < rows; ++row) {
    csr.row_ptr[static_cast<size_t>(row) + 1] += csr.row_ptr[static_cast<size_t>(row)];
  }

  std::vector<int> cursor = csr.row_ptr;
  for (int64_t entry = 0; entry < expanded_nnz; ++entry) {
    const int row = row_ids[static_cast<size_t>(entry)];
    const int offset = cursor[static_cast<size_t>(row)]++;
    csr.col_idx[static_cast<size_t>(offset)] = col_idx[static_cast<size_t>(entry)];
    csr.values[static_cast<size_t>(offset)] = values[static_cast<size_t>(entry)];
  }

  std::vector<int> compact_row_ptr(static_cast<size_t>(rows) + 1, 0);
  std::vector<int> compact_col_idx;
  std::vector<float> compact_values;
  compact_col_idx.reserve(static_cast<size_t>(expanded_nnz));
  compact_values.reserve(static_cast<size_t>(expanded_nnz));
  std::vector<ColValue> row_values;
  for (int row = 0; row < rows; ++row) {
    row_values.clear();
    const int begin = csr.row_ptr[static_cast<size_t>(row)];
    const int end = csr.row_ptr[static_cast<size_t>(row) + 1];
    row_values.reserve(static_cast<size_t>(end - begin));
    for (int offset = begin; offset < end; ++offset) {
      row_values.push_back({csr.col_idx[static_cast<size_t>(offset)],
                            csr.values[static_cast<size_t>(offset)]});
    }
    std::sort(row_values.begin(), row_values.end(), [](const ColValue& lhs, const ColValue& rhs) {
      return lhs.col < rhs.col;
    });
    for (const ColValue& value : row_values) {
      if (!compact_col_idx.empty() &&
          compact_row_ptr[static_cast<size_t>(row)] <
              static_cast<int>(compact_col_idx.size()) &&
          compact_col_idx.back() == value.col) {
        compact_values.back() += value.value;
      } else {
        compact_col_idx.push_back(value.col);
        compact_values.push_back(value.value);
      }
    }
    compact_row_ptr[static_cast<size_t>(row) + 1] =
        static_cast<int>(compact_col_idx.size());
  }

  csr.row_ptr = std::move(compact_row_ptr);
  csr.col_idx = std::move(compact_col_idx);
  csr.values = std::move(compact_values);
  csr.nnz = static_cast<int64_t>(csr.col_idx.size());
  return csr;
}

}  // namespace STCC
