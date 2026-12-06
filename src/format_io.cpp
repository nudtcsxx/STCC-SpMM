#include "STCC/format_io.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#include "STCC/sptc_kernel.hpp"

namespace STCC {
namespace {

constexpr std::array<char, 8> kMagic = {'S', 'T', 'C', 'C', 'D', 'B', 'F', '\0'};
constexpr uint32_t kSchemaVersionV1 = 1;
constexpr uint32_t kSchemaVersionV2 = 2;
constexpr uint32_t kEndianMarker = 0x01020304U;
constexpr uint64_t kMaxPayloadBytes = uint64_t{1} << 40U;
constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kSerializedTaskBytes = 54U;

class BinaryWriter {
 public:
  explicit BinaryWriter(const std::string& path) : out_(path, std::ios::binary) {
    if (!out_) {
      throw std::runtime_error("failed to open format output: " + path);
    }
  }

  void bytes(const void* data, size_t size) {
    out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out_) {
      throw std::runtime_error("failed while writing DualBitTCF file");
    }
    const auto* input = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
      checksum_ = (checksum_ ^ input[i]) * kFnvPrime;
    }
  }

  template <typename T>
  void scalar(const T& value) {
    static_assert(std::is_arithmetic<T>::value, "scalar requires arithmetic type");
    bytes(&value, sizeof(value));
  }

  template <typename T>
  void vector(const std::vector<T>& values) {
    static_assert(std::is_trivially_copyable<T>::value, "vector payload must be POD");
    scalar(static_cast<uint64_t>(values.size()));
    if (!values.empty()) {
      bytes(values.data(), values.size() * sizeof(T));
    }
  }

  void string(const std::string& value) {
    scalar(static_cast<uint64_t>(value.size()));
    if (!value.empty()) {
      bytes(value.data(), value.size());
    }
  }

  void finish() {
    out_.write(reinterpret_cast<const char*>(&checksum_), sizeof(checksum_));
    if (!out_) {
      throw std::runtime_error("failed to finish DualBitTCF file");
    }
  }

 private:
  std::ofstream out_;
  uint64_t checksum_ = kFnvOffset;
};

class BinaryReader {
 public:
  explicit BinaryReader(const std::string& path) : in_(path, std::ios::binary) {
    if (!in_) {
      throw std::runtime_error("failed to open format input: " + path);
    }
    in_.seekg(0, std::ios::end);
    const std::streamoff end = in_.tellg();
    if (end < static_cast<std::streamoff>(sizeof(uint64_t))) {
      throw std::runtime_error("truncated DualBitTCF file");
    }
    file_size_ = static_cast<uint64_t>(end);
    in_.seekg(0, std::ios::beg);
  }

  void bytes(void* data, size_t size) {
    if (size > file_size_ - std::min(file_size_, bytes_read_)) {
      throw std::runtime_error("truncated DualBitTCF file");
    }
    in_.read(static_cast<char*>(data), static_cast<std::streamsize>(size));
    if (!in_) {
      throw std::runtime_error("truncated DualBitTCF file");
    }
    const auto* input = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
      checksum_ = (checksum_ ^ input[i]) * kFnvPrime;
    }
    bytes_read_ += size;
  }

  template <typename T>
  T scalar() {
    static_assert(std::is_arithmetic<T>::value, "scalar requires arithmetic type");
    T value{};
    bytes(&value, sizeof(value));
    return value;
  }

  template <typename T>
  std::vector<T> vector() {
    static_assert(std::is_trivially_copyable<T>::value, "vector payload must be POD");
    const uint64_t count = scalar<uint64_t>();
    if (count > kMaxPayloadBytes / std::max<size_t>(1, sizeof(T)) ||
        count > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        count > remaining_payload_bytes() / sizeof(T)) {
      throw std::runtime_error("DualBitTCF vector length exceeds safety limit");
    }
    std::vector<T> values(static_cast<size_t>(count));
    if (!values.empty()) {
      bytes(values.data(), values.size() * sizeof(T));
    }
    return values;
  }

  std::string string() {
    const uint64_t count = scalar<uint64_t>();
    if (count > kMaxPayloadBytes ||
        count > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        count > remaining_payload_bytes()) {
      throw std::runtime_error("DualBitTCF string length exceeds safety limit");
    }
    std::string value(static_cast<size_t>(count), '\0');
    if (!value.empty()) {
      bytes(value.data(), value.size());
    }
    return value;
  }

  void verify_finish() {
    uint64_t stored = 0;
    in_.read(reinterpret_cast<char*>(&stored), sizeof(stored));
    if (!in_ || stored != checksum_) {
      throw std::runtime_error("DualBitTCF checksum mismatch");
    }
    char trailing = 0;
    if (in_.read(&trailing, 1)) {
      throw std::runtime_error("DualBitTCF file has trailing data");
    }
  }

  uint64_t remaining_payload_bytes() const {
    if (file_size_ < bytes_read_ + sizeof(uint64_t)) {
      return 0;
    }
    return file_size_ - bytes_read_ - sizeof(uint64_t);
  }

 private:
  std::ifstream in_;
  uint64_t file_size_ = 0;
  uint64_t bytes_read_ = 0;
  uint64_t checksum_ = kFnvOffset;
};

void write_task(BinaryWriter& writer, const TaskDesc& task) {
  writer.scalar(task.task_id);
  writer.scalar(task.row_base);
  writer.scalar(task.col_base);
  writer.scalar(task.value_offset);
  writer.scalar(task.meta_offset);
  writer.scalar(task.index_offset);
  writer.scalar(task.row_id_offset);
  writer.scalar(task.output_offset);
  writer.scalar(task.nnz_count);
  writer.scalar(task.false_zero_count);
  writer.scalar(task.mma_count);
  writer.scalar(task.row_span);
  writer.scalar(task.rhs_tile_id);
  writer.scalar(task.expected_mma);
  writer.scalar(task.expected_fma);
  writer.scalar(task.path_type);
  writer.scalar(task.balance_group_id);
  writer.scalar(task.n_tile_id);
  writer.scalar(task.flags);
  writer.scalar(task.estimated_cost);
}

TaskDesc read_task(BinaryReader& reader) {
  TaskDesc task;
  task.task_id = reader.scalar<uint32_t>();
  task.row_base = reader.scalar<uint32_t>();
  task.col_base = reader.scalar<uint32_t>();
  task.value_offset = reader.scalar<uint32_t>();
  task.meta_offset = reader.scalar<uint32_t>();
  task.index_offset = reader.scalar<uint32_t>();
  task.row_id_offset = reader.scalar<uint32_t>();
  task.output_offset = reader.scalar<uint32_t>();
  task.nnz_count = reader.scalar<uint16_t>();
  task.false_zero_count = reader.scalar<uint16_t>();
  task.mma_count = reader.scalar<uint16_t>();
  task.row_span = reader.scalar<uint16_t>();
  task.rhs_tile_id = reader.scalar<uint16_t>();
  task.expected_mma = reader.scalar<uint16_t>();
  task.expected_fma = reader.scalar<uint16_t>();
  task.path_type = reader.scalar<uint8_t>();
  task.balance_group_id = reader.scalar<uint8_t>();
  task.n_tile_id = reader.scalar<uint8_t>();
  task.flags = reader.scalar<uint8_t>();
  task.estimated_cost = reader.scalar<float>();
  return task;
}

void write_stats(BinaryWriter& writer, const FormatStats& stats) {
  writer.scalar(stats.rows);
  writer.scalar(stats.cols);
  writer.scalar(stats.nnz);
  writer.scalar(stats.task_count);
  writer.scalar(stats.sp_task_count);
  writer.scalar(stats.cuda_task_count);
  writer.scalar(stats.hybrid_task_count);
  writer.scalar(stats.false_zero_count);
  writer.scalar(stats.real_nnz_in_tasks);
  writer.scalar(static_cast<uint64_t>(stats.metadata_bytes));
  writer.scalar(stats.padding_ratio);
  writer.scalar(stats.false_zero_ratio);
}

FormatStats read_stats(BinaryReader& reader) {
  FormatStats stats;
  stats.rows = reader.scalar<int>();
  stats.cols = reader.scalar<int>();
  stats.nnz = reader.scalar<int64_t>();
  stats.task_count = reader.scalar<uint32_t>();
  stats.sp_task_count = reader.scalar<uint32_t>();
  stats.cuda_task_count = reader.scalar<uint32_t>();
  stats.hybrid_task_count = reader.scalar<uint32_t>();
  stats.false_zero_count = reader.scalar<uint64_t>();
  stats.real_nnz_in_tasks = reader.scalar<uint64_t>();
  const uint64_t metadata_bytes = reader.scalar<uint64_t>();
  if (metadata_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::runtime_error("DualBitTCF metadata size does not fit this platform");
  }
  stats.metadata_bytes = static_cast<size_t>(metadata_bytes);
  stats.padding_ratio = reader.scalar<float>();
  stats.false_zero_ratio = reader.scalar<float>();
  return stats;
}

void add_error(FormatValidationResult* result, const std::string& error) {
  result->ok = false;
  if (result->errors.size() < 32U) {
    result->errors.push_back(error);
  }
}

template <typename T>
bool range_fits(uint32_t offset, uint32_t count, const std::vector<T>& storage) {
  return static_cast<uint64_t>(offset) + count <= storage.size();
}

struct EntryKey {
  int row = 0;
  int col = 0;
  uint32_t value_bits = 0;

  bool operator<(const EntryKey& other) const {
    return std::tie(row, col, value_bits) < std::tie(other.row, other.col, other.value_bits);
  }
  bool operator==(const EntryKey& other) const {
    return row == other.row && col == other.col && value_bits == other.value_bits;
  }
};

uint32_t float_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

}  // namespace

std::string FormatValidationResult::message() const {
  if (ok) {
    return "ok";
  }
  std::ostringstream out;
  for (size_t i = 0; i < errors.size(); ++i) {
    if (i != 0) {
      out << "; ";
    }
    out << errors[i];
  }
  return out.str();
}

FormatValidationResult validate_dual_bittcf(const DualBitTCF& format,
                                            const CSRMatrix* source,
                                            bool require_exact_coverage) {
  FormatValidationResult result;
  if (format.stats.rows < 0 || format.stats.cols < 0 || format.stats.nnz < 0) {
    add_error(&result, "negative matrix dimensions or nnz");
  }
  if (format.n_tile <= 0) {
    add_error(&result, "n_tile must be positive");
  }
  if (format.stats.task_count != format.tasks.size()) {
    add_error(&result, "task_count does not match tasks size");
  }
  if (format.stats.sp_task_count != format.sp_task_ids.size() ||
      format.stats.cuda_task_count != format.cuda_task_ids.size() ||
      format.stats.hybrid_task_count != format.hybrid_task_ids.size()) {
    add_error(&result, "path task counts do not match task-id vectors");
  }
  if (format.format_version != kSchemaVersionV1 &&
      format.format_version != kSchemaVersionV2) {
    add_error(&result, "unsupported in-memory format version");
  }
  if (format.format_version >= kSchemaVersionV2) {
    if (format.execution_path == ExecutionPath::PureCuda &&
        !format.sp_task_ids.empty()) {
      add_error(&result, "Pure CUDA format contains SpTC tasks");
    } else if (format.execution_path == ExecutionPath::PureSpTC &&
               !format.cuda_task_ids.empty()) {
      add_error(&result, "Pure SpTC format contains CUDA tasks");
    } else if (format.execution_path == ExecutionPath::Mixed &&
               (format.sp_task_ids.empty() || format.cuda_task_ids.empty())) {
      add_error(&result, "Mixed format must contain both SpTC and CUDA tasks");
    }
  }
  const bool has_external_cuda_cols = format.external_cuda_col_idx != nullptr;
  const bool has_external_cuda_values = format.external_cuda_values != nullptr;
  if (has_external_cuda_cols != has_external_cuda_values) {
    add_error(&result, "external CUDA column/value pointers must be provided together");
  }
  if (!has_external_cuda_cols && format.cuda_col_idx.size() != format.cuda_values.size()) {
    add_error(&result, "CUDA column/value array lengths differ");
  }

  std::vector<uint8_t> memberships(format.tasks.size(), 0U);
  auto validate_ids = [&](const std::vector<uint32_t>& ids, PathType expected,
                          const char* label) {
    for (const uint32_t id : ids) {
      if (id >= format.tasks.size()) {
        add_error(&result, std::string(label) + " contains an out-of-range task id");
        continue;
      }
      ++memberships[id];
      if (format.tasks[id].path_type != static_cast<uint8_t>(expected)) {
        add_error(&result, std::string(label) + " disagrees with task path_type");
      }
    }
  };
  validate_ids(format.sp_task_ids, PathType::SpTC, "sp_task_ids");
  validate_ids(format.cuda_task_ids, PathType::CUDA, "cuda_task_ids");
  validate_ids(format.hybrid_task_ids, PathType::Hybrid, "hybrid_task_ids");

  const size_t cuda_count = cuda_storage_count(format);
  const int* cuda_cols = cuda_col_idx_data(format);
  const float* cuda_values = cuda_values_data(format);
  std::vector<std::vector<size_t>> row_writers(static_cast<size_t>(std::max(0, format.stats.rows)));
  auto add_row_writer = [&](size_t row, size_t task_index) {
    if (row >= row_writers.size()) {
      return;
    }
    std::vector<size_t>& writers = row_writers[row];
    if (writers.empty() || writers.back() != task_index) {
      writers.push_back(task_index);
    }
  };
  for (size_t index = 0; index < format.tasks.size(); ++index) {
    const TaskDesc& task = format.tasks[index];
    if (task.task_id != index) {
      add_error(&result, "task_id is not its tasks-vector index");
    }
    if (memberships[index] != 1U) {
      add_error(&result, "task must occur in exactly one path list");
    }
    if (task.path_type > static_cast<uint8_t>(PathType::Hybrid)) {
      add_error(&result, "task has an unknown path_type");
    }
    if (task.row_span == 0 || static_cast<uint64_t>(task.row_base) + task.row_span >
                                  static_cast<uint64_t>(format.stats.rows)) {
      add_error(&result, "task row range exceeds matrix rows");
    }
    const bool cuda_path = task.path_type == static_cast<uint8_t>(PathType::CUDA);
    const bool has_cuda_mirror = (task.flags & kTaskFlagSptcFallback) != 0U;
    if (task.path_type == static_cast<uint8_t>(PathType::Hybrid)) {
      add_error(&result, "PathType::Hybrid tasks are not executable; split them into SpTC/CUDA tasks");
    }
    if ((cuda_path || has_cuda_mirror) &&
        static_cast<uint64_t>(task.index_offset) + task.nnz_count > cuda_count) {
      add_error(&result, "CUDA task data range exceeds CUDA storage");
    }
    if ((cuda_path || has_cuda_mirror) && task.row_span > 1U &&
        !range_fits(task.row_id_offset, task.nnz_count, format.cuda_row_id_local)) {
      add_error(&result, "CUDA task row-id range exceeds row-id storage");
    }
    if ((cuda_path || has_cuda_mirror) &&
        static_cast<uint64_t>(task.index_offset) + task.nnz_count <= cuda_count) {
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint32_t offset = task.index_offset + local;
        uint16_t local_row = 0;
        if (task.row_span > 1U &&
            static_cast<uint64_t>(task.row_id_offset) + local < format.cuda_row_id_local.size()) {
          local_row = format.cuda_row_id_local[task.row_id_offset + local];
        }
        if (local_row >= task.row_span) {
          add_error(&result, "CUDA task local row exceeds task row_span");
        } else if (cuda_cols[offset] < 0 || cuda_cols[offset] >= format.stats.cols) {
          add_error(&result, "CUDA task column exceeds matrix columns");
        } else {
          add_row_writer(task.row_base + local_row, index);
        }
      }
    } else if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      for (uint32_t local_row = 0; local_row < task.row_span; ++local_row) {
        add_row_writer(task.row_base + local_row, index);
      }
    }
    if (task.path_type == static_cast<uint8_t>(PathType::SpTC)) {
      if ((task.flags & kTaskFlagSptcLayout) == 0U) {
        add_error(&result, "SpTC task lacks the SpTC layout flag");
      }
      if ((task.flags & kTaskFlagPaddedTc) == 0U) {
        std::string message;
        if (!validate_sptc_task_layout(format, task, &message)) {
          add_error(&result, "invalid SpTC task layout: " + message);
        }
      }
    }
  }

  const size_t sp_count = format.sp_task_ids.size();
  if (sp_count > 0 &&
      (format.sp_ptx_values.size() != sp_count * 128U ||
       format.sp_ptx_metadata.size() != sp_count * 8U ||
       format.sp_ptx_k_columns.size() != sp_count * 16U)) {
    add_error(&result, "SpTC PTX arrays do not match the selected SpTC task count");
  }
  for (const uint32_t col : format.sp_ptx_k_columns) {
    if (col >= static_cast<uint32_t>(std::max(0, format.stats.cols))) {
      add_error(&result, "SpTC PTX column exceeds matrix columns");
      break;
    }
  }
  for (const std::vector<size_t>& writers : row_writers) {
    if (writers.size() < 2U) {
      continue;
    }
    for (const size_t task_index : writers) {
      const TaskDesc& task = format.tasks[task_index];
      if (task.path_type == static_cast<uint8_t>(PathType::CUDA) &&
          (task.flags & (kTaskFlagAccumulate | kTaskFlagHeavy)) == 0U) {
        add_error(&result, "CUDA task sharing an output row lacks an accumulation flag");
      }
    }
  }

  if (source != nullptr) {
    if (source->rows != format.stats.rows || source->cols != format.stats.cols ||
        source->nnz != format.stats.nnz) {
      add_error(&result, "source CSR dimensions/nnz do not match format statistics");
    }
  }
  if (source != nullptr && require_exact_coverage) {
    std::vector<EntryKey> expected;
    expected.reserve(static_cast<size_t>(source->nnz));
    for (int row = 0; row < source->rows; ++row) {
      for (int ptr = source->row_ptr[row]; ptr < source->row_ptr[row + 1]; ++ptr) {
        expected.push_back({row, source->col_idx[ptr], float_bits(source->values[ptr])});
      }
    }

    std::vector<EntryKey> actual;
    actual.reserve(expected.size());
    for (const TaskDesc& task : format.tasks) {
      const bool has_mirror = task.path_type == static_cast<uint8_t>(PathType::CUDA) ||
                              (task.flags & kTaskFlagSptcFallback) != 0U;
      if (!has_mirror || static_cast<uint64_t>(task.index_offset) + task.nnz_count > cuda_count) {
        add_error(&result, "exact coverage requires CUDA mirror data for every task");
        break;
      }
      for (uint32_t local = 0; local < task.nnz_count; ++local) {
        const uint32_t offset = task.index_offset + local;
        uint16_t local_row = 0;
        if (task.row_span > 1U) {
          if (static_cast<uint64_t>(task.row_id_offset) + local >=
              format.cuda_row_id_local.size()) {
            add_error(&result, "exact coverage row-id range is invalid");
            break;
          }
          local_row = format.cuda_row_id_local[task.row_id_offset + local];
        }
        actual.push_back({static_cast<int>(task.row_base + local_row), cuda_cols[offset],
                          float_bits(cuda_values[offset])});
      }
    }
    std::sort(expected.begin(), expected.end());
    std::sort(actual.begin(), actual.end());
    if (actual != expected) {
      add_error(&result, "task coverage differs from source CSR (missing, duplicate, or changed entry)");
    }
  }
  return result;
}

void save_dual_bittcf(const DualBitTCF& format, const std::string& path,
                      FormatVersion version) {
  const FormatValidationResult validation = validate_dual_bittcf(format);
  if (!validation.ok) {
    throw std::invalid_argument("cannot save invalid DualBitTCF: " + validation.message());
  }
  BinaryWriter writer(path);
  writer.bytes(kMagic.data(), kMagic.size());
  writer.scalar(static_cast<uint32_t>(version));
  writer.scalar(kEndianMarker);
  writer.scalar(static_cast<uint32_t>(sizeof(float)));
  writer.scalar(static_cast<uint32_t>(sizeof(int)));
  writer.string(format.source_name);
  writer.scalar(format.n_tile);
  write_stats(writer, format.stats);

  writer.scalar(static_cast<uint64_t>(format.tasks.size()));
  for (const TaskDesc& task : format.tasks) {
    write_task(writer, task);
  }
  writer.vector(format.sp_task_ids);
  writer.vector(format.cuda_task_ids);
  writer.vector(format.hybrid_task_ids);
  writer.vector(format.sp_values);
  writer.vector(format.sp_metadata);
  writer.vector(format.sp_ptx_values);
  writer.vector(format.sp_ptx_metadata);
  writer.vector(format.sp_ptx_k_columns);
  writer.vector(format.sp_ptx_k_columns_packed16);
  writer.vector(format.padded_tc_block_starts);
  writer.vector(format.padded_tc_block_ends);
  writer.vector(format.padded_tc_block_ranges);

  const size_t cuda_count = cuda_storage_count(format);
  writer.scalar(static_cast<uint64_t>(cuda_count));
  if (cuda_count > 0) {
    writer.bytes(cuda_col_idx_data(format), cuda_count * sizeof(int));
  }
  writer.scalar(static_cast<uint64_t>(cuda_count));
  if (cuda_count > 0) {
    writer.bytes(cuda_values_data(format), cuda_count * sizeof(float));
  }
  writer.vector(format.cuda_row_id_local);
  writer.scalar(format.vector_row_length);
  writer.vector(format.vector_row_offsets);
  writer.vector(format.vector_col_idx);
  writer.vector(format.vector_values);
  writer.scalar(format.tf32_window_rows);
  writer.vector(format.tf32_window_offsets);
  writer.vector(format.tf32_tile_offsets);
  writer.vector(format.tf32_columns);
  writer.vector(format.tf32_columns_u16);
  writer.vector(format.tf32_masks);
  writer.vector(format.tf32_values);
  writer.vector(format.row_masks);
  writer.vector(format.raw_masks_16x8);
  writer.vector(format.task_cost);
  writer.scalar(format.tc_value_scale);
  writer.scalar(format.tc_output_scale);
  if (version == FormatVersion::V2) {
    writer.scalar(static_cast<uint8_t>(format.execution_path));
    writer.scalar(format.planner_fingerprint);
    writer.string(format.decision_reason);
  }
  writer.finish();
}

DualBitTCF load_dual_bittcf(const std::string& path) {
  BinaryReader reader(path);
  std::array<char, 8> magic{};
  reader.bytes(magic.data(), magic.size());
  if (magic != kMagic) {
    throw std::runtime_error("not a DualBitTCF file (bad magic)");
  }
  const uint32_t schema_version = reader.scalar<uint32_t>();
  if (schema_version != kSchemaVersionV1 &&
      schema_version != kSchemaVersionV2) {
    throw std::runtime_error("unsupported DualBitTCF file version");
  }
  if (reader.scalar<uint32_t>() != kEndianMarker ||
      reader.scalar<uint32_t>() != sizeof(float) ||
      reader.scalar<uint32_t>() != sizeof(int)) {
    throw std::runtime_error("DualBitTCF platform encoding is incompatible");
  }

  DualBitTCF format;
  format.format_version = schema_version;
  format.source_name = reader.string();
  format.n_tile = reader.scalar<int>();
  format.stats = read_stats(reader);
  const uint64_t task_count = reader.scalar<uint64_t>();
  if (task_count > kMaxPayloadBytes / kSerializedTaskBytes ||
      task_count > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
      task_count > reader.remaining_payload_bytes() / kSerializedTaskBytes) {
    throw std::runtime_error("DualBitTCF task count exceeds safety limit");
  }
  format.tasks.reserve(static_cast<size_t>(task_count));
  for (uint64_t i = 0; i < task_count; ++i) {
    format.tasks.push_back(read_task(reader));
  }
  format.sp_task_ids = reader.vector<uint32_t>();
  format.cuda_task_ids = reader.vector<uint32_t>();
  format.hybrid_task_ids = reader.vector<uint32_t>();
  format.sp_values = reader.vector<float>();
  format.sp_metadata = reader.vector<uint32_t>();
  format.sp_ptx_values = reader.vector<float>();
  format.sp_ptx_metadata = reader.vector<uint32_t>();
  format.sp_ptx_k_columns = reader.vector<uint32_t>();
  format.sp_ptx_k_columns_packed16 = reader.vector<uint32_t>();
  format.padded_tc_block_starts = reader.vector<uint32_t>();
  format.padded_tc_block_ends = reader.vector<uint32_t>();
  format.padded_tc_block_ranges = reader.vector<uint32_t>();
  format.cuda_col_idx = reader.vector<int>();
  format.cuda_values = reader.vector<float>();
  if (format.cuda_col_idx.size() != format.cuda_values.size()) {
    throw std::runtime_error("DualBitTCF CUDA column/value array lengths differ");
  }
  format.cuda_row_id_local = reader.vector<uint16_t>();
  format.vector_row_length = reader.scalar<int>();
  format.vector_row_offsets = reader.vector<int>();
  format.vector_col_idx = reader.vector<int>();
  format.vector_values = reader.vector<float>();
  format.tf32_window_rows = reader.scalar<int>();
  format.tf32_window_offsets = reader.vector<uint32_t>();
  format.tf32_tile_offsets = reader.vector<uint32_t>();
  format.tf32_columns = reader.vector<uint32_t>();
  format.tf32_columns_u16 = reader.vector<uint16_t>();
  format.tf32_masks = reader.vector<uint64_t>();
  format.tf32_values = reader.vector<float>();
  format.row_masks = reader.vector<uint64_t>();
  format.raw_masks_16x8 = reader.vector<RawMask128>();
  format.task_cost = reader.vector<float>();
  format.tc_value_scale = reader.scalar<float>();
  format.tc_output_scale = reader.scalar<float>();
  if (schema_version == kSchemaVersionV2) {
    const uint8_t path = reader.scalar<uint8_t>();
    if (path > static_cast<uint8_t>(ExecutionPath::Mixed)) {
      throw std::runtime_error("DualBitTCF has an invalid execution path");
    }
    format.execution_path = static_cast<ExecutionPath>(path);
    format.planner_fingerprint = reader.scalar<uint64_t>();
    format.decision_reason = reader.string();
  } else if (!format.sp_task_ids.empty() && !format.cuda_task_ids.empty()) {
    format.execution_path = ExecutionPath::Mixed;
    format.decision_reason = "inferred_from_v1";
  } else if (!format.sp_task_ids.empty()) {
    format.execution_path = ExecutionPath::PureSpTC;
    format.decision_reason = "inferred_from_v1";
  } else {
    format.execution_path = ExecutionPath::PureCuda;
    format.decision_reason = "inferred_from_v1";
  }
  reader.verify_finish();

  const FormatValidationResult validation = validate_dual_bittcf(format);
  if (!validation.ok) {
    throw std::runtime_error("loaded DualBitTCF failed validation: " + validation.message());
  }
  return format;
}

}  // namespace STCC
