#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "STCC/STCC_preprocess.hpp"

namespace {

struct Args {
  std::string matrix;
  std::string toy = "matching";
  std::string out_dir = "results";
  std::string mp_preprocess_csv =
      "MPSpMM/result_our_4090GPU/preprocess/analyze_time_mpspmm.csv";
  int n = 128;
  int top_k = 4;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--matrix path.mtx] [--toy irregular|regular|powerlaw|matching]"
            << " [--n 128] [--top-k 4] [--out-dir results]"
            << " [--mp-preprocess-csv path.csv]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--matrix" && i + 1 < argc) {
      args.matrix = argv[++i];
    } else if (arg == "--toy" && i + 1 < argc) {
      args.toy = argv[++i];
    } else if (arg == "--n" && i + 1 < argc) {
      args.n = std::stoi(argv[++i]);
    } else if (arg == "--top-k" && i + 1 < argc) {
      args.top_k = std::stoi(argv[++i]);
    } else if (arg == "--out-dir" && i + 1 < argc) {
      args.out_dir = argv[++i];
    } else if (arg == "--mp-preprocess-csv" && i + 1 < argc) {
      args.mp_preprocess_csv = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      std::exit(0);
    } else {
      usage(argv[0]);
      throw std::runtime_error("unknown argument: " + arg);
    }
  }
  return args;
}

std::vector<std::string> split_csv_simple(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream ss(line);
  std::string field;
  while (std::getline(ss, field, ',')) {
    if (!field.empty() && field.back() == '\r') {
      field.pop_back();
    }
    fields.push_back(field);
  }
  return fields;
}

std::string trim(std::string value) {
  const size_t begin = value.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return "";
  }
  const size_t end = value.find_last_not_of(" \t\r\n");
  return value.substr(begin, end - begin + 1);
}

bool parse_ms_field(std::string value, double* out) {
  value = trim(value);
  if (value.empty()) {
    return false;
  }
  const size_t ms_pos = value.find("ms");
  if (ms_pos != std::string::npos) {
    value = value.substr(0, ms_pos);
  }
  try {
    *out = std::stod(value);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

int find_header_index(const std::vector<std::string>& header, const std::string& name) {
  for (size_t i = 0; i < header.size(); ++i) {
    if (trim(header[i]) == name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct MpPreprocessSummary {
  bool available = false;
  std::string source;
  size_t rows = 0;
  size_t max_rows = 0;
  size_t n32_rows = 0;
  size_t n128_rows = 0;
  double avg_max_total_time_ms = 0.0;
  double avg_kernel_n32_ms = 0.0;
  double avg_kernel_n128_ms = 0.0;
};

MpPreprocessSummary read_mp_preprocess_summary(const std::string& path) {
  MpPreprocessSummary summary;
  summary.source = path;
  if (path.empty()) {
    return summary;
  }

  std::ifstream in(path);
  if (!in) {
    return summary;
  }

  std::string line;
  if (!std::getline(in, line)) {
    return summary;
  }

  const std::vector<std::string> header = split_csv_simple(line);
  const int dataset_idx = find_header_index(header, "dataSet");
  const int n32_idx = find_header_index(header, "MP-SpMM(Max)_N32");
  const int n128_idx = find_header_index(header, "MP-SpMM(Max)_N128");
  const int max_total_idx = find_header_index(header, "max_total_time(ms)");
  if (dataset_idx < 0 || max_total_idx < 0) {
    return summary;
  }

  double max_total_sum = 0.0;
  double n32_sum = 0.0;
  double n128_sum = 0.0;
  while (std::getline(in, line)) {
    const std::vector<std::string> fields = split_csv_simple(line);
    if (fields.size() <= static_cast<size_t>(dataset_idx) || trim(fields[dataset_idx]).empty()) {
      continue;
    }
    ++summary.rows;

    double value = 0.0;
    if (fields.size() > static_cast<size_t>(max_total_idx) &&
        parse_ms_field(fields[max_total_idx], &value)) {
      max_total_sum += value;
      ++summary.max_rows;
    }
    if (n32_idx >= 0 && fields.size() > static_cast<size_t>(n32_idx) &&
        parse_ms_field(fields[n32_idx], &value)) {
      n32_sum += value;
      ++summary.n32_rows;
    }
    if (n128_idx >= 0 && fields.size() > static_cast<size_t>(n128_idx) &&
        parse_ms_field(fields[n128_idx], &value)) {
      n128_sum += value;
      ++summary.n128_rows;
    }
  }

  summary.available = summary.max_rows > 0;
  if (summary.max_rows > 0) {
    summary.avg_max_total_time_ms = max_total_sum / static_cast<double>(summary.max_rows);
  }
  if (summary.n32_rows > 0) {
    summary.avg_kernel_n32_ms = n32_sum / static_cast<double>(summary.n32_rows);
  }
  if (summary.n128_rows > 0) {
    summary.avg_kernel_n128_ms = n128_sum / static_cast<double>(summary.n128_rows);
  }
  return summary;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::CSRMatrix csr =
        args.matrix.empty() ? STCC::make_toy_matrix(args.toy) : STCC::read_matrix_market(args.matrix);
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.enable_sptc_candidates = true;
    params.theta_sptc = 0.0F;
    const STCC::PreprocessReport report = STCC::run_STCC_preprocess_mvp(csr, params, args.top_k);
    const MpPreprocessSummary mp_summary =
        read_mp_preprocess_summary(args.mp_preprocess_csv);

    const std::string prefix = args.out_dir;
    {
      std::ofstream out(prefix + "/matching_quality.csv");
      out << "matrix,unit_count,matched_units,selected_edges,matching_ratio,top_k,"
             "candidate_time_ms,preprocess_time_ms\n";
      out << csr.name << "," << report.units.size() << "," << report.matched_units << ","
          << report.selected_edges.size() << "," << report.matching_ratio << "," << args.top_k
          << "," << report.candidate_time_ms << "," << report.preprocess_time_ms << "\n";
    }

    {
      std::ofstream out(prefix + "/false_zero_vs_mp.csv");
      out << "matrix,method,false_zero_ratio,padding_ratio,false_zero_count,real_nnz\n";
      out << csr.name << ",STCC-MVP," << report.false_zero_ratio << "," << report.padding_ratio
          << "," << report.format.stats.false_zero_count << ","
          << report.format.stats.real_nnz_in_tasks << "\n";
      out << csr.name << ",MP-style-reference-unavailable,,,,\n";
    }

    {
      std::ofstream out(prefix + "/preprocess_time_vs_mp.csv");
      out << "matrix,method,time_kind,time_ms,conversion_time_ms,candidate_time_ms,"
             "source_rows,source\n";
      out << csr.name << ",STCC-MVP,preprocess," << report.preprocess_time_ms << ","
          << report.conversion_time_ms << "," << report.candidate_time_ms << ",1,STCC-SpMM\n";
      if (mp_summary.available) {
        out << "MPSpMM-existing-results,MP-Maximum-average,preprocess,"
            << mp_summary.avg_max_total_time_ms << ",0,0," << mp_summary.max_rows << ","
            << mp_summary.source << "\n";
        if (mp_summary.n32_rows > 0) {
          out << "MPSpMM-existing-results,MP-Maximum-kernel-N32-average,kernel,"
              << mp_summary.avg_kernel_n32_ms << ",0,0," << mp_summary.n32_rows << ","
              << mp_summary.source << "\n";
        }
        if (mp_summary.n128_rows > 0) {
          out << "MPSpMM-existing-results,MP-Maximum-kernel-N128-average,kernel,"
              << mp_summary.avg_kernel_n128_ms << ",0,0," << mp_summary.n128_rows << ","
              << mp_summary.source << "\n";
        }
      } else {
        out << "MPSpMM-existing-results,MP-Maximum-unavailable,preprocess,0,0,0,0,"
            << mp_summary.source << "\n";
      }
    }

    std::cout << "wrote STCC preprocessing MVP reports to " << prefix << "\n";
  } catch (const std::exception& error) {
    std::cerr << "STCC_preprocess_report failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
