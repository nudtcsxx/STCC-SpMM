#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

#include "STCC/converter.hpp"
#include "STCC/csr.hpp"
#include "STCC/hbtp_scheduler.hpp"
#include "STCC/STCC_preprocess.hpp"

namespace {

struct Args {
  std::string out_dir = "results";
  std::string matrix_list;
  int n = 128;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--n 128] [--out-dir results]"
            << " [--matrix-list file_with_mtx_paths.txt | --matrix file.mtx | --toy name]\n";
}

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--n" && i + 1 < argc) {
      args.n = std::stoi(argv[++i]);
    } else if (arg == "--out-dir" && i + 1 < argc) {
      args.out_dir = argv[++i];
    } else if (arg == "--matrix-list" && i + 1 < argc) {
      args.matrix_list = argv[++i];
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

/// Read matrix paths from a file (one per line, skip blank lines and #-comments).
std::vector<std::string> read_matrix_list(const std::string& path) {
  std::vector<std::string> lines;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open matrix list: " + path);
  std::string line;
  while (std::getline(in, line)) {
    // trim
    line.erase(0, line.find_first_not_of(" \t\r\n"));
    line.erase(line.find_last_not_of(" \t\r\n") + 1);
    if (line.empty() || line[0] == '#') continue;
    lines.push_back(line);
  }
  return lines;
}

std::vector<STCC::CSRMatrix> load_matrices(const Args& args) {
  std::vector<STCC::CSRMatrix> matrices;
  if (!args.matrix_list.empty()) {
    const auto paths = read_matrix_list(args.matrix_list);
    for (const auto& p : paths) {
      std::string name = p;
      auto slash = p.find_last_of('/');
      if (slash != std::string::npos) name = p.substr(slash + 1);
      if (name.size() > 4 && name.substr(name.size() - 4) == ".mtx") {
        name = name.substr(0, name.size() - 4);
      }
      try {
        matrices.push_back(STCC::read_matrix_market_fast(p));
        matrices.back().name = name;
      } catch (const std::exception& e) {
        std::cerr << "SKIP " << p << ": " << e.what() << "\n";
      }
    }
  } else {
    matrices = {STCC::make_toy_matrix("irregular"), STCC::make_toy_matrix("powerlaw"),
                STCC::make_toy_matrix("matching"), STCC::make_toy_matrix("sptc"),
                STCC::make_toy_matrix("balance")};
  }
  return matrices;
}

std::vector<int> row_lengths(const STCC::CSRMatrix& csr) {
  std::vector<int> lengths;
  lengths.reserve(static_cast<size_t>(csr.rows));
  for (int row = 0; row < csr.rows; ++row) {
    lengths.push_back(csr.row_ptr[row + 1] - csr.row_ptr[row]);
  }
  return lengths;
}

double mean(const std::vector<int>& values) {
  if (values.empty()) {
    return 0.0;
  }
  const double sum = std::accumulate(values.begin(), values.end(), 0.0);
  return sum / static_cast<double>(values.size());
}

double cv(const std::vector<int>& values) {
  const double avg = mean(values);
  if (avg == 0.0) {
    return 0.0;
  }
  double variance = 0.0;
  for (int value : values) {
    const double delta = static_cast<double>(value) - avg;
    variance += delta * delta;
  }
  variance /= static_cast<double>(values.size());
  return std::sqrt(variance) / avg;
}

double tile_density(const STCC::CSRMatrix& csr) {
  if (csr.rows == 0 || csr.cols == 0) {
    return 0.0;
  }
  const int row_tiles = (csr.rows + 15) / 16;
  const int col_tiles = (csr.cols + 15) / 16;
  const double tile_capacity = static_cast<double>(row_tiles * col_tiles * 16 * 16);
  return tile_capacity == 0.0 ? 0.0 : static_cast<double>(csr.nnz) / tile_capacity;
}

double b_tile_reuse(const STCC::PreprocessReport& report) {
  if (report.units.empty()) {
    return 0.0;
  }
  std::vector<uint16_t> tiles;
  tiles.reserve(report.units.size());
  for (const STCC::Unit& unit : report.units) {
    tiles.push_back(unit.b_tile_id);
  }
  std::sort(tiles.begin(), tiles.end());
  tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
  return static_cast<double>(report.units.size()) / static_cast<double>(tiles.size());
}

std::string bucket_name(const STCC::CSRMatrix& csr, double row_cv, double matching_ratio,
                        double sp_task_ratio, double false_zero_ratio) {
  if (csr.nnz < 16) {
    return "tiny";
  }
  if (sp_task_ratio > 0.5 || false_zero_ratio < 0.05) {
    return "sptc_friendly";
  }
  (void)matching_ratio;
  if (row_cv > 1.0) {
    return "powerlaw";
  }
  return "mixed";
}

void write_matrix_buckets(const Args& args, const std::vector<STCC::CSRMatrix>& matrices) {
  std::ofstream out(args.out_dir + "/matrix_buckets.csv");
  out << "matrix,rows,cols,nnz,avg_row_nnz,max_row_nnz,row_length_cv,matching_ratio,"
         "padding_ratio,false_zero_ratio,b_tile_reuse,tile_density,bucket\n";

  for (const STCC::CSRMatrix& csr : matrices) {
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.enable_sptc_candidates = true;
    params.theta_sptc = 0.0F;
    params.rho_false = 0.75F;
    const STCC::PreprocessReport report = STCC::run_STCC_preprocess_mvp(csr, params, 4);
    const std::vector<int> lengths = row_lengths(csr);
    const int max_row_nnz = lengths.empty() ? 0 : *std::max_element(lengths.begin(), lengths.end());
    const double row_cv = cv(lengths);
    const double task_count =
        static_cast<double>(std::max<uint32_t>(1, report.format.stats.task_count));
    const double sp_task_ratio = static_cast<double>(report.format.stats.sp_task_count) / task_count;
    out << csr.name << "," << csr.rows << "," << csr.cols << "," << csr.nnz << ","
        << mean(lengths) << "," << max_row_nnz << "," << row_cv << ","
        << report.matching_ratio << "," << report.padding_ratio << ","
        << report.false_zero_ratio << "," << b_tile_reuse(report) << "," << tile_density(csr)
        << ","
        << bucket_name(csr, row_cv, report.matching_ratio, sp_task_ratio,
                       report.false_zero_ratio)
        << "\n";
  }
}

void write_false_zero_sweep(const Args& args, const STCC::CSRMatrix& csr) {
  std::ofstream out(args.out_dir + "/false_zero_threshold_sweep.csv");
  out << "matrix,N,rho_false,sp_task_count,cuda_task_count,sp_task_ratio,cuda_task_ratio,"
         "false_zero_ratio,padding_ratio,task_count\n";
  for (float rho : {0.05F, 0.10F, 0.20F, 0.35F, 0.50F, 0.75F}) {
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.enable_sptc_candidates = true;
    params.theta_sptc = 0.0F;
    params.rho_false = rho;
    const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
    const double task_count = static_cast<double>(std::max<uint32_t>(1, format.stats.task_count));
    out << csr.name << "," << args.n << "," << rho << "," << format.stats.sp_task_count << ","
        << format.stats.cuda_task_count << ","
        << static_cast<double>(format.stats.sp_task_count) / task_count << ","
        << static_cast<double>(format.stats.cuda_task_count) / task_count << ","
        << format.stats.false_zero_ratio << "," << format.stats.padding_ratio << ","
        << format.stats.task_count << "\n";
  }
}

void write_utility_ablation(const Args& args, const std::vector<STCC::CSRMatrix>& matrices) {
  std::ofstream out(args.out_dir + "/utility_ablation.csv");
  out << "matrix,N,policy,theta_sptc,rho_false,sp_task_count,cuda_task_count,sp_task_ratio,"
         "false_zero_ratio,padding_ratio,estimated_cost_sum\n";
  for (const STCC::CSRMatrix& csr : matrices) {
    for (const auto& policy : {std::tuple<const char*, float, float>{"utility_aware", 8.0F, 0.35F},
                              std::tuple<const char*, float, float>{"no_utility", -1000.0F, 1.01F}}) {
      STCC::ConversionParams params;
      params.n_tile = args.n;
      params.enable_sptc_candidates = true;
      params.collect_diagnostics = true;
      params.theta_sptc = std::get<1>(policy);
      params.rho_false = std::get<2>(policy);
      const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
      const double task_count = static_cast<double>(std::max<uint32_t>(1, format.stats.task_count));
      const double cost_sum =
          std::accumulate(format.task_cost.begin(), format.task_cost.end(), 0.0);
      out << csr.name << "," << args.n << "," << std::get<0>(policy) << ","
          << params.theta_sptc << "," << params.rho_false << ","
          << format.stats.sp_task_count << "," << format.stats.cuda_task_count << ","
          << static_cast<double>(format.stats.sp_task_count) / task_count << ","
          << format.stats.false_zero_ratio << "," << format.stats.padding_ratio << ","
          << cost_sum << "\n";
    }
  }
}

void write_hbtp_ablation(const Args& args, const STCC::CSRMatrix& csr) {
  STCC::ConversionParams params;
  params.n_tile = args.n;
  params.heavy_row_threshold = 4;
  params.heavy_segment_nnz = 3;
  const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
  const STCC::HbtpSchedule schedule = STCC::schedule_hbtp_static(format, 4);

  std::ofstream out(args.out_dir + "/hbtp_ablation.csv");
  out << "matrix,variant,group_count,max_over_avg,cv,max_cost,avg_cost,stddev_cost\n";
  out << csr.name << ",no_hbtp," << schedule.group_count << "," << schedule.original.max_over_avg
      << "," << schedule.original.cv << "," << schedule.original.max_cost << ","
      << schedule.original.avg_cost << "," << schedule.original.stddev_cost << "\n";
  out << csr.name << ",hbtp_static," << schedule.group_count << ","
      << schedule.scheduled.max_over_avg << "," << schedule.scheduled.cv << ","
      << schedule.scheduled.max_cost << "," << schedule.scheduled.avg_cost << ","
      << schedule.scheduled.stddev_cost << "\n";
}

void write_granularity_ablation(const Args& args, const std::vector<STCC::CSRMatrix>& matrices) {
  std::ofstream out(args.out_dir + "/granularity_ablation.csv");
  out << "matrix,N,granularity,row_window,short_rows_per_task,task_count,sp_task_count,"
         "cuda_task_count,false_zero_ratio,padding_ratio,estimated_cost_sum\n";
  for (const STCC::CSRMatrix& csr : matrices) {
    for (const auto& variant : {std::tuple<const char*, int, int>{"task_level", 16, 4},
                                std::tuple<const char*, int, int>{"row_level", 16, 1}}) {
      STCC::ConversionParams params;
      params.n_tile = args.n;
      params.row_window = std::get<1>(variant);
      params.short_rows_per_task = std::get<2>(variant);
      params.enable_sptc_candidates = true;
      params.collect_diagnostics = true;
      params.theta_sptc = 0.0F;
      params.rho_false = 0.75F;
      const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
      const double cost_sum =
          std::accumulate(format.task_cost.begin(), format.task_cost.end(), 0.0);
      out << csr.name << "," << args.n << "," << std::get<0>(variant) << ","
          << params.row_window << "," << params.short_rows_per_task << ","
          << format.stats.task_count << "," << format.stats.sp_task_count << ","
          << format.stats.cuda_task_count << "," << format.stats.false_zero_ratio << ","
          << format.stats.padding_ratio << "," << cost_sum << "\n";
    }
  }
}

void write_task_order_ablation(const Args& args,
                               const std::vector<STCC::CSRMatrix>& matrices) {
  std::ofstream out(args.out_dir + "/task_order_ablation.csv");
  out << "matrix,order,task_count,rhs_tile_switches,monotonic_row_breaks,cost_drop_breaks\n";
  for (const STCC::CSRMatrix& csr : matrices) {
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.heavy_row_threshold = 4;
    params.heavy_segment_nnz = 3;
    const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);

    auto write_metrics = [&](const char* order, std::vector<STCC::TaskDesc> tasks) {
      int rhs_switches = 0;
      int row_breaks = 0;
      int cost_drop_breaks = 0;
      for (size_t i = 1; i < tasks.size(); ++i) {
        if (tasks[i].rhs_tile_id != tasks[i - 1].rhs_tile_id) ++rhs_switches;
        if (tasks[i].row_base < tasks[i - 1].row_base) ++row_breaks;
        if (tasks[i].estimated_cost > tasks[i - 1].estimated_cost) ++cost_drop_breaks;
      }
      out << csr.name << "," << order << "," << tasks.size() << "," << rhs_switches << ","
          << row_breaks << "," << cost_drop_breaks << "\n";
    };

    write_metrics("original", format.tasks);
    std::vector<STCC::TaskDesc> rhs_order = format.tasks;
    std::sort(rhs_order.begin(), rhs_order.end(), [](const STCC::TaskDesc& lhs,
                                                     const STCC::TaskDesc& rhs) {
      return lhs.rhs_tile_id != rhs.rhs_tile_id ? lhs.rhs_tile_id < rhs.rhs_tile_id
                                                : lhs.row_base < rhs.row_base;
    });
    write_metrics("rhs_tile_id", rhs_order);

    std::vector<STCC::TaskDesc> reuse_cost_order = format.tasks;
    std::sort(reuse_cost_order.begin(), reuse_cost_order.end(),
              [](const STCC::TaskDesc& lhs, const STCC::TaskDesc& rhs) {
                if (lhs.rhs_tile_id != rhs.rhs_tile_id)
                  return lhs.rhs_tile_id < rhs.rhs_tile_id;
                if (lhs.estimated_cost != rhs.estimated_cost)
                  return lhs.estimated_cost > rhs.estimated_cost;
                return lhs.row_base < rhs.row_base;
              });
    write_metrics("b_reuse_cost", reuse_cost_order);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const std::vector<STCC::CSRMatrix> matrices = load_matrices(args);
    if (matrices.empty()) {
      std::cerr << "no matrices loaded\n";
      return 1;
    }
    write_matrix_buckets(args, matrices);
    // write_false_zero_sweep(args, STCC::make_toy_matrix("matching"));
    write_utility_ablation(args, matrices);
    write_granularity_ablation(args, matrices);
    // AC-2: HBTP ablation on ALL loaded matrices (not just one toy)
    {
      std::ofstream out(args.out_dir + "/hbtp_ablation.csv");
      out << "matrix,variant,group_count,max_over_avg,cv,max_cost,avg_cost,stddev_cost\n";
      for (const STCC::CSRMatrix& csr : matrices) {
        STCC::ConversionParams params;
        params.n_tile = args.n;
        params.heavy_row_threshold = 4;
        params.heavy_segment_nnz = 3;
        const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
        const STCC::HbtpSchedule schedule = STCC::schedule_hbtp_static(format, 4);
        out << csr.name << ",no_hbtp," << schedule.group_count << ","
            << schedule.original.max_over_avg << "," << schedule.original.cv << ","
            << schedule.original.max_cost << "," << schedule.original.avg_cost << ","
            << schedule.original.stddev_cost << "\n";
        out << csr.name << ",hbtp_static," << schedule.group_count << ","
            << schedule.scheduled.max_over_avg << "," << schedule.scheduled.cv << ","
            << schedule.scheduled.max_cost << "," << schedule.scheduled.avg_cost << ","
            << schedule.scheduled.stddev_cost << "\n";
      }
    }
    write_task_order_ablation(args, matrices);
    std::cout << "wrote " << matrices.size() << " matrices to " << args.out_dir << "\n";
  } catch (const std::exception& error) {
    std::cerr << "experiment_report failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
