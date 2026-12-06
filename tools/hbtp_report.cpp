#include <fstream>
#include <iostream>
#include <string>

#include "STCC/converter.hpp"
#include "STCC/hbtp_scheduler.hpp"

namespace {

struct Args {
  std::string matrix;
  std::string toy = "balance";
  std::string out_dir = "results";
  int n = 128;
  uint32_t groups = 4;
};

void usage(const char* argv0) {
  std::cerr << "Usage: " << argv0
            << " [--matrix path.mtx] [--toy irregular|regular|powerlaw|matching|balance]"
            << " [--n 128] [--groups 4] [--out-dir results]\n";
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
    } else if (arg == "--groups" && i + 1 < argc) {
      args.groups = static_cast<uint32_t>(std::stoi(argv[++i]));
    } else if (arg == "--out-dir" && i + 1 < argc) {
      args.out_dir = argv[++i];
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

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const STCC::CSRMatrix csr =
        args.matrix.empty() ? STCC::make_toy_matrix(args.toy) : STCC::read_matrix_market(args.matrix);
    STCC::ConversionParams params;
    params.n_tile = args.n;
    params.heavy_row_threshold = 4;
    params.heavy_segment_nnz = 3;
    const STCC::DualBitTCF format = STCC::convert_csr_to_dual_bittcf(csr, params);
    const STCC::HbtpSchedule schedule = STCC::schedule_hbtp_static(format, args.groups);

    {
      std::ofstream out(args.out_dir + "/imbalance_metric.csv");
      out << "matrix,stage,group_count,max_over_avg,cv,max_cost,avg_cost,stddev_cost\n";
      out << csr.name << ",original," << schedule.group_count << ","
          << schedule.original.max_over_avg << "," << schedule.original.cv << ","
          << schedule.original.max_cost << "," << schedule.original.avg_cost << ","
          << schedule.original.stddev_cost << "\n";
      out << csr.name << ",hbtp_static," << schedule.group_count << ","
          << schedule.scheduled.max_over_avg << "," << schedule.scheduled.cv << ","
          << schedule.scheduled.max_cost << "," << schedule.scheduled.avg_cost << ","
          << schedule.scheduled.stddev_cost << "\n";
    }

    {
      std::ofstream out(args.out_dir + "/load_balance_ablation.csv");
      out << "matrix,task_id,queue,balance_group_id,cost\n";
      for (const STCC::ScheduledTask& task : schedule.tasks) {
        out << csr.name << "," << task.task_id << "," << STCC::queue_kind_name(task.queue)
            << "," << static_cast<int>(task.balance_group_id) << "," << task.cost << "\n";
      }
    }

    {
      std::ofstream out(args.out_dir + "/short_row_perf.csv");
      out << "matrix,queue,task_count\n";
      out << csr.name << ",Q_cuda_short," << schedule.q_cuda_short << "\n";
    }

    {
      std::ofstream out(args.out_dir + "/heavy_row_perf.csv");
      out << "matrix,queue,task_count,reduction\n";
      out << csr.name << ",Q_cuda_heavy," << schedule.q_cuda_heavy << ",two_stage_optional\n";
    }

    std::cout << "wrote HBTP reports to " << args.out_dir << "\n";
  } catch (const std::exception& error) {
    std::cerr << "hbtp_report failed: " << error.what() << "\n";
    return 1;
  }
  return 0;
}
