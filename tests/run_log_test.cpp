// `rvegen --log FILE`: the numsim-log run log of a small run has the header,
// the stage, placement, progress and result records with their required keys;
// a jammed placement writes rve.volume_fraction_short, a missed count
// rve.count_short; a strict miss ends with `stop` (error) and exit 1; a large
// placement writes a bounded number of records; Ctrl-C ends with `stop`
// (cancelled) and exit 130 (POSIX); no --log, no log file.
//
// Usage: rvegen_run_log_test <rvegen executable>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

int failures = 0;
#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at line " << __LINE__ << "\n";   \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

json config(json termination, int attempts, bool post = true, bool strict = false, double r_lo = 0.08,
            double r_hi = 0.12) {
  json c{{"domain_box", {1.0, 1.0, 0.0}},
          {"seed", 7},
          {"distributions",
           {{"x", {{"type", "uniform_real"}, {"a", 0.1}, {"b", 0.9}}},
            {"r", {{"type", "uniform_real"}, {"a", r_lo}, {"b", r_hi}}}}},
          {"shapes", {{{"type", "circle_input"}, {"pos_x_dist", "x"}, {"pos_y_dist", "x"}, {"radius_dist", "r"}}}},
          {"generator", {{"type", "only_inside"}, {"max_attempts", attempts}}},
          {"termination", std::move(termination)},
          {"postprocess",
           {{{"type", "voxel"}, {"nx", 16}, {"ny", 16}, {"nz", 1}, {"output_path", "a.vox"}},
            {{"type", "svg"}, {"canvas_width", 200.0}, {"output_path", "a.svg"}}}}};
  if (!post) c.erase("postprocess");
  if (strict) c["strict"] = true;
  return c;
}

// A fresh directory under the system temp directory, removed on scope exit.
struct temp_dir {
  fs::path path;
  explicit temp_dir(std::string const &name) {
    std::random_device rd;
    for (;;) {
      path = fs::temp_directory_path() / ("rvegen_run_log_" + name + "_" + std::to_string(rd()));
      if (fs::create_directories(path)) break;
    }
  }
  ~temp_dir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

int exit_code(int status) {
#ifdef _WIN32
  return status;
#else
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

struct outcome {
  int code = -1;
  double seconds = 0;
  std::vector<json> log;
};

std::vector<json> read_log(fs::path const &file) {
  std::vector<json> lines;
  std::ifstream in{file};
  for (std::string l; std::getline(in, l);) lines.push_back(json::parse(l));
  return lines;
}

// Runs the CLI in `dir` on `cfg`; returns the exit code and the lines of the log, if any.
outcome run(std::string const &exe, fs::path const &dir, json const &cfg, bool with_log) {
  std::ofstream{dir / "cfg.json"} << cfg.dump();
  auto const cmd = "\"" + exe + "\" --output-dir \"" + dir.string() + "\"" +
                   (with_log ? " --log \"" + (dir / "run.jsonl").string() + "\"" : "") + " \"" +
                   (dir / "cfg.json").string() + "\" > \"" + (dir / "out.txt").string() + "\" 2>&1";
  auto const t0 = std::chrono::steady_clock::now();
  outcome o;
  o.code = exit_code(std::system(cmd.c_str()));
  o.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  o.log = read_log(dir / "run.jsonl");
  return o;
}

bool has(json const &j, std::initializer_list<char const *> keys) {
  for (auto k : keys)
    if (!j.contains(k)) return false;
  return true;
}

// Required keys of the envelope, core and rvegen vocabularies.
void check_records(std::vector<json> const &log) {
  REQUIRE(!log.empty());
  if (log.empty()) return;
  REQUIRE(has(log[0], {"format", "version", "tool", "tool_version", "started", "vocabularies"}));
  REQUIRE(log[0]["format"] == "numsim-log" && log[0]["tool"] == "rvegen");
  REQUIRE((log[0]["vocabularies"] == json{{"core", "1.0"}, {"rvegen", "1.0"}}));
  for (std::size_t i = 1; i < log.size(); ++i) {
    auto const &r = log[i];
    REQUIRE(has(r, {"t", "level", "event"}));
    auto const e = r.value("event", "");
    if (e == "rvegen.stage") {
      REQUIRE(has(r, {"stage", "phase"}));
      REQUIRE(r["stage"] == "placement" || (r["stage"] == "postprocess" && has(r, {"type"})));
    }
    else if (e == "rvegen.placement") REQUIRE(has(r, {"placed", "volume_fraction"}));
    else if (e == "progress") REQUIRE(r.contains("fraction") && r["fraction"] >= 0 && r["fraction"] <= 1);
    else if (e == "diagnostic") REQUIRE(has(r, {"severity", "code", "message"}));
    else if (e == "result") REQUIRE(has(r, {"values"}) && has(r["values"], {"volume_fraction", "shape_count", "seed"}));
    else if (e == "stop") REQUIRE(has(r, {"reason"}));
    else REQUIRE(false);
  }
}

std::size_t count(std::vector<json> const &log, std::string const &event) {
  std::size_t n = 0;
  for (auto const &r : log) n += r.value("event", "") == event;
  return n;
}


#ifndef _WIN32
// Ctrl-C on a placement that cannot finish: `stop` (cancelled), exit 130, no `result`.
void test_interrupt(std::string const &exe) {
  temp_dir dir{"sigint"};
  std::ofstream{dir.path / "cfg.json"} << config({{"type", "volume_fraction"}, {"target_fraction", 0.95}}, 2000000000, false).dump();
  auto const out = (dir.path / "out.txt").string(), logf = (dir.path / "run.jsonl").string(),
             cfg = (dir.path / "cfg.json").string(), outdir = dir.path.string();
  pid_t const pid = fork();
  if (pid == 0) {
    if (!std::freopen(out.c_str(), "w", stdout) || !std::freopen(out.c_str(), "a", stderr)) _exit(127);
    execl(exe.c_str(), exe.c_str(), "--output-dir", outdir.c_str(), "--log", logf.c_str(), cfg.c_str(),
          static_cast<char *>(nullptr));
    _exit(127);
  }
  REQUIRE(pid > 0);
  if (pid <= 0) return;
  // The handler is installed before the log is opened: wait for its first record after the header.
  auto const t0 = std::chrono::steady_clock::now();
  auto const elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  bool started = false;
  while (!started && elapsed() < 30) {
    try {
      started = read_log(logf).size() >= 2;
    } catch (json::exception const &) {
    }
    if (!started) std::this_thread::sleep_for(std::chrono::milliseconds{50});
  }
  REQUIRE(started);
  kill(pid, SIGINT);
  int status = 0;
  pid_t done = 0;
  while ((done = waitpid(pid, &status, WNOHANG)) == 0 && elapsed() < 60)
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
  if (done == 0) {
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
  }
  REQUIRE(done == pid);
  REQUIRE(exit_code(status) == 130);
  auto const log = read_log(logf);
  check_records(log);
  REQUIRE(count(log, "result") == 0);
  REQUIRE(!log.empty() && log.back().value("event", "") == "stop");
  if (!log.empty()) {
    REQUIRE(log.back()["reason"] == "cancelled");
    REQUIRE(log.back()["level"] == "warning");
  }
}
#endif

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::string const exe = argv[1];

  {
    temp_dir dir{"small"};
    auto const small = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 10}}, 100000), true);
    REQUIRE(small.code == 0);
    check_records(small.log);
    // placement, then voxel and svg: begin and end each
    REQUIRE(count(small.log, "rvegen.stage") == 6);
    std::vector<std::string> types;
    for (auto const &r : small.log)
      if (r.value("event", "") == "rvegen.stage" && r["stage"] == "postprocess" && r["phase"] == "begin")
        types.push_back(r["type"]);
    REQUIRE((types == std::vector<std::string>{"voxel", "svg"}));
    REQUIRE(count(small.log, "rvegen.placement") >= 1);
    REQUIRE(count(small.log, "progress") >= 1);
    REQUIRE(count(small.log, "diagnostic") == 0);
    REQUIRE(count(small.log, "result") == 1 && small.log.back()["event"] == "result");
    REQUIRE(small.log.back()["values"]["shape_count"] == 10 && small.log.back()["values"]["seed"] == 7);
    REQUIRE(fs::exists(dir.path / "a.vox"));
  }

  {
    temp_dir dir{"jam"};
    auto const jam =
        run(exe, dir.path, config({{"type", "volume_fraction"}, {"target_fraction", 0.9}}, 300), true);
    REQUIRE(jam.code == 0);
    check_records(jam.log);
    std::size_t diag = 0;
    for (auto const &r : jam.log)
      if (r.value("event", "") == "diagnostic") {
        ++diag;
        REQUIRE(r["code"] == "rve.volume_fraction_short" && r["level"] == "warning" && r["severity"] == "warning");
      }
    REQUIRE(diag == 1);
    REQUIRE(count(jam.log, "result") == 1);
  }

  {
    temp_dir dir{"count"};
    auto const miss = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 400}}, 300, false), true);
    REQUIRE(miss.code == 0);
    check_records(miss.log);
    std::size_t diag = 0;
    for (auto const &r : miss.log)
      if (r.value("event", "") == "diagnostic") {
        ++diag;
        REQUIRE(r["code"] == "rve.count_short" && r["severity"] == "warning");
      }
    REQUIRE(diag == 1);
    REQUIRE(count(miss.log, "result") == 1);
  }

  {
    // Strict: the diagnostic, then `stop` (error) with reached and target, exit 1, no result.
    temp_dir dir{"strict"};
    auto const strict =
        run(exe, dir.path, config({{"type", "volume_fraction"}, {"target_fraction", 0.9}}, 300, true, true), true);
    REQUIRE(strict.code == 1);
    check_records(strict.log);
    REQUIRE(count(strict.log, "result") == 0);
    REQUIRE(count(strict.log, "diagnostic") == 1);
    REQUIRE(strict.log.size() >= 3);
    if (strict.log.size() >= 3) {
      auto const &diag = strict.log[strict.log.size() - 2];
      auto const &stop = strict.log.back();
      REQUIRE(diag.value("event", "") == "diagnostic" && diag["code"] == "rve.volume_fraction_short");
      REQUIRE(stop.value("event", "") == "stop" && stop["level"] == "error");
      REQUIRE(has(stop, {"reason", "reached", "target"}));
      REQUIRE(stop.value("target", 0.0) == 0.9 && stop.value("reached", 1.0) < 0.9);
    }
    REQUIRE(!fs::exists(dir.path / "a.vox"));
  }

  {
    // Many shapes: unthrottled this is a pair per 25 shapes (over a hundred records); the
    // throttle allows one pair per 0.5 s of run time, plus the final one.
    temp_dir dir{"large"};
    auto const large = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 3000}}, 1000000, false, false, 0.003, 0.005), true);
    REQUIRE(large.code == 0);
    check_records(large.log);
    REQUIRE(large.log.back()["values"]["shape_count"] == 3000);
    auto const allowed = static_cast<std::size_t>(large.seconds / 0.5) + 1;
    REQUIRE(count(large.log, "rvegen.placement") <= allowed);
    REQUIRE(count(large.log, "progress") <= allowed);
    REQUIRE(count(large.log, "rvegen.placement") >= 1);
  }

#ifndef _WIN32
  test_interrupt(exe);
#endif

  {
    temp_dir dir{"none"};
    auto const none = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 5}}, 1000), false);
    REQUIRE(none.code == 0);
    REQUIRE(none.log.empty());
    REQUIRE(!fs::exists(dir.path / "run.jsonl"));
    REQUIRE(fs::exists(dir.path / "a.vox"));
  }

  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
