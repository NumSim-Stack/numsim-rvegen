// `rvegen --log FILE`: the numsim-log run log of a small run has the header,
// the stage, placement, progress and result records with their required keys;
// a jammed placement writes rve.volume_fraction_short, a missed count
// rve.count_short; a strict miss ends with `stop` (error, no warning before
// it) and exit 1; the run's lines go to stdout; a large placement writes a
// bounded number of records; an ensemble logs a stage and a row per run;
// no --log, no log file.
//
// Usage: rvegen_run_log_test <rvegen executable>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/wait.h>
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

// cmd.exe strips the first and last quote of a line that starts with one, so
// the whole line is quoted once more there.
int shell(std::string const &cmd) {
#ifdef _WIN32
  return std::system(("\"" + cmd + "\"").c_str());
#else
  return std::system(cmd.c_str());
#endif
}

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
  std::string out, err;   // stdout, stderr
};

std::string read_text(fs::path const &file) {
  std::ifstream in{file};
  return {std::istreambuf_iterator<char>{in}, {}};
}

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
                   (dir / "cfg.json").string() + "\" > \"" + (dir / "out.txt").string() + "\" 2> \"" +
                   (dir / "err.txt").string() + "\"";
  auto const t0 = std::chrono::steady_clock::now();
  outcome o;
  o.code = exit_code(shell(cmd));
  o.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  o.log = read_log(dir / "run.jsonl");
  o.out = read_text(dir / "out.txt");
  o.err = read_text(dir / "err.txt");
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
  REQUIRE((log[0]["vocabularies"] == json{{"core", "1.1"}, {"rvegen", "1.0"}}));
  for (std::size_t i = 1; i < log.size(); ++i) {
    auto const &r = log[i];
    REQUIRE(has(r, {"t", "level", "event"}));
    auto const e = r.value("event", "");
    if (e == "stage") {
      REQUIRE(has(r, {"name", "phase"}));
      REQUIRE(r["name"] == "placement" || (r["name"] == "postprocess" && (r["phase"] != "begin" || has(r, {"type"}))));
    }
    else if (e == "rvegen.placement") REQUIRE(has(r, {"placed", "volume_fraction"}) &&
                                             (!r.contains("fraction") || (r["fraction"] >= 0 && r["fraction"] <= 1)));
    else if (e == "diagnostic") REQUIRE(has(r, {"severity", "code", "message"}));
    else if (e == "result") REQUIRE(has(r, {"values"}) && has(r["values"], {"volume_fraction", "shape_count", "seed", "report"}));
    else if (e == "stop") REQUIRE(has(r, {"reason"}));
    else if (e == "rvegen.file_written") REQUIRE(has(r, {"path", "type", "bytes"}));
    else if (e == "message") REQUIRE(has(r, {"text"}) && (r["level"] == "info" || r["level"] == "debug"));
    else REQUIRE(false);
  }
}

// A missed target (not a writer's warning or "no postprocess entries").
bool placement_diagnostic(json const &r) {
  return r.value("event", "") == "diagnostic" && r.value("code", "").ends_with("_short");
}

std::size_t count(std::vector<json> const &log, std::string const &event) {
  std::size_t n = 0;
  for (auto const &r : log) n += r.value("event", "") == event;
  return n;
}

json find(std::vector<json> const &log, std::string const &event) {
  for (auto const &r : log)
    if (r.value("event", "") == event) return r;
  return json::object();
}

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
    REQUIRE(count(small.log, "stage") == 6);
    std::vector<std::string> types;
    for (auto const &r : small.log)
      if (r.value("event", "") == "stage" && r["name"] == "postprocess" && r["phase"] == "begin")
        types.push_back(r["type"]);
    REQUIRE((types == std::vector<std::string>{"voxel", "svg"}));
    REQUIRE(count(small.log, "rvegen.placement") >= 1);
    // One event per progress tick; the final state (all 10 placed) once.
    std::size_t finals = 0;
    for (auto const &r : small.log)
      if (r.value("event", "") == "rvegen.placement" && r["placed"] == 10) {
        ++finals;
        REQUIRE(r.value("fraction", 0.0) == 1.0);
      }
    REQUIRE(finals == 1);
    for (auto const &r : small.log) REQUIRE(!placement_diagnostic(r));
    // The result ends the generation, before the writers.
    REQUIRE(find(small.log, "stage")["name"] == "placement");
    REQUIRE(count(small.log, "result") == 1);
    auto const res = find(small.log, "result");
    REQUIRE(res["values"]["shape_count"] == 10 && res["values"]["seed"] == 7);
    REQUIRE(res["values"]["report"]["termination"] == "number_of_inclusions");
    REQUIRE(fs::exists(dir.path / "a.vox"));
    // One record per file written, with its size.
    REQUIRE(count(small.log, "rvegen.file_written") == 2);
    auto const vox = find(small.log, "rvegen.file_written");
    REQUIRE(vox["type"] == "voxel" && vox["bytes"] == fs::file_size(dir.path / "a.vox"));
    // The terminal sink prints the run's lines on stdout, as before the log.
    REQUIRE(small.err.find("rvegen: generated") == std::string::npos);
    REQUIRE(small.out.find("rvegen: generated 10 shapes\n") != std::string::npos);
    REQUIRE(small.out.find("rvegen: post-process 'svg' done\n") != std::string::npos);
  }

  {
    // random_generator places shapes centred outside the box; the result
    // gives the same count and volume fraction as the final placement event.
    temp_dir dir{"outside"};
    auto cfg = config({{"type", "number_of_inclusions"}, {"target", 30}}, 100000, false);
    cfg["generator"]["type"] = "random";
    cfg["distributions"]["x"]["a"] = -0.3;
    cfg["distributions"]["x"]["b"] = 1.3;
    auto const out = run(exe, dir.path, cfg, true);
    REQUIRE(out.code == 0);
    check_records(out.log);
    json last;
    for (auto const &r : out.log)
      if (r.value("event", "") == "rvegen.placement") last = r;
    auto const res = find(out.log, "result")["values"];
    REQUIRE(!last.is_null() && !res.is_null());
    if (!last.is_null() && !res.is_null()) {
      REQUIRE(last["placed"] == 30 && res["shape_count"] == 30);
      REQUIRE(last["volume_fraction"].get<double>() == res["volume_fraction"].get<double>());
      REQUIRE(res["volume_fraction"].get<double>() > 0.0);
    }
  }

  {
    temp_dir dir{"jam"};
    auto const jam =
        run(exe, dir.path, config({{"type", "volume_fraction"}, {"target_fraction", 0.9}}, 300), true);
    REQUIRE(jam.code == 0);
    check_records(jam.log);
    std::size_t diag = 0;
    for (auto const &r : jam.log)
      if (placement_diagnostic(r)) {
        ++diag;
        REQUIRE(r["code"] == "rve.volume_fraction_short" && r["level"] == "warning" && r["severity"] == "warning");
      }
    REQUIRE(diag == 1);
    REQUIRE(count(jam.log, "result") == 1);
    REQUIRE(jam.err.find("rvegen: warning - volume_fraction: reached ") != std::string::npos);
  }

  {
    temp_dir dir{"count"};
    auto const miss = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 400}}, 300, false), true);
    REQUIRE(miss.code == 0);
    check_records(miss.log);
    std::size_t diag = 0;
    for (auto const &r : miss.log)
      if (placement_diagnostic(r)) {
        ++diag;
        REQUIRE(r["code"] == "rve.count_short" && r["severity"] == "warning");
      }
    REQUIRE(diag == 1);
    REQUIRE(count(miss.log, "result") == 1);
  }

  {
    // Strict: `stop` (error) with reached and target, exit 1, no warning, no result.
    temp_dir dir{"strict"};
    auto const strict =
        run(exe, dir.path, config({{"type", "volume_fraction"}, {"target_fraction", 0.9}}, 300, true, true), true);
    REQUIRE(strict.code == 1);
    check_records(strict.log);
    REQUIRE(count(strict.log, "result") == 0);
    for (auto const &r : strict.log) REQUIRE(!placement_diagnostic(r));
    REQUIRE(strict.log.size() >= 2);
    if (strict.log.size() >= 2) {
      auto const &stop = strict.log.back();
      REQUIRE(stop.value("event", "") == "stop" && stop["level"] == "error");
      REQUIRE(has(stop, {"reason", "reached", "target"}));
      REQUIRE(stop.value("target", 0.0) == 0.9 && stop.value("reached", 1.0) < 0.9);
    }
    REQUIRE(!fs::exists(dir.path / "a.vox"));
    REQUIRE(strict.err.find("rvegen: error: target not reached - volume_fraction: reached ") !=
            std::string::npos);
    REQUIRE(strict.err.find("warning") == std::string::npos);
  }

  {
    // Many shapes: unthrottled this is a record per 25 shapes (120); the
    // throttle allows one per 0.5 s of run time, plus the last one held back
    // and the final one.
    temp_dir dir{"large"};
    auto const large = run(exe, dir.path, config({{"type", "number_of_inclusions"}, {"target", 3000}}, 1000000, false, false, 0.003, 0.005), true);
    REQUIRE(large.code == 0);
    check_records(large.log);
    REQUIRE(find(large.log, "result")["values"]["shape_count"] == 3000);
    auto const allowed = static_cast<std::size_t>(large.seconds / 0.5) + 3;
    REQUIRE(count(large.log, "rvegen.placement") <= allowed);
    REQUIRE(count(large.log, "rvegen.placement") >= 1);
  }

  {
    // An ensemble logs a realisation stage and a row per run; the table is the same.
    temp_dir dir{"ensemble"};
    std::ofstream{dir.path / "cfg.json"} << config({{"type", "number_of_inclusions"}, {"target", 5}}, 1000, false).dump();
    auto const cmd = "\"" + exe + "\" ensemble \"" + (dir.path / "cfg.json").string() +
                     "\" --seeds 2 --sizes 1,2 --grid 16 --no-gaps --log \"" + (dir.path / "run.jsonl").string() +
                     "\" --output \"" + (dir.path / "t.csv").string() + "\" > \"" + (dir.path / "out.txt").string() + "\"";
    REQUIRE(exit_code(shell(cmd)) == 0);
    auto const log = read_log(dir.path / "run.jsonl");
    REQUIRE(count(log, "rvegen.ensemble_row") == 4);
    std::size_t begins = 0;
    for (auto const &r : log)
      if (r.value("event", "") == "stage" && r["name"] == "realisation" && r["phase"] == "begin") {
        ++begins;
        REQUIRE(has(r, {"size", "seed", "index", "total"}));
      }
    REQUIRE(begins == 4);
    auto const out = read_text(dir.path / "out.txt");
    REQUIRE(out.find("rvegen: ensemble 4 / 4: size 2, seed 2, 20 inclusions") != std::string::npos);
    std::string const table = read_text(dir.path / "t.csv");
    REQUIRE(std::count(table.begin(), table.end(), '\n') == 5);
  }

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
