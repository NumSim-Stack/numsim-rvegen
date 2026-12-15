// `rvegen --log FILE`: the numsim-log run log of a small run has the header,
// the stage, placement, progress and result records with their required keys;
// a jammed placement writes rve.volume_fraction_short; no --log, no log file.
//
// Usage: rvegen_run_log_test <rvegen executable>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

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

json config(json termination, int attempts) {
  return {{"domain_box", {1.0, 1.0, 0.0}},
          {"seed", 7},
          {"distributions",
           {{"x", {{"type", "uniform_real"}, {"a", 0.1}, {"b", 0.9}}},
            {"r", {{"type", "uniform_real"}, {"a", 0.08}, {"b", 0.12}}}}},
          {"shapes", {{{"type", "circle_input"}, {"pos_x_dist", "x"}, {"pos_y_dist", "x"}, {"radius_dist", "r"}}}},
          {"generator", {{"type", "only_inside"}, {"max_attempts", attempts}}},
          {"termination", std::move(termination)},
          {"postprocess",
           {{{"type", "voxel"}, {"nx", 16}, {"ny", 16}, {"nz", 1}, {"output_path", "a.vox"}},
            {{"type", "svg"}, {"canvas_width", 200.0}, {"output_path", "a.svg"}}}}};
}

// Runs the CLI in `dir` on `cfg`; returns the lines of the log, if any.
std::vector<json> run(std::string const &exe, fs::path const &dir, json const &cfg, bool with_log) {
  fs::create_directories(dir);
  std::ofstream{dir / "cfg.json"} << cfg.dump();
  auto const cmd = "\"" + exe + "\" --output-dir \"" + dir.string() + "\"" +
                   (with_log ? " --log \"" + (dir / "run.jsonl").string() + "\"" : "") + " \"" +
                   (dir / "cfg.json").string() + "\" > \"" + (dir / "out.txt").string() + "\" 2>&1";
  std::system(cmd.c_str());
  std::vector<json> lines;
  std::ifstream in{dir / "run.jsonl"};
  for (std::string l; std::getline(in, l);) lines.push_back(json::parse(l));
  return lines;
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
    if (e == "rvegen.stage") REQUIRE(has(r, {"stage", "phase"}));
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

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  std::string const exe = argv[1];
  auto const root = fs::temp_directory_path() / "rvegen_run_log_test";
  fs::remove_all(root);

  auto const small = run(exe, root / "small", config({{"type", "number_of_inclusions"}, {"target", 10}}, 100000), true);
  check_records(small);
  REQUIRE(count(small, "rvegen.stage") == 6); // placement, voxelisation, outputs: begin and end
  REQUIRE(count(small, "rvegen.placement") >= 1);
  REQUIRE(count(small, "progress") >= 1);
  REQUIRE(count(small, "diagnostic") == 0);
  REQUIRE(count(small, "result") == 1 && small.back()["event"] == "result");
  REQUIRE(small.back()["values"]["shape_count"] == 10 && small.back()["values"]["seed"] == 7);
  REQUIRE(fs::exists(root / "small" / "a.vox"));

  auto const jam = run(exe, root / "jam", config({{"type", "volume_fraction"}, {"target_fraction", 0.9}}, 300), true);
  check_records(jam);
  std::size_t diag = 0;
  for (auto const &r : jam)
    if (r.value("event", "") == "diagnostic") {
      ++diag;
      REQUIRE(r["code"] == "rve.volume_fraction_short" && r["level"] == "warning" && r["severity"] == "warning");
    }
  REQUIRE(diag == 1);
  REQUIRE(count(jam, "result") == 1);

  auto const none = run(exe, root / "none", config({{"type", "number_of_inclusions"}, {"target", 5}}, 1000), false);
  REQUIRE(none.empty());
  REQUIRE(!fs::exists(root / "none" / "run.jsonl"));
  REQUIRE(fs::exists(root / "none" / "a.vox"));

  fs::remove_all(root);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
