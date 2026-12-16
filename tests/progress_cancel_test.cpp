// Smoke test for progress reporting and cancel on rve_generator_base::compute().
//
// 1. Progress records reach the logger for a long-running placement, and
//    shapes_placed is monotonically non-decreasing.
// 2. Setting cancel() to return true halts the generator early — the
//    returned vector size is strictly less than the termination target.
// 3. compute() without progress_options: never cancelled.
// 4. The final state is reported exactly once.

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "rvegen/rvegen.h"

namespace {
// A logger without sinks: the runs whose records these tests do not read.
numsim::log::logger silent_log;
} // namespace

namespace {

int failures = 0;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " __FILE__ ":" << __LINE__    \
                << "\n";                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

// The rvegen.placement records a generator sends to its logger.
struct placements {
  std::vector<rvegen::progress_info> seen;
  std::vector<double> fractions;   // the share done, when there is one
  numsim::log::logger log;
  placements() {
    log.add_sink([this](numsim::log::record const& r) {
      if (r.kind != rvegen::log_events::placement::kind) return;
      if (r.fields.contains("fraction")) fractions.push_back(r.fields["fraction"]);
      seen.push_back({r.fields["placed"], r.fields.value("target", std::size_t{0}),
                      r.fields["volume_fraction"], 0.0});
    });
  }
};

// circle_input borrows distributions by reference; build the distributions
// in the test scope (not in a helper function) so they outlive the inputs.

void test_progress_callback_fires_and_is_monotonic() {
  std::mt19937 engine{42};
  rvegen::uniform_real_distribution<double> pos_x{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> pos_y{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> radius{0.01, 0.02, engine};

  rvegen::only_inside_generator<double>::input_vector inputs;
  inputs.push_back(std::make_unique<rvegen::circle_input<double>>(pos_x, pos_y, radius));

  rvegen::number_of_inclusions<double> termination{500};
  rvegen::only_inside_generator<double> generator;

  placements p;
  rvegen::progress_options opts;
  opts.emit_every = 50;

  auto shapes = generator.compute(inputs, termination, {1.0, 1.0, 0.0}, p.log, opts);
  REQUIRE(shapes.size() == 500);
  std::vector<std::size_t> recorded;
  for (auto const& s : p.seen) recorded.push_back(s.shapes_placed);
  // A count target gives the share done as well.
  REQUIRE(p.fractions.size() == recorded.size());
  REQUIRE(!p.fractions.empty() && p.fractions.back() == 1.0);

  // At least one callback should have fired (500 / 50 ≈ 10 expected).
  REQUIRE(!recorded.empty());
  REQUIRE(recorded.size() >= 5);

  // shapes_placed is monotonically non-decreasing.
  for (std::size_t i = 1; i < recorded.size(); ++i) {
    REQUIRE(recorded[i] >= recorded[i - 1]);
  }

  // Last reported value is <= final accepted size.
  REQUIRE(recorded.back() <= shapes.size());
  // The final state once: the tick at 500 is not followed by a copy.
  REQUIRE(std::count(recorded.begin(), recorded.end(), std::size_t{500}) == 1);
}

void test_cancel_halts_generator() {
  std::mt19937 engine{7};
  rvegen::uniform_real_distribution<double> pos_x{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> pos_y{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> radius{0.01, 0.02, engine};

  rvegen::only_inside_generator<double>::input_vector inputs;
  inputs.push_back(std::make_unique<rvegen::circle_input<double>>(pos_x, pos_y, radius));

  rvegen::number_of_inclusions<double> termination{10000}; // unreachable in a [0,1]² box
  rvegen::only_inside_generator<double> generator;
  generator.set_max_attempts(10'000'000);

  std::atomic<bool> cancel_flag{false};
  const std::size_t cancel_after_n_callbacks = 2;
  std::size_t callback_count = 0;

  numsim::log::logger log;
  log.add_sink([&](numsim::log::record const& r) {
    if (r.kind == rvegen::log_events::placement::kind &&
        ++callback_count >= cancel_after_n_callbacks)
      cancel_flag.store(true);
  });
  rvegen::progress_options opts;
  opts.emit_every = 25;
  opts.cancel = [&cancel_flag] { return cancel_flag.load(); };

  auto shapes = generator.compute(inputs, termination, {1.0, 1.0, 0.0}, log, opts);

  // Cancel triggered well before the 10000-shape target → vector is partial.
  REQUIRE(shapes.size() < 10000);
  // Cancel should fire after at least a few placements were emitted.
  REQUIRE(callback_count >= cancel_after_n_callbacks);
}

void test_progress_carries_termination_target_count() {
  // number_of_inclusions termination should surface its target count
  // as the target of every placement record ("X / N" in a progress bar).
  std::mt19937 engine{11};
  rvegen::uniform_real_distribution<double> pos_x{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> pos_y{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> radius{0.01, 0.02, engine};

  rvegen::only_inside_generator<double>::input_vector inputs;
  inputs.push_back(std::make_unique<rvegen::circle_input<double>>(pos_x, pos_y, radius));

  constexpr std::size_t kTarget = 200;
  rvegen::number_of_inclusions<double> termination{kTarget};
  rvegen::only_inside_generator<double> generator;

  placements p;
  rvegen::progress_options opts;
  opts.emit_every = 50;

  auto shapes = generator.compute(inputs, termination, {1.0, 1.0, 0.0}, p.log, opts);
  REQUIRE(shapes.size() == kTarget);
  auto const& snapshots = p.seen;
  REQUIRE(!snapshots.empty());

  for (auto const& snap : snapshots) {
    REQUIRE(snap.shapes_target == kTarget);
    // current_volume_fraction should be in (0, 1) for a 1x1 box with
    // 0.01-0.02 radius circles — non-zero (we placed shapes) and well
    // below 1.0 (200 small circles can't fill a unit box).
    REQUIRE(snap.volume_fraction > 0.0);
    REQUIRE(snap.volume_fraction < 1.0);
  }

  // Volume fraction should be monotonically non-decreasing as more
  // shapes accumulate (only_inside doesn't remove anything).
  for (std::size_t i = 1; i < snapshots.size(); ++i) {
    REQUIRE(snapshots[i].volume_fraction >= snapshots[i - 1].volume_fraction);
  }
}

void test_progress_target_unknown_for_until_full() {
  // until_full has no notion of "target" — both progress fields stay
  // at the default-zero, signalling "unbounded" to the consumer.
  std::mt19937 engine{13};
  rvegen::uniform_real_distribution<double> pos_x{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> pos_y{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> radius{0.05, 0.07, engine};

  rvegen::only_inside_generator<double>::input_vector inputs;
  inputs.push_back(std::make_unique<rvegen::circle_input<double>>(pos_x, pos_y, radius));

  rvegen::until_full<double> termination;
  rvegen::only_inside_generator<double> generator;
  generator.set_max_attempts(20'000);

  placements p;
  rvegen::progress_options opts;
  opts.emit_every = 5;

  auto shapes = generator.compute(inputs, termination, {1.0, 1.0, 0.0}, p.log, opts);
  REQUIRE(!shapes.empty());
  auto const& snapshots = p.seen;
  REQUIRE(!snapshots.empty() && p.fractions.empty());   // no share done to report

  // until_full leaves both progress targets at zero: a consumer shows the
  // count only.
  REQUIRE(termination.target_count() == 0);
  REQUIRE(termination.target_volume_fraction() == 0.0);
  for (auto const& snap : snapshots) {
    REQUIRE(snap.shapes_target == 0);
  }
}

void test_default_options_match_pre_hook_behaviour() {
  // Calling compute() with no opts argument compiles (default-constructed
  // progress_options never cancels) and places every shape.
  std::mt19937 engine{42};
  rvegen::uniform_real_distribution<double> pos_x{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> pos_y{0.05, 0.95, engine};
  rvegen::uniform_real_distribution<double> radius{0.03, 0.05, engine};

  rvegen::only_inside_generator<double>::input_vector inputs;
  inputs.push_back(std::make_unique<rvegen::circle_input<double>>(pos_x, pos_y, radius));

  rvegen::number_of_inclusions<double> termination{10};
  rvegen::only_inside_generator<double> generator;

  auto shapes = generator.compute(inputs, termination, {1.0, 1.0, 0.0}, silent_log);
  REQUIRE(shapes.size() == 10);
}

} // namespace

int main() {
  test_default_options_match_pre_hook_behaviour();
  test_progress_callback_fires_and_is_monotonic();
  test_cancel_halts_generator();

  if (failures > 0) {
    std::cerr << failures << " progress/cancel test failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "progress_cancel_test: PASS\n";
  return EXIT_SUCCESS;
}
