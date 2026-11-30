#pragma once

// A context owns the shape dispatchers a run uses: the collision dispatcher
// (narrow-phase tests in the generators and the statistics) and the mesh
// dispatcher (shape -> triangle mesh in the 3D writers), and registries for
// types of its own (distributions, direction distributions, inputs,
// generators, terminations, post-processes). Without one,
// everything uses the process-wide defaults, collision_dispatcher<T>::
// instance() and mesh_dispatcher<T>::instance(), as before.
//
//   rvegen::context<double> ctx;                 // built-ins registered
//   ctx.meshes().register_shape<my_shape<double>>();
//   rvegen::register_type<my_generator<double>>(ctx.types().generators, "mine");
//   rvegen::pipeline_options opts;
//   opts.context = &ctx;                         // this run uses ctx
//   auto result = rvegen::run_pipeline(config, opts);
//
// or, for code that calls the library directly:
//
//   rvegen::context_scope scope{ctx};            // this thread uses ctx
//   ...                                          // until scope ends
//
// Thread safety:
//   * Register into a context before it is used. Afterwards its lookups are
//     read-only and any number of threads may use it at once.
//   * Two runs on two contexts share no dispatcher state and may run
//     concurrently, with different registrations.
//   * context_scope is per thread: it changes nothing for other threads.
//     A generator or writer must run on the thread that holds the scope
//     (the library starts no threads of its own). Scopes end in reverse
//     order, and the context must outlive them (checked in debug builds).
//   * The defaults and the per-thread "current" pointers are inline
//     variables: one per program, but one per shared library when rvegen
//     is compiled into several with hidden symbols (as instance() was).
//
// Types (#187): a run looks a "type" name up in types() of its context
// first, then in the process-wide registries (object_registry::instance()),
// which are filled once with the built-ins (register_all_types). So a type
// registered in a context is known to that context's runs only, and may
// replace a built-in there. types() starts empty, with and without `empty`.
// A type registered in an instance() is visible to every run.
// pipeline_options::context selects the registries; context_scope has no
// effect on them.

#include <cassert>

#include "intersection/collision_dispatcher.h"
#include "registry/register_collisions.h"
#include "registry/register_meshes.h"
#include "registry/registry_types.h"
#include "visualization/mesh_dispatcher.h"

namespace rvegen {

template <typename T = double>
class context {
public:
  struct empty_t {
    explicit empty_t() = default;
  };
  // context<T>{context<T>::empty}: no pair and no mesh registered. Pairs
  // then fall back to the bounding boxes; the writers still install the
  // built-in meshes on first use.
  static constexpr empty_t empty{};

  // The built-in collision pairs and meshes, registered.
  context() {
    register_all_collision_pairs<T>(_collisions);
    register_all_meshes<T>(_meshes);
  }
  explicit context(empty_t) noexcept {}

  // The scopes and the bound rows point into the dispatchers.
  context(context const&) = delete;
  context& operator=(context const&) = delete;

  [[nodiscard]] collision_dispatcher<T>& collisions() noexcept {
    return _collisions;
  }
  [[nodiscard]] collision_dispatcher<T> const& collisions() const noexcept {
    return _collisions;
  }
  [[nodiscard]] mesh_dispatcher<T>& meshes() noexcept { return _meshes; }
  [[nodiscard]] mesh_dispatcher<T> const& meshes() const noexcept {
    return _meshes;
  }
  // The types of this context, besides the process-wide ones.
  [[nodiscard]] type_registries<T>& types() noexcept { return _types; }
  [[nodiscard]] type_registries<T> const& types() const noexcept { return _types; }

private:
  collision_dispatcher<T> _collisions;
  mesh_dispatcher<T> _meshes;
  type_registries<T> _types;
};

// While alive, `ctx` is the context of the calling thread: current() of
// both dispatchers returns its dispatchers. Scopes nest; destroying one
// puts back what was current before. A null context leaves the thread's
// current context as it is.
template <typename T = double>
class context_scope {
public:
  explicit context_scope(context<T>& ctx) noexcept : context_scope{&ctx} {}
  explicit context_scope(context<T>* ctx) noexcept {
    if (!ctx) return;
    _ctx = ctx;
    _collisions = collision_dispatcher<T>::exchange_current(&ctx->collisions());
    _meshes = mesh_dispatcher<T>::exchange_current(&ctx->meshes());
  }
  // Scopes end in reverse order of their start, and a context outlives
  // every scope on it.
  ~context_scope() {
    if (!_ctx) return;
    assert(&collision_dispatcher<T>::current() == &_ctx->collisions() &&
           "context_scope: scopes on one thread must end in reverse order");
    collision_dispatcher<T>::exchange_current(_collisions);
    mesh_dispatcher<T>::exchange_current(_meshes);
  }
  context_scope(context_scope const&) = delete;
  context_scope& operator=(context_scope const&) = delete;

private:
  context<T>* _ctx{nullptr};
  collision_dispatcher<T>* _collisions{nullptr};
  mesh_dispatcher<T>* _meshes{nullptr};
};

template <typename T>
context_scope(context<T>&) -> context_scope<T>;

} // namespace rvegen
