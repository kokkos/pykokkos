#include "scratch.hpp"

#include <Kokkos_Core.hpp>

#include "traits.hpp"

namespace {
template <size_t SpaceIdx>
void bind_scratch_size_max(py::module& kokkos) {
  using space = execution_space_t<SpaceIdx>;
  if constexpr (is_available<space>::value) {
    kokkos.def(
        "scratch_size_max_for_space",
        [](const space&, int level) {
          return Kokkos::TeamPolicy<space>::scratch_size_max(level);
        },
        py::arg("space"), py::arg("level") = 0);
  }
}

template <size_t... SpaceIdx>
void bind_scratch_sizes(py::module& kokkos, std::index_sequence<SpaceIdx...>) {
  (bind_scratch_size_max<SpaceIdx>(kokkos), ...);
}
}  // namespace

void generate_scratch(py::module& kokkos) {
  bind_scratch_sizes(kokkos, std::make_index_sequence<ExecutionSpacesEnd>{});
}
