#pragma once

// Shared by the parts of extra_types_smoke (#188: one 4000-line file
// needed 1.8 GB to compile; four parts stay below half of that peak).

#include <cstdlib>
#include <iostream>

namespace ets {

inline int failures = 0;

#define REQUIRE(cond)                                                          \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "REQUIRE failed: " #cond " at " __FILE__ ":" << __LINE__    \
                << "\n";                                                       \
      ++::ets::failures;                                                       \
    }                                                                          \
  } while (0)

// Defined in extra_types_smoke_<1-4>.cpp, run by main in its order.
void test_periodic_collision_across_box_faces();
void test_periodic_aabb_overlap_helper();
void test_random_generator_allows_outside_box();
void test_rectangle_input_via_registry();
void test_box_input_via_registry();
void test_until_full_lets_generator_max_attempts_cap();
void test_ellipse_basics_and_rotation();
void test_ellipse_collision_via_gte();
void test_circle_ellipse_collision();
void test_ellipse_input_via_registry();
void test_polyline_tube_inside_along_segment();
void test_polyline_tube_bend_inside_corner();
void test_polyline_tube_volume_and_bbox();
void test_polyline_tube_translate_via_set_middle_point();
void test_vtk_legacy_writer_header_and_size();
void test_gmsh_geo_writer_periodic_2d();
void test_gmsh_geo_writer_periodic_3d();
void test_gmsh_geo_writer_non_periodic_unchanged();
void test_gmsh_geo_writer_sets_occ_factory_and_fragments();
void test_gmsh_geo_writer_clips_inclusions_leaving_the_domain();
void test_gmsh_geo_writer_unsupported_shape_throws();
void test_gmsh_geo_writer_emits_rotated_ellipse_and_round_trip_numbers();
void test_gmsh_geo_writer_2d_physical_groups_per_phase();
void test_gmsh_geo_writer_3d_physical_groups_per_phase();
void test_gmsh_geo_writer_without_phases_emits_no_physical_groups();
void test_gmsh_geo_writer_periodic_and_phases_combine();
void test_gmsh_geo_writer_periodic_and_phases_combine_3d();
void test_gmsh_geo_writer_physical_groups_emitted_in_alpha_order();
void test_gmsh_geo_writer_phases_unknown_name_throws();
void test_gmsh_geo_writer_strict_mode_rejects_untagged_shape();
void test_gmsh_geo_writer_strict_mode_no_phases_attached_is_noop();
void test_voxel_writer_strict_mode_rejects_untagged_shape();
void test_vtk_legacy_writer_strict_mode_rejects_untagged_shape();
void test_oriented_uniform_uniform_regime();
void test_oriented_uniform_concentrated_regime();
void test_voronoi_cell_unit_cube_volume_and_inside();
void test_voronoi_cell_face_with_collinear_first_three_vertices();
void test_voronoi_cell_scale_invariant_collinear_threshold();
void test_voronoi_cell_translate_via_set_middle_point();
void test_stl_ascii_reader_triangle_count();
void test_mesh_inclusion_inside_outside_cube();
void test_mesh_inclusion_volume_unit_cube();
void test_mesh_inclusion_translate_via_set_middle_point();
void test_ply_ascii_reader_triangulates_quad_faces();
void test_ply_ascii_reader_round_trips_through_mesh_inclusion();
void test_ply_ascii_reader_rejects_binary_format();
void test_ply_binary_reader_round_trips_unit_cube();
void test_ply_auto_detect_routes_binary_and_ascii();
void test_ply_binary_reader_rejects_ascii_format();
void test_ply_binary_reader_short_read_throws();
void test_ply_ascii_reader_rejects_missing_xyz();
void test_ply_ascii_reader_skips_extra_vertex_properties();
void test_ply_ascii_reader_rejects_out_of_range_index();
void test_stl_ascii_reader_rejects_binary_stl();
void test_polyline_tube_input_via_registry();
void test_polyline_tube_input_direct_ctor();
void test_polyline_tube_input_missing_dist_throws();
void test_polyline_tube_directional_input_via_registry();
void test_circle_schema_annotations();
void test_circle_schema_driven_ctor();
void test_sphere_schema_annotations();
void test_sphere_schema_driven_ctor();
void test_rectangle_schema_annotations();
void test_rectangle_schema_driven_ctor();
void test_box_schema_annotations();
void test_box_schema_driven_ctor();
void test_ellipse_schema_annotations();
void test_ellipse_schema_driven_ctor();
void test_bingham_uniform_regime_unit_length();
void test_bingham_prolate_clusters_on_axis();
void test_bingham_oblate_avoids_axis();
void test_bingham_uniform_kappa_zero_spreads_over_sphere();
void test_bingham_operator_call_matches_sample();
void test_bingham_rotated_oblate_avoids_axis();
void test_bingham_rotated_axis();
void test_bingham_implements_direction_distribution_base();
void test_polyline_tube_oriented_input_aligns_with_bingham_axis();
void test_polyline_tube_oriented_input_uses_scalar_position_distributions();
void test_direction_distribution_registry_builds_bingham_from_json();
void test_direction_distribution_registry_schema_has_descriptions();
void test_weave_generator_tube_count_matches_warp_plus_weft();
void test_weave_generator_warp_yarns_run_along_x();
void test_weave_generator_weft_yarns_run_along_y();
void test_weave_generator_warp_and_weft_interlace_180_out_of_phase();
void test_weave_generator_phase_tagging();
void test_weave_generator_validation_throws_on_bad_input();
void test_tow_weave_generator_expands_each_yarn_to_n_fibres();
void test_tow_weave_generator_propagates_phase_names();
void test_tow_weave_generator_validation_throws();
void test_cluster_seeds_2d_count_and_bounds();
void test_cluster_seeds_2d_seeds_cluster_around_centers();
void test_cluster_seeds_2d_validation_throws();
void test_voronoi_generator_3d_single_seed_returns_full_box();
void test_voronoi_generator_3d_two_seeds_split_by_bisector();
void test_voronoi_generator_3d_partition_invariant();
void test_voronoi_generator_3d_validation_throws();
void test_cluster_seeds_2d_compose_with_voronoi();
void test_tow_weave_generator_n_fibres_1_collapses_to_yarn_centerline();
void test_voronoi_generator_2d_single_seed_returns_full_domain();
void test_voronoi_generator_2d_two_seeds_split_by_bisector();
void test_voronoi_generator_2d_four_corner_seeds_quadrant_split();
void test_voronoi_generator_2d_cells_cover_domain();
void test_voronoi_generator_2d_each_cell_contains_its_seed();
void test_voronoi_generator_2d_validation_throws();
void test_convex_polygon_unit_square_basics();
void test_convex_polygon_triangle_area_and_inside();
void test_convex_polygon_set_middle_point_translates_vertices();
void test_convex_polygon_bounding_box_is_aabb();
void test_convex_polygon_clone_is_independent_copy();
void test_convex_polygon_rejects_too_few_vertices();
void test_convex_polygon_wraps_voronoi_cell();
void test_gmsh_geo_writer_emits_plane_surface_for_convex_polygon();
void test_gmsh_geo_writer_polygon_id_appears_in_physical_group();
void test_gmsh_geo_writer_emits_mesh_size_directives_when_set();
void test_gmsh_geo_writer_emits_element_order_when_set();
void test_gmsh_geo_writer_omits_element_order_when_default();
void test_gmsh_geo_writer_emits_algorithm_when_set();
void test_gmsh_geo_writer_emits_recombine_when_set();
void test_gmsh_geo_writer_omits_algorithm_and_recombine_when_default();
void test_gmsh_geo_writer_keeps_placeholders_when_mesh_size_default();
void test_voronoi_to_shapes_helper_returns_shape_vector();
void test_svg_writer_emits_polygon_element_for_convex_polygon();
void test_phase_collection_basics_and_ids();
void test_phase_collection_duplicate_throws();
void test_phase_collection_at_unknown_throws();
void test_stl_ascii_reader_parse_error_includes_position();
void test_mesh_inclusion_input_via_registry();
void test_mesh_inclusion_input_accepts_canonical_mesh_path();
void test_mesh_inclusion_input_max_triangles_key();
void test_mesh_inclusion_input_rejects_both_mesh_and_stl_path();
void test_mesh_inclusion_input_rejects_neither_mesh_nor_stl_path();
void test_mesh_inclusion_input_missing_file_throws();
void test_mesh_inclusion_input_accepts_binary_stl();
void test_read_mesh_file_dispatches_stl_and_ply();
void test_read_mesh_file_unknown_extension_throws();
void test_read_mesh_file_trims_trailing_whitespace();
void test_ply_ascii_reader_tolerates_unknown_header_lines();
void test_ply_ascii_reader_parse_error_includes_position();
void test_mesh_inclusion_input_accepts_ply_via_dispatch();
void test_mesh_inclusion_input_empty_stl_throws();
void test_load_phases_from_json_rejects_non_array();
void test_load_phases_from_json_rejects_missing_name();
void test_load_phases_from_json_rejects_material();
void test_load_phases_from_json_round_trip();
void test_input_stamps_phase_name_on_produced_shape();
void test_input_phase_name_default_is_empty();
void test_input_metadata_json_field_merges_into_info();
void test_input_metadata_overrides_phase_name();
void test_info_generic_metadata_round_trip();
void test_stl_binary_reader_basic();
void test_stl_binary_reader_short_file_throws();
void test_stl_binary_reader_sanity_cap_throws();
void test_stl_auto_detect_dispatches_correctly();
void test_voxel_writer_emits_phase_ids_from_phase_collection();
void test_vtk_legacy_writer_emits_phase_ids_from_phase_collection();
void test_voxel_writer_unknown_phase_name_throws();
void test_voxel_writer_without_phases_keeps_shape_index_mode();
void test_voxel_writer_header_lists_phase_names_when_attached();

} // namespace ets
