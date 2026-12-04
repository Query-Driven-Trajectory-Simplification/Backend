set(FETCHCONTENT_FULLY_DISCONNECTED OFF)
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

include(FetchContent)

FetchContent_Declare(
    magic_enum
    URL https://github.com/Neargye/magic_enum/archive/refs/tags/v0.9.7.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM
)
FetchContent_MakeAvailable(magic_enum)

add_library(engine
    src/core/trajectory_db.cpp
    src/io/parquet_loader.cpp
    src/io/workload_export.cpp
    src/pipeline/config.cpp
    src/pipeline/pipeline.cpp
    src/pipeline/scorer.cpp
    src/pipeline/test_workloads.cpp
    src/selection/rdp.cpp
    src/selection/bottom_up.cpp
    src/selection/distance_functions.cpp
    src/selection/sed.cpp
    src/selection/uniform.cpp
    src/selection/selector.cpp
    src/split/split.cpp
    src/allocation/budget_allocator.cpp
    src/allocation/size_proportional.cpp
    src/query/where_at_query.cpp
    src/core/interpolation.cpp
    src/core/simplification.cpp
    src/evaluator/evaluator.cpp
    src/evaluator/knn.cpp
    src/query/knn.cpp
    src/query/frechet_helper.cpp
    src/query/continuous_frechet.cpp
    src/evaluator/where_at.cpp
    src/query/range_query.cpp
    src/evaluator/range.cpp
    src/query/join.cpp
    src/evaluator/join.cpp
    src/evaluator/combined.cpp
    src/query/route_clustering.cpp
    src/evaluator/route_clustering.cpp
    src/teacher/workloads.cpp
    src/teacher/objective.cpp
    src/teacher/curves.cpp
    src/teacher/greedy.cpp
    src/teacher/teacher.cpp
    src/student/candidate_pool.cpp
    src/student/range_sampler.cpp
    src/student/features.cpp
    src/student/point_selection/point_selection.cpp
    src/student/point_selection/pool_selector.cpp
    src/student/point_selection/prepared_pool.cpp
    src/student/point_selection/segment_scores.cpp
    src/student/student_model.cpp
    src/student/water_filling.cpp
    src/student/student.cpp
)

target_include_directories(engine PUBLIC include)
target_link_libraries(engine PRIVATE Arrow::arrow_shared Parquet::parquet_shared
    nlohmann_json::nlohmann_json magic_enum::magic_enum)

add_executable(run
    apps/run.cpp
)

target_link_libraries(run PRIVATE engine)

add_executable(teacher_eval
    apps/teacher_eval.cpp
)

target_link_libraries(teacher_eval PRIVATE engine)

add_executable(student_tool
    apps/student_tool.cpp
)

target_link_libraries(student_tool PRIVATE engine nlohmann_json::nlohmann_json)

add_executable(engine_tests
    tests/allocation/size_proportional_test.cpp
    tests/core/interpolation_test.cpp
    tests/core/parallel_test.cpp
    tests/core/projection_test.cpp
    tests/core/simplification_test.cpp
    tests/core/subset_test.cpp
    tests/evaluator/combined_test.cpp
    tests/evaluator/evaluator_test.cpp
    tests/io/parquet_loader_test.cpp
    tests/pipeline/config_test.cpp
    tests/query/continuous_frechet_test.cpp
    tests/query/join_test.cpp
    tests/query/knn_test.cpp
    tests/query/range_test.cpp
    tests/query/route_clustering_test.cpp
    tests/query/where_at_test.cpp
    tests/selection/bottom_up_test.cpp
    tests/selection/rdp_test.cpp
    tests/selection/sed_test.cpp
    tests/selection/simplify_database_test.cpp
    tests/split/random_split_test.cpp
    tests/split/time_split_test.cpp
    tests/teacher/certificate_test.cpp
    tests/teacher/curves_test.cpp
    tests/teacher/teacher_test.cpp
    tests/student/student_test.cpp
)
target_link_libraries(engine_tests PRIVATE engine GTest::gtest_main Arrow::arrow_shared Parquet::parquet_shared)
gtest_discover_tests(engine_tests)
