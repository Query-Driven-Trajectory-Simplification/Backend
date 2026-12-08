add_library(data_processing
    src/readers/geolife.cpp
    src/filters/boundingbox.cpp
    src/filters/duplicatetime.cpp
    src/filters/filters.cpp
    src/filters/minsize.cpp
    src/filters/timegap.cpp
)
target_include_directories(data_processing PUBLIC include)

add_executable(convert
    apps/convert.cpp
)
target_link_libraries(convert PRIVATE data_processing Arrow::arrow_shared Parquet::parquet_shared)

add_executable(data_processing_tests
    tests/geolife_test.cpp
    tests/duplicatetime_test.cpp
)
target_link_libraries(data_processing_tests PRIVATE data_processing GTest::gtest_main)
gtest_discover_tests(data_processing_tests)
