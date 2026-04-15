// GoogleTest entry point.
// Actual tests are registered in later tasks (5+).
#include <gtest/gtest.h>

// At least one test so GoogleTest doesn't warn about "0 tests registered".
TEST(Sanity, CompilerWorks) {
    EXPECT_EQ(2 + 2, 4);
}
