CXX ?= g++
CXXFLAGS ?= -std=c++17 -pthread -Ofast -Wall -Wextra -pedantic -I./src/structure/include -I./src/diff_flow -I./src/legality -I./src/heuristic
OPENMP_FLAGS ?= -fopenmp
CXXFLAGS += $(OPENMP_FLAGS)
TARGET ?= cadd0037
BUILD_DIR ?= build

SRCS := src/main.cpp $(wildcard src/structure/src/*.cpp) $(wildcard src/diff_flow/*.cpp) $(wildcard src/diff_flow/forward/*.cpp) $(wildcard src/diff_flow/backward/*.cpp) $(wildcard src/legality/*.cpp) $(wildcard src/heuristic/*.cpp)
OBJS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SRCS))
DEPS := $(OBJS:.o=.d)

.PHONY: all clean testcase-description testcase4-10x test-lse test-timing-cleanup test-schedule test-connection-pruning

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(DEPS)

clean:
	rm -rf $(BUILD_DIR) $(TARGET)

testcase-description:
	python3 tools/generate_description_testcase.py --out testcase0

testcase4-10x:
	python3 tools/clone_testcase.py testcase4 testcase4_10x --copies 10

test-lse:
	$(CXX) $(CXXFLAGS) tests/lse_objective_test.cpp \
	  $(filter-out build/src/main.o,$(OBJS)) -o build/lse_objective_test
	build/lse_objective_test

test-schedule: $(OBJS)
	$(CXX) $(CXXFLAGS) tests/schedule_controller_test.cpp \
	  $(filter-out build/src/main.o,$(OBJS)) -o build/schedule_controller_test
	build/schedule_controller_test

test-timing-cleanup:
	$(CXX) $(CXXFLAGS) tests/timing_cleanup_test.cpp \
	  $(filter-out build/src/main.o,$(OBJS)) -o build/timing_cleanup_test
	build/timing_cleanup_test

test-connection-pruning: $(OBJS)
	$(CXX) $(CXXFLAGS) tests/connection_pruning_test.cpp \
	  build/src/diff_flow/connection_pruning.o -o build/connection_pruning_test
	build/connection_pruning_test
