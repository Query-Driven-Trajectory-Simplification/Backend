#pragma once

#include "backend/engine/core/simplification.hpp"
#include "backend/engine/core/trajectory_db.hpp"
#include "backend/engine/teacher/curves.hpp"
#include "backend/engine/teacher/objective.hpp"
#include "backend/engine/teacher/workloads.hpp"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace teacher {

//   BUDGET_RDP           budgets from value curves, RDP
//   BUDGET_CHOICE        budgets from value curves, best candidate each
//   BUDGET_LOOP          then best response against the others' current state until nothing
//                        switches
//   BUDGET_LOOP_REFINE   then alternating free-knot refinement and 1-point budget trades while
//                        exact J_T rises
inline constexpr std::array<std::string_view, 4> kArms{"BUDGET_RDP", "BUDGET_CHOICE", "BUDGET_LOOP",
                                                       "BUDGET_LOOP_REFINE"};

// The candidate recipes, in the order Trace's recipe indices use
inline constexpr std::array<std::string_view, 5> kRecipes{"RDP", "SED", "UNIFORM", "GREEDY",
                                                          "GREEDY_JOINT"};

// What one run did, for inspection in the frontend. Per-trajectory vectors are indexed like the
// database; a recipe of -1 means the step did not run
struct Trace {
    struct Step {
        std::string stage;
        std::size_t round = 0;
        double j_t = 0.0;
        bool exact = false; // false: the trackers' running J_T
        std::size_t candidates = 0, accepted = 0;
        double seconds = 0.0;                                // since the run started
        std::optional<std::array<double, kTermCount>> terms; // normalised, when exact
    };
    struct Move {
        std::string stage;
        std::size_t round = 0;
        std::size_t trajectory = 0;
        std::optional<std::size_t> partner; // the seller of a traded point
        int from_recipe = -1, to_recipe = -1;
        double gain = 0.0;
    };
    std::vector<std::size_t> caps, equal_budgets, rdp_budgets, budgets, final_budgets;
    std::vector<int> choice, loop;
    std::vector<Curve> curves, rdp_curves;
    std::vector<Step> steps;
    std::vector<Move> moves;
    // Step seconds count from here
    std::chrono::steady_clock::time_point started;
};

bool is_arm(std::string_view name);
// Throws std::invalid_argument on an unknown or repeated arm
void check_arms(std::span<const std::string> arms);

struct TeacherConfig {
    bool enabled = false;
    std::filesystem::path cache_dir = "cache";
    std::vector<std::string> arms{"BUDGET_CHOICE", "BUDGET_LOOP"};
    std::size_t range_query_count = kRangeQueryCount;
    // Unset: join.score_eps_m, the thresholds J4 averages over
    std::optional<std::vector<double>> extra_join_eps_m;
    TermWeights term_weights{1.0, 1.0, 1.0, 1.0, 0.0, 0.0};
};

struct Arm {
    std::string name;
    core::Simplification simplification;
    double objective = 0.0;                  // J_T
    std::optional<Objective::Terms> metrics; // the raw J_T metrics, when computed on the way
};

// Sees only the database it is given and workloads built from it. Trained for held-out queries
class Teacher {
  public:
    Teacher(const core::TrajectoryDb &db, TeacherWorkloads workloads, const ObjectiveConfig &config,
            std::uint64_t seed);
    Teacher(const Teacher &) = delete;
    Teacher &operator=(const Teacher &) = delete;

    // The requested arms, in order
    std::vector<Arm> run(std::size_t total_budget, std::span<const std::string> arms,
                         Trace *trace = nullptr) const;

    // RECIPE_<recipe>: one recipe for every trajectory at equal budgets
    std::vector<Arm> single_recipes(std::size_t total_budget) const;

    const Objective &objective() const { return m_objective; }

  private:
    const core::TrajectoryDb &m_db;
    TeacherWorkloads m_workloads; // before m_objective, which refers to it
    Objective m_objective;
    std::uint64_t m_seed;
};

} // namespace teacher
