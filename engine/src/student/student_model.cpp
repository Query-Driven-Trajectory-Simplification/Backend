#include "backend/engine/student/student_model.hpp"

#include "backend/engine/core/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace student {

namespace {

std::uint32_t read_u32(std::istream &in) {
    std::uint32_t value = 0;
    if (!in.read(reinterpret_cast<char *>(&value), sizeof(value)))
        throw std::runtime_error("unexpected EOF reading student model");
    return value;
}

std::vector<float> read_floats(std::istream &in, std::size_t count) {
    std::vector<float> values(count);
    if (count > 0 && !in.read(reinterpret_cast<char *>(values.data()),
                              static_cast<std::streamsize>(count * sizeof(float))))
        throw std::runtime_error("unexpected EOF reading student model weights");
    return values;
}

std::vector<MlpLayer> read_layers(std::istream &in) {
    const auto num_layers = read_u32(in);
    std::vector<MlpLayer> layers(num_layers);
    for (auto &layer : layers) {
        layer.in_dim = read_u32(in);
        layer.out_dim = read_u32(in);
        layer.has_layernorm = read_u32(in) != 0;
        layer.weight = read_floats(in, static_cast<std::size_t>(layer.out_dim) * layer.in_dim);
        layer.bias = read_floats(in, layer.out_dim);
        if (layer.has_layernorm) {
            layer.ln_gamma = read_floats(in, layer.out_dim);
            layer.ln_beta = read_floats(in, layer.out_dim);
        }
    }
    return layers;
}

void check_layers(std::span<const MlpLayer> layers, std::uint32_t in_dim, std::uint32_t out_dim) {
    std::uint32_t expected = in_dim;
    for (const auto &layer : layers) {
        if (layer.in_dim != expected)
            throw std::runtime_error("student model layer sizes do not chain");
        expected = layer.out_dim;
    }
    if (layers.empty() || expected != out_dim)
        throw std::runtime_error("student model output size does not match its header");
}

void layer_norm_silu(std::span<float> values, std::span<const float> gamma,
                     std::span<const float> beta) {
    double mean = 0.0;
    for (float val : values)
        mean += val;
    mean /= static_cast<double>(values.size());
    double variance = 0.0;
    for (float val : values) {
        const double diff = val - mean;
        variance += diff * diff;
    }
    variance /= static_cast<double>(values.size());
    const double inv_std = 1.0 / std::sqrt(variance + kLayerNormEps);
    for (std::size_t idx = 0; idx < values.size(); ++idx) {
        const double normed = (values[idx] - mean) * inv_std * gamma[idx] + beta[idx];
        values[idx] = static_cast<float>(normed / (1.0 + std::exp(-normed))); // SiLU
    }
}

void run_mlp(std::span<const MlpLayer> layers, std::span<const float> input,
             std::vector<float> &activations, std::vector<float> &next_activations) {
    activations.assign(input.begin(), input.end());
    for (const auto &layer : layers) {
        next_activations.resize(layer.out_dim);
        for (std::uint32_t out_idx = 0; out_idx < layer.out_dim; ++out_idx) {
            const float *row_weights =
                layer.weight.data() + static_cast<std::size_t>(out_idx) * layer.in_dim;
            float sum = layer.bias[out_idx];
            for (std::uint32_t in_idx = 0; in_idx < layer.in_dim; ++in_idx)
                sum += row_weights[in_idx] * activations[in_idx];
            next_activations[out_idx] = sum;
        }
        if (layer.has_layernorm)
            layer_norm_silu(next_activations, layer.ln_gamma, layer.ln_beta);
        activations.swap(next_activations);
    }
}

double softplus(double x) { return x > kSoftplusLinearAbove ? x : std::log1p(std::exp(x)); }

} // namespace

StudentModel load_model(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open student model: " + path.string());
    if (read_u32(in) != kModelMagic || read_u32(in) != kModelVersion)
        throw std::runtime_error("invalid student model header: " + path.string());

    StudentModel model;
    model.s1_in_dim = read_u32(in);
    model.num_anchors = read_u32(in);
    model.s1_mean = read_floats(in, model.s1_in_dim);
    model.s1_std = read_floats(in, model.s1_in_dim);
    model.log_anchors = read_floats(in, model.num_anchors);
    model.s1_layers = read_layers(in);

    model.s2_in_dim = read_u32(in);
    model.num_presets = read_u32(in);
    model.s2_mean = read_floats(in, model.s2_in_dim);
    model.s2_std = read_floats(in, model.s2_in_dim);
    model.log_presets = read_floats(in, static_cast<std::size_t>(model.num_presets) * 3);
    model.s2_layers = read_layers(in);
    const auto fixed = read_floats(in, 3);
    std::ranges::copy(fixed, model.fixed_weights.begin());
    if (in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("trailing bytes in student model: " + path.string());

    if (model.num_anchors < 2)
        throw std::runtime_error("student model requires at least 2 anchors");
    for (std::size_t i = 1; i < model.log_anchors.size(); ++i)
        if (!(model.log_anchors[i] > model.log_anchors[i - 1]))
            throw std::runtime_error("student model log_anchors must be strictly increasing");
    if (model.num_presets == 0)
        throw std::runtime_error("student model requires at least 1 preset");
    auto check_std = [](std::span<const float> stds, const char *stage) {
        for (float s : stds)
            if (!std::isfinite(s) || s <= 0.0f)
                throw std::runtime_error(std::string("student model non-positive std in ") + stage);
    };
    check_std(model.s1_std, "stage 1");
    check_std(model.s2_std, "stage 2");

    check_layers(model.s1_layers, model.s1_in_dim, model.num_anchors);
    check_layers(model.s2_layers, model.s2_in_dim, model.num_presets);
    return model;
}

std::vector<double> predict_marginal_curves(const StudentModel &model,
                                            const TrajectoryFeatureTable &feats) {
    const std::size_t num_trajs = feats.num_trajs;
    const std::size_t num_features = model.s1_in_dim;
    const std::size_t num_anchors = model.num_anchors;
    if (feats.feature_names.size() != num_features)
        throw std::invalid_argument("student model expects a different feature count");
    if (feats.values.size() != num_trajs * num_features)
        throw std::invalid_argument("feature table size does not match num_trajs * num_features");

    std::vector<double> marginal_curves(num_trajs * num_anchors, 0.0);
    core::parallel_for(num_trajs, [&](std::size_t traj_idx) {
        std::vector<float> input(num_features), activations, scratch;
        const auto feature_row =
            std::span(feats.values).subspan(traj_idx * num_features, num_features);
        for (std::size_t feat_idx = 0; feat_idx < num_features; ++feat_idx)
            input[feat_idx] =
                (feature_row[feat_idx] - model.s1_mean[feat_idx]) / model.s1_std[feat_idx];
        run_mlp(model.s1_layers, input, activations, scratch);

        // Softplus drops keep the curve strictly decreasing, as in training
        const auto curve = std::span(marginal_curves).subspan(traj_idx * num_anchors, num_anchors);
        curve[0] = activations[0];
        for (std::size_t anchor_idx = 1; anchor_idx < num_anchors; ++anchor_idx)
            curve[anchor_idx] =
                curve[anchor_idx - 1] - (softplus(activations[anchor_idx]) + kMinCurveDrop);
    });
    return marginal_curves;
}

std::vector<SelectorWeights> predict_selector_weights(const StudentModel &model,
                                                      const TrajectoryFeatureTable &feats,
                                                      std::span<const std::size_t> lengths,
                                                      std::span<const std::size_t> budgets) {
    const std::size_t num_trajs = feats.num_trajs;
    const std::size_t num_features = feats.feature_names.size();
    const std::size_t num_presets = model.num_presets;
    if (num_features + 2 != model.s2_in_dim)
        throw std::invalid_argument("student model expects a different feature count");
    if (feats.values.size() != num_trajs * num_features || lengths.size() != num_trajs ||
        budgets.size() != num_trajs)
        throw std::invalid_argument("predict_selector_weights: mismatched input sizes");

    std::vector<SelectorWeights> weights_out(num_trajs);
    core::parallel_for(num_trajs, [&](std::size_t traj_idx) {
        std::vector<float> input(num_features + 2), activations, scratch;
        const float *feature_row = feats.values.data() + traj_idx * num_features;
        for (std::size_t feat_idx = 0; feat_idx < num_features; ++feat_idx)
            input[feat_idx] = feature_row[feat_idx];
        const float budget_f = std::max(2.0f, static_cast<float>(budgets[traj_idx]));
        const float length_f = std::max(2.0f, static_cast<float>(lengths[traj_idx]));
        input[num_features + 0] = std::log(budget_f);
        input[num_features + 1] = budget_f / length_f;
        for (std::size_t feat_idx = 0; feat_idx < num_features + 2; ++feat_idx)
            input[feat_idx] = (input[feat_idx] - model.s2_mean[feat_idx]) / model.s2_std[feat_idx];
        run_mlp(model.s2_layers, input, activations, scratch);

        double max_logit = -std::numeric_limits<double>::infinity();
        for (std::size_t preset_idx = 0; preset_idx < num_presets; ++preset_idx)
            max_logit = std::max(max_logit, static_cast<double>(activations[preset_idx]));
        double exp_sum = 0.0;
        double log_weights[3] = {0.0, 0.0, 0.0};
        for (std::size_t preset_idx = 0; preset_idx < num_presets; ++preset_idx) {
            const double weight_exp =
                std::exp(static_cast<double>(activations[preset_idx]) - max_logit);
            exp_sum += weight_exp;
            log_weights[0] += weight_exp * model.log_presets[preset_idx * 3 + 0];
            log_weights[1] += weight_exp * model.log_presets[preset_idx * 3 + 1];
            log_weights[2] += weight_exp * model.log_presets[preset_idx * 3 + 2];
        }
        weights_out[traj_idx] = {std::exp(log_weights[0] / exp_sum),
                                 std::exp(log_weights[1] / exp_sum),
                                 std::exp(log_weights[2] / exp_sum)};
    });
    return weights_out;
}

} // namespace student
