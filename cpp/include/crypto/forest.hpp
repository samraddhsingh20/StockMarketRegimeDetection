// Reads a LightGBM regression model from its text file and evaluates it.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace crypto {

class Forest {
 public:
  static Forest load(const std::string& path);

  // Adds this forest's forecast for each row to `total`. Going tree by tree keeps one tree in the
  // cache while all rows pass through it, and rows move in groups so that their loads overlap.
  void add(const float* rows, std::size_t count, std::size_t stride, double* total) const {
    constexpr std::size_t kGroup = 8;
    for (const Tree& tree : trees_) {
      std::size_t i = 0;
      for (; i + kGroup <= count; i += kGroup) walk<kGroup>(tree, rows + i * stride, stride, total + i);
      for (; i < count; ++i) walk<1>(tree, rows + i * stride, stride, total + i);
    }
  }

  std::size_t trees() const { return trees_.size(); }
  const std::vector<std::string>& features() const { return features_; }

  // A leaf is a node that leads to itself, so every row can take the same number of steps.
  struct Node {
    double value;           // the threshold, or the forecast of a leaf
    std::int32_t child[2];  // where to go when the input is above the threshold, and when it is not
    std::uint16_t feature;
    std::uint16_t missing_left;
  };
  struct Tree {
    std::int32_t root;
    int depth;
  };
  const std::vector<Node>& nodes() const { return nodes_; }
  const std::vector<Tree>& list() const { return trees_; }

 private:
  template <std::size_t N>
  void walk(const Tree& tree, const float* rows, std::size_t stride, double* total) const {
    std::int32_t at[N];
    for (std::size_t k = 0; k < N; ++k) at[k] = tree.root;
    for (int d = 0; d < tree.depth; ++d)
      for (std::size_t k = 0; k < N; ++k) {
        const Node& node = nodes_[static_cast<std::size_t>(at[k])];
        const double x = rows[k * stride + node.feature];
        // A missing value goes where training sent it. Splits that saw none treat it as zero.
        at[k] = node.child[(x <= node.value) | ((x != x) & (node.missing_left != 0))];
      }
    for (std::size_t k = 0; k < N; ++k) total[k] += nodes_[static_cast<std::size_t>(at[k])].value;
  }

  std::vector<Node> nodes_;
  std::vector<Tree> trees_;
  std::vector<std::string> features_;
};

}  // namespace crypto
