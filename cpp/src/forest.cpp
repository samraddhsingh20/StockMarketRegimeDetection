#include "crypto/forest.hpp"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>

namespace crypto {
namespace {

std::vector<std::string_view> split(std::string_view text) {
  std::vector<std::string_view> out;
  while (!text.empty()) {
    const std::size_t cut = text.find(' ');
    if (cut != 0) out.push_back(text.substr(0, cut));
    if (cut == std::string_view::npos) break;
    text.remove_prefix(cut + 1);
  }
  return out;
}

template <typename T>
std::vector<T> numbers(const std::map<std::string, std::string>& tree, const std::string& key,
                       std::size_t expected) {
  const auto found = tree.find(key);
  if (found == tree.end()) throw std::runtime_error("model file: missing " + key);
  std::vector<T> out;
  for (const std::string_view word : split(found->second)) {
    T value{};
    const auto [end, error] = std::from_chars(word.data(), word.data() + word.size(), value);
    if (error != std::errc{} || end != word.data() + word.size())
      throw std::runtime_error("model file: bad number in " + key);
    out.push_back(value);
  }
  if (out.size() != expected) throw std::runtime_error("model file: wrong length of " + key);
  return out;
}

}  // namespace

Forest Forest::load(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open " + path);
  Forest out;
  std::map<std::string, std::string> fields;
  bool in_tree = false, finished = false;

  const auto finish_tree = [&] {
    if (!in_tree) return;
    const auto leaves = static_cast<std::size_t>(numbers<int>(fields, "num_leaves", 1)[0]);
    if (leaves == 0 || numbers<int>(fields, "num_cat", 1)[0] != 0 ||
        (fields.count("is_linear") && numbers<int>(fields, "is_linear", 1)[0] != 0))
      throw std::runtime_error("model file: only plain numerical trees are supported");
    const std::vector<double> value = numbers<double>(fields, "leaf_value", leaves);
    const auto node0 = static_cast<std::int32_t>(out.nodes_.size());
    const std::size_t n = leaves - 1;
    const auto leaf0 = node0 + static_cast<std::int32_t>(n);
    const auto add_leaves = [&] {
      for (std::size_t i = 0; i < leaves; ++i) {
        const auto self = static_cast<std::int32_t>(out.nodes_.size());
        out.nodes_.push_back({value[i], {self, self}, 0, 0});
      }
    };
    if (n == 0) {
      add_leaves();
      out.trees_.push_back({node0, 0});
      return;
    }
    const auto feature = numbers<int>(fields, "split_feature", n);
    const auto kind = numbers<int>(fields, "decision_type", n);
    const auto threshold = numbers<double>(fields, "threshold", n);
    const auto left = numbers<int>(fields, "left_child", n);
    const auto right = numbers<int>(fields, "right_child", n);
    // Children are always written after their parent, so a walk always ends.
    const auto child = [&](std::size_t parent, int c) {
      if (c < 0 ? static_cast<std::size_t>(~c) >= leaves
                : static_cast<std::size_t>(c) >= n || static_cast<std::size_t>(c) <= parent)
        throw std::runtime_error("model file: a child is out of range");
      return c < 0 ? leaf0 + ~c : node0 + c;
    };
    std::vector<int> level(n, 1);  // steps from the root to beyond this node
    int depth = 1;
    for (std::size_t i = 0; i < n; ++i) {
      const int missing = (kind[i] >> 2) & 3;  // 0 none, 1 zero, 2 not a number
      if ((kind[i] & 1) != 0 || missing == 1 || feature[i] < 0 ||
          static_cast<std::size_t>(feature[i]) >= out.features_.size())
        throw std::runtime_error("model file: unsupported split");
      const bool missing_left = missing == 2 ? (kind[i] & 2) != 0 : 0.0 <= threshold[i];
      for (const int c : {left[i], right[i]})
        if (c >= 0 && static_cast<std::size_t>(c) < n)
          depth = std::max(depth, level[static_cast<std::size_t>(c)] = level[i] + 1);
      out.nodes_.push_back({threshold[i], {child(i, right[i]), child(i, left[i])},
                            static_cast<std::uint16_t>(feature[i]),
                            static_cast<std::uint16_t>(missing_left)});
    }
    add_leaves();
    out.trees_.push_back({node0, depth});
  };

  for (std::string line; !finished && std::getline(file, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.rfind("Tree=", 0) == 0 || line == "end of trees") {
      finish_tree();
      fields.clear();
      in_tree = line != "end of trees";
      finished = !in_tree;
      continue;
    }
    const std::size_t equals = line.find('=');
    if (equals == std::string::npos) continue;
    const std::string key = line.substr(0, equals);
    if (in_tree) fields[key] = line.substr(equals + 1);
    else if (key == "feature_names")
      for (const std::string_view name : split(std::string_view(line).substr(equals + 1)))
        out.features_.emplace_back(name);
  }
  if (!finished || out.trees_.empty())
    throw std::runtime_error("model file: cut short or empty: " + path);
  if (out.features_.size() > std::numeric_limits<std::uint16_t>::max())
    throw std::runtime_error("model file: too many features");
  return out;
}

}  // namespace crypto
