// Evaluates many boosted trees for many coins at once.
//
// Walking trees one coin at a time is slow, because every step waits for the one before it. Here
// each distinct question (is input f at most t?) is asked once, and its answer is a mask with one
// bit a coin. A tree of four levels then takes eleven bit selections whatever the inputs are, and
// they give the number of each coin's leaf. Leaves are 16-bit whole numbers, so a table lookup
// covers 64 coins.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "crypto/vector.hpp"

namespace crypto {

inline constexpr std::size_t kSlots = 128;  // coins handled together

struct Mask {
  std::uint64_t word[2];
};

class QuickForest {
 public:
  static constexpr std::size_t kDepth = 4, kLeaves = 16, kNodes = 15, kEdges = 64;

  // Reads LightGBM text files with trees of up to four levels and up to 63 distinct thresholds an
  // input. The forecast is the sum of `weights[i]` times forest i. `inputs` gives the order of the
  // rows of the input table.
  QuickForest(const std::vector<std::string>& files, const std::vector<double>& weights,
              const std::vector<std::string>& inputs);
  QuickForest() = default;

  // `inputs` holds kSlots values for each input, 64-byte aligned. Writes kSlots forecasts.
  void predict(const float* inputs, float* out);
  // The same with plain loops. The results are identical to the last bit.
  void predict_plainly(const float* inputs, float* out);

  std::size_t trees() const { return trees_; }
  std::size_t questions() const { return questions_.size(); }
  // The most that rounding the leaves can move a forecast.
  double rounding() const { return rounding_; }

 private:
  static constexpr std::size_t kBlock = 32;  // trees whose leaves share one scale
  struct Question {
    std::uint16_t row;  // of `bins_`
    std::uint8_t bin;
  };

  std::size_t trees_ = 0;
  double rounding_ = 0.0;
  float base_ = 0.0F;
  Array<float> edges_;  // kEdges an input, rising, then infinity
  std::vector<Question> questions_;
  std::vector<std::uint16_t> nodes_;  // kNodes questions a tree, level by level
  Array<std::uint8_t> leaves_;        // a tree: 16 low bytes, then 16 high bytes
  std::vector<float> scale_;          // one a block
  // For each input two rows of kSlots. A missing value is above every threshold in the first and
  // below it in the second, for questions that send missing values to no and to yes.
  Array<std::uint8_t> bins_;
  Array<Mask> answers_, numbers_;     // one a question, and four a tree: the bits of the leaf
};

}  // namespace crypto
