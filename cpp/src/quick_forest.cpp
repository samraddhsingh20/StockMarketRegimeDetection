#include "crypto/quick_forest.hpp"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && \
    defined(__AVX512VBMI__) && defined(__GFNI__)
#define CRYPTO_AVX512 1
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

#include "crypto/forest.hpp"

namespace crypto {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

// Inputs are floats, so a threshold can be rounded down to a float without changing an answer.
float edge(const Forest::Node& node) {
  const auto t = static_cast<float>(node.value);
  return static_cast<double>(t) > node.value ? std::nextafter(t, -kInf) : t;
}

// b ? yes : no, bit by bit.
Mask choose(const Mask& b, const Mask& no, const Mask& yes) {
  return {{(b.word[0] & yes.word[0]) | (~b.word[0] & no.word[0]),
           (b.word[1] & yes.word[1]) | (~b.word[1] & no.word[1])}};
}

// Adds each of 64 coins' leaf, whose number has its bits in four masks. Leaves are split into low
// and high bytes.
void add_leaves(const std::array<std::uint64_t, 4>& number, const std::uint8_t* low,
                const std::uint8_t* high, std::uint16_t* total) {
#ifdef __AVX2__
  const auto table = [](const std::uint8_t* from) {
    return _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(from)));
  };
  // Byte i of the result looks at bit i of the mask.
  const __m256i spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,  //
                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
  const __m256i bit = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
  for (std::size_t half = 0; half < 2; ++half) {
    __m256i leaf = _mm256_setzero_si256();
    for (std::size_t i = 0; i < 4; ++i) {
      const auto bits = static_cast<int>(static_cast<std::uint32_t>(number[i] >> (32 * half)));
      const __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits), spread);
      const __m256i on = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit);
      leaf = _mm256_or_si256(leaf, _mm256_and_si256(on, _mm256_set1_epi8(static_cast<char>(1 << i))));
    }
    const __m256i l = _mm256_shuffle_epi8(table(low), leaf);
    const __m256i h = _mm256_shuffle_epi8(table(high), leaf);
    const __m256i a = _mm256_unpacklo_epi8(l, h), b = _mm256_unpackhi_epi8(l, h);
    const auto add = [&](std::size_t at, __m256i x) {
      auto* to = reinterpret_cast<__m256i*>(total + 32 * half + at);
      _mm256_storeu_si256(to, _mm256_add_epi16(_mm256_loadu_si256(to), x));
    };
    add(0, _mm256_permute2x128_si256(a, b, 0x20));
    add(16, _mm256_permute2x128_si256(a, b, 0x31));
  }
#else
  for (std::size_t s = 0; s < 64; ++s) {
    std::size_t leaf = 0;
    for (std::size_t i = 0; i < 4; ++i) leaf |= ((number[i] >> s) & 1U) << i;
    total[s] = static_cast<std::uint16_t>(total[s] + low[leaf] + (high[leaf] << 8));
  }
#endif
}

}  // namespace

QuickForest::QuickForest(const std::vector<std::string>& files, const std::vector<double>& weights,
                         const std::vector<std::string>& inputs) {
  if (files.empty() || files.size() != weights.size())
    throw std::invalid_argument("quick forest: one weight a file");
  std::vector<Forest> forests;
  std::vector<std::vector<std::size_t>> places;  // of each file's inputs in our table
  std::vector<std::set<float>> edges(inputs.size());
  const auto is_leaf = [](const auto& nodes, std::int32_t at) {
    return nodes[static_cast<std::size_t>(at)].child[0] == at;
  };
  for (const std::string& file : files) {
    const Forest& forest = forests.emplace_back(Forest::load(file));
    std::vector<std::size_t>& place = places.emplace_back();
    for (const std::string& name : forest.features()) {
      const auto at = std::find(inputs.begin(), inputs.end(), name);
      if (at == inputs.end()) throw std::runtime_error("quick forest: unknown input " + name);
      place.push_back(static_cast<std::size_t>(at - inputs.begin()));
    }
    const auto& nodes = forest.nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i)
      if (!is_leaf(nodes, static_cast<std::int32_t>(i)))
        edges[place[nodes[i].feature]].insert(edge(nodes[i]));
    for (const Forest::Tree& tree : forest.list())
      if (tree.depth > static_cast<int>(kDepth))
        throw std::runtime_error("quick forest: a tree has more than four levels");
    trees_ += forest.trees();
  }
  edges_.assign(kEdges * inputs.size(), kInf);
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (edges[i].size() >= kEdges) throw std::runtime_error("quick forest: too many thresholds");
    std::copy(edges[i].begin(), edges[i].end(),
              edges_.begin() + static_cast<std::ptrdiff_t>(i * kEdges));
  }

  // Questions in the order of the table, then trees filled up to four levels.
  using Key = std::array<std::size_t, 3>;
  std::map<Key, std::uint16_t> index;
  const auto key = [&](std::size_t f, const Forest::Node& node) {
    const std::size_t input = places[f][node.feature];
    const auto bin = std::distance(edges[input].begin(), edges[input].find(edge(node)));
    return Key{input, node.missing_left, static_cast<std::size_t>(bin)};
  };
  for (std::size_t f = 0; f < forests.size(); ++f) {
    const auto& nodes = forests[f].nodes();
    for (std::size_t i = 0; i < nodes.size(); ++i)
      if (!is_leaf(nodes, static_cast<std::int32_t>(i))) index.emplace(key(f, nodes[i]), 0);
  }
  if (index.empty()) throw std::runtime_error("quick forest: the trees ask nothing");
  if (index.size() > 0xffff) throw std::runtime_error("quick forest: too many questions");
  for (auto& [k, number] : index) {
    number = static_cast<std::uint16_t>(questions_.size());
    questions_.push_back({static_cast<std::uint16_t>(2 * k[0] + (k[1] != 0 ? 1 : 0)),
                          static_cast<std::uint8_t>(k[2])});
  }

  std::vector<std::array<double, kLeaves>> leaves;
  for (std::size_t f = 0; f < forests.size(); ++f) {
    const auto& nodes = forests[f].nodes();
    for (const Forest::Tree& tree : forests[f].list()) {
      // The answers so far, first answer in the lowest bit, number the node within its level.
      std::array<std::int32_t, kLeaves> at{};
      at[0] = tree.root;
      for (std::size_t level = 0; level < kDepth; ++level) {
        std::array<std::int32_t, kLeaves> next{};
        for (std::size_t path = 0; path < (std::size_t{1} << level); ++path) {
          const Forest::Node& node = nodes[static_cast<std::size_t>(at[path])];
          // Below a leaf both answers lead back to it, so any question will do.
          nodes_.push_back(is_leaf(nodes, at[path]) ? std::uint16_t{0} : index.at(key(f, node)));
          next[path] = node.child[0];
          next[path + (std::size_t{1} << level)] = node.child[1];
        }
        at = next;
      }
      auto& values = leaves.emplace_back();
      for (std::size_t j = 0; j < kLeaves; ++j)
        values[j] = nodes[static_cast<std::size_t>(at[j])].value * weights[f];
    }
  }
  if (leaves.size() % 2) {  // trees are run in pairs
    leaves.emplace_back().fill(0.0);
    nodes_.insert(nodes_.end(), kNodes, 0);
  }

  // Leaves become whole numbers around the middle of their tree. The scale of a block is the finest
  // for which no sum over its trees can overflow.
  double base = 0.0;
  leaves_.resize(leaves.size() * 2 * kLeaves);
  for (std::size_t first = 0; first < leaves.size(); first += kBlock) {
    const std::size_t last = std::min(first + kBlock, leaves.size());
    double widest = 0.0;
    for (std::size_t t = first; t < last; ++t) {
      const auto [low, high] = std::minmax_element(leaves[t].begin(), leaves[t].end());
      const double middle = 0.5 * (*low + *high);
      base += middle;
      widest += *high - middle;
      for (double& x : leaves[t]) x -= middle;
    }
    const double scale = widest > 0.0 ? widest / (32767.0 - kBlock) : 1.0;
    scale_.push_back(static_cast<float>(scale));
    rounding_ += 0.5 * scale * static_cast<double>(last - first);
    for (std::size_t t = first; t < last; ++t)
      for (std::size_t j = 0; j < kLeaves; ++j) {
        const auto x = static_cast<std::uint16_t>(std::lround(leaves[t][j] / scale));
        leaves_[(2 * t) * kLeaves + j] = static_cast<std::uint8_t>(x & 0xff);
        leaves_[(2 * t + 1) * kLeaves + j] = static_cast<std::uint8_t>(x >> 8);
      }
  }
  base_ = static_cast<float>(base);
  bins_.resize(2 * kSlots * inputs.size());
  answers_.resize(questions_.size());
  numbers_.resize(kDepth * kBlock);
}

void QuickForest::predict_plainly(const float* inputs, float* out) {
  for (std::size_t input = 0; input < edges_.size() / kEdges; ++input) {
    const float *edges = edges_.data() + input * kEdges, *x = inputs + input * kSlots;
    std::int32_t below[kSlots] = {};  // thresholds below each value. None is below a missing one
    for (std::size_t k = 0; k < kEdges && edges[k] < kInf; ++k)
      for (std::size_t s = 0; s < kSlots; ++s) below[s] += edges[k] < x[s];
    std::uint8_t* to = bins_.data() + 2 * input * kSlots;
    for (std::size_t s = 0; s < kSlots; ++s) {
      to[s] = static_cast<std::uint8_t>(x[s] == x[s] ? below[s] : 0xff);
      to[kSlots + s] = static_cast<std::uint8_t>(below[s]);
    }
  }
  for (std::size_t q = 0; q < questions_.size(); ++q) {
    const std::uint8_t *bin = bins_.data() + questions_[q].row * kSlots, t = questions_[q].bin;
    std::uint8_t yes[kSlots];
    for (std::size_t s = 0; s < kSlots; ++s) yes[s] = bin[s] <= t;
    // Eight answers at a time: a multiplication gathers eight bytes of 0 or 1 into eight bits.
    for (std::size_t w = 0; w < 2; ++w) {
      std::uint64_t word = 0;
      for (std::size_t g = 0; g < 8; ++g) {
        std::uint64_t eight = 0;
        for (std::size_t i = 0; i < 8; ++i)
          eight |= static_cast<std::uint64_t>(yes[64 * w + 8 * g + i]) << (8 * i);
        word |= (eight * 0x0102040810204080ULL >> 56) << (8 * g);
      }
      answers_[q].word[w] = word;
    }
  }
  std::fill(out, out + kSlots, base_);
  const std::size_t trees = nodes_.size() / kNodes;
  for (std::size_t first = 0; first < trees; first += kBlock) {
    std::uint16_t total[kSlots] = {};  // wraps around, and ends within its range
    for (std::size_t t = first; t < std::min(first + kBlock, trees); ++t) {
      const auto a = [&](std::size_t i) { return answers_[nodes_[t * kNodes + i]]; };
      const Mask b0 = a(0), b1 = choose(b0, a(1), a(2));
      const Mask b2 = choose(b1, choose(b0, a(3), a(4)), choose(b0, a(5), a(6)));
      const Mask b3 =
          choose(b2, choose(b1, choose(b0, a(7), a(8)), choose(b0, a(9), a(10))),
                 choose(b1, choose(b0, a(11), a(12)), choose(b0, a(13), a(14))));
      const std::uint8_t *low = leaves_.data() + 2 * t * kLeaves, *high = low + kLeaves;
      for (std::size_t w = 0; w < 2; ++w)
        add_leaves({b0.word[w], b1.word[w], b2.word[w], b3.word[w]}, low, high, total + 64 * w);
    }
    for (std::size_t s = 0; s < kSlots; ++s)
      out[s] += static_cast<float>(static_cast<std::int16_t>(total[s])) * scale_[first / kBlock];
  }
}

#ifndef CRYPTO_AVX512
void QuickForest::predict(const float* inputs, float* out) { predict_plainly(inputs, out); }
#else
void QuickForest::predict(const float* inputs, float* out) {
  // How many thresholds are below each value: a binary search in registers, 16 values at a time.
  for (std::size_t input = 0; input < edges_.size() / kEdges; ++input) {
    const float* edges = edges_.data() + input * kEdges;
    const __m512 e0 = _mm512_load_ps(edges), e1 = _mm512_load_ps(edges + 16);
    const __m512 e2 = _mm512_load_ps(edges + 32), e3 = _mm512_load_ps(edges + 48);
    // Thresholds 3, 7, 11, ... 63 decide the first four steps.
    const __m512i fourth = _mm512_set_epi32(31, 27, 23, 19, 15, 11, 7, 3, 31, 27, 23, 19, 15, 11, 7, 3);
    const __m512 coarse = _mm512_shuffle_f32x4(_mm512_permutex2var_ps(e0, fourth, e1),
                                               _mm512_permutex2var_ps(e2, fourth, e3), 0x44);
    for (std::size_t g = 0; g < kSlots / 16; ++g) {
      const __m512 x = _mm512_load_ps(inputs + input * kSlots + 16 * g);
      __m512i at = _mm512_setzero_si512();  // how many of `coarse` are below x
      const auto step = [&](int size) {
        const __m512i next = _mm512_add_epi32(at, _mm512_set1_epi32(size));
        const __m512 t =
            _mm512_permutexvar_ps(_mm512_sub_epi32(next, _mm512_set1_epi32(1)), coarse);
        at = _mm512_mask_mov_epi32(at, _mm512_cmp_ps_mask(t, x, _CMP_LT_OQ), next);
      };
      step(8);
      step(4);
      step(2);
      step(1);
      at = _mm512_slli_epi32(at, 2);
      const auto fine = [&](int size) {
        const __m512i next = _mm512_add_epi32(at, _mm512_set1_epi32(size));
        const __m512i k = _mm512_sub_epi32(next, _mm512_set1_epi32(1));
        const __m512 t = _mm512_mask_blend_ps(_mm512_test_epi32_mask(k, _mm512_set1_epi32(32)),
                                              _mm512_permutex2var_ps(e0, k, e1),
                                              _mm512_permutex2var_ps(e2, k, e3));
        at = _mm512_mask_mov_epi32(at, _mm512_cmp_ps_mask(t, x, _CMP_LT_OQ), next);
      };
      fine(2);
      fine(1);
      auto* to = reinterpret_cast<__m128i*>(bins_.data() + 2 * input * kSlots + 16 * g);
      const __m128i bin = _mm512_cvtepi32_epi8(at);
      _mm_store_si128(to + kSlots / 16, bin);
      _mm_store_si128(to, _mm_mask_mov_epi8(bin, _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q),
                                            _mm_set1_epi8(-1)));
    }
  }

  for (std::size_t q = 0; q < questions_.size(); ++q) {
    const std::uint8_t* bin = bins_.data() + questions_[q].row * kSlots;
    const __m512i t = _mm512_set1_epi8(static_cast<char>(questions_[q].bin));
    for (std::size_t w = 0; w < 2; ++w)
      _store_mask64(reinterpret_cast<__mmask64*>(&answers_[q].word[w]),
                    _mm512_cmple_epu8_mask(_mm512_load_si512(bin + 64 * w), t));
  }

  const std::size_t trees = nodes_.size() / kNodes;
  // Two trees give eight masks. Turned on their side they are one byte a coin with two leaf
  // numbers: bytes are regrouped so that eight coins share a word, then each 8 by 8 block of bits
  // is transposed.
  alignas(64) std::uint8_t regroup[64];
  for (std::size_t i = 0; i < 8; ++i)
    for (std::size_t p = 0; p < 8; ++p)
      regroup[8 * i + 7 - p] = static_cast<std::uint8_t>(8 * p + i);
  const __m512i order = _mm512_load_si512(regroup);
  const __m512i firsts = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i seconds = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
  const __m512i diagonal = _mm512_set1_epi64(static_cast<long long>(0x8040201008040201ULL));
  const __m512i nibble = _mm512_set1_epi8(0x0f);
  __m512 total[8];
  for (__m512& x : total) x = _mm512_set1_ps(base_);
  const std::uint8_t* leaf = leaves_.data();
  const std::uint16_t* node = nodes_.data();
  for (std::size_t first = 0; first < trees; first += kBlock) {
    const std::size_t last = std::min(first + kBlock, trees);
    Mask* number = numbers_.data();
    for (std::size_t t = first; t < last; ++t, node += kNodes, number += kDepth) {
      const auto a = [&](std::size_t i) {
        return _mm_load_si128(reinterpret_cast<const __m128i*>(&answers_[node[i]]));
      };
      const auto pick = [](__m128i b, __m128i no, __m128i yes) {
        return _mm_ternarylogic_epi64(b, yes, no, 0xca);
      };
      const __m128i b0 = a(0), b1 = pick(b0, a(1), a(2));
      const __m128i b2 = pick(b1, pick(b0, a(3), a(4)), pick(b0, a(5), a(6)));
      const __m128i b3 = pick(b2, pick(b1, pick(b0, a(7), a(8)), pick(b0, a(9), a(10))),
                              pick(b1, pick(b0, a(11), a(12)), pick(b0, a(13), a(14))));
      _mm_store_si128(reinterpret_cast<__m128i*>(number), b0);
      _mm_store_si128(reinterpret_cast<__m128i*>(number + 1), b1);
      _mm_store_si128(reinterpret_cast<__m128i*>(number + 2), b2);
      _mm_store_si128(reinterpret_cast<__m128i*>(number + 3), b3);
    }
    number = numbers_.data();
    __m512i sum[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                      _mm512_setzero_si512()};
    for (std::size_t t = first; t < last; t += 2, number += 2 * kDepth, leaf += 4 * kLeaves) {
      const __m512i a = _mm512_load_si512(number), b = _mm512_load_si512(number + kDepth);
      const auto table = [&](std::size_t i) {
        return _mm512_broadcast_i32x4(
            _mm_load_si128(reinterpret_cast<const __m128i*>(leaf + i * kLeaves)));
      };
      const __m512i low_a = table(0), high_a = table(1), low_b = table(2), high_b = table(3);
      const auto half = [&](__m512i pick, __m512i* to) {
        const __m512i masks = _mm512_permutexvar_epi8(order, _mm512_permutex2var_epi64(a, pick, b));
        const __m512i both = _mm512_gf2p8affine_epi64_epi8(diagonal, masks, 0);
        const auto add = [&](__m512i at, __m512i low, __m512i high) {
          const __m512i l = _mm512_shuffle_epi8(low, at), h = _mm512_shuffle_epi8(high, at);
          to[0] = _mm512_add_epi16(to[0], _mm512_unpacklo_epi8(l, h));
          to[1] = _mm512_add_epi16(to[1], _mm512_unpackhi_epi8(l, h));
        };
        add(_mm512_and_si512(both, nibble), low_a, high_a);
        add(_mm512_and_si512(_mm512_srli_epi16(both, 4), nibble), low_b, high_b);
      };
      half(firsts, sum);
      half(seconds, sum + 2);
    }
    const __m512 scale = _mm512_set1_ps(scale_[first / kBlock]);
    for (std::size_t h = 0; h < 2; ++h) {
      const __m512i x = sum[2 * h], y = sum[2 * h + 1];
      const __m512i parts[2] = {
          _mm512_permutex2var_epi64(x, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), y),
          _mm512_permutex2var_epi64(x, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), y)};
      for (std::size_t p = 0; p < 2; ++p) {
        __m512& t0 = total[4 * h + 2 * p];
        __m512& t1 = total[4 * h + 2 * p + 1];
        const __m512i low = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(parts[p]));
        const __m512i high = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(parts[p], 1));
        t0 = _mm512_add_ps(t0, _mm512_mul_ps(_mm512_cvtepi32_ps(low), scale));
        t1 = _mm512_add_ps(t1, _mm512_mul_ps(_mm512_cvtepi32_ps(high), scale));
      }
    }
  }
  for (std::size_t g = 0; g < 8; ++g) _mm512_storeu_ps(out + 16 * g, total[g]);
}
#endif

}  // namespace crypto
