// ToolGrammar C++ core: a port of grammar/parser.py, grammar/cached.py (MaskStore /
// classification) and the CachedMatcher hot paths. Same algorithms; the Python
// implementation stays the reference (tests diff the two and XGrammar bit-for-bit).
//
// Objects exposed to Python (see toolgrammar/grammar/cpp.py):
//   Vocab   - token bytes, byte trie (DFS-numbered subtrees), universe, stop ids   (per tokenizer)
//   Store   - grammar rules (synced from the Python IR), interned parser frames and
//             states, and the token-mask cache keyed by (position, FOLLOW id)          (per engine)
//   View    - one compiled grammar: root, FOLLOW id per rule, per-tool JIT metadata
//   Matcher - per-request parser state; fills the packed int32 bitmask
//
// Parser state representation: a frame (rule, alt, pos, sub, parent) is interned to an
// int id; a configuration is a frame id (or ACCEPT / CTX); a state is a sorted vector
// of configurations, interned to an int id. step(state, byte) is a pure function of ids.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace tg {

constexpr int32_t P_NONE = -1;     // parent of the root frame
constexpr int32_t P_CONTEXT = -2;  // unknown caller (Stage 2 classification)
constexpr int32_t ACCEPT = -3;
constexpr int32_t CTX = -4;
constexpr int64_t UTF8_TAG = int64_t(1) << 62;

enum Kind : uint8_t { LIT = 0, CC = 1, REF = 2, REPEAT = 3, DISPATCH = 4 };

struct Automaton {
  std::vector<std::array<int32_t, 256>> delta;
  std::vector<int32_t> final_;  // trigger index or -1
};

struct Elem {
  Kind kind;
  std::string lit;
  std::bitset<128> ascii;  // CC / REPEAT: membership of ASCII code points (after negation)
  bool negated = false, non_ascii = false;
  std::vector<std::pair<int32_t, int32_t>> ranges;
  int32_t target = -1;              // REF
  int32_t automaton = -1;           // DISPATCH
  std::vector<int32_t> targets;     // DISPATCH

  bool contains(int32_t cp) const {
    if (cp < 128) return ascii[cp];
    bool in = false;
    for (auto& r : ranges) if (r.first <= cp && cp <= r.second) { in = true; break; }
    return in != negated;
  }
};

using Seq = std::vector<Elem>;
using Rule = std::vector<Seq>;

// Thrown when the parser has to enter a rule that was declared lazy and has no body yet (the
// argument grammar of a tool no call has selected so far). The Python side builds the rule and
// repeats the operation; nothing is committed before the throw (no mask entry is stored, the
// matcher state does not advance).
struct LazyRule : public std::exception {
  int32_t rule;
  std::string msg;
  explicit LazyRule(int32_t r) : rule(r), msg(std::to_string(r)) {}
  const char* what() const noexcept override { return msg.c_str(); }
};

// (rule, parent) pairs already entered while expanding one parser step. A handful of entries at
// most, so a linear scan over a reused vector beats a hash set that allocates on every step.
struct SeenSet {
  std::vector<int64_t> keys;
  void clear() { keys.clear(); }
  bool insert(int64_t k) {
    for (int64_t x : keys) if (x == k) return false;
    keys.push_back(k);
    return true;
  }
};

struct Frame {
  int32_t rule, alt, pos;
  int64_t sub;
  int32_t parent;
  bool operator==(const Frame& o) const {
    return rule == o.rule && alt == o.alt && pos == o.pos && sub == o.sub && parent == o.parent;
  }
};
struct FrameHash {
  size_t operator()(const Frame& f) const {
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
    mix(uint32_t(f.rule)); mix(uint32_t(f.alt)); mix(uint32_t(f.pos)); mix(uint64_t(f.sub)); mix(uint32_t(f.parent));
    return h;
  }
};
struct VecHash {
  size_t operator()(const std::vector<int32_t>& v) const {
    uint64_t h = 1469598103934665603ULL ^ v.size();
    for (int32_t x : v) h = (h ^ uint32_t(x)) * 1099511628211ULL;
    return h;
  }
};

// Heap-size estimates for the memory accounting in stats() (capacity of vectors; node + bucket
// array of hash tables). They cover the C++ side only; the Python grammar IR is not included.
template <class T>
static size_t vec_bytes(const std::vector<T>& v) { return v.capacity() * sizeof(T); }
template <class M>
static size_t map_bytes(const M& m) {
  return m.size() * (sizeof(typename M::value_type) + 2 * sizeof(void*)) + m.bucket_count() * sizeof(void*);
}

// lead byte -> (need, lo, hi, bits)
static const std::array<std::array<int32_t, 4>, 256>& utf8_leads() {
  static std::array<std::array<int32_t, 4>, 256> t = [] {
    std::array<std::array<int32_t, 4>, 256> a{};
    for (auto& x : a) x = {0, 0, 0, 0};
    for (int b = 0xC2; b < 0xE0; ++b) a[b] = {1, 0x80, 0xBF, b & 0x1F};
    for (int b = 0xE0; b < 0xF0; ++b) a[b] = {2, b == 0xE0 ? 0xA0 : 0x80, 0xBF, b & 0x0F};
    for (int b = 0xF0; b < 0xF5; ++b) a[b] = {3, b == 0xF0 ? 0x90 : 0x80, b == 0xF4 ? 0x8F : 0xBF, b & 0x07};
    return a;
  }();
  return t;
}
static inline int64_t enc_utf8(int64_t need, int64_t lo, int64_t hi, int64_t cp) {
  return UTF8_TAG | (need << 56) | (lo << 48) | (hi << 40) | cp;
}

// --------------------------------------------------------------------------------- Vocab
struct TrieNode {
  std::vector<std::pair<uint8_t, int32_t>> children;  // sorted by byte
  std::vector<int32_t> tokens;
  int32_t lo = 0, hi = 0;
};

class Vocab {
 public:
  Vocab(const std::vector<py::bytes>& vocab, const std::vector<int32_t>& excluded, const std::vector<int32_t>& stop)
      : stop_(stop) {
    V = int32_t(vocab.size());
    tokens_.reserve(V);
    for (auto& b : vocab) tokens_.push_back(std::string(b));
    std::unordered_set<int32_t> ex(excluded.begin(), excluded.end());
    for (int32_t s : stop) ex.insert(s);
    is_stop_.assign(V, 0);
    for (int32_t s : stop) if (s >= 0 && s < V) is_stop_[s] = 1;
    matchable_.assign(V, 0);
    nodes_.emplace_back();
    for (int32_t t = 0; t < V; ++t) {
      if (tokens_[t].empty() || ex.count(t)) continue;
      matchable_[t] = 1;
      int32_t n = 0;
      for (unsigned char c : tokens_[t]) {
        auto& ch = nodes_[n].children;
        auto it = std::find_if(ch.begin(), ch.end(), [&](auto& p) { return p.first == c; });
        if (it == ch.end()) {
          int32_t id = int32_t(nodes_.size());
          nodes_[n].children.push_back({c, id});
          nodes_.emplace_back();
          n = id;
        } else {
          n = it->second;
        }
      }
      nodes_[n].tokens.push_back(t);
    }
    for (auto& nd : nodes_) std::sort(nd.children.begin(), nd.children.end());
    // DFS numbering: subtree of node = order_[lo, hi)
    std::vector<std::pair<int32_t, bool>> st{{0, false}};
    while (!st.empty()) {
      auto [n, done] = st.back();
      st.pop_back();
      if (done) { nodes_[n].hi = int32_t(order_.size()); continue; }
      nodes_[n].lo = int32_t(order_.size());
      for (int32_t t : nodes_[n].tokens) order_.push_back(t);
      st.push_back({n, true});
      for (auto it = nodes_[n].children.rbegin(); it != nodes_[n].children.rend(); ++it) st.push_back({it->second, false});
    }
    words = (V + 31) / 32;
    universe_.assign(words, 0);
    for (int32_t t : order_) universe_[t >> 5] |= 1u << (t & 31);
  }
  int32_t V, words;
  std::vector<std::string> tokens_;
  std::vector<int32_t> stop_;
  std::vector<uint8_t> is_stop_, matchable_;
  std::vector<TrieNode> nodes_;
  std::vector<int32_t> order_;
  std::vector<uint32_t> universe_;
  size_t n_nodes() const { return nodes_.size(); }
  size_t memory_bytes() const {
    size_t b = vec_bytes(tokens_) + vec_bytes(stop_) + vec_bytes(is_stop_) + vec_bytes(matchable_) +
               vec_bytes(nodes_) + vec_bytes(order_) + vec_bytes(universe_);
    for (auto& t : tokens_) b += t.capacity() > 15 ? t.capacity() + 1 : 0;  // beyond the small-string buffer
    for (auto& n : nodes_) b += vec_bytes(n.children) + vec_bytes(n.tokens);
    return b;
  }
};

// --------------------------------------------------------------------------------- Store
struct Entry {
  bool stores_accepted;
  std::vector<int32_t> ids;  // accepted or rejected token ids
  std::vector<int32_t> ctx;  // context-dependent token ids
  // Third storage form (as in XGrammar's adaptive cache): when the rejected list is the short
  // one, the accepted set is also kept as a packed bitmask, so the matcher ORs whole words
  // instead of clearing the rejected tokens out of a copy of the vocabulary on every mask.
  std::vector<uint32_t> dense;
  int32_t n_accepted;
  size_t nbytes() const { return (ids.size() + ctx.size()) * sizeof(int32_t); }
  size_t heap_bytes() const { return vec_bytes(ids) + vec_bytes(ctx) + vec_bytes(dense); }
};
struct PosKey {
  int32_t rule, alt, pos, follow;
  int64_t sub;
  bool operator==(const PosKey& o) const {
    return rule == o.rule && alt == o.alt && pos == o.pos && follow == o.follow && sub == o.sub;
  }
};
struct PosKeyHash {
  size_t operator()(const PosKey& k) const {
    return FrameHash()(Frame{k.rule, k.alt, k.pos, k.sub, k.follow});
  }
};

class Store {
 public:
  explicit Store(std::shared_ptr<Vocab> vocab) : vocab_(std::move(vocab)) {
    states_.push_back({});  // state 0 = empty (dead)
    state_ids_[{}] = 0;
  }

  // ---- grammar sync (from the Python IR) ----------------------------------------
  // Declares ``rid`` as a rule whose body comes later. Entering it before then throws LazyRule.
  void set_lazy(int32_t rid) {
    if (rid >= int32_t(rules_.size())) rules_.resize(rid + 1);
    if (rid >= int32_t(lazy_.size())) lazy_.resize(rid + 1, 0);
    if (rules_[rid].empty()) lazy_[rid] = 1;
  }
  bool is_lazy(int32_t rid) const { return rid < int32_t(lazy_.size()) && lazy_[rid]; }

  void set_rule(int32_t rid, const py::list& alts) {
    if (rid >= int32_t(rules_.size())) rules_.resize(rid + 1);
    else if (!rules_[rid].empty()) first_valid_.assign(first_valid_.size(), 0);   // redefinition
    if (rid < int32_t(lazy_.size())) lazy_[rid] = 0;
    Rule rule;
    for (auto alt_h : alts) {
      Seq seq;
      for (auto el_h : alt_h.cast<py::list>()) {
        auto el = el_h.cast<py::tuple>();
        std::string k = el[0].cast<std::string>();
        Elem e{};
        if (k == "L") {
          e.kind = LIT;
          e.lit = el[1].cast<std::string>();
        } else if (k == "C" || k == "P") {
          e.kind = k == "C" ? CC : REPEAT;
          e.negated = el[1].cast<bool>();
          e.ranges = el[2].cast<std::vector<std::pair<int32_t, int32_t>>>();
          e.non_ascii = el[3].cast<bool>();
          for (int c = 0; c < 128; ++c) {
            bool in = false;
            for (auto& r : e.ranges) if (r.first <= c && c <= r.second) { in = true; break; }
            e.ascii[c] = in != e.negated;
          }
        } else if (k == "R") {
          e.kind = REF;
          e.target = el[1].cast<int32_t>();
        } else if (k == "D") {
          e.kind = DISPATCH;
          e.automaton = add_automaton(el[1].cast<std::vector<std::vector<int32_t>>>(), el[2].cast<std::vector<int32_t>>());
          e.targets = el[3].cast<std::vector<int32_t>>();
        } else {
          throw std::runtime_error("unknown element kind " + k);
        }
        seq.push_back(std::move(e));
      }
      rule.push_back(std::move(seq));
    }
    rules_[rid] = std::move(rule);
  }
  int32_t n_rules() const { return int32_t(rules_.size()); }

  int32_t add_automaton(const std::vector<std::vector<int32_t>>& delta, const std::vector<int32_t>& fin) {
    Automaton a;
    a.delta.resize(delta.size());
    for (size_t s = 0; s < delta.size(); ++s)
      for (int b = 0; b < 256; ++b) a.delta[s][b] = delta[s][b];
    a.final_ = fin;
    autos_.push_back(std::move(a));
    return int32_t(autos_.size() - 1);
  }

  // ---- interning -----------------------------------------------------------------
  int32_t frame(int32_t r, int32_t a, int32_t p, int64_t sub, int32_t parent) {
    Frame f{r, a, p, sub, parent};
    auto it = frame_ids_.find(f);
    if (it != frame_ids_.end()) return it->second;
    int32_t id = int32_t(frames_.size());
    frames_.push_back(f);
    frame_ids_.emplace(f, id);
    return id;
  }
  int32_t state(std::vector<int32_t>&& v) { return state_of(v); }
  // Interns the configurations in ``v`` (sorted and deduplicated in place). ``v`` keeps its
  // buffer, so the caller can reuse it for the next step.
  int32_t state_of(std::vector<int32_t>& v) {
    if (v.size() > 1) {
      std::sort(v.begin(), v.end());
      v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    auto it = state_ids_.find(v);
    if (it != state_ids_.end()) return it->second;
    int32_t id = int32_t(states_.size());
    states_.push_back(v);
    state_ids_.emplace(v, id);
    return id;
  }

  // ---- parser (mirrors grammar/parser.py) ----------------------------------------
  void expand(int32_t r, int32_t a, int32_t p, int32_t parent, std::vector<int32_t>& out, SeenSet& seen) {
    while (true) {
      if (p < int32_t(rules_[r][a].size())) break;
      if (parent == P_NONE) { out.push_back(ACCEPT); return; }
      if (parent == P_CONTEXT) { out.push_back(CTX); return; }
      Frame f = frames_[parent];
      r = f.rule; a = f.alt; p = f.pos + 1; parent = f.parent;
    }
    const Elem& el = rules_[r][a][p];
    if (el.kind == REF) {
      enter(el.target, r, a, p, parent, out, seen);
    } else if (el.kind == DISPATCH || el.kind == REPEAT) {
      out.push_back(frame(r, a, p, 0, parent));
      expand(r, a, p + 1, parent, out, seen);
    } else {
      out.push_back(frame(r, a, p, 0, parent));
    }
  }
  void enter(int32_t target, int32_t r, int32_t a, int32_t p, int32_t parent, std::vector<int32_t>& out,
             SeenSet& seen) {
    if (is_lazy(target)) throw LazyRule(target);
    int32_t child_parent = (p == int32_t(rules_[r][a].size()) - 1) ? parent : frame(r, a, p, 0, parent);
    int64_t key = (int64_t(target) << 32) | uint32_t(child_parent);
    if (!seen.insert(key)) return;
    for (int32_t alt = 0; alt < int32_t(rules_[target].size()); ++alt) expand(target, alt, 0, child_parent, out, seen);
  }
  int32_t initial(int32_t root) {
    std::vector<int32_t> out;
    SeenSet seen;
    for (int32_t a = 0; a < int32_t(rules_[root].size()); ++a) expand(root, a, 0, P_NONE, out, seen);
    return state(std::move(out));
  }
  int32_t single(int32_t config) { return state(std::vector<int32_t>{config}); }

  int32_t step(int32_t sid, uint8_t byte) {
    std::vector<int32_t>& out = step_out_;      // scratch buffers reused across steps
    SeenSet& seen = step_seen_;
    out.clear();
    seen.clear();
    const auto& lead = utf8_leads();
    for (size_t ci = 0; ci < states_[sid].size(); ++ci) {   // by index: interning below may grow states_
      int32_t c = states_[sid][ci];
      if (c < 0) continue;
      Frame f = frames_[c];
      const Elem& el = rules_[f.rule][f.alt][f.pos];
      switch (el.kind) {
        case LIT:
          if (uint8_t(el.lit[f.sub]) == byte) {
            if (f.sub + 1 < int64_t(el.lit.size())) out.push_back(frame(f.rule, f.alt, f.pos, f.sub + 1, f.parent));
            else expand(f.rule, f.alt, f.pos + 1, f.parent, out, seen);
          }
          break;
        case REPEAT:
          if (byte < 128 && el.ascii[byte]) {
            out.push_back(c);
            expand(f.rule, f.alt, f.pos + 1, f.parent, out, seen);
          }
          break;
        case DISPATCH: {
          const Automaton& ac = autos_[el.automaton];
          int32_t nxt = ac.delta[f.sub][byte];
          int32_t trig = ac.final_[nxt];
          if (trig >= 0) {
            enter(el.targets[trig], f.rule, f.alt, f.pos, f.parent, out, seen);
          } else {
            out.push_back(frame(f.rule, f.alt, f.pos, nxt, f.parent));
            expand(f.rule, f.alt, f.pos + 1, f.parent, out, seen);
          }
          break;
        }
        case CC: {
          if (f.sub == 0) {
            if (byte < 128) {
              if (el.ascii[byte]) expand(f.rule, f.alt, f.pos + 1, f.parent, out, seen);
            } else if (lead[byte][0] && el.non_ascii) {
              out.push_back(frame(f.rule, f.alt, f.pos, enc_utf8(lead[byte][0], lead[byte][1], lead[byte][2], lead[byte][3]), f.parent));
            }
          } else {
            int64_t need = (f.sub >> 56) & 0x3, lo = (f.sub >> 48) & 0xFF, hi = (f.sub >> 40) & 0xFF;
            int64_t cp = f.sub & 0xFFFFFFFFFFLL;
            if (byte < lo || byte > hi) break;
            cp = (cp << 6) | (byte & 0x3F);
            if (need == 1) {
              if (el.contains(int32_t(cp))) expand(f.rule, f.alt, f.pos + 1, f.parent, out, seen);
            } else {
              out.push_back(frame(f.rule, f.alt, f.pos, enc_utf8(need - 1, 0x80, 0xBF, cp), f.parent));
            }
          }
          break;
        }
        case REF:
          break;
      }
    }
    return state_of(out);
  }

  // Bytes that can have a transition out of ``sid`` (a superset; step() decides). Lets the
  // classifier skip the trie children that are dead on arrival, which is almost all of them at
  // a literal position: one candidate byte instead of 256 failed steps.
  const std::bitset<256>& first_bytes(int32_t sid) {
    if (sid >= int32_t(first_valid_.size())) {
      first_valid_.resize(states_.size(), 0);
      first_bytes_.resize(states_.size());
    }
    if (first_valid_[sid]) return first_bytes_[sid];
    std::bitset<256> fb;
    for (int32_t c : states_[sid]) {
      if (c < 0) continue;
      const Frame& f = frames_[c];
      const Elem& el = rules_[f.rule][f.alt][f.pos];
      switch (el.kind) {
        case LIT:
          fb.set(uint8_t(el.lit[f.sub]));
          break;
        case REPEAT:
          for (int b = 0; b < 128; ++b) if (el.ascii[b]) fb.set(b);
          break;
        case DISPATCH:
          fb.set();
          break;
        case CC:
          if (f.sub == 0) {
            for (int b = 0; b < 128; ++b) if (el.ascii[b]) fb.set(b);
            if (el.non_ascii) for (int b = 0xC2; b < 0xF5; ++b) fb.set(b);
          } else {
            int64_t lo = (f.sub >> 48) & 0xFF, hi = (f.sub >> 40) & 0xFF;
            for (int64_t b = lo; b <= hi; ++b) fb.set(size_t(b));
          }
          break;
        case REF:
          break;
      }
    }
    first_bytes_[sid] = fb;
    first_valid_[sid] = 1;
    return first_bytes_[sid];
  }
  int32_t step_bytes(int32_t sid, const std::string& data) {
    for (unsigned char b : data) {
      sid = step(sid, b);
      if (sid == 0) return 0;
    }
    return sid;
  }
  bool has(int32_t sid, int32_t marker) const {
    const auto& v = states_[sid];
    return std::binary_search(v.begin(), v.end(), marker);
  }

  // ---- positions + classification (mirrors MaskStore._classify) -------------------
  std::vector<std::array<int64_t, 4>> positions(const std::vector<int32_t>& rules) const {
    std::vector<std::array<int64_t, 4>> out;
    for (int32_t r : rules)
      for (int32_t a = 0; a < int32_t(rules_[r].size()); ++a)
        for (int32_t p = 0; p < int32_t(rules_[r][a].size()); ++p) {
          const Elem& el = rules_[r][a][p];
          if (el.kind == LIT) for (size_t o = 0; o < el.lit.size(); ++o) out.push_back({r, a, p, int64_t(o)});
          else if (el.kind == DISPATCH) {
            const auto& ac = autos_[el.automaton];
            for (size_t s = 0; s < ac.final_.size(); ++s) if (ac.final_[s] < 0) out.push_back({r, a, p, int64_t(s)});
          } else if (el.kind != REF) out.push_back({r, a, p, 0});
        }
    return out;
  }

  int32_t intern_follow(const std::vector<int32_t>& bytes) {
    std::bitset<256> bs;
    for (int32_t b : bytes) bs[b] = true;
    std::string key = bs.to_string();
    auto it = follow_ids_.find(key);
    if (it != follow_ids_.end()) return it->second;
    int32_t id = int32_t(follows_.size());
    follows_.push_back(bs);
    follow_ids_.emplace(key, id);
    return id;
  }

  const Entry& get(int32_t r, int32_t a, int32_t p, int64_t sub, int32_t follow, bool* built = nullptr) {
    PosKey k{r, a, p, follow, sub};
    n_lookups_++;
    auto it = entries_.find(k);
    if (it != entries_.end()) { if (built) *built = false; return it->second; }
    auto t0 = std::chrono::steady_clock::now();
    Entry e;
    try {
      e = classify(r, a, p, sub, follow);
    } catch (const LazyRule&) {
      n_lookups_--;                      // the lookup is repeated once the rule exists
      throw;
    }
    build_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    n_built_++;
    if (built) *built = true;
    return entries_.emplace(k, std::move(e)).first->second;
  }

  Entry classify(int32_t r, int32_t a, int32_t p, int64_t sub, int32_t follow) {
    const Vocab& vc = *vocab_;
    std::vector<int32_t> accepted;
    std::vector<std::pair<int32_t, int32_t>> ctx_ranges;
    int32_t start = single(frame(r, a, p, sub, P_CONTEXT));
    std::unordered_map<int64_t, int32_t> memo;
    struct Item { int32_t node, state; bool ctx_seen; };
    std::vector<Item> stack{{0, start, false}};
    n_classified_++;
    while (!stack.empty()) {
      Item it = stack.back();
      stack.pop_back();
      n_nodes_visited_++;
      const TrieNode& nd = vc.nodes_[it.node];
      accepted.insert(accepted.end(), nd.tokens.begin(), nd.tokens.end());
      bool has_ctx = has(it.state, CTX);
      const std::bitset<256> fb = first_bytes(it.state);   // copy: step() may grow the cache
      for (auto& [b, child] : nd.children) {
        bool ctx_child = it.ctx_seen || (has_ctx && (follow < 0 || follows_[follow][b]));
        int32_t nxt = 0;
        if (fb[b]) {
          int64_t mk = (int64_t(it.state) << 8) | b;
          auto m = memo.find(mk);
          if (m != memo.end()) { nxt = m->second; n_memo_hits_++; }
          else { nxt = step(it.state, b); memo.emplace(mk, nxt); n_steps_++; }
        }
        if (nxt) stack.push_back({child, nxt, ctx_child});
        else if (ctx_child) ctx_ranges.push_back({vc.nodes_[child].lo, vc.nodes_[child].hi});
      }
    }
    Entry e;
    for (auto& [lo, hi] : ctx_ranges) e.ctx.insert(e.ctx.end(), vc.order_.begin() + lo, vc.order_.begin() + hi);
    e.n_accepted = int32_t(accepted.size());
    int32_t n_rej = int32_t(vc.order_.size()) - e.n_accepted - int32_t(e.ctx.size());
    if (e.n_accepted <= n_rej) {
      e.stores_accepted = true;
      e.ids = std::move(accepted);
    } else {
      e.stores_accepted = false;
      std::vector<uint8_t> keep(vc.V, 0);
      for (int32_t t : vc.order_) keep[t] = 1;
      for (int32_t t : accepted) keep[t] = 0;
      for (int32_t t : e.ctx) keep[t] = 0;
      for (int32_t t = 0; t < vc.V; ++t) if (keep[t]) e.ids.push_back(t);
      e.dense.assign(vc.words, 0u);
      for (int32_t t : accepted) e.dense[t >> 5] |= 1u << (t & 31);
    }
    return e;
  }

  // Estimated heap bytes of everything the store owns: mask entries, the interned parser
  // frames and states, and the synced grammar rules.
  size_t memory_bytes() const {
    size_t b = map_bytes(entries_) + vec_bytes(frames_) + map_bytes(frame_ids_) + vec_bytes(states_) +
               map_bytes(state_ids_) + vec_bytes(rules_) + vec_bytes(autos_) + vec_bytes(follows_) +
               map_bytes(follow_ids_);
    for (auto& kv : entries_) b += kv.second.heap_bytes();
    for (auto& v : states_) b += 2 * vec_bytes(v);  // also the copy used as the key of state_ids_
    for (auto& kv : follow_ids_) b += kv.first.capacity();
    for (auto& a : autos_) b += vec_bytes(a.delta) + vec_bytes(a.final_);
    for (auto& rule : rules_) {
      b += vec_bytes(rule);
      for (auto& seq : rule) {
        b += vec_bytes(seq);
        for (auto& e : seq) b += (e.lit.capacity() > 15 ? e.lit.capacity() + 1 : 0) + vec_bytes(e.ranges) + vec_bytes(e.targets);
      }
    }
    return b;
  }

  py::dict stats() const {
    size_t bytes = 0;
    for (auto& kv : entries_) bytes += kv.second.nbytes();
    py::dict d;
    d["store_entries"] = entries_.size();
    d["store_memory_bytes"] = memory_bytes();
    d["store_bytes"] = bytes;
    d["store_build_ms"] = build_s_ * 1e3;
    d["store_lookups"] = n_lookups_;
    d["store_built"] = n_built_;
    d["frames"] = frames_.size();
    d["states"] = states_.size();
    // classification work counters (profiling): positions classified, trie nodes visited,
    // parser steps taken, and steps answered by the per-classification memo
    d["classified"] = n_classified_;
    d["classify_nodes"] = n_nodes_visited_;
    d["classify_steps"] = n_steps_;
    d["classify_memo_hits"] = n_memo_hits_;
    return d;
  }

  std::shared_ptr<Vocab> vocab_;
  std::vector<Rule> rules_;
  std::vector<Automaton> autos_;
  std::vector<Frame> frames_;
  std::unordered_map<Frame, int32_t, FrameHash> frame_ids_;
  std::vector<std::vector<int32_t>> states_;
  std::unordered_map<std::vector<int32_t>, int32_t, VecHash> state_ids_;
  std::unordered_map<PosKey, Entry, PosKeyHash> entries_;
  std::vector<std::bitset<256>> follows_;
  std::unordered_map<std::string, int32_t> follow_ids_;
  std::vector<uint8_t> lazy_;                   // rule id -> declared, body not built yet
  std::vector<int32_t> step_out_;
  SeenSet step_seen_;
  std::vector<std::bitset<256>> first_bytes_;   // per state id, filled on demand
  std::vector<uint8_t> first_valid_;
  double build_s_ = 0;
  int64_t n_built_ = 0, n_lookups_ = 0;
  int64_t n_classified_ = 0, n_nodes_visited_ = 0, n_steps_ = 0, n_memo_hits_ = 0;
};

// --------------------------------------------------------------------------------- View
class View {
 public:
  View(std::shared_ptr<Store> store, int32_t root, const std::unordered_map<int32_t, int32_t>& follow_of_rule,
       const std::unordered_map<int32_t, int32_t>& tool_of_rule, const std::vector<std::vector<int32_t>>& tool_rules,
       bool jit)
      : store_(std::move(store)), root_(root), follow_(follow_of_rule), tool_of_rule_(tool_of_rule),
        tool_rules_(tool_rules), jit_(jit) {
    index_jit_rules();
  }

  void index_jit_rules() {
    jit_rules_.clear();
    for (auto& rules : tool_rules_) jit_rules_.insert(rules.begin(), rules.end());
  }

  int32_t follow(int32_t rule) const {
    auto it = follow_.find(rule);
    return it == follow_.end() ? -1 : it->second;
  }

  void precompute(const std::vector<int32_t>& rules) {
    for (auto& ps : store_->positions(rules)) lookup_pos(int32_t(ps[0]), int32_t(ps[1]), int32_t(ps[2]), ps[3]);
  }

  const Entry& lookup_pos(int32_t r, int32_t a, int32_t p, int64_t sub) {
    // per-view cache (as MaskCache.local in Python): the store is consulted once per position,
    // so store lookups / builds measure cross-grammar reuse, not per-step traffic
    PosKey k{r, a, p, 0, sub};
    auto it = local_.find(k);
    if (it != local_.end()) return *it->second;
    bool built = false;
    const Entry& e = store_->get(r, a, p, sub, follow(r), &built);
    if (built) new_entries_++;
    else hits_++;
    local_.emplace(k, &e);
    return e;
  }

  const Entry& lookup(int32_t config) {
    Frame f = store_->frames_[config];
    // Per-tool JIT: the first lookup of a position inside a tool's lazily classified rules
    // classifies all of them at once. Envelope positions (shared by the tools' alternatives, or
    // a tool's name) never trigger it, so reading a name does not warm every tool.
    if (jit_ && jit_rules_.count(f.rule) && !local_.count(PosKey{f.rule, f.alt, f.pos, 0, f.sub})) {
      int32_t tool = tool_of(config);
      if (tool >= 0 && !warmed_.count(tool)) {
        auto t0 = std::chrono::steady_clock::now();
        precompute(tool_rules_[tool]);       // may throw LazyRule: then the tool is warmed on the retry
        warmed_.insert(tool);
        jit_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
    }
    return lookup_pos(f.rule, f.alt, f.pos, f.sub);
  }

  // A lazily built tool becomes known to this grammar: its rules (classified on first entry)
  // and the FOLLOW ids that are new or changed. A rule this view already resolved positions
  // for can only be one shared with an earlier tool; if its FOLLOW id changed, the positions
  // resolved so far are looked up again.
  void activate(int32_t tool, const std::vector<int32_t>& rules, const std::unordered_map<int32_t, int32_t>& follow_ids) {
    bool changed = false;
    for (auto& kv : follow_ids) {
      auto it = follow_.find(kv.first);
      if (it == follow_.end()) follow_.emplace(kv.first, kv.second);
      else if (it->second != kv.second) { it->second = kv.second; changed = true; }
    }
    if (changed) { local_.clear(); warmed_.clear(); }
    tool_rules_[tool] = rules;
    jit_rules_.insert(rules.begin(), rules.end());
    warmed_.erase(tool);
  }

  int32_t tool_of(int32_t config) const {
    int32_t fid = config;
    while (fid >= 0) {
      const Frame& f = store_->frames_[fid];
      auto it = tool_of_rule_.find(f.rule);
      if (it != tool_of_rule_.end()) return it->second;
      fid = f.parent;
    }
    return -1;
  }

  size_t memory_bytes() const {
    size_t b = sizeof(View) + map_bytes(follow_) + map_bytes(tool_of_rule_) + vec_bytes(tool_rules_) +
               map_bytes(warmed_) + map_bytes(local_);
    for (auto& r : tool_rules_) b += vec_bytes(r);
    return b;
  }

  py::dict stats() const {
    py::dict d;
    d["new_entries"] = new_entries_;
    d["view_hits"] = hits_;
    d["tools_warmed"] = warmed_.size();
    d["jit_ms"] = jit_s_ * 1e3;
    return d;
  }

  std::shared_ptr<Store> store_;
  int32_t root_;
  std::unordered_map<int32_t, int32_t> follow_;   // rule -> FOLLOW id (absent: no context expansion)
  std::unordered_map<int32_t, int32_t> tool_of_rule_;
  std::vector<std::vector<int32_t>> tool_rules_;
  bool jit_;
  std::unordered_set<int32_t> warmed_;
  std::unordered_set<int32_t> jit_rules_;       // every rule listed in tool_rules_
  std::unordered_map<PosKey, const Entry*, PosKeyHash> local_;
  int64_t new_entries_ = 0, hits_ = 0;
  double jit_s_ = 0;
};

// ------------------------------------------------------------------------------ Matcher
class Matcher {
 public:
  explicit Matcher(std::shared_ptr<View> view) : view_(std::move(view)) { reset(); }

  void reset() {
    state_ = view_->store_->initial(view_->root_);
    history_.clear();
    terminated_ = false;
  }

  // The GIL is released while the mask is computed, so the decode loop can run this in a
  // worker thread next to the model's forward pass. The store is not thread-safe: at most one
  // thread may use the matchers and views of an engine at a time.
  void fill(py::array_t<int32_t, py::array::c_style> bitmask) {
    uint32_t* m = reinterpret_cast<uint32_t*>(bitmask.mutable_data());
    if (bitmask.size() < view_->store_->vocab_->words) throw std::runtime_error("bitmask too small");
    py::gil_scoped_release release;
    fill_words(m);
  }

  void fill_words(uint32_t* m) {
    Store& st = *view_->store_;
    const Vocab& vc = *st.vocab_;
    int32_t words = vc.words;
    std::fill(m, m + words, 0u);
    if (terminated_) return;
    bool can_stop = false;
    // by index: a lookup may classify (JIT) and intern new states, which can move states_
    for (size_t ci = 0; ci < st.states_[state_].size(); ++ci) {
      int32_t c = st.states_[state_][ci];
      if (c == ACCEPT) { can_stop = true; continue; }
      if (c < 0) continue;
      const Entry& e = view_->lookup(c);
      if (e.stores_accepted) {
        for (int32_t t : e.ids) m[t >> 5] |= 1u << (t & 31);
      } else {
        const uint32_t* d = e.dense.data();
        for (int32_t w = 0; w < words; ++w) m[w] |= d[w];
      }
      if (!e.ctx.empty()) {
        int32_t single = st.single(c);
        for (int32_t t : e.ctx) {
          if (m[t >> 5] & (1u << (t & 31))) continue;
          ctx_checked_++;
          if (st.step_bytes(single, vc.tokens_[t])) m[t >> 5] |= 1u << (t & 31);
        }
      }
    }
    if (can_stop) for (int32_t s : vc.stop_) m[s >> 5] |= 1u << (s & 31);
  }

  bool accept(int32_t token) {
    Store& st = *view_->store_;
    const Vocab& vc = *st.vocab_;
    if (terminated_ || token < 0 || token >= vc.V) return false;
    if (vc.is_stop_[token]) {
      if (!st.has(state_, ACCEPT)) return false;
      history_.push_back(state_);
      terminated_ = true;
      return true;
    }
    if (!vc.matchable_[token]) return false;
    int32_t nxt = st.step_bytes(state_, vc.tokens_[token]);
    if (!nxt) return false;
    history_.push_back(state_);
    state_ = nxt;
    return true;
  }

  void rollback(int32_t n) {
    for (int32_t i = 0; i < n && !history_.empty(); ++i) {
      state_ = history_.back();
      history_.pop_back();
      terminated_ = false;
    }
  }

  bool terminated() const { return terminated_; }
  int64_t ctx_checked() const { return ctx_checked_; }
  int32_t n_configs() const { return int32_t(view_->store_->states_[state_].size()); }

 private:
  std::shared_ptr<View> view_;
  int32_t state_ = 0;
  std::vector<int32_t> history_;
  bool terminated_ = false;
  int64_t ctx_checked_ = 0;
};

// ------------------------------------------------------------------- bitmask application
// Bits of word w that mark disallowed tokens among the first V tokens (padding bits ignored).
static inline uint32_t disallowed_bits(const uint32_t* m, int64_t w, int64_t V) {
  uint32_t bits = ~m[w];
  int64_t rem = V - w * 32;
  return rem >= 32 ? bits : bits & ((1u << rem) - 1u);
}

// logits[t] = -inf for every token t whose bit is 0. Works a word at a time: a word that
// allows all 32 tokens is skipped, one that allows none is filled in a single loop.
template <class F>
static void apply_bitmask(py::array_t<F, py::array::c_style> logits, py::array_t<int32_t, py::array::c_style> bitmask) {
  if (logits.ndim() != 1) throw std::runtime_error("logits must be 1-D");
  F* z = logits.mutable_data();
  const uint32_t* m = reinterpret_cast<const uint32_t*>(bitmask.data());
  int64_t V = logits.size(), words = (V + 31) / 32;
  if (bitmask.size() < words) throw std::runtime_error("bitmask too small");
  const F ninf = -std::numeric_limits<F>::infinity();
  for (int64_t w = 0; w < words; ++w) {
    uint32_t bits = disallowed_bits(m, w, V);
    if (!bits) continue;
    F* zw = z + w * 32;
    if (bits == 0xFFFFFFFFu) {
      for (int b = 0; b < 32; ++b) zw[b] = ninf;
    } else {
      for (; bits; bits &= bits - 1) zw[__builtin_ctz(bits)] = ninf;
    }
  }
}

// Greedy choice under the mask without writing the masked logits: argmax over the allowed
// tokens only, lowest id on ties (as numpy.argmax of the masked array). Returns -1 if no
// token is allowed.
template <class F>
static int64_t masked_argmax(py::array_t<F, py::array::c_style> logits, py::array_t<int32_t, py::array::c_style> bitmask) {
  if (logits.ndim() != 1) throw std::runtime_error("logits must be 1-D");
  const F* z = logits.data();
  const uint32_t* m = reinterpret_cast<const uint32_t*>(bitmask.data());
  int64_t V = logits.size(), words = (V + 31) / 32;
  if (bitmask.size() < words) throw std::runtime_error("bitmask too small");
  int64_t best = -1;
  for (int64_t w = 0; w < words; ++w) {
    uint32_t bits = ~disallowed_bits(m, w, V);
    int64_t rem = V - w * 32;
    if (rem < 32) bits &= (1u << rem) - 1u;
    for (; bits; bits &= bits - 1) {
      int64_t t = w * 32 + __builtin_ctz(bits);
      if (best < 0 || z[t] > z[best]) best = t;
    }
  }
  return best;
}

}  // namespace tg

PYBIND11_MODULE(_core, m) {
  using namespace tg;
  m.doc() = "ToolGrammar C++ core (parser, token-mask cache, matcher)";
  m.def("apply_bitmask", &apply_bitmask<float>, py::arg("logits").noconvert(), py::arg("bitmask").noconvert());
  m.def("apply_bitmask", &apply_bitmask<double>, py::arg("logits").noconvert(), py::arg("bitmask").noconvert());
  m.def("masked_argmax", &masked_argmax<float>, py::arg("logits").noconvert(), py::arg("bitmask").noconvert());
  m.def("masked_argmax", &masked_argmax<double>, py::arg("logits").noconvert(), py::arg("bitmask").noconvert());
  py::register_exception<LazyRule>(m, "LazyRule");
  py::class_<Vocab, std::shared_ptr<Vocab>>(m, "Vocab")
      .def(py::init<const std::vector<py::bytes>&, const std::vector<int32_t>&, const std::vector<int32_t>&>())
      .def_property_readonly("n_nodes", &Vocab::n_nodes)
      .def_property_readonly("memory_bytes", &Vocab::memory_bytes)
      .def_readonly("vocab_size", &Vocab::V);
  py::class_<Store, std::shared_ptr<Store>>(m, "Store")
      .def(py::init<std::shared_ptr<Vocab>>())
      .def("set_rule", &Store::set_rule)
      .def("set_lazy", &Store::set_lazy)
      .def_property_readonly("n_rules", &Store::n_rules)
      .def("intern_follow", &Store::intern_follow)
      .def("stats", &Store::stats);
  py::class_<View, std::shared_ptr<View>>(m, "View")
      .def(py::init<std::shared_ptr<Store>, int32_t, const std::unordered_map<int32_t, int32_t>&,
                    const std::unordered_map<int32_t, int32_t>&, const std::vector<std::vector<int32_t>>&, bool>())
      .def("precompute", &View::precompute, py::call_guard<py::gil_scoped_release>())
      .def("activate", &View::activate)
      .def_property_readonly("memory_bytes", &View::memory_bytes)
      .def("stats", &View::stats);
  py::class_<Matcher>(m, "Matcher")
      .def(py::init<std::shared_ptr<View>>())
      .def("fill", &Matcher::fill)
      .def("accept", &Matcher::accept, py::call_guard<py::gil_scoped_release>())
      .def("reset", &Matcher::reset)
      .def("rollback", &Matcher::rollback)
      .def("terminated", &Matcher::terminated)
      .def_property_readonly("ctx_checked", &Matcher::ctx_checked)
      .def_property_readonly("n_configs", &Matcher::n_configs);
}
