#include "mobile_internal.h"
#include "key_alignment.h"

#include <string_view>

namespace {

using songyan::mobile::Mapped;
constexpr uint32_t beam = 32;
constexpr uint32_t mask = (1u<<27)-1;
constexpr uint32_t end = UINT32_MAX;

struct Node {
  uint32_t branch, values;
  unsigned letter(unsigned base) const { return (branch>>27)+base; }
  uint32_t first() const { return branch&mask; }
};

struct Edge { uint32_t start, terminal; float cost; };

struct Index {
  const Node* nodes;
  const uint32_t* offsets;
  uint32_t size, entries;
  unsigned base;

  float penalty(unsigned a, unsigned b) const {
    if (base=='a') return songyan::mobile::key_cost(a,b)*.05f;
    // The top left digit is 1, even though the first letter key is 2.
    const int p = int(a)-'1', q = int(b)-'1';
    return std::abs(p/3-q/3)+std::abs(p%3-q%3)==1 ? 1.f : 1.65f;
  }

  bool children(uint32_t at) const {
    const auto a = nodes[at].first(), b = nodes[at+1].first();
    return a > at && a <= b && b <= size && b-a <= 26;
  }
  uint32_t advance(uint32_t at, unsigned code) const {
    for (uint32_t i=nodes[at].first(); i<nodes[at+1].first(); ++i)
      if (nodes[i].letter(base) == code) return i;
    return end;
  }
};

// Enumerating changes in the trie visits only prefixes found in the dictionary.
// Words can have separate edits, but they share the same total cost budget.
struct Search {
  const Index& index;
  std::string_view keys;
  std::vector<std::vector<Edge>> incoming;
  Search(const Index& tree, std::string_view input)
      : index(tree), keys(input), incoming(input.size()+1) {}

  bool match(uint32_t start, uint32_t pos, uint32_t at, float cost) {
    for (;;) {
      if (!index.children(at)) return false;
      const Node *node = index.nodes+at;
      if (pos>start) {
        if (node->values>node[1].values || node[1].values>index.entries) return false;
        if (node->values != node[1].values)
          incoming[pos].push_back({start, at, cost});
      }
      if (cost == 0.f) {
        if (pos<keys.size() && !match(start, pos+1, at, 1.f)) return false;
        if (pos+1<keys.size() && keys[pos]!=keys[pos+1]) {
          auto next = index.advance(at, keys[pos+1]);
          if (next != end) {
            if (!index.children(next)) return false;
            next = index.advance(next, keys[pos]);
            if (next != end && !match(start, pos+2, next, 1.f)) return false;
          }
        }
        for (uint32_t i=node->first(); i<node[1].first(); ++i) {
          const auto ch = index.nodes[i].letter(index.base);
          if (ch>unsigned(index.base=='2' ? '9' : 'z')) return false;
          if (pos<keys.size() && ch!=unsigned(keys[pos])) {
            const float penalty = index.penalty(ch, keys[pos]);
            if (!match(start, pos+1, i, penalty)) return false;
          }
          if (!match(start, pos, i, 1.f)) return false;
        }
      }
      if (pos==keys.size()) break;
      at = index.advance(at, keys[pos++]);
      if (at == end) break;
    }
    return true;
  }
};

struct Path { std::string text; float cost, score; };
struct Extension {
  const Path* prefix;
  std::string_view word;
  float cost, score;
  bool operator<(const Extension& other) const { return score>other.score; }
};

}  // namespace

struct sym_spelling {
  Mapped file;
  Index full, fly, nine{};
  const uint8_t* words;
  uint32_t bytes;

  int open(const char* path) {
    int rc = file.open_file(path);
    if (rc) return rc;
    const auto* h = reinterpret_cast<const uint32_t*>(file.data);
    if (std::memcmp(h, "SYKL", 4) || (h[1]!=1 && h[1]!=2) || h[2]!=file.size || !h[3] || !h[5] ||
        h[3]>mask || h[5]>mask) return SYM_FORMAT;
    uint64_t size = 128+8*(uint64_t(h[3])+h[5]+2)+4*(uint64_t(h[4])+h[6])+h[7];
    if (h[1]==2) {
      if (!h[8] || h[8]>mask) return SYM_FORMAT;
      size += 8*(uint64_t(h[8])+1)+4*uint64_t(h[9]);
    }
    if (size!=file.size) return SYM_FORMAT;
    const auto* cursor = file.data+128;
    auto read = [&](uint32_t count, uint32_t entries, unsigned base) {
      auto* nodes = reinterpret_cast<const Node*>(cursor);
      cursor += (count+1)*sizeof(Node);
      auto* values = reinterpret_cast<const uint32_t*>(cursor);
      cursor += entries*sizeof(uint32_t);
      return Index{nodes, values, count, entries, base};
    };
    full = read(h[3], h[4], 'a');
    fly = read(h[5], h[6], 'a');
    if (h[1]==2) nine = read(h[8], h[9], '2');
    words = cursor;
    bytes = h[7];
    return SYM_OK;
  }

  const Index* select(int layout, std::string_view keys) const {
    if (layout==SYM_NINE) {
      for (char key : keys) if (key<'2' || key>'9') return nullptr;
      return nine.size ? &nine : nullptr;
    }
    for (char key : keys) if (key<'a' || key>'z') return nullptr;
    return layout==SYM_PINYIN ? &full : layout==SYM_FLYPY ? &fly : nullptr;
  }

  template<class Emit>
  int visit(const Index& tree, std::vector<Edge>& edges, Emit emit) const {
    // A repeated digit can reach the same terminal through several edits.
    // Its entire list of homophones has the same minimum cost.
    std::sort(edges.begin(), edges.end(), [](auto& a, auto& b) {
      if (a.start!=b.start) return a.start<b.start;
      if (a.terminal!=b.terminal) return a.terminal<b.terminal;
      return a.cost<b.cost;
    });
    uint32_t start=end, previous=end;
    for (auto edge: edges) {
      if (previous==edge.terminal && start==edge.start) continue;
      previous = edge.terminal;
      start = edge.start;
      const auto* node = tree.nodes+edge.terminal;
      for (uint32_t w=node->values; w<node[1].values; ++w) {
        const uint32_t offset = tree.offsets[w];
        if (uint64_t(offset)+5>bytes) return SYM_FORMAT;
        const auto* data = words+offset;
        float logp;
        std::memcpy(&logp, data, 4);
        if (!std::isfinite(logp) || uint64_t(offset)+5+data[4]>bytes) return SYM_FORMAT;
        std::string_view word(reinterpret_cast<const char*>(data+5), data[4]);
        emit(start, word, logp, edge.cost);
      }
    }
    return SYM_OK;
  }

  int lookup(const Index& tree, std::string_view keys, sym_spelling_candidate* out, uint32_t cap) const {
    Search search(tree, keys);
    for (uint32_t i=0; i<keys.size(); ++i)
      if (!search.match(i, i, 0, 0)) return SYM_FORMAT;
    std::vector<std::vector<Path>> best(keys.size()+1);
    best[0].push_back({"",0,0});
    std::vector<Extension> top;
    for (size_t i=1; i<=keys.size(); ++i) {
      top.clear();
      float cutoff = -INFINITY;
      const int status = visit(tree, search.incoming[i], [&](uint32_t start, std::string_view word,
                                                        float logp, float cost) {
        for (const auto& p: best[start]) {
          if (p.cost+cost>2.1f) continue;
          const float score = p.score+logp-6.f*cost+2.f;
          if (score<cutoff) break;
          top.push_back({&p,word,p.cost+cost,score});
          // Different word boundaries can yield the same text. Keep extra paths until merging.
          if (top.size()>=beam*6) {
            std::nth_element(top.begin(), top.begin()+beam*3, top.end());
            cutoff = top[beam*3].score;
            top.resize(beam*3);
          }
        }
      });
      if (status) return status;
      std::sort(top.begin(), top.end());
      auto& live = best[i];
      for (const auto& item: top) {
        auto phrase = item.prefix->text;
        phrase.append(item.word);
        if (std::any_of(live.begin(), live.end(), [&](auto& p) { return p.text==phrase; })) continue;
        live.push_back({std::move(phrase),item.cost,item.score});
        if (live.size()==beam) break;
      }
    }
    const auto& paths = best.back();
    uint32_t n = std::min(cap, uint32_t(paths.size()));
    for (uint32_t i=0; i<n; ++i) {
      if (paths[i].text.size()>=sizeof(out[i].text)) return SYM_LIMIT;
      out[i].distance = paths[i].cost;
      std::memcpy(out[i].text, paths[i].text.c_str(), paths[i].text.size()+1);
    }
    return int(n);
  }
};

int sym_spelling_open(const char* path, sym_spelling** out) {
  if (!path || !out) return SYM_INVALID;
  *out = nullptr;
  try {
    auto p = std::make_unique<sym_spelling>();
    int rc = p->open(path);
    if (!rc) *out = p.release();
    return rc;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

void sym_spelling_close(sym_spelling* index) { delete index; }

int sym_spelling_search(const sym_spelling* index, int layout, const char* keys, size_t len,
                        sym_spelling_candidate* out, uint32_t capacity) {
  if (!index || !keys || !len || !out || !capacity)
    return SYM_INVALID;
  if (len>songyan::mobile::max_keys || capacity>beam) return SYM_LIMIT;
  const std::string_view input(keys, len);
  const Index* tree = index->select(layout,input);
  if (!tree) return SYM_INVALID;
  try { return index->lookup(*tree, input, out, capacity); }
  catch (const std::bad_alloc&) { return SYM_MEMORY; }
}


int songyan::mobile::SpellingGraph::build(const sym_spelling* index, int layout, std::string_view keys,
                                         bool remember, const KeyHint& hint) {
  const uint32_t count = uint32_t(keys.size());
  const Index* tree = index->select(layout,keys);
  if (!tree) return SYM_INVALID;
  Search search(*tree,keys);
  for (uint32_t i = 0; i < count; ++i)
    if (!search.match(i, i, 0, 0)) return SYM_FORMAT;
  next.resize(count+1);
  for (uint32_t i = 1; i <= count; ++i) {
    const int rc = index->visit(*tree, search.incoming[i], [&](uint32_t start, std::string_view word,
                                                        float logp, float cost) {
      const float lift = hint ? hint(start,i,word) : 0.f;
      next[start].push_back({i, uint32_t(std::lround(cost*20)), word, logp-8.f*cost+1.f+lift, lift});
    });
    if (rc) return rc;
  }

  // Look ahead to the end of the keys so that a good short word cannot strand
  // the remaining syllables or consume the edit needed to finish the next one.
  suffix.resize(count+1);
  if (remember) best.resize(count+1);
  suffix[count].fill(0.f);
  for (uint32_t i = count; i-- > 0;) {
    suffix[i].fill(-INFINITY);
    for (const auto& word : next[i]) {
      for (unsigned k = 0; k < 3; ++k) {
        const unsigned used = k*20+word.cost;
        if (used > 40) continue;
        const float score = word.score + bound(word.pos, used);
        if (score > suffix[i][k]) {
          suffix[i][k] = score;
          if (remember) best[i][k] = &word;
        }
      }
    }
  }
  return SYM_OK;
}
