#include "songyan_keyboard.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "Failed at %d: %s\n", \
  __LINE__, #expr); return 1; } } while (0)

static int check_numeric(sym_model* model, sym_context* c, sym_spelling* index) {
  sym_spelling_candidate out[32];
  int n = sym_spelling_search(index, SYM_NINE, "548464", 6, out, 32);
  REQUIRE(n > 0);
  for (const char* word : {"力挺", "机厅"}) {
    REQUIRE(std::any_of(out, out+n, [word](auto& item) {
      return item.distance == 0.f && !std::strcmp(item.text, word);
    }));
  }
  REQUIRE(sym_spelling_search(index, SYM_NINE, "54a", 3, out, 4) == SYM_INVALID);
  const uint32_t bos = 1;
  REQUIRE(sym_forward(c, 0, &bos, 1) == SYM_OK);
  REQUIRE(sym_compose(c, index, SYM_NINE, "5468426", 7, out, 4) > 0);
  REQUIRE(!std::strcmp(out[0].text, "今天") && out[0].distance == 0.f);
  REQUIRE(sym_compose(c, index, SYM_NINE, "10", 2, out, 4) == SYM_INVALID);

  // Editing a composition must leave the committed text available for the next word.
  std::array<uint32_t, 481> prompt{bos};
  uint32_t words[32];
  const char text[] = "今天下班以后一起吃饭";
  const int count = sym_encode(model, text, sizeof(text)-1, words, 32);
  REQUIRE(count > 1);
  for (size_t i = 1; i < prompt.size(); ++i) prompt[i] = words[(i-1) % count];
  REQUIRE(sym_forward(c, 0, prompt.data(), prompt.size()) == SYM_OK);
  float before, after;
  REQUIRE(sym_score(c, prompt.size(), words, 1, 1, &before) == SYM_OK);
  sym_spelling_candidate original[4];
  n = sym_compose(c, index, SYM_NINE, "548464", 6, original, 4);
  REQUIRE(n > 0);
  REQUIRE(sym_compose(c, index, SYM_PINYIN, "jintian", 7, out, 4) > 0);
  REQUIRE(sym_compose(c, index, SYM_NINE, "548464", 6, out, 4) == n);
  for (int i = 0; i < n; ++i) REQUIRE(!std::strcmp(original[i].text, out[i].text));
  REQUIRE(sym_score(c, prompt.size(), words, 1, 1, &after) == SYM_OK);
  REQUIRE(after == before);
  return 0;
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  sym_model* model = nullptr;
  sym_spelling* index = nullptr;
  sym_context* session = nullptr;
  REQUIRE(sym_open(argv[1], &model) == SYM_OK);
  REQUIRE(sym_create(model, 512, &session) == SYM_OK);
  REQUIRE(sym_spelling_open(argv[2], &index) == SYM_OK);
  const int result = check_numeric(model, session, index);
  sym_spelling_close(index);
  sym_free(session);
  sym_close(model);
  return result;
}
