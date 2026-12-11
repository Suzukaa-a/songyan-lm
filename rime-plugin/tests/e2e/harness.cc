// Drives real librime with the songyan_lm plugin linked in: replays key sequences (optionally with
// touch traces) from a TSV case file, writes one JSON line per case, and checks expectations.
//
// Case TSV columns (tab separated, '#' starts a comment line):
//   schema  id  category  keys  target  touch  [expect]  [props]
// keys:   printable ASCII keys, plus '<' for XK_BackSpace (0xff08) and '|' to fire
//         songyan_lm.tier3_trigger (simulating a typing/backspace pause refresh).
// touch:  comma separated "dx:dy" per key (hundredths of a key width) or "-" for a missing sample;
//         empty means no touch data.
// expect: ';' separated "@N=text" (candidate N must equal text) or "@N!=text"; the process exits
//         non-zero if any expectation fails.
// props:  ';' separated "name=value" Rime properties applied before typing and cleared after.
#include <rime_api.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

extern "C" void sylm_rime_register_module(void);

namespace {

constexpr size_t kMaxCandidates = 10;

std::vector<std::string> Split(const std::string& s, char delim) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == delim) {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

std::vector<std::string> ReadCandidates(RimeApi* api, RimeSessionId sid) {
  std::vector<std::string> cands;
  RimeCandidateListIterator it = {0};
  if (!api->candidate_list_begin(sid, &it)) return cands;
  while (cands.size() < kMaxCandidates && api->candidate_list_next(&it)) {
    if (it.candidate.text) cands.push_back(it.candidate.text);
  }
  api->candidate_list_end(&it);
  return cands;
}

// Returns the number of failed expectations in `expect`.
int CheckExpectations(const std::string& id, const std::string& expect,
                      const std::vector<std::string>& cands) {
  int failures = 0;
  for (const std::string& item : Split(expect, ';')) {
    if (item.empty() || item[0] != '@') continue;
    const size_t eq = item.find('=');
    if (eq == std::string::npos) continue;
    const bool negate = eq > 1 && item[eq - 1] == '!';
    const size_t index = std::stoul(item.substr(1, (negate ? eq - 1 : eq) - 1));
    const std::string want = item.substr(eq + 1);
    const bool same = index < cands.size() && cands[index] == want;
    if (same == negate) {
      ++failures;
      std::string got;
      for (const auto& c : cands) got += (got.empty() ? "" : " ") + c;
      std::fprintf(stderr, "FAIL %s: expected candidate %s%zu = %s; got [%s]\n", id.c_str(),
                   negate ? "!" : "", index, want.c_str(), got.c_str());
    }
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  std::string shared, user, cases, out;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    if (key == "--shared") shared = argv[i + 1];
    else if (key == "--user") user = argv[i + 1];
    else if (key == "--cases") cases = argv[i + 1];
    else if (key == "--out") out = argv[i + 1];
  }
  if (shared.empty() || user.empty() || cases.empty()) {
    std::fprintf(stderr, "usage: harness --shared DIR --user DIR --cases FILE [--out FILE]\n");
    return 2;
  }

  RimeApi* api = rime_get_api();
  RIME_STRUCT(RimeTraits, traits);
  traits.shared_data_dir = shared.c_str();
  traits.user_data_dir = user.c_str();
  traits.distribution_name = "SongyanE2E";
  traits.distribution_code_name = "songyan_e2e";
  traits.distribution_version = "1.0";
  traits.app_name = "rime.songyan_e2e";
  static const char* modules[] = {"default", "songyan_lm", nullptr};
  traits.modules = modules;
  traits.min_log_level = 2;
  const std::string log_dir = user + "/logs";
  traits.log_dir = log_dir.c_str();
  sylm_rime_register_module();
  api->setup(&traits);
  api->initialize(&traits);
  if (api->start_maintenance(True)) api->join_maintenance_thread();
  const RimeSessionId sid = api->create_session();

  std::ifstream in(cases);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", cases.c_str());
    return 2;
  }
  std::ofstream os;
  if (!out.empty()) os.open(out);

  std::string line, current_schema;
  int touch_seq = 0, failures = 0, ran = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto f = Split(line, '\t');
    if (f.size() < 6) continue;
    const std::string& schema = f[0];
    if (schema != current_schema) {
      if (!api->select_schema(sid, schema.c_str())) {
        std::fprintf(stderr, "select_schema %s failed\n", schema.c_str());
        return 2;
      }
      current_schema = schema;
      // The first keystroke after a schema switch loads dictionaries; keep that out of the
      // steady-state latency numbers.
      api->simulate_key_sequence(sid, "nihao");
      api->clear_composition(sid);
    }
    api->clear_composition(sid);
    api->set_property(sid, "songyan_lm.touch", "");
    std::vector<std::pair<std::string, std::string>> props;
    if (f.size() > 7) {
      for (const std::string& p : Split(f[7], ';')) {
        const size_t eq = p.find('=');
        if (eq == std::string::npos) continue;
        props.emplace_back(p.substr(0, eq), p.substr(eq + 1));
        api->set_property(sid, props.back().first.c_str(), props.back().second.c_str());
      }
    }

    std::vector<std::string> touch;
    if (!f[5].empty()) touch = Split(f[5], ',');
    std::vector<double> latency_ms;
    const std::string& keys = f[3];
    for (size_t i = 0; i < keys.size(); ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      if (keys[i] == '|') {
        char nonce[32];
        std::snprintf(nonce, sizeof nonce, "%d", ++touch_seq);
        api->set_property(sid, "songyan_lm.tier3_trigger", nonce);
      } else {
        if (i < touch.size() && touch[i] != "-") {
          const auto xy = Split(touch[i], ':');
          if (xy.size() == 2) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "%d:%c:%s,%s", ++touch_seq, keys[i], xy[0].c_str(),
                          xy[1].c_str());
            api->set_property(sid, "songyan_lm.touch", buf);
          }
        }
        const int keycode = (keys[i] == '<') ? 0xff08 : static_cast<unsigned char>(keys[i]);
        api->process_key(sid, keycode, 0);
      }
      // Reading the context is part of what a frontend does per key.
      RIME_STRUCT(RimeContext, ctx);
      if (api->get_context(sid, &ctx)) api->free_context(&ctx);
      const auto t1 = std::chrono::steady_clock::now();
      latency_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    const auto cands = ReadCandidates(api, sid);
    if (f.size() > 6 && !f[6].empty()) failures += CheckExpectations(f[1], f[6], cands);
    for (const auto& p : props) api->set_property(sid, p.first.c_str(), "");
    ++ran;

    if (os) {
      os << "{\"id\":\"" << JsonEscape(f[1]) << "\",\"schema\":\"" << schema << "\",\"cat\":\""
         << f[2] << "\",\"target\":\"" << JsonEscape(f[4]) << "\",\"cands\":[";
      for (size_t i = 0; i < cands.size(); ++i) {
        os << (i ? "," : "") << "\"" << JsonEscape(cands[i]) << "\"";
      }
      os << "],\"lat\":[";
      for (size_t i = 0; i < latency_ms.size(); ++i) os << (i ? "," : "") << latency_ms[i];
      os << "]}\n";
    }
  }
  api->clear_composition(sid);
  api->destroy_session(sid);
  api->finalize();
  std::printf("%d case(s) run, %d expectation failure(s)\n", ran, failures);
  return ran == 0 || failures ? 1 : 0;
}
