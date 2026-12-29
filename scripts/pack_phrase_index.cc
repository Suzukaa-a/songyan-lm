// Offline packer for export_phrase_index.py. Read UTF-16LE words and write
// sorted fixed-width records, so binary search never materializes a dictionary.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <memory>

namespace {
using Phrase = std::array<uint16_t, 8>;
struct Entry {
  Phrase word;
  uint32_t count;
};
std::array<uint16_t, 65536> phones;
std::array<std::vector<Entry>, 6> tables;
void input(void *data, size_t size) {
  if (std::fread(data, 1, size, stdin) != size) throw std::runtime_error("Incomplete training stream");
}
void output(FILE *file, const void *data, size_t size) {
  if (std::fwrite(data, 1, size, file) != size) throw std::runtime_error("Cannot write index");
}
void collect(uint32_t minimum) {
  for (;;) {
    uint8_t fields[2];
    input(fields, sizeof fields);
    int n = fields[0];
    if (!n) break;
    if (n < 3 || n > 8 || fields[1] > 15) throw std::runtime_error("Invalid label");
    Phrase word{};
    input(word.data(), 2*n);
    tables[n-3].push_back({word, uint32_t(fields[1]) << 28});
  }
  if (!minimum) return;
  std::vector<Phrase> phrases;
  uint32_t capacity;
  input(&capacity,sizeof capacity);
  phrases.reserve(capacity);
  for (;;) {
    uint16_t n;
    input(&n,sizeof n);
    if (!n) break;
    std::vector<uint16_t> line(n+7,0);
    input(line.data(),n*2);
    for (int i=0; i+2<n; ++i) {
      Phrase value;
      std::memcpy(value.data(),line.data()+i,sizeof value);
      phrases.push_back(value);
    }
  }
  std::printf("Phrase corpus %zu suffixes\n",phrases.size());
  std::fflush(stdout);
  std::sort(phrases.begin(),phrases.end(),[](const Phrase& a,const Phrase& b){
    return std::memcmp(a.data(),b.data(),sizeof a)<0;
  });
  std::array<size_t,9> start{};
  for (size_t i=1; i<=phrases.size(); ++i) {
    const auto& last=phrases[i-1];
    size_t common=0;
    if (i<phrases.size()) {
      while (common<8 && last[common]==phrases[i][common]) ++common;
    }
    for (size_t n=std::max<size_t>(3,common+1); n<=8; ++n) {
      const auto count=i-start[n];
      if (last[n-1] && count>=minimum) {
        if (count >= (1u<<28)) throw std::runtime_error("Phrase frequency exceeds storage");
        Phrase clean{};
        std::copy_n(last.begin(),n,clean.begin());
        tables[n-3].push_back({clean,uint32_t(count)});
      }
      start[n]=i;
    }
  }
}
void pack(FILE* file,const std::array<double,64>& rule,uint32_t minimum) {
  uint32_t header[32]={0x49505953,1,minimum};
  output(file,header,sizeof header);
  output(file,rule.data(),sizeof rule);
  output(file,phones.data(),sizeof phones);
  uint8_t padding[64]={};
  for (int n=3;n<=8;++n) {
    auto& records=tables[n-3];
    auto less=[n](const Entry& a,const Entry& b) {
      for (int i=0;i<n;++i) {
        const auto x=phones[a.word[i]],y=phones[b.word[i]];
        if (x!=y) return x<y;
      }
      return a.word<b.word;
    };
    std::sort(records.begin(),records.end(),less);
    size_t written=0;
    for (size_t j=0;j<records.size();) {
      auto entry=records[j++];
      while (j<records.size() && records[j].word==entry.word) entry.count+=records[j++].count;
      output(file,entry.word.data(),n*2);
      output(file,&entry.count,4);
      ++written;
    }
    header[n]=uint32_t(written);
    const size_t row=2*n+4;
    output(file,padding,(64-(row*written)%64)%64);
    std::printf("Phrase slots %d %zu %zu\n",n,written,row*written);
    std::fflush(stdout);
  }
  if (std::fseek(file,0,SEEK_SET)) throw std::runtime_error("Cannot seek in index");
  output(file,header,sizeof header);
}
}
int main(int argc,char** argv) {
  static_assert(std::endian::native==std::endian::little);
  if (argc!=3) return 2;
  const uint32_t minimum=uint32_t(std::stoul(argv[1]));
  std::array<double,64> rule;
  input(rule.data(),sizeof rule);
  input(phones.data(),sizeof phones);
  collect(minimum);
  FILE *f=std::fopen(argv[2],"wb");
  if (!f) return 1;
  pack(f,rule,minimum);
  return std::fclose(f)==0 ? 0 : 1;
}

