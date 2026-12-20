#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

int civil(int y, unsigned m, unsigned d) {
  y -= m <= 2;
  int era = (y >= 0 ? y : y - 399) / 400;
  unsigned yo = y - era * 400;
  unsigned dy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  return era * 146097 + yo * 365 + yo / 4 - yo / 100 + dy;
}
int day(const std::string& s) {
  return civil(std::stoi(s.substr(0, 4)), std::stoi(s.substr(5, 2)),
               std::stoi(s.substr(8, 2))) - civil(2018, 1, 1);
}
struct State {
  int last = -1;
  int last_mapped = -1;
  int full_n = 0;
  unsigned selected = 0;
  std::vector<int> history;
};
std::string stratum(int w, int n, int count, int week) {
  return std::to_string(w) + ":" + std::to_string(n) + ":" +
         std::to_string(count) + ":" + std::to_string(week);
}

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage: extract_short RAW INPUT_DIR OUTPUT_TSV");
    const std::string dir = argv[2];
    std::unordered_map<int, int> mapping;
    std::array<std::unordered_map<int, int>, 3> counts;
    std::unordered_set<std::string> excluded, wanted;
    std::ifstream map_in(dir + "/mapping.tsv"), cat_in(dir + "/catalog.tsv"),
        exclude_in(dir + "/excluded.txt"), strata_in(dir + "/strata.txt");
    if (!map_in || !cat_in || !exclude_in || !strata_in)
      throw std::runtime_error("missing preparation input");
    int a, row, w, c;
    while (map_in >> a >> row) mapping.emplace(a, row);
    while (cat_in >> w >> a >> c) counts.at(w).emplace(a, c);
    std::string line;
    while (exclude_in >> line) excluded.insert(line);
    while (strata_in >> line) wanted.insert(line);
    std::array<int, 3> starts{day("2020-02-01"), day("2020-04-01"), day("2020-06-03")};
    std::array<int, 3> ends{day("2020-05-01"), day("2020-07-01"), day("2020-09-01")};
    std::ifstream in(argv[1]);
    std::ifstream existing(argv[3]);
    if (!in || existing.good()) throw std::runtime_error("missing raw or output already exists");
    std::ofstream out(argv[3]);
    if (!out) throw std::runtime_error("cannot create output");
    out << "window\tuser_id\tgap_start\treturn_day\tgap\tarticle\tfull_n\thistory\n";
    std::unordered_map<std::string, State> users;
    users.reserve(1400000);
    long long rows = 0, emitted = 0;
    std::array<long long, 3> eligible{};
    int previous_day = -1;
    std::getline(in, line);
    if (line.rfind("t_dat,customer_id,article_id,", 0) != 0)
      throw std::runtime_error("unexpected raw header");
    while (std::getline(in, line)) {
      ++rows;
      if (line.size() < 87 || line[10] != ',' || line[75] != ',')
        throw std::runtime_error("malformed row " + std::to_string(rows));
      int d = day(line);
      if (d < previous_day) throw std::runtime_error("raw dates not ordered");
      previous_day = d;
      std::string uid = line.substr(11, 64);
      if (uid.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::runtime_error("invalid user id");
      if (excluded.count(uid)) continue;
      int article = std::stoi(line.substr(76, line.find(',', 76) - 76));
      auto& s = users[uid];
      auto mapped = mapping.find(article);
      if (d != s.last) {
        int gap = d - s.last;
        if (s.last >= 0 && s.last_mapped == s.last && gap >= 1 && gap <= 30 && !s.history.empty() && mapped != mapping.end()) {
          for (int wi = 0; wi < 3; ++wi) {
            auto count = counts[wi].find(article);
            if (!(s.selected & (1U << wi)) && d >= starts[wi] && d <= ends[wi] && count != counts[wi].end()) {
              // Select the first eligible event even when it has no matching stratum.
              s.selected |= 1U << wi;
              ++eligible[wi];
              if (!wanted.count(stratum(wi, s.history.size(), count->second, (d - starts[wi]) / 7))) continue;
              out << wi << '\t' << uid << '\t' << s.last << '\t' << d << '\t'
                  << gap << '\t' << article << '\t' << s.full_n << '\t';
              for (size_t j = 0; j < s.history.size(); ++j) {
                if (j) out << ',';
                out << s.history[j];
              }
              out << '\n';
              ++emitted;
            }
          }
        }
        s.last = d;
      }
      if (mapped != mapping.end()) {
        s.last_mapped = d;
        ++s.full_n;
        if (s.history.size() == 50) s.history.erase(s.history.begin());
        s.history.push_back(mapped->second);
      }
    }
    out.close();
    if (!out) throw std::runtime_error("output write failed");
    std::cout << "{\"rows\":" << rows << ",\"emitted\":" << emitted
              << ",\"eligible\":[" << eligible[0] << ',' << eligible[1] << ',' << eligible[2]
              << "],\"malformed\":0}\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
