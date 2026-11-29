#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct Key {
  std::array<std::uint64_t, 4> words{};
  bool operator==(const Key& other) const { return words == other.words; }
  bool operator<(const Key& other) const { return words < other.words; }
};

struct KeyHash {
  std::size_t operator()(const Key& key) const noexcept {
    std::uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (const auto word : key.words) {
      h ^= word + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return static_cast<std::size_t>(h);
  }
};

struct UserState {
  std::uint16_t last_day = 0;
  std::uint16_t distinct_days = 0;
  std::uint16_t max_gap = 0;
  std::uint16_t max_gap_start_day = 0;
  std::uint16_t max_return_day = 0;
  bool max_gap_has_earlier_history = false;
};

struct Window {
  const char* name;
  const char* start;
  const char* end;
  int start_day = 0;
  int end_day = 0;
};

struct SelectedRecord {
  Key key;
  std::uint8_t window_index = 0;
  std::uint16_t gap_start_day = 0;
  std::uint16_t return_day = 0;
  std::uint16_t max_gap = 0;
  bool strict_event_eligible = false;
  std::vector<std::uint32_t> stable_items;
  std::vector<std::uint32_t> boundary_items;
  std::uint32_t target_item = 0;
};

int days_from_civil(int year, unsigned month, unsigned day) {
  year -= month <= 2;
  const int era = (year >= 0 ? year : year - 399) / 400;
  const unsigned yoe = static_cast<unsigned>(year - era * 400);
  const unsigned doy =
      (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + static_cast<int>(doe);
}

int parse_day(const char* value) {
  const int year = (value[0] - '0') * 1000 + (value[1] - '0') * 100 +
                   (value[2] - '0') * 10 + (value[3] - '0');
  const unsigned month = (value[5] - '0') * 10 + (value[6] - '0');
  const unsigned day = (value[8] - '0') * 10 + (value[9] - '0');
  return days_from_civil(year, month, day) - days_from_civil(2018, 1, 1);
}

std::uint64_t parse_hex64(const char* value) {
  std::uint64_t result = 0;
  for (int index = 0; index < 16; ++index) {
    const char ch = value[index];
    const std::uint64_t digit =
        ch >= '0' && ch <= '9' ? static_cast<std::uint64_t>(ch - '0')
                               : static_cast<std::uint64_t>(ch - 'a' + 10);
    result = (result << 4) | digit;
  }
  return result;
}

Key parse_key(const char* value) {
  Key key;
  for (int word = 0; word < 4; ++word) {
    key.words[word] = parse_hex64(value + word * 16);
  }
  return key;
}

std::uint32_t parse_article(const char* value) {
  std::uint32_t result = 0;
  while (*value >= '0' && *value <= '9') {
    result = result * 10 + static_cast<std::uint32_t>(*value - '0');
    ++value;
  }
  return result;
}

std::string format_key(const Key& key) {
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (const auto word : key.words) output << std::setw(16) << word;
  return output.str();
}

bool return_in_window(int day, const Window& window) {
  return day >= window.start_day && day <= window.end_day;
}

bool catalog_in_window(int day, const Window& window) {
  return day >= window.start_day && day < window.end_day;
}

void write_item_list(std::ostream& output,
                     const std::vector<std::uint32_t>& items) {
  for (std::size_t index = 0; index < items.size(); ++index) {
    if (index) output << ',';
    output << items[index];
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Usage: " << argv[0]
              << " transactions.csv users.tsv catalog.tsv summary.json\n";
    return 2;
  }

  std::array<Window, 3> windows = {{{"2020-05", "2020-02-01", "2020-05-01"},
                                     {"2020-07", "2020-04-01", "2020-07-01"},
                                     {"2020-09", "2020-06-03", "2020-09-01"}}};
  for (auto& window : windows) {
    window.start_day = parse_day(window.start);
    window.end_day = parse_day(window.end);
  }

  std::ifstream first_pass(argv[1]);
  if (!first_pass) {
    std::cerr << "Cannot open " << argv[1] << "\n";
    return 2;
  }
  std::unordered_map<Key, UserState, KeyHash> users;
  users.reserve(1500000);
  users.max_load_factor(0.80f);

  std::string line;
  std::getline(first_pass, line);
  std::uint64_t rows_first = 0;
  std::uint64_t malformed_first = 0;
  while (std::getline(first_pass, line)) {
    ++rows_first;
    if (line.size() < 87 || line[10] != ',' || line[75] != ',') {
      ++malformed_first;
      continue;
    }
    const int day = parse_day(line.data());
    const Key key = parse_key(line.data() + 11);
    auto [it, inserted] = users.try_emplace(key);
    UserState& state = it->second;
    if (inserted) {
      state.last_day = static_cast<std::uint16_t>(day);
      state.distinct_days = 1;
      continue;
    }
    if (state.last_day == day) continue;

    const int gap = day - state.last_day;
    if (gap > state.max_gap) {
      state.max_gap = static_cast<std::uint16_t>(gap);
      state.max_gap_start_day = state.last_day;
      state.max_return_day = static_cast<std::uint16_t>(day);
      state.max_gap_has_earlier_history = state.distinct_days >= 2;
    }
    state.last_day = static_cast<std::uint16_t>(day);
    ++state.distinct_days;
  }
  first_pass.close();

  std::vector<SelectedRecord> selected;
  selected.reserve(80000);
  for (const auto& [key, state] : users) {
    if (state.max_gap < 365) continue;
    for (std::size_t window_index = 0; window_index < windows.size();
         ++window_index) {
      if (!return_in_window(state.max_return_day, windows[window_index])) continue;
      SelectedRecord record;
      record.key = key;
      record.window_index = static_cast<std::uint8_t>(window_index);
      record.gap_start_day = state.max_gap_start_day;
      record.return_day = state.max_return_day;
      record.max_gap = state.max_gap;
      record.strict_event_eligible = state.max_gap_has_earlier_history;
      selected.push_back(std::move(record));
    }
  }
  users.clear();
  users.rehash(0);

  std::sort(selected.begin(), selected.end(), [](const auto& left, const auto& right) {
    if (left.window_index != right.window_index)
      return left.window_index < right.window_index;
    return left.key < right.key;
  });
  std::unordered_map<Key, std::vector<std::size_t>, KeyHash> lookup;
  lookup.reserve(selected.size());
  for (std::size_t index = 0; index < selected.size(); ++index) {
    lookup[selected[index].key].push_back(index);
  }

  std::array<std::unordered_map<std::uint32_t, std::uint32_t>, 3> catalogs;
  for (auto& catalog : catalogs) catalog.reserve(50000);
  std::ifstream second_pass(argv[1]);
  if (!second_pass) {
    std::cerr << "Cannot reopen " << argv[1] << "\n";
    return 2;
  }
  std::getline(second_pass, line);
  std::uint64_t rows_second = 0;
  std::uint64_t malformed_second = 0;
  while (std::getline(second_pass, line)) {
    ++rows_second;
    if (line.size() < 87 || line[10] != ',' || line[75] != ',') {
      ++malformed_second;
      continue;
    }
    const int day = parse_day(line.data());
    const std::uint32_t article = parse_article(line.data() + 76);
    for (std::size_t window_index = 0; window_index < windows.size();
         ++window_index) {
      if (catalog_in_window(day, windows[window_index])) {
        ++catalogs[window_index][article];
      }
    }

    const Key key = parse_key(line.data() + 11);
    const auto found = lookup.find(key);
    if (found == lookup.end()) continue;
    for (const std::size_t record_index : found->second) {
      SelectedRecord& record = selected[record_index];
      if (day < record.gap_start_day) {
        record.stable_items.push_back(article);
      } else if (day == record.gap_start_day) {
        record.boundary_items.push_back(article);
      } else if (day == record.return_day && record.target_item == 0) {
        record.target_item = article;
      }
    }
  }
  if (rows_first != rows_second || malformed_first != 0 || malformed_second != 0) {
    std::cerr << "Fail-closed source audit: rows_first=" << rows_first
              << " rows_second=" << rows_second
              << " malformed_first=" << malformed_first
              << " malformed_second=" << malformed_second << "\n";
    return 3;
  }

  std::ofstream users_output(argv[2]);
  users_output << "window\twindow_index\tcustomer_id\tgap_start_day\treturn_day\t"
                  "max_gap_days\tstrict_event_eligible\ttarget_article_id\t"
                  "stable_article_ids\tboundary_article_ids\n";
  std::array<std::uint64_t, 3> selected_counts{};
  std::array<std::uint64_t, 3> strict_counts{};
  std::array<std::uint64_t, 3> missing_target_counts{};
  std::array<std::uint64_t, 3> missing_boundary_counts{};
  for (const auto& record : selected) {
    const auto window_index = record.window_index;
    ++selected_counts[window_index];
    if (record.strict_event_eligible) ++strict_counts[window_index];
    if (record.target_item == 0) ++missing_target_counts[window_index];
    if (record.boundary_items.empty()) ++missing_boundary_counts[window_index];
    users_output << windows[window_index].name << '\t'
                 << static_cast<int>(window_index) << '\t' << format_key(record.key)
                 << '\t' << record.gap_start_day << '\t' << record.return_day << '\t'
                 << record.max_gap << '\t' << (record.strict_event_eligible ? 1 : 0)
                 << '\t' << record.target_item << '\t';
    write_item_list(users_output, record.stable_items);
    users_output << '\t';
    write_item_list(users_output, record.boundary_items);
    users_output << '\n';
  }

  std::ofstream catalog_output(argv[3]);
  catalog_output << "window\twindow_index\tarticle_id\tcount\n";
  for (std::size_t window_index = 0; window_index < windows.size(); ++window_index) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> rows(
        catalogs[window_index].begin(), catalogs[window_index].end());
    std::sort(rows.begin(), rows.end());
    for (const auto& [article, count] : rows) {
      catalog_output << windows[window_index].name << '\t' << window_index << '\t'
                     << article << '\t' << count << '\n';
    }
  }

  std::ofstream summary_output(argv[4]);
  summary_output << "{\n"
                 << "  \"schema\": \"hm_anchor_inclusive_extract.v1\",\n"
                 << "  \"source\": \"" << argv[1] << "\",\n"
                 << "  \"rows_first_pass\": " << rows_first << ",\n"
                 << "  \"rows_second_pass\": " << rows_second << ",\n"
                 << "  \"malformed_first_pass\": " << malformed_first << ",\n"
                 << "  \"malformed_second_pass\": " << malformed_second << ",\n"
                 << "  \"selection\": \"global longest gap >=365 days; return date in window; history includes the observed gap-start basket\",\n"
                 << "  \"windows\": [\n";
  for (std::size_t index = 0; index < windows.size(); ++index) {
    if (index) summary_output << ",\n";
    summary_output << "    {\"window\": \"" << windows[index].name
                   << "\", \"catalog_interval\": \"[" << windows[index].start
                   << "," << windows[index].end << ")\", \"return_interval\": \"["
                   << windows[index].start << "," << windows[index].end
                   << "]\", \"selected\": " << selected_counts[index]
                   << ", \"strict_event_subset\": " << strict_counts[index]
                   << ", \"missing_target\": " << missing_target_counts[index]
                   << ", \"missing_boundary\": " << missing_boundary_counts[index]
                   << ", \"raw_catalog_size\": " << catalogs[index].size() << "}";
  }
  summary_output << "\n  ]\n}\n";

  std::cerr << "rows=" << rows_second << " selected_records=" << selected.size()
            << "\n";
  return 0;
}
