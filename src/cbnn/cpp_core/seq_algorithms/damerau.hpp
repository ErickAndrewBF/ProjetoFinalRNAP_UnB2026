#ifndef DAMERAU_HPP
#define DAMERAU_HPP

#include <vector>
#include <string>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <unordered_map>
using namespace std;

namespace seq {
    class DamerauLevenshteinClassifier {
    private:
        vector<string> texts;
        vector<int> labels;
        int k;

        int damerau_distance(const string &s1, const string &s2) {
            size_t n = s1.size(), m = s2.size();
            vector<vector<int>> dp(n+2, vector<int>(m+2));
            int maxdist = n + m;
            dp[0][0] = maxdist;
            for (size_t i = 0; i <= n; ++i) {
                dp[i+1][1] = i;
                dp[i+1][0] = maxdist;
            }
            for (size_t j = 0; j <= m; ++j) {
                dp[1][j+1] = j;
                dp[0][j+1] = maxdist;
            }
            unordered_map<char, size_t> last;
            for (size_t i = 1; i <= n; ++i) {
                size_t db = 0;
                for (size_t j = 1; j <= m; ++j) {
                    size_t i1 = last.count(s2[j-1]) ? last[s2[j-1]] : 0;
                    size_t j1 = db;
                    int cost = (s1[i-1] == s2[j-1]) ? 0 : 1;
                    if (!cost) db = j;
                    dp[i+1][j+1] = min({ dp[i][j] + cost,
                                            dp[i+1][j] + 1,
                                            dp[i][j+1] + 1,
                                            dp[i1][j1] + int((i - i1 -1) + 1 + (j - j1 -1)) });
                }
                last[s1[i-1]] = i;
            }
            return dp[n+1][m+1];
        }

    public:
        explicit DamerauLevenshteinClassifier(int k_) : texts(), labels(), k(k_) {}
        void fit(const vector<string> &ts, const vector<int> &ls) {
            texts = ts; labels = ls;
        }
        vector<int> predict(const string &query) {
            size_t n = texts.size();
            vector<pair<int,int>> dists; dists.reserve(n);
            for (size_t i=0; i<n; ++i){
                if(query != texts[i]){
                    dists.emplace_back(damerau_distance(query, texts[i]), labels[i]);
                }
            }
            sort(dists.begin(), dists.end(), [](auto &a, auto &b){ return a.first < b.first; });
            size_t m = min<size_t>(k, dists.size());
            vector<int> out; out.reserve(m);
            for (size_t i=0; i<m; ++i) out.push_back(dists[i].second);
            return out;
        }
    };
}
#endif
