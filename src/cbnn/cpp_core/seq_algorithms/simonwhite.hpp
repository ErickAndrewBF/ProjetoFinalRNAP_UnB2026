#ifndef SIMON_WHITE_HPP
#define SIMON_WHITE_HPP

#include <vector>
#include <string>
#include <algorithm>
#include <unordered_set>
using namespace std;

namespace seq {
    class SimonWhiteClassifier {
    private:
        vector<string> texts;
        vector<int> labels;
        int k;

        unordered_set<string> generate_bigrams(const string &s) {
            unordered_set<string> bigrams;
            for(size_t i = 0; i + 1 < s.size(); ++i) {
                bigrams.insert(s.substr(i, 2));
            }
            return bigrams;
        }

        double simon_white_distance(const string &s1, const string &s2) {
            auto bigrams1 = generate_bigrams(s1);
            auto bigrams2 = generate_bigrams(s2);

            if(bigrams1.empty() && bigrams2.empty()) return 0.0;

            size_t intersection = 0;
            for(const auto &bg : bigrams1) {
                if(bigrams2.count(bg)) ++intersection;
            }

            size_t total = bigrams1.size() + bigrams2.size();
            if(total == 0) return 0.0;
            
            double similarity = (2.0 * intersection) / total;
            return 1.0 - similarity;
        }

    public:
        explicit SimonWhiteClassifier(int k_) : texts(), labels(), k(k_) {}
        
        void fit(const vector<string> &ts, const vector<int> &ls) {
            texts = ts;
            labels = ls;
        }

        vector<int> predict(const string &query) {
            size_t n = texts.size();
            vector<pair<double, int>> dists;
            dists.reserve(n);
            
            for(size_t i = 0; i < n; ++i) {
                if(query != texts[i]) {
                    dists.emplace_back(
                        simon_white_distance(query, texts[i]),
                        labels[i]
                    );
                }
            }
            
            sort(dists.begin(), dists.end(), [](auto &a, auto &b){return a.first < b.first;});
            
            size_t m = min<size_t>(k, dists.size());
            vector<int> out;
            out.reserve(m);
            for(size_t i = 0; i < m; ++i) {
                out.push_back(dists[i].second);
            }
            
            return out;
        }
    };
}
#endif