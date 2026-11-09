#ifndef LEVENSHTEIN_HPP
#define LEVENSHTEIN_HPP

#include <vector>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <cstddef>
using namespace std;

namespace seq {
    class LevenshteinClassifier {
    private:
        vector<string> texts;
        vector<int> labels;
        int k;

        int levenshtein_distance(const string &s1,const string &s2){
            const size_t n = s1.size(), m = s2.size();
            vector<int> v0(m+1), v1(m+1);
            for (size_t j = 0; j <= m; ++j) v0[j] = j;
            for (size_t i = 1; i <= n; ++i) {
                v1[0] = i;
                for (size_t j = 1; j <= m; ++j) {
                    int cost = (s1[i-1] == s2[j-1]) ? 0 : 1;
                    v1[j] = min({v1[j-1]+1,v0[j]+1,v0[j-1]+cost});
                }
                v0 = v1;
            }
            return v1[m];
        }

    public:
        explicit LevenshteinClassifier(int k_): texts(), labels(), k(k_){}

        void fit(const vector<string> &ts, const vector<int> &ls){
            texts = ts;
            labels = ls;
        }
        vector<int> predict(const string &query){
            size_t n = texts.size();
            vector<pair<int,int>> dists;
            dists.reserve(n);

            for (size_t i = 0; i < n; ++i) {
                if(texts[i] != query){
                    int d = levenshtein_distance(query, texts[i]);
                    dists.emplace_back(d, labels[i]);
                }
            }

            sort(dists.begin(), dists.end(), [](auto &a, auto &b){return a.first < b.first;});
            size_t m = min<size_t>(k, dists.size());
            vector<int> out;
            out.reserve(m);
            for (size_t i = 0; i < m; ++i) {
                out.push_back(dists[i].second);
            }
            return out;
        }
    };
}

#endif
