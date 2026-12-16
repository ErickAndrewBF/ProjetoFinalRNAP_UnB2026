#ifndef JAROWINKLER_HPP
#define JAROWINKLER_HPP

#include <vector>
#include <string>
#include <algorithm>
#include <cstddef>
#include <cmath>
using namespace std;

namespace seq {

    class JaroWinklerClassifier {
    private:
        vector<string> texts;
        vector<int> labels;
        int k;

        double jaro(const string &s1, const string &s2) {
            size_t n = s1.size(), m = s2.size();
            if (n == 0) return m == 0 ? 1.0 : 0.0;
            size_t match_dist = floor(max(n,m)/2) - 1;
            vector<bool> s1_match(n,false), s2_match(m,false);
            size_t matches=0;
            for (size_t i=0; i<n; ++i) {
                size_t st = (i>=match_dist)? i-match_dist:0;
                size_t en = min(i+match_dist+1, m);
                for (size_t j=st; j<en; ++j) {
                    if (!s2_match[j] && s1[i]==s2[j]) {
                        s1_match[i]=s2_match[j]=true;
                        matches++;
                        break;
                    }
                }
            }
            if (matches==0) return 0.0;
            double t=0; size_t k1=0;
            for (size_t i=0; i<n; ++i) if (s1_match[i]) {
                while(!s2_match[k1]) k1++;
                if (s1[i]!=s2[k1]) t++;
                k1++;
            }
            t /= 2.0;
            return ((matches/double(n)) + (matches/double(m)) + ((matches-t)/matches)) / 3.0;
        }

        double jaro_winkler(const string &s1, const string &s2) {
            double j = jaro(s1,s2);
            size_t prefix=0;
            for (; prefix<min<size_t>(4,s1.size()) && s1[prefix]==s2[prefix]; ++prefix);
            return j + 0.1*prefix*(1.0-j);
        }

    public:
        explicit JaroWinklerClassifier(int k_): texts(), labels(), k(k_) {}
        void fit(const vector<string>& ts, const vector<int>& ls) {
            texts = ts; labels = ls;
        }
        vector<int> predict(const string& query) {
            size_t n = texts.size();
            vector<pair<double,int>> sims; sims.reserve(n);
            for (size_t i=0; i<n; ++i){
                if(query != texts[i]) sims.emplace_back(jaro_winkler(query, texts[i]), labels[i]);
            }
            sort(sims.begin(), sims.end(), [](auto &a, auto &b){return a.first > b.first;});
            size_t m = min<size_t>(k, sims.size());
            vector<int> out; out.reserve(m);
            for (size_t i=0; i<m; ++i) out.push_back(sims[i].second);
            return out;
        }
    };
}

#endif
