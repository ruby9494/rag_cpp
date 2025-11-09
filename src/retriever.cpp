#include "retriever.hpp"
#include "embeddings.hpp"
#include "json.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cmath>

using json = nlohmann::json;
namespace fs = std::filesystem;

static std::vector<std::string> split_paragraphs(const std::string& s){
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string line, buf;
    while(std::getline(ss, line)){
        if(line.size()<2){ // 空行切段
            if(!buf.empty()){ out.push_back(buf); buf.clear(); }
        }else{
            buf += line + "\n";
        }
    }
    if(!buf.empty()) out.push_back(buf);
    return out;
}

bool build_index_from_docs(const std::string& docs_dir, const std::string& out_jsonl){
    std::ofstream ofs(out_jsonl);
    if(!ofs) return false;

    for(auto& p : fs::directory_iterator(docs_dir)){
        if(!p.is_regular_file()) continue;
        if(p.path().extension() != ".txt") continue;

        std::ifstream ifs(p.path());
        if(!ifs) continue;
        std::stringstream buffer; buffer << ifs.rdbuf();
        auto paras = split_paragraphs(buffer.str());
        int idx=0;
        for(auto& para : paras){
            if(para.size()<10) continue;
            auto v = embed_text(para);
            if(v.empty()) continue;
            json row = {
                {"id", p.path().filename().string() + "#" + std::to_string(idx++)},
                {"text", para},
                {"vec", v}
            };
            ofs << row.dump() << "\n";
        }
    }
    return true;
}

std::vector<Chunk> load_index(const std::string& jsonl_path){
    std::vector<Chunk> all;
    std::ifstream ifs(jsonl_path);
    if(!ifs) return all;
    std::string line;
    while(std::getline(ifs, line)){
        if(line.empty()) continue;
        auto j = json::parse(line);
        Chunk c;
        c.id = j["id"].get<std::string>();
        c.text = j["text"].get<std::string>();
        for(auto& x : j["vec"]) c.vec.push_back(x.get<float>());
        all.push_back(std::move(c));
    }
    return all;
}

static float cosine(const std::vector<float>& a, const std::vector<float>& b){
    if(a.size()!=b.size() || a.empty()) return -1.f;
    double dot=0, na=0, nb=0;
    for(size_t i=0;i<a.size();++i){
        dot += double(a[i])*b[i];
        na += double(a[i])*a[i];
        nb += double(b[i])*b[i];
    }
    if(na==0 || nb==0) return -1.f;
    return float(dot / (std::sqrt(na)*std::sqrt(nb)));
}

std::vector<Chunk> topk_by_cosine(const std::vector<Chunk>& corpus,
                                  const std::vector<float>& qvec, int k){
    std::vector<std::pair<float,int>> sc;
    sc.reserve(corpus.size());
    for(size_t i=0;i<corpus.size();++i){
        float s = cosine(corpus[i].vec, qvec);
        sc.emplace_back(s, (int)i);
    }
    std::partial_sort(sc.begin(), sc.begin()+std::min(k,(int)sc.size()), sc.end(),
                      [](auto& A, auto& B){ return A.first > B.first; });
    std::vector<Chunk> out;
    for(int i=0;i<k && i<(int)sc.size();++i){
        out.push_back(corpus[sc[i].second]);
    }
    return out;
}
float max_cosine_score(const std::vector<Chunk>& corpus,
    const std::vector<float>& qvec,
    Chunk* best) {
float best_s = -1.f;
int best_i = -1;
for (size_t i = 0; i < corpus.size(); ++i) {
float s = cosine(corpus[i].vec, qvec);   // 直接用現有的 cosine()
if (s > best_s) { best_s = s; best_i = (int)i; }
}
if (best && best_i >= 0) *best = corpus[best_i];
return best_s;
}
