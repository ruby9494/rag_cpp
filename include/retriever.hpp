#pragma once
#include <string>
#include <vector>

struct Chunk {
    std::string id;       // 檔名#段落序號
    std::string text;     // 文字片段
    std::vector<float> vec; // 向量
};

bool build_index_from_docs(const std::string& docs_dir, const std::string& out_jsonl);
std::vector<Chunk> load_index(const std::string& jsonl_path);
std::vector<Chunk> topk_by_cosine(const std::vector<Chunk>& corpus,
                                  const std::vector<float>& qvec, int k);


float max_cosine_score(const std::vector<Chunk>& corpus,
const std::vector<float>& qvec,
Chunk* best = nullptr);
             