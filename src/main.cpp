#include <iostream>
#include <string>
#include <vector>
#include "json.hpp"
#include "http.hpp"
#include "embeddings.hpp"
#include "retriever.hpp"
#include "util.hpp"

using json = nlohmann::json;

static const std::string CHAT_URL = "http://127.0.0.1:11434/api/chat";
static const std::string DEFAULT_MODEL = "llama3.1";
static const std::string INDEX_FILE = "data/index.jsonl";

static const float RAG_THRESHOLD = 0.35f; // 相關度門檻，0~1，可依效果微調

// 英文系統規則（一般回答）
static const char* SYS_GENERAL =
    "You are a helpful assistant. Always answer in English.";

// 英文系統規則（有文件時，優先依據文件）
static const char* SYS_WITH_CONTEXT =
    "You are a helpful assistant. Always answer in English. "
    "When context snippets are provided, ground your answer primarily in them. "
    "If the context is incomplete, you may supplement with general knowledge.";


static std::string build_prompt_with_context(const std::string& question,
const std::vector<Chunk>& ctx){
std::string context;
for (auto& c : ctx) context += "----\n" + c.text + "\n";
std::string user =
std::string("[Context]\n") + context + "\n[Question]\n" + question;
return user; // 系統規則改由 llm_chat 時帶入
}


static std::string llm_chat(const std::string& prompt){
    json payload = {
        {"model", DEFAULT_MODEL},
        {"stream", false},
        {"messages", json::array({
            json{{"role","system"},{"content","你是營養/一般知識助理，回答務必根據提供的背景文件。"}},
            json{{"role","user"},{"content", prompt}}
        })}
    };
    auto r = http_post_json(CHAT_URL, payload.dump());
    if(!r.error.empty() || r.status!=200){
        return "[LLM Error] status="+std::to_string(r.status)+": "+r.error+"\n"+r.body;
    }
    auto j = json::parse(r.body);
    return j["message"]["content"].get<std::string>();
}

static std::string llm_chat_general(const std::string& question){
    json payload = {
        {"model", DEFAULT_MODEL},
        {"stream", false},
        {"messages", json::array({
            json{{"role","system"},{"content", SYS_GENERAL}},
            json{{"role","user"},{"content", question}}
        })}
    };
    auto r = http_post_json(CHAT_URL, payload.dump());
    if(!r.error.empty() || r.status!=200) return "[LLM Error] " + r.body;
    auto j = json::parse(r.body);
    return j["message"]["content"].get<std::string>();
}

// 讓 llm_chat 用有文件的英文規則
static std::string llm_chat_with_context(const std::string& prompt_with_ctx){
    json payload = {
        {"model", DEFAULT_MODEL},
        {"stream", false},
        {"messages", json::array({
            json{{"role","system"},{"content", SYS_WITH_CONTEXT}},
            json{{"role","user"},{"content", prompt_with_ctx}}
        })}
    };
    auto r = http_post_json(CHAT_URL, payload.dump());
    if(!r.error.empty() || r.status!=200) return "[LLM Error] " + r.body;
    auto j = json::parse(r.body);
    return j["message"]["content"].get<std::string>();
}


int main(int argc, char** argv){
    if(argc>=2 && std::string(argv[1])=="build-index"){
        std::cout << "為 docs/ 產生向量索引...\n";
        bool ok = build_index_from_docs("docs", INDEX_FILE);
        std::cout << (ok ? "索引完成：" : "索引失敗：") << INDEX_FILE << "\n";
        return 0;
    }

    std::cout << "RAG Chat 模式。輸入問題（exit 離開）。\n";
    auto corpus = load_index(INDEX_FILE);
    if(corpus.empty()){
        std::cout << "找不到索引，請先執行：./build/rag_chat build-index\n";
        return 0;
    }

    while (true) {
        std::cout << "\nYou> ";
        std::string q; std::getline(std::cin, q);
        if (q=="exit" || q=="quit") break;
        if (q.empty()) continue;
    
        // 產生查詢向量
        auto qvec = embed_text(q);
        if (qvec.empty()) { // 嵌入失敗就走一般回答
            std::cout << "Assistant> " << llm_chat_general(q) << "\n";
            continue;
        }
    
        // 計算最大相似度，決定是否啟用 RAG
        Chunk best; 
        float score = max_cosine_score(corpus, qvec, &best);
    
        if (score >= RAG_THRESHOLD) {
            // 用 RAG：取前4段當 context
            auto ctx = topk_by_cosine(corpus, qvec, 4);
            auto prompt = build_prompt_with_context(q, ctx);
            std::cout << "[RAG score=" << score << "]\n";
            std::cout << "Assistant> " << llm_chat_with_context(prompt) << "\n";
        } else {
            // 低於門檻 → 走一般回答（使用模型內建知識）
            std::cout << "[No RAG, score=" << score << "]\n";
            std::cout << "Assistant> " << llm_chat_general(q) << "\n";
        }
    }
    
    return 0;
}
