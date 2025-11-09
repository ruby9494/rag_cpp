#include "embeddings.hpp"
#include "json.hpp"
#include "http.hpp"
using json = nlohmann::json;

static const std::string OLLAMA_EMBED_URL = "http://127.0.0.1:11434/api/embeddings";

std::vector<float> embed_text(const std::string& text, const std::string& model){
    json payload = { {"model", model}, {"prompt", text} };
    HttpResponse r = http_post_json(OLLAMA_EMBED_URL, payload.dump());
    if(!r.error.empty() || r.status!=200) return {};
    auto j = json::parse(r.body);
    auto arr = j["embedding"];
    std::vector<float> v; v.reserve(arr.size());
    for(auto& x : arr) v.push_back(x.get<float>());
    return v;
}
