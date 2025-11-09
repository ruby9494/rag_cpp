#pragma once
#include <string>
#include <vector>
#include <functional>

struct HttpResponse {
    long status = 0;
    std::string body;
    std::string error;
};

HttpResponse http_post_json(const std::string& url, const std::string& json);
