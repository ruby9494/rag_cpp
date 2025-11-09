#pragma once
#include <vector>
#include <string>

std::vector<float> embed_text(const std::string& text, const std::string& model="nomic-embed-text");
