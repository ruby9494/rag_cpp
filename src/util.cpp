#include "util.hpp"
#include <fstream>
#include <sstream>
std::string read_file(const std::string& path){
    std::ifstream ifs(path);
    std::stringstream ss; ss << ifs.rdbuf();
    return ss.str();
}
