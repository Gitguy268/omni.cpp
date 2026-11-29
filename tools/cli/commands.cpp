#include <cstdio>
#include "commands.h"
namespace cli {
int  cmd_doctor() { return 1; }
int  cmd_serve(const nlohmann::json &, const std::vector<std::string> &) { fprintf(stderr, "not built yet\n"); return 1; }
int  run_policy_env(Model &, const nlohmann::json &, bool) { return 1; }
void draw_boxes(const std::vector<omni::Value> &, const std::vector<omni::Value> &, const std::string &) {}
}
