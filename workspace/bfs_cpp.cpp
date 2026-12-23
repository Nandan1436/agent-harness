#include <iostream>

using namespace std;

void bfs(int start, vector<vector<int>> graph) {
    vector<int> visited;
    queue<int> q;
    q.push(start);
    visited.push_back(start);

    while (!q.empty()) {
        int u = q.front();
        q.pop();
        for (int v : graph[u]) {
            if (!visited.contains(v)) {
                visited.push_back(v);
                q.push(v);
            }
        }
    }
}

int main() {
    vector<vector<int>> graph = {
        {1, 2},
        {0, 3},
        {0, 4},
        {1, 5},
        {2, 6}
    };
    bfs(0, graph);
    return 0;
}