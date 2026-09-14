#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>

/*
g++ check.cpp -O3 -o check
./check small_example.tsv output.tsv
*/

using namespace std;

struct Edge {
    unsigned int a, b, w;
    bool operator<(const Edge& o) const {
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return w < o.w;
    }
    bool operator==(const Edge& o) const {
        return a == o.a && b == o.b && w == o.w;
    }
};

vector<Edge> load(const string& filename) {
    FILE* f = fopen(filename.c_str(), "rb");
    if (!f) { cerr << "Cannot open " << filename << "\n"; exit(1); }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    vector<char> buf(fsize + 1);
    fread(buf.data(), 1, fsize, f);
    buf[fsize] = 0;
    fclose(f);

    vector<Edge> edges;
    edges.reserve(fsize / 16);

    const char* cur = buf.data();
    const char* end = cur + fsize;
    while (cur < end) {
        unsigned int u = 0, v = 0, w = 0;
        while (cur < end && *cur >= '0' && *cur <= '9') { u = u*10 + (*cur - '0'); cur++; }
        if (cur < end) cur++;
        while (cur < end && *cur >= '0' && *cur <= '9') { v = v*10 + (*cur - '0'); cur++; }
        if (cur < end) cur++;
        while (cur < end && *cur >= '0' && *cur <= '9') { w = w*10 + (*cur - '0'); cur++; }
        while (cur < end && (*cur == '\n' || *cur == '\r')) cur++;

        if (u > v) swap(u, v);
        edges.push_back({u, v, w});
    }
    return edges;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        cerr << "Usage: " << argv[0] << " input.tsv output.tsv\n";
        return 1;
    }
    string f1 = argv[1], f2 = argv[2];

    vector<Edge> a = load(f1);
    vector<Edge> b = load(f2);

    cout << f1 << ": " << a.size() << " edges\n";
    cout << f2 << ": " << b.size() << " edges\n";

    if (a.size() != b.size()) {
        cout << "MISMATCH: different number of edges\n";
        return 1;
    }

    sort(a.begin(), a.end());
    sort(b.begin(), b.end());

    for (size_t i = 0; i < a.size(); i++) {
        if (!(a[i] == b[i])) {
            cout << "MISMATCH at position " << i << ":\n";
            cout << "  first:  " << a[i].a << " " << a[i].b << " " << a[i].w << "\n";
            cout << "  second: " << b[i].a << " " << b[i].b << " " << b[i].w << "\n";
            return 1;
        }
    }

    cout << "OK: files represent the same graph\n";
    return 0;
}