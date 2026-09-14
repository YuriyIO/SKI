#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>

/*
g++ task1.cpp -O3 -o run

./run -s -i small_example.tsv -o graph.bin
./run -d -i graph.bin -o output.tsv
./check small_example.tsv output.tsv

./run -s -i large_example.tsv -o graph.bin
./run -d -i graph.bin -o output.tsv
./check large_example.tsv output.tsv

./run -s -i empty_graph.tsv -o graph.bin
*/

using namespace std;

struct Edge { 
    uint32_t from, to;
    uint8_t weight;
};

struct CSR {
    uint32_t graph_size = 0;
    vector<uint32_t> rowptr;
    vector<uint32_t> colptr;
    vector<uint8_t>  val;
};

vector<Edge> read_edges(const string& filename) {
    FILE* f = fopen(filename.c_str(), "rb");
    if (!f) { 
        cerr << "Cannot open " << filename << "\n"; 
        exit(1); 
    }

    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    vector<char> buf(fsize + 1);
    size_t read = fread(buf.data(), 1, fsize, f);
    if (read != fsize) {
        cerr << "Short read on " << filename << ": "
            << read << " of " << fsize << " bytes\n";
        exit(1);
    }
    buf[fsize] = 0;
    fclose(f);

    vector<Edge> edges;
    edges.reserve(fsize / 12);

    const char* cur_pos = buf.data();
    const char* end_pos = cur_pos + fsize;
    while (cur_pos < end_pos) {
        uint32_t from = 0, to = 0;
        uint8_t weight = 0;
        while (cur_pos < end_pos && *cur_pos >= '0' && *cur_pos <= '9') { from = from*10 + (*cur_pos - '0'); cur_pos++; }
        while (cur_pos < end_pos && *cur_pos != '\t') cur_pos++;
        if (cur_pos < end_pos) cur_pos++;
        while (cur_pos < end_pos && *cur_pos >= '0' && *cur_pos <= '9') { to = to*10 + (*cur_pos - '0'); cur_pos++; }
        while (cur_pos < end_pos && *cur_pos != '\t') cur_pos++;
        if (cur_pos < end_pos) cur_pos++;
        while (cur_pos < end_pos && *cur_pos >= '0' && *cur_pos <= '9') { weight = weight*10 + (*cur_pos - '0'); cur_pos++; }
        while (cur_pos < end_pos && (*cur_pos == '\n' || *cur_pos == '\r')) cur_pos++;

        if (from > to) 
            swap(from, to);
        edges.push_back({from, to, weight});
    }

    if (edges.empty()) {
        cerr << "No edges found in " << filename << "\n";
        exit(1);
    }
    return edges;
}

void print_edges(const vector<Edge>& edges, const int num) {
    int limit = num > edges.size()? edges.size() : num;
    for(int i = 0; i < limit; i++) {
        cout << edges[i].from << " " << edges[i].to << " " << static_cast<int> (edges[i].weight)<< endl;
    }

}

vector<uint32_t> get_unique_ids(const vector<Edge>& edges) {
    vector<uint32_t> ids(edges.size() * 2);
    size_t k = 0;
    for (const auto& e : edges) {
        ids[k++] = e.from;
        if (e.from != e.to)
            ids[k++] = e.to;
    }
    ids.resize(k);

    sort(ids.begin(), ids.end());
    ids.erase(unique(ids.begin(), ids.end()), ids.end());

    ids.shrink_to_fit();
    return ids;
}

uint32_t id_to_idx(const vector<uint32_t>& ids, uint32_t id) {
    return (uint32_t)(lower_bound(ids.begin(), ids.end(), id) - ids.begin());
}

CSR build_csr(vector<Edge>& edges, const vector<uint32_t>& ids) {
    CSR csr;
    csr.graph_size = (uint32_t)ids.size();

    csr.rowptr.assign(csr.graph_size + 1, 0);
    for (const auto& e : edges) {
        uint32_t a = id_to_idx(ids, e.from);
        csr.rowptr[a + 1]++;
    }

    for (uint32_t i = 0; i < csr.graph_size; i++) {
        csr.rowptr[i + 1] += csr.rowptr[i];
    }

    csr.colptr.resize(edges.size());
    csr.val.resize(edges.size());
    for (size_t k = 0; k < edges.size(); k++) {
        csr.colptr[k] = id_to_idx(ids, edges[k].to);
        csr.val[k]    = edges[k].weight;
    }

    return csr;
}

void write_varint(ofstream& out, uint32_t x) {
    while (x >= 0x80) {
        out.put((char)((x & 0x7F) | 0x80));
        x >>= 7;
    }
    out.put((char)x);
}

void write_graph(const string& filename, const CSR& csr, const vector<uint32_t>& ids) {
    ofstream out(filename, ios::binary);
    if (!out) { 
        cerr << "Cannot open " << filename << "\n"; 
        exit(1); 
    }

    write_varint(out, csr.graph_size);

    out.write((const char*)&ids[0], 4);
    {
        uint32_t prev = ids[0];
        for (uint32_t i = 1; i < csr.graph_size; i++) {
            write_varint(out, ids[i] - prev);
            prev = ids[i];
        }
    }

    for (uint32_t i = 0; i < csr.graph_size; i++) {
        write_varint(out, csr.rowptr[i + 1] - csr.rowptr[i]);
    }

    for (uint32_t i = 0; i < csr.graph_size; i++) {
        uint32_t prev = i - 1;
        for (uint32_t k = csr.rowptr[i]; k < csr.rowptr[i + 1]; k++) {
            uint32_t v = csr.colptr[k];
            write_varint(out, v - prev - 1);
            out.put((char)csr.val[k]);
            prev = v;
        }
    }
    out.close();
}


void serialize(const string& input_file, const string& output_file) {
    vector<Edge> edges = read_edges(input_file);
    sort(edges.begin(), edges.end(), [](const Edge& x, const Edge& y) {
        if (x.from != y.from) return x.from < y.from;
        return x.to < y.to;
    });

    vector<uint32_t> ids = get_unique_ids(edges);
    CSR csr = build_csr(edges, ids);
    write_graph(output_file, csr, ids);
}

uint32_t read_varint(ifstream& in) {
    uint32_t x = 0;
    int shift = 0;
    while (true) {
        char c;
        in.get(c);
        uint8_t b = (uint8_t)c;
        x |= (uint32_t)(b & 0x7F) << shift;
        if (!(b & 0x80)) break;
        shift += 7;
    }
    return x;
}

void deserialize(const string& input_file, const string& output_file) {
    ifstream in(input_file, ios::binary);
    if (!in) { 
        cerr << "Cannot open " << input_file << "\n";
        exit(1); 
    }

    uint32_t N = read_varint(in);

    vector<uint32_t> ids(N);
    in.read((char*)&ids[0], 4);
    {
        uint32_t prev = ids[0];
        for (uint32_t i = 1; i < N; i++) {
            uint32_t d = read_varint(in);
            ids[i] = prev + d;
            prev = ids[i];
        }
    }

    vector<uint32_t> rowptr(N + 1, 0);
    for (uint32_t i = 0; i < N; i++) {
        uint32_t deg = read_varint(in);
        rowptr[i + 1] = rowptr[i] + deg;
    }

    ofstream out(output_file);
    if (!out) { 
        cerr << "Cannot open " << output_file << "\n"; 
        exit(1); 
    }

    string buf;
    buf.reserve(1 << 20);
    auto putNum = [&](uint32_t x) {
        char t[12]; int len = 0;
        if (!x) t[len++] = '0';
        else { while (x) { t[len++] = (char)('0' + x % 10); x /= 10; } reverse(t, t + len); }
        buf.append(t, len);
    };

    for (uint32_t i = 0; i < N; i++) {
        uint32_t prev = i - 1;
        for (uint32_t k = rowptr[i]; k < rowptr[i + 1]; k++) {
            uint32_t d = read_varint(in);
            uint32_t v = prev + d + 1;
            char c; in.get(c);
            uint32_t w = (uint8_t)c;

            putNum(ids[i]); buf += '\t';
            putNum(ids[v]); buf += '\t';
            putNum(w);      buf += '\n';

            if (buf.size() >= (1u << 19)) {
                out.write(buf.data(), buf.size());
                buf.clear();
            }
            prev = v;
        }
    }
    if (!buf.empty()) out.write(buf.data(), buf.size());
    out.close();
}

int main(int argc, char** argv) {

    if (argc != 6) {
        cerr << "Usage: " << argv[0] << " -s|-d -i input -o output\n";
        return 1;
    }

    string mode = argv[1], input = argv[3], output = argv[5];

    if (mode == "-s") 
        serialize(input, output);
    else if (mode == "-d") 
        deserialize(input, output);
    else 
        { cerr << "Unknown mode\n"; return 1; }
    return 0;
}