#include <iostream>
#include <cmath>
#include <iomanip>
#include <cstring>
#include <fstream>
#include <chrono>
#include <string>

/*
g++ v3.cpp -O3 -o v3

./v3 128 1 20

./v3 256 1 20

./v3 512 1 20

./v3 128 3.14 20

./v3 256 3.14 20

./v3 512 3.14 20
*/


using namespace std;

const double PI = 3.14159265358979323846;

struct Params {
    int Nx, Ny, Nz;
    double Lx, Ly, Lz;
    double hx, hy, hz;
    double hx2, hy2, hz2;
    double tau;
    int K, total_size;
};

inline int idx(int i, int j, int k, int Ny, int Nz) {
    return (i * Ny + j) * Nz + k;
}

void zero_x_boundaries(double* u, const Params& p) {
    for (int j = 0; j < p.Ny; ++j)
        for (int k = 0; k < p.Nz; ++k) {
            u[idx(0,    j, k, p.Ny, p.Nz)] = 0.0;
            u[idx(p.Nx, j, k, p.Ny, p.Nz)] = 0.0;
        }
}

double u_analytical(double x, double y, double z, double t, double Lx, double Ly, double Lz) {
    double alpha = PI * sqrt((3.0 / Lx) * (3.0 / Lx) + (2.0 / Ly) * (2.0 / Ly) + (2.0 / Lz) * (2.0 / Lz));
    return sin(3.0 * PI * x / Lx) * sin(2.0 * PI * y / Ly) * sin(2.0 * PI * z / Lz) * cos(alpha * t + 4.0 * PI);
}

double laplacian(const double* u, int i, int j, int k, const Params& p) {
    int j_pred = (j - 1 + p.Ny) % p.Ny, j_next = (j + 1) % p.Ny;
    int k_pred = (k - 1 + p.Nz) % p.Nz, k_next = (k + 1) % p.Nz;
    
    double d2x, d2y, d2z;

    d2x = (u[idx(i - 1, j, k, p.Ny, p.Nz)]  - 2.0 * u[idx(i, j, k, p.Ny, p.Nz)] + u[idx(i + 1, j, k, p.Ny, p.Nz)])  / p.hx2;
    d2y = (u[idx(i, j_pred, k, p.Ny, p.Nz)] - 2.0 * u[idx(i, j, k, p.Ny, p.Nz)] + u[idx(i, j_next, k, p.Ny, p.Nz)]) / p.hy2;
    d2z = (u[idx(i, j, k_pred, p.Ny, p.Nz)] - 2.0 * u[idx(i, j, k, p.Ny, p.Nz)] + u[idx(i, j, k_next, p.Ny, p.Nz)]) / p.hz2;

    return d2x + d2y + d2z;
}

void compute_u0(double* u0, const Params& p) {
    for (int i = 1; i < p.Nx; ++i)
        for (int j = 0; j < p.Ny; ++j)
            for (int k = 0; k < p.Nz; ++k)
                u0[idx(i, j, k, p.Ny, p.Nz)] = u_analytical(i * p.hx, j * p.hy, k * p.hz, 0.0, p.Lx, p.Ly, p.Lz);
}

void compute_u1(const double* u0, double* u1, const Params& p) {
    for (int i = 1; i < p.Nx; ++i)
        for (int j = 0; j < p.Ny; ++j)
            for (int k = 0; k < p.Nz; ++k) {
                int id = idx(i, j, k, p.Ny, p.Nz);
                double lap = laplacian(u0, i, j, k, p);
                u1[id] = u0[id] + 0.5 * p.tau * p.tau * lap;
            }
}

void make_step(const double* u0, const double* u1, double* u2, const Params& p) {
    for (int i = 1; i < p.Nx; ++i)
        for (int j = 0; j < p.Ny; ++j)
            for (int k = 0; k < p.Nz; ++k) {
                int id = idx(i, j, k, p.Ny, p.Nz);
                double lap = laplacian(u1, i, j, k, p);
                u2[id] = 2.0 * u1[id] - u0[id] + p.tau * p.tau * lap;
            }
}

double compute_error(const double* u, double t, const Params& p) {
    double err_max = 0.0;
    for (int i = 0; i <= p.Nx; ++i)
        for (int j = 0; j < p.Ny; ++j)/*j < p.Ny так как u(*, 0, *) == u(*, Ny, *)*/
            for (int k = 0; k < p.Nz; ++k) {
                double exact = u_analytical(i * p.hx, j * p.hy, k * p.hz, t, p.Lx, p.Ly, p.Lz);
                double e = fabs(u[idx(i, j, k, p.Ny, p.Nz)] - exact);
                if (e > err_max) 
                    err_max = e;
            }
    return err_max;
}

string make_filename(const string& version, int N, double L, int K, int num_th) {
    string L_str = (fabs(L - PI) < 1e-9) ? "Pi" : "1";
    return version + "_" + L_str + "_" + to_string(N) + "_" + to_string(K) + "_" + to_string(num_th) + ".txt";
}

int main(int argc, char** argv) {

    if (argc != 4) {
        std::cerr << "Использование: " << argv[0] << " N L K\n"
                  << "  N — число интервалов по каждому направлению\n"
                  << "  L — длина области. При вводе 3.14 L присваивается Pi \n"
                  << "  K — число шагов по времени\n";
        return 1;
    }

    int N = atoi(argv[1]);
    double L = strcmp(argv[2], "3.14") == 0 ? PI : atof(argv[2]);
    int K = atoi(argv[3]);

    if (N <= 0 || L <= 0 || K <= 0)  {
        cout << "Входные параметры должны быть положительны" << endl;
        return 2;
    }

    Params p;
    p.Nx = p.Ny = p.Nz = N;
    p.Lx = p.Ly = p.Lz = L;
    p.hx = p.Lx / p.Nx, p.hy = p.Ly / p.Ny, p.hz = p.Lz / p.Nz;
    p.hx2 = p.hx * p.hx, p.hy2 = p.hy * p.hy, p.hz2 = p.hz * p.hz;
    p.tau = 0.5 / sqrt(1.0 / p.hx2 + 1.0 / p.hy2 + 1.0 / p.hz2);
    p.K = K;
    p.total_size = (p.Nx + 1) * p.Ny * p.Nz; /*за счет периодичности мы не храним последние значения для y z*/

    double* u0 = new double[p.total_size];
    double* u1 = new double[p.total_size];
    double* u2 = new double[p.total_size];

    string fname = make_filename("v3", p.Nx, p.Lx, p.K, 0);
    ofstream fout(fname);
    fout << left << setw(8) << "step" 
        << right << setw(20) << "t" 
        << setw(20) << "error" << endl;
    fout << string(48, '-') << "\n";

    auto print_row = [&](int step, double t, double err) {
        fout << left << setw(8) << step
             << right << setw(20) << fixed << setprecision(8) << t
             << setw(20) << scientific << setprecision(8) << err << "\n";
    };

    double t = 0;
    double last_error = 0;
    auto t_start = chrono::steady_clock::now();

    zero_x_boundaries(u0, p);
    zero_x_boundaries(u1, p);
    zero_x_boundaries(u2, p);

    compute_u0(u0, p);
    last_error = compute_error(u0, t, p);
    print_row(0, t, last_error);

    t = p.tau;
    compute_u1(u0, u1, p);
    last_error = compute_error(u1, t, p);
    print_row(1, t, last_error);

    for (int n = 1; n < p.K; ++n) {
        make_step(u0, u1, u2, p);
        swap(u0, u1);
        swap(u1, u2);
        t += p.tau;
        last_error = compute_error(u1, t, p);
        print_row(n + 1, t, last_error);
    }

    auto t_end = chrono::steady_clock::now();
    double elapsed = chrono::duration<double>(t_end - t_start).count();

    fout << endl 
        << "Tau: " << scientific << setprecision(6) << p.tau << endl
        << "LastError: " << scientific << setprecision(6) << last_error << endl
        << "Time: " << fixed << setprecision(8) << elapsed << endl;

    delete[] u0; 
    delete[] u1; 
    delete[] u2;

    return 0;
}
