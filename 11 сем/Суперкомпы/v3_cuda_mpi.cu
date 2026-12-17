#include <mpi.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <iomanip>
#include <fstream>
#include <cstring>
#include <string>
#include <sstream>
#include <algorithm>
#include <cstdlib>
#include <cstddef>

using namespace std;

const double PI = 3.14159265358979323846;

#define CUDA_CHECK(call) do {                                                 \
    cudaError_t err = (call);                                                 \
    if (err != cudaSuccess) {                                                 \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "  \
                  << cudaGetErrorString(err) << std::endl;                    \
        MPI_Abort(MPI_COMM_WORLD, 1);                                         \
    }                                                                         \
} while (0)

struct Params {
    int    N;
    double Lx, Ly, Lz;
    double hx, hy, hz;
    double hx2, hy2, hz2;
    double tau;
    int    K;
    int    Px, Py, Pz;
    int    rx, ry, rz;
    int    Nx, Ny, Nz;
    int    x0, y0, z0;
    int    lx, ly, lz;
    size_t total_size;
    int    nbr_left, nbr_right;
    int    nbr_down, nbr_up;
    int    nbr_front, nbr_back;
};

struct Timers {
    double compute_u0, compute_u1, zero, error_phase, total;
    double post, wait, compute_int, compute_bnd;
    double pack, memcpy_d2h, mpi_post, mpi_wait, memcpy_h2d, unpack;
    Timers() : compute_u0(0), compute_u1(0), zero(0), error_phase(0), total(0),
               post(0), wait(0), compute_int(0), compute_bnd(0),
               pack(0), memcpy_d2h(0), mpi_post(0), mpi_wait(0),
               memcpy_h2d(0), unpack(0) {}
};

int split_size(int total, int nproc, int r) {
    int base = total / nproc, rem = total % nproc;
    return base + (r < rem ? 1 : 0);
}
int split_offset(int total, int nproc, int r) {
    int base = total / nproc, rem = total % nproc;
    int lo = (r < rem) ? r : rem;
    return r * base + lo;
}

__host__ __device__ inline size_t lidx(int i, int j, int k, int ly, int lz) {
    return ((size_t)i * ly + j) * lz + k;
}
__host__ __device__ inline double gx(int i, int x0, double hx) { return (x0 + i - 1) * hx; }
__host__ __device__ inline double gy(int j, int y0, double hy) { return (y0 + j - 1) * hy; }
__host__ __device__ inline double gz(int k, int z0, double hz) { return (z0 + k - 1) * hz; }

__host__ __device__ double u_analytical(double x, double y, double z, double t,
                                         double Lx, double Ly, double Lz) {
    double alpha = PI * sqrt((3.0/Lx)*(3.0/Lx) + (2.0/Ly)*(2.0/Ly) + (2.0/Lz)*(2.0/Lz));
    return sin(3.0*PI*x/Lx) * sin(2.0*PI*y/Ly) * sin(2.0*PI*z/Lz)
         * cos(alpha*t + 4.0*PI);
}

__host__ __device__ double laplacian(const double* __restrict__ u,
                                     int i, int j, int k, const Params& p) {
    double uc = u[lidx(i,   j,   k,   p.ly, p.lz)];
    double xm = u[lidx(i-1, j,   k,   p.ly, p.lz)];
    double xp = u[lidx(i+1, j,   k,   p.ly, p.lz)];
    double ym = u[lidx(i,   j-1, k,   p.ly, p.lz)];
    double yp = u[lidx(i,   j+1, k,   p.ly, p.lz)];
    double zm = u[lidx(i,   j,   k-1, p.ly, p.lz)];
    double zp = u[lidx(i,   j,   k+1, p.ly, p.lz)];
    return (xm - 2.0*uc + xp) / p.hx2
         + (ym - 2.0*uc + yp) / p.hy2
         + (zm - 2.0*uc + zp) / p.hz2;
}

__device__ double atomicMaxDouble(double* addr, double val) {
    unsigned long long* a = (unsigned long long*)addr;
    unsigned long long old = *a, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) >= val) break;
        old = atomicCAS(a, assumed, __double_as_longlong(val));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__device__ double warp_reduce_max(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        double o = __shfl_down(v, off);
        if (o > v) v = o;
    }
    return v;
}

__global__ void k_compute_u0(double* __restrict__ u0, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= p.Nx && j <= p.Ny && k <= p.Nz) {
        u0[lidx(i, j, k, p.ly, p.lz)] = u_analytical(
            gx(i, p.x0, p.hx), gy(j, p.y0, p.hy), gz(k, p.z0, p.hz),
            0.0, p.Lx, p.Ly, p.Lz);
    }
}

__global__ void k_compute_u1(const double* __restrict__ u0,
                              double* __restrict__ u1, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i <= p.Nx && j <= p.Ny && k <= p.Nz) {
        size_t id = lidx(i, j, k, p.ly, p.lz);
        u1[id] = u0[id] + 0.5 * p.tau * p.tau * laplacian(u0, i, j, k, p);
    }
}

__global__ void k_make_step_interior(const double* __restrict__ u0,
                                      const double* __restrict__ u1,
                                      double* __restrict__ u2, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 2;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 2;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 2;
    if (i <= p.Nx-1 && j <= p.Ny-1 && k <= p.Nz-1) {
        size_t id = lidx(i, j, k, p.ly, p.lz);
        u2[id] = 2.0*u1[id] - u0[id] + p.tau*p.tau*laplacian(u1, i, j, k, p);
    }
}

__global__ void k_make_step_boundary(const double* __restrict__ u0,
                                      const double* __restrict__ u1,
                                      double* __restrict__ u2, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int i = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (i > p.Nx || j > p.Ny || k > p.Nz) return;
    if (i >= 2 && i <= p.Nx-1 && j >= 2 && j <= p.Ny-1 && k >= 2 && k <= p.Nz-1) return;
    size_t id = lidx(i, j, k, p.ly, p.lz);
    u2[id] = 2.0*u1[id] - u0[id] + p.tau*p.tau*laplacian(u1, i, j, k, p);
}

__global__ void k_zero_x_boundaries(double* u, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (j <= p.Ny && k <= p.Nz) {
        if (p.x0 == 0)
            u[lidx(1, j, k, p.ly, p.lz)] = 0.0;
        if (p.x0 + p.Nx - 1 == p.N)
            u[lidx(p.Nx, j, k, p.ly, p.lz)] = 0.0;
    }
}

__global__ void k_zero_x_halo(double* u, int idx, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j <= p.Ny + 1 && k <= p.Nz + 1)
        u[lidx(idx, j, k, p.ly, p.lz)] = 0.0;
}

__global__ void k_pack_x(const double* u, double* buf, int idx, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (j <= p.Ny && k <= p.Nz)
        buf[(j-1)*p.Nz + (k-1)] = u[lidx(idx, j, k, p.ly, p.lz)];
}
__global__ void k_unpack_x(double* u, const double* buf, int idx, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (j <= p.Ny && k <= p.Nz)
        u[lidx(idx, j, k, p.ly, p.lz)] = buf[(j-1)*p.Nz + (k-1)];
}

__global__ void k_pack_y(const double* u, double* buf, int idx, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && k <= p.Nz)
        buf[(i-1)*p.Nz + (k-1)] = u[lidx(i, idx, k, p.ly, p.lz)];
}
__global__ void k_unpack_y(double* u, const double* buf, int idx, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && k <= p.Nz)
        u[lidx(i, idx, k, p.ly, p.lz)] = buf[(i-1)*p.Nz + (k-1)];
}

__global__ void k_pack_z(const double* u, double* buf, int idx, Params p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && j <= p.Ny)
        buf[(i-1)*p.Ny + (j-1)] = u[lidx(i, j, idx, p.ly, p.lz)];
}
__global__ void k_unpack_z(double* u, const double* buf, int idx, Params p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && j <= p.Ny)
        u[lidx(i, j, idx, p.ly, p.lz)] = buf[(i-1)*p.Ny + (j-1)];
}

__global__ void k_periodic_y(double* u, Params p) {
    int k = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && k <= p.Nz) {
        u[lidx(i, p.Ny+1, k, p.ly, p.lz)] = u[lidx(i, 1,    k, p.ly, p.lz)];
        u[lidx(i, 0,      k, p.ly, p.lz)] = u[lidx(i, p.Ny, k, p.ly, p.lz)];
    }
}
__global__ void k_periodic_z(double* u, Params p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i <= p.Nx && j <= p.Ny) {
        u[lidx(i, j, p.Nz+1, p.ly, p.lz)] = u[lidx(i, j, 1,    p.ly, p.lz)];
        u[lidx(i, j, 0,      p.ly, p.lz)] = u[lidx(i, j, p.Nz, p.ly, p.lz)];
    }
}

__global__ void k_error(const double* __restrict__ u, double t, Params p,
                         double* __restrict__ d_max) {
    size_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t inter  = (size_t)p.Nx * p.Ny * p.Nz;

    double local = 0.0;
    for (size_t t_idx = tid; t_idx < inter; t_idx += stride) {
        int k = (int)(t_idx % p.Nz) + 1;
        int j = (int)((t_idx / p.Nz) % p.Ny) + 1;
        int i = (int)(t_idx / ((size_t)p.Nz * p.Ny)) + 1;
        double exact = u_analytical(gx(i,p.x0,p.hx), gy(j,p.y0,p.hy),
                                    gz(k,p.z0,p.hz), t, p.Lx, p.Ly, p.Lz);
        double e = fabs(u[lidx(i,j,k,p.ly,p.lz)] - exact);
        if (e > local) local = e;
    }
    local = warp_reduce_max(local);
    if ((threadIdx.x & 31) == 0)
        atomicMaxDouble(d_max, local);
}

static void post_halo_async(double* d_u, const Params& p, MPI_Comm cart,
                            double* d_sbuf, double* d_rbuf,
                            double* h_sbuf, double* h_rbuf,
                            int mp, MPI_Request* reqs, int& nreq, Timers& tm) {
    nreq = 0;
    int nx = p.Ny*p.Nz, ny = p.Nx*p.Nz, nz = p.Nx*p.Ny;
    dim3 block(32, 8);
    dim3 gxx((p.Nz+31)/32, (p.Ny+7)/8);
    dim3 gyy((p.Nz+31)/32, (p.Nx+7)/8);
    dim3 gzz((p.Ny+31)/32, (p.Nx+7)/8);
    double t;

    if (p.Px > 1) {
        t = MPI_Wtime();
        if (p.nbr_left  != MPI_PROC_NULL) k_pack_x<<<gxx, block>>>(d_u, d_sbuf + 0*mp, 1,    p);
        if (p.nbr_right != MPI_PROC_NULL) k_pack_x<<<gxx, block>>>(d_u, d_sbuf + 1*mp, p.Nx, p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        tm.pack += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_left  != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 0*mp, d_sbuf + 0*mp, nx*sizeof(double), cudaMemcpyDeviceToHost));
        if (p.nbr_right != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 1*mp, d_sbuf + 1*mp, nx*sizeof(double), cudaMemcpyDeviceToHost));
        tm.memcpy_d2h += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_left != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 0*mp, nx, MPI_DOUBLE, p.nbr_left,  0, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 1*mp, nx, MPI_DOUBLE, p.nbr_left,  0, cart, &reqs[nreq++]);
        }
        if (p.nbr_right != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 1*mp, nx, MPI_DOUBLE, p.nbr_right, 0, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 0*mp, nx, MPI_DOUBLE, p.nbr_right, 0, cart, &reqs[nreq++]);
        }
        tm.mpi_post += MPI_Wtime() - t;
    }

    if (p.Py == 1) {
        t = MPI_Wtime();
        k_periodic_y<<<gyy, block>>>(d_u, p);
        CUDA_CHECK(cudaGetLastError());
        tm.zero += MPI_Wtime() - t;
    } else {
        t = MPI_Wtime();
        if (p.nbr_down != MPI_PROC_NULL) k_pack_y<<<gyy, block>>>(d_u, d_sbuf + 2*mp, 1,    p);
        if (p.nbr_up   != MPI_PROC_NULL) k_pack_y<<<gyy, block>>>(d_u, d_sbuf + 3*mp, p.Ny, p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        tm.pack += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_down != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 2*mp, d_sbuf + 2*mp, ny*sizeof(double), cudaMemcpyDeviceToHost));
        if (p.nbr_up   != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 3*mp, d_sbuf + 3*mp, ny*sizeof(double), cudaMemcpyDeviceToHost));
        tm.memcpy_d2h += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_down != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 2*mp, ny, MPI_DOUBLE, p.nbr_down, 1, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 3*mp, ny, MPI_DOUBLE, p.nbr_down, 1, cart, &reqs[nreq++]);
        }
        if (p.nbr_up != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 3*mp, ny, MPI_DOUBLE, p.nbr_up,   1, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 2*mp, ny, MPI_DOUBLE, p.nbr_up,   1, cart, &reqs[nreq++]);
        }
        tm.mpi_post += MPI_Wtime() - t;
    }

    if (p.Pz == 1) {
        t = MPI_Wtime();
        k_periodic_z<<<gzz, block>>>(d_u, p);
        CUDA_CHECK(cudaGetLastError());
        tm.zero += MPI_Wtime() - t;
    } else {
        t = MPI_Wtime();
        if (p.nbr_front != MPI_PROC_NULL) k_pack_z<<<gzz, block>>>(d_u, d_sbuf + 4*mp, 1,    p);
        if (p.nbr_back  != MPI_PROC_NULL) k_pack_z<<<gzz, block>>>(d_u, d_sbuf + 5*mp, p.Nz, p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        tm.pack += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_front != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 4*mp, d_sbuf + 4*mp, nz*sizeof(double), cudaMemcpyDeviceToHost));
        if (p.nbr_back  != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_sbuf + 5*mp, d_sbuf + 5*mp, nz*sizeof(double), cudaMemcpyDeviceToHost));
        tm.memcpy_d2h += MPI_Wtime() - t;

        t = MPI_Wtime();
        if (p.nbr_front != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 4*mp, nz, MPI_DOUBLE, p.nbr_front, 2, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 5*mp, nz, MPI_DOUBLE, p.nbr_front, 2, cart, &reqs[nreq++]);
        }
        if (p.nbr_back != MPI_PROC_NULL) {
            MPI_Isend(h_sbuf + 5*mp, nz, MPI_DOUBLE, p.nbr_back,  2, cart, &reqs[nreq++]);
            MPI_Irecv(h_rbuf + 4*mp, nz, MPI_DOUBLE, p.nbr_back,  2, cart, &reqs[nreq++]);
        }
        tm.mpi_post += MPI_Wtime() - t;
    }
}

static void wait_unpack_halo(double* d_u, const Params& p, MPI_Comm cart,
                             double* d_rbuf, double* h_rbuf,
                             int mp, MPI_Request* reqs, int nreq, Timers& tm) {
    int nx = p.Ny*p.Nz, ny = p.Nx*p.Nz, nz = p.Nx*p.Ny;
    dim3 block(32, 8);
    dim3 gxx((p.Nz+31)/32, (p.Ny+7)/8);
    dim3 gyy((p.Nz+31)/32, (p.Nx+7)/8);
    dim3 gzz((p.Ny+31)/32, (p.Nx+7)/8);
    double t;

    t = MPI_Wtime();
    if (nreq > 0) MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
    tm.mpi_wait += MPI_Wtime() - t;

    t = MPI_Wtime();
    if (p.Px > 1) {
        if (p.nbr_right != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 0*mp, h_rbuf + 0*mp, nx*sizeof(double), cudaMemcpyHostToDevice));
        if (p.nbr_left  != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 1*mp, h_rbuf + 1*mp, nx*sizeof(double), cudaMemcpyHostToDevice));
    }
    if (p.Py > 1) {
        if (p.nbr_up   != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 2*mp, h_rbuf + 2*mp, ny*sizeof(double), cudaMemcpyHostToDevice));
        if (p.nbr_down != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 3*mp, h_rbuf + 3*mp, ny*sizeof(double), cudaMemcpyHostToDevice));
    }
    if (p.Pz > 1) {
        if (p.nbr_back  != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 4*mp, h_rbuf + 4*mp, nz*sizeof(double), cudaMemcpyHostToDevice));
        if (p.nbr_front != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_rbuf + 5*mp, h_rbuf + 5*mp, nz*sizeof(double), cudaMemcpyHostToDevice));
    }
    tm.memcpy_h2d += MPI_Wtime() - t;

    t = MPI_Wtime();
    if (p.Px > 1) {
        if (p.nbr_right != MPI_PROC_NULL) k_unpack_x<<<gxx, block>>>(d_u, d_rbuf + 0*mp, p.Nx+1, p);
        if (p.nbr_left  != MPI_PROC_NULL) k_unpack_x<<<gxx, block>>>(d_u, d_rbuf + 1*mp, 0,      p);
    }
    if (p.Py > 1) {
        if (p.nbr_up   != MPI_PROC_NULL) k_unpack_y<<<gyy, block>>>(d_u, d_rbuf + 2*mp, p.Ny+1, p);
        if (p.nbr_down != MPI_PROC_NULL) k_unpack_y<<<gyy, block>>>(d_u, d_rbuf + 3*mp, 0,      p);
    }
    if (p.Pz > 1) {
        if (p.nbr_back  != MPI_PROC_NULL) k_unpack_z<<<gzz, block>>>(d_u, d_rbuf + 4*mp, p.Nz+1, p);
        if (p.nbr_front != MPI_PROC_NULL) k_unpack_z<<<gzz, block>>>(d_u, d_rbuf + 5*mp, 0,      p);
    }
    if (p.nbr_left == MPI_PROC_NULL) {
        dim3 gzp((p.Nz+2+31)/32, (p.Ny+2+7)/8);
        k_zero_x_halo<<<gzp, block>>>(d_u, 0, p);
    }
    if (p.nbr_right == MPI_PROC_NULL) {
        dim3 gzp((p.Nz+2+31)/32, (p.Ny+2+7)/8);
        k_zero_x_halo<<<gzp, block>>>(d_u, p.Nx+1, p);
    }
    CUDA_CHECK(cudaGetLastError());
    tm.unpack += MPI_Wtime() - t;
}

static double compute_error_gpu(const double* d_u, double t, const Params& p) {
    double local = 0.0;
    size_t inter = (size_t)p.Nx * p.Ny * p.Nz;
    if (inter > 0) {
        const int threads = 256;
        int blocks = (int)min((inter + threads - 1) / threads, (size_t)1024);
        if (blocks < 1) blocks = 1;

        double* d_max = 0;
        CUDA_CHECK(cudaMalloc((void**)&d_max, sizeof(double)));
        CUDA_CHECK(cudaMemset(d_max, 0, sizeof(double)));

        k_error<<<blocks, threads>>>(d_u, t, p, d_max);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(&local, d_max, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_max));
    }
    double global = 0.0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global;
}

static string int_to_str(int v) {
    ostringstream oss;
    oss << v;
    return oss.str();
}

static string make_filename(const string& version, int N, double L, int K, int nproc) {
    string L_str = (fabs(L - PI) < 1e-9) ? "Pi" : "1";
    return version + "_" + L_str + "_" + int_to_str(N) + "_" + int_to_str(K)
         + "_" + int_to_str(nproc) + ".txt";
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int dev_count = 0;
    cudaGetDeviceCount(&dev_count);
    if (dev_count == 0) {
        if (rank == 0) cerr << "No CUDA devices found" << endl;
        MPI_Finalize();
        return 3;
    }
    cudaSetDevice(rank % dev_count);

    if (argc != 4) {
        if (rank == 0)
            cerr << "Usage: " << argv[0] << " N L K\n"
                 << "  N - intervals per direction\n"
                 << "  L - domain length (3.14 -> Pi)\n"
                 << "  K - number of time steps\n";
        MPI_Finalize();
        return 1;
    }

    int N = atoi(argv[1]);
    double L = strcmp(argv[2], "3.14") == 0 ? PI : atof(argv[2]);
    int K = atoi(argv[3]);
    if (N <= 0 || L <= 0 || K <= 0) {
        if (rank == 0) cout << "Input parameters must be positive" << endl;
        MPI_Finalize();
        return 2;
    }

    Timers tm;
    double t_total_start = MPI_Wtime();

    Params p;
    p.N = N;
    p.Lx = p.Ly = p.Lz = L;
    p.hx = p.Lx / N; p.hy = p.Ly / N; p.hz = p.Lz / N;
    p.hx2 = p.hx*p.hx; p.hy2 = p.hy*p.hy; p.hz2 = p.hz*p.hz;
    p.tau = 0.5 / sqrt(1.0/p.hx2 + 1.0/p.hy2 + 1.0/p.hz2);
    p.K = K;

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    int periods[3] = {0, 1, 1};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);

    int coords[3];
    MPI_Cart_coords(cart, rank, 3, coords);
    p.Px = dims[0]; p.Py = dims[1]; p.Pz = dims[2];
    p.rx = coords[0]; p.ry = coords[1]; p.rz = coords[2];

    int Gx = N + 1, Gy = N, Gz = N;
    p.Nx = split_size(Gx, p.Px, p.rx);
    p.Ny = split_size(Gy, p.Py, p.ry);
    p.Nz = split_size(Gz, p.Pz, p.rz);
    p.x0 = split_offset(Gx, p.Px, p.rx);
    p.y0 = split_offset(Gy, p.Py, p.ry);
    p.z0 = split_offset(Gz, p.Pz, p.rz);

    MPI_Cart_shift(cart, 0, 1, &p.nbr_left,  &p.nbr_right);
    MPI_Cart_shift(cart, 1, 1, &p.nbr_down,  &p.nbr_up);
    MPI_Cart_shift(cart, 2, 1, &p.nbr_front, &p.nbr_back);

    p.lx = p.Nx + 2;
    p.ly = p.Ny + 2;
    p.lz = p.Nz + 2;
    p.total_size = (size_t)p.lx * p.ly * p.lz;

    size_t bytes = p.total_size * sizeof(double);
    double *d_u0 = 0, *d_u1 = 0, *d_u2 = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_u0, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_u1, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_u2, bytes));

    int max_plane = p.Ny*p.Nz;
    if (p.Nx*p.Nz > max_plane) max_plane = p.Nx*p.Nz;
    if (p.Nx*p.Ny > max_plane) max_plane = p.Nx*p.Ny;
    if (max_plane < 1) max_plane = 1;
    int mp = max_plane;

    double *d_sbuf = 0, *d_rbuf = 0, *h_sbuf = 0, *h_rbuf = 0;
    CUDA_CHECK(cudaMalloc((void**)&d_sbuf, 6 * mp * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_rbuf, 6 * mp * sizeof(double)));
    CUDA_CHECK(cudaHostAlloc((void**)&h_sbuf, 6 * mp * sizeof(double), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc((void**)&h_rbuf, 6 * mp * sizeof(double), cudaHostAllocDefault));

    dim3 block3d(8, 8, 8);
    dim3 grid3d((p.Nz+7)/8, (p.Ny+7)/8, (p.Nx+7)/8);
    int gxi = max(1, (p.Nx-2+7)/8);
    int gyi = max(1, (p.Ny-2+7)/8);
    int gzi = max(1, (p.Nz-2+7)/8);
    dim3 grid3d_int(gzi, gyi, gxi);
    dim3 block2d(32, 8);
    dim3 grid_x((p.Nz+31)/32, (p.Ny+7)/8);

    cudaEvent_t ev_int_0, ev_int_1, ev_bnd_0, ev_bnd_1;
    cudaEventCreate(&ev_int_0); cudaEventCreate(&ev_int_1);
    cudaEventCreate(&ev_bnd_0); cudaEventCreate(&ev_bnd_1);

    MPI_Request reqs[12];
    int nreq = 0;

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    double t_start_compute = MPI_Wtime();

    double t;

    t = MPI_Wtime();
    k_compute_u0<<<grid3d, block3d>>>(d_u0, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.compute_u0 = MPI_Wtime() - t;

    t = MPI_Wtime();
    post_halo_async(d_u0, p, cart, d_sbuf, d_rbuf, h_sbuf, h_rbuf, mp, reqs, nreq, tm);
    wait_unpack_halo(d_u0, p, cart, d_rbuf, h_rbuf, mp, reqs, nreq, tm);
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.post += MPI_Wtime() - t;

    t = MPI_Wtime();
    k_compute_u1<<<grid3d, block3d>>>(d_u0, d_u1, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.compute_u1 = MPI_Wtime() - t;

    t = MPI_Wtime();
    k_zero_x_boundaries<<<grid_x, block2d>>>(d_u1, p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    tm.zero += MPI_Wtime() - t;

    for (int n = 1; n < p.K; ++n) {
        t = MPI_Wtime();
        post_halo_async(d_u1, p, cart, d_sbuf, d_rbuf, h_sbuf, h_rbuf, mp, reqs, nreq, tm);
        tm.post += MPI_Wtime() - t;

        cudaEventRecord(ev_int_0);
        k_make_step_interior<<<grid3d_int, block3d>>>(d_u0, d_u1, d_u2, p);
        cudaEventRecord(ev_int_1);

        t = MPI_Wtime();
        wait_unpack_halo(d_u1, p, cart, d_rbuf, h_rbuf, mp, reqs, nreq, tm);
        tm.wait += MPI_Wtime() - t;

        cudaEventRecord(ev_bnd_0);
        k_make_step_boundary<<<grid3d, block3d>>>(d_u0, d_u1, d_u2, p);
        cudaEventRecord(ev_bnd_1);

        double* tmp = d_u0; d_u0 = d_u1; d_u1 = d_u2; d_u2 = tmp;

        t = MPI_Wtime();
        k_zero_x_boundaries<<<grid_x, block2d>>>(d_u1, p);
        CUDA_CHECK(cudaGetLastError());
        cudaEventSynchronize(ev_bnd_1);
        tm.zero += MPI_Wtime() - t;

        float ms;
        cudaEventElapsedTime(&ms, ev_int_0, ev_int_1); tm.compute_int += ms / 1000.0;
        cudaEventElapsedTime(&ms, ev_bnd_0, ev_bnd_1); tm.compute_bnd += ms / 1000.0;
    }

    t = MPI_Wtime();
    double last_error = compute_error_gpu(d_u1, p.tau * p.K, p);
    tm.error_phase = MPI_Wtime() - t;

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(MPI_COMM_WORLD);
    tm.total = MPI_Wtime() - t_total_start;

    if (rank == 0) {
        string fname = make_filename("v3_mpi_cuda", N, L, K, size);
        ofstream fout(fname.c_str());
        fout << "Tau: " << scientific << setprecision(6) << p.tau << "\n"
             << "LastError: " << scientific << setprecision(6) << last_error << "\n"
             << "N: " << N << " L: " << L << " K: " << K << " procs: " << size << "\n"
             << "\n[PHASES]\n"
             << "T_total: "     << fixed << setprecision(6) << tm.total        << "\n"
             << "T_compute_u0: "<< tm.compute_u0 << "\n"
             << "T_compute_u1: "<< tm.compute_u1 << "\n"
             << "T_compute_int: "<< tm.compute_int << "\n"
             << "T_compute_bnd: "<< tm.compute_bnd << "\n"
             << "T_zero: "      << tm.zero << "\n"
             << "T_error: "     << tm.error_phase << "\n"
             << "\n[COMM]\n"
             << "T_post_wall: "  << tm.post        << "\n"
             << "T_wait_wall: "  << tm.wait        << "\n"
             << "T_pack: "       << tm.pack        << "\n"
             << "T_memcpy_d2h: " << tm.memcpy_d2h  << "\n"
             << "T_mpi_post: "   << tm.mpi_post    << "\n"
             << "T_mpi_wait: "   << tm.mpi_wait    << "\n"
             << "T_memcpy_h2d: " << tm.memcpy_h2d  << "\n"
             << "T_unpack: "     << tm.unpack      << "\n";
        fout.close();
    }

    cudaEventDestroy(ev_int_0); cudaEventDestroy(ev_int_1);
    cudaEventDestroy(ev_bnd_0); cudaEventDestroy(ev_bnd_1);
    CUDA_CHECK(cudaFreeHost(h_sbuf));
    CUDA_CHECK(cudaFreeHost(h_rbuf));
    CUDA_CHECK(cudaFree(d_sbuf));
    CUDA_CHECK(cudaFree(d_rbuf));
    CUDA_CHECK(cudaFree(d_u0));
    CUDA_CHECK(cudaFree(d_u1));
    CUDA_CHECK(cudaFree(d_u2));

    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}