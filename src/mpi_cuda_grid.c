/**
 * MPI + CUDA 多GPU拓扑优化实现
 */

#include "../include/mpi_cuda_grid.h"
#include "../include/cuda_kernels.h"
#include "../include/stencil_grid_utility.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// LAPACK函数声明
extern void dpotrf_(char *uplo, int *n, double *a, int *lda, int *info);
extern void dpotrs_(char *uplo, int *n, int *nrhs, double *a, int *lda, 
                    double *b, int *ldb, int *info);

// ============================================================================
// 初始化和清理
// ============================================================================

void mpi_cuda_init(MPICudaGrid *grid, int argc, char **argv,
                   uint32_t nelx, uint32_t nely, uint32_t nelz, int num_levels) {
    
    // 初始化MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &grid->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &grid->nprocs);
    
    // 设置邻居
    grid->left_rank = (grid->rank > 0) ? grid->rank - 1 : -1;
    grid->right_rank = (grid->rank < grid->nprocs - 1) ? grid->rank + 1 : -1;
    
    // 选择GPU（每个进程使用一个GPU）
    int num_devices;
    CUDA_CHECK(cudaGetDeviceCount(&num_devices));
    int device_id = grid->rank % num_devices;
    CUDA_CHECK(cudaSetDevice(device_id));
    
    if (grid->rank == 0) {
        printf("MPI+CUDA Topology Optimization\n");
        printf("  Processes: %d\n", grid->nprocs);
        printf("  GPUs per node: %d\n", num_devices);
        printf("  Global grid: %u x %u x %u\n", nelx, nely, nelz);
    }
    
    // 创建CUDA流
    CUDA_CHECK(cudaStreamCreate(&grid->stream));
    CUDA_CHECK(cudaStreamCreate(&grid->halo_stream));
    
    // 创建cuBLAS句柄
    CUBLAS_CHECK(cublasCreate(&grid->cublas));
    CUBLAS_CHECK(cublasSetStream(grid->cublas, grid->stream));
    
    // 计算本地网格尺寸（沿x方向分割）
    uint32_t base_nelx = nelx / grid->nprocs;
    uint32_t remainder = nelx % grid->nprocs;
    
    grid->local_nelx = base_nelx + (grid->rank < remainder ? 1 : 0);
    grid->nely = nely;
    grid->nelz = nelz;
    
    // 计算全局偏移
    grid->global_x_offset = 0;
    for (int i = 0; i < grid->rank; i++) {
        grid->global_x_offset += base_nelx + (i < remainder ? 1 : 0);
    }
    
    // 计算带padding的尺寸
    grid->wrapx = grid->local_nelx + 3;  // 包含halo
    grid->wrapy = nely + ((STENCIL_SIZE_Y - ((nely + 1) % STENCIL_SIZE_Y)) % STENCIL_SIZE_Y) + 3;
    grid->wrapz = nelz + ((STENCIL_SIZE_Z - ((nelz + 1) % STENCIL_SIZE_Z)) % STENCIL_SIZE_Z) + 3;
    
    // 计算自由度数
    grid->local_ndof = 3 * grid->wrapx * grid->wrapy * grid->wrapz;
    grid->local_nelem = (grid->wrapx - 1) * (grid->wrapy - 1) * (grid->wrapz - 1);
    
    // Halo大小（每层3个自由度 * wrapy * wrapz）
    grid->halo_size = 3 * grid->wrapy * grid->wrapz;
    
    // 多重网格层级
    grid->num_levels = num_levels;
    grid->mg_levels = (MGLevel*)calloc(num_levels, sizeof(MGLevel));
    
    // 初始化每个层级
    for (int l = 0; l < num_levels; l++) {
        allocate_mg_level(grid, l);
    }
    
    // 分配设备内存
    allocate_device_memory(grid);
    
    // 打印信息
    if (grid->rank == 0) {
        printf("  Local grid (rank 0): %u x %u x %u\n", 
               grid->local_nelx, grid->nely, grid->nelz);
        printf("  Wrapped size: %u x %u x %u\n",
               grid->wrapx, grid->wrapy, grid->wrapz);
        printf("  Local DOFs: %lu\n", (unsigned long)grid->local_ndof);
        printf("  MG levels: %d\n", num_levels);
    }
    
    MPI_Barrier(MPI_COMM_WORLD);
}

void mpi_cuda_finalize(MPICudaGrid *grid) {
    // 释放设备内存
    free_device_memory(grid);
    
    // 释放多重网格层级
    for (int l = 0; l < grid->num_levels; l++) {
        free_mg_level(grid, l);
    }
    free(grid->mg_levels);
    
    // 销毁CUDA资源
    CUBLAS_CHECK(cublasDestroy(grid->cublas));
    CUDA_CHECK(cudaStreamDestroy(grid->stream));
    CUDA_CHECK(cudaStreamDestroy(grid->halo_stream));
    
    // 结束MPI
    MPI_Finalize();
}

// ============================================================================
// 内存分配
// ============================================================================

void allocate_device_memory(MPICudaGrid *grid) {
    uint64_t ndof = grid->local_ndof;
    uint64_t nelem = grid->local_nelem;
    uint64_t halo = grid->halo_size;
    
    // 密度场
    CUDA_CHECK(cudaMalloc(&grid->d_x, nelem * sizeof(DTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_xnew, nelem * sizeof(DTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_dc, nelem * sizeof(DTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_dv, nelem * sizeof(DTYPE)));
    
    // 状态向量
    CUDA_CHECK(cudaMalloc(&grid->d_u, ndof * sizeof(STYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_f, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_r, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_z, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_p, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_q, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_d, ndof * sizeof(CTYPE)));
    
    // 对角线逆
    CUDA_CHECK(cudaMalloc(&grid->d_invD, ndof * sizeof(MTYPE)));
    
    // 单元刚度矩阵（24x24）
    CUDA_CHECK(cudaMalloc(&grid->d_ke, 24 * 24 * sizeof(MTYPE)));
    
    // Halo缓冲区（设备端）
    CUDA_CHECK(cudaMalloc(&grid->d_halo_send_left, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_halo_send_right, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_halo_recv_left, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&grid->d_halo_recv_right, 2 * halo * sizeof(CTYPE)));
    
    // Halo缓冲区（主机端，pinned memory）
    CUDA_CHECK(cudaMallocHost(&grid->h_halo_send_left, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&grid->h_halo_send_right, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&grid->h_halo_recv_left, 2 * halo * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&grid->h_halo_recv_right, 2 * halo * sizeof(CTYPE)));
    
    // 初始化为零
    CUDA_CHECK(cudaMemset(grid->d_u, 0, ndof * sizeof(STYPE)));
    CUDA_CHECK(cudaMemset(grid->d_r, 0, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMemset(grid->d_z, 0, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMemset(grid->d_p, 0, ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMemset(grid->d_q, 0, ndof * sizeof(CTYPE)));
}

void free_device_memory(MPICudaGrid *grid) {
    CUDA_CHECK(cudaFree(grid->d_x));
    CUDA_CHECK(cudaFree(grid->d_xnew));
    CUDA_CHECK(cudaFree(grid->d_dc));
    CUDA_CHECK(cudaFree(grid->d_dv));
    
    CUDA_CHECK(cudaFree(grid->d_u));
    CUDA_CHECK(cudaFree(grid->d_f));
    CUDA_CHECK(cudaFree(grid->d_r));
    CUDA_CHECK(cudaFree(grid->d_z));
    CUDA_CHECK(cudaFree(grid->d_p));
    CUDA_CHECK(cudaFree(grid->d_q));
    CUDA_CHECK(cudaFree(grid->d_d));
    
    CUDA_CHECK(cudaFree(grid->d_invD));
    CUDA_CHECK(cudaFree(grid->d_ke));
    
    CUDA_CHECK(cudaFree(grid->d_halo_send_left));
    CUDA_CHECK(cudaFree(grid->d_halo_send_right));
    CUDA_CHECK(cudaFree(grid->d_halo_recv_left));
    CUDA_CHECK(cudaFree(grid->d_halo_recv_right));
    
    CUDA_CHECK(cudaFreeHost(grid->h_halo_send_left));
    CUDA_CHECK(cudaFreeHost(grid->h_halo_send_right));
    CUDA_CHECK(cudaFreeHost(grid->h_halo_recv_left));
    CUDA_CHECK(cudaFreeHost(grid->h_halo_recv_right));
}

void allocate_mg_level(MPICudaGrid *grid, int level) {
    MGLevel *mg = &grid->mg_levels[level];
    
    int ncell = 1 << level;  // 2^level
    
    mg->nelx = grid->local_nelx / ncell;
    mg->nely = grid->nely / ncell;
    mg->nelz = grid->nelz / ncell;
    
    mg->wrapx = mg->nelx + 3;
    mg->wrapy = mg->nely + ((STENCIL_SIZE_Y - ((mg->nely + 1) % STENCIL_SIZE_Y)) % STENCIL_SIZE_Y) + 3;
    mg->wrapz = mg->nelz + ((STENCIL_SIZE_Z - ((mg->nelz + 1) % STENCIL_SIZE_Z)) % STENCIL_SIZE_Z) + 3;
    
    mg->ndof = 3 * mg->wrapx * mg->wrapy * mg->wrapz;
    mg->halo_size = 3 * mg->wrapy * mg->wrapz;
    
    // 分配设备内存
    CUDA_CHECK(cudaMalloc(&mg->d_r, mg->ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_z, mg->ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_d, mg->ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_invD, mg->ndof * sizeof(MTYPE)));
    
    // Halo缓冲区
    CUDA_CHECK(cudaMalloc(&mg->d_halo_send_left, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_halo_send_right, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_halo_recv_left, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMalloc(&mg->d_halo_recv_right, 2 * mg->halo_size * sizeof(CTYPE)));
    
    CUDA_CHECK(cudaMallocHost(&mg->h_halo_send_left, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&mg->h_halo_send_right, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&mg->h_halo_recv_left, 2 * mg->halo_size * sizeof(CTYPE)));
    CUDA_CHECK(cudaMallocHost(&mg->h_halo_recv_right, 2 * mg->halo_size * sizeof(CTYPE)));
    
    // 初始化为零
    CUDA_CHECK(cudaMemset(mg->d_r, 0, mg->ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMemset(mg->d_z, 0, mg->ndof * sizeof(CTYPE)));
    CUDA_CHECK(cudaMemset(mg->d_d, 0, mg->ndof * sizeof(CTYPE)));
    
    // CSR矩阵指针初始化为NULL
    mg->d_csr_row_ptr = NULL;
    mg->d_csr_col_ind = NULL;
    mg->d_csr_val = NULL;
    mg->csr_nrows = 0;
    mg->csr_nnz = 0;
}

void free_mg_level(MPICudaGrid *grid, int level) {
    MGLevel *mg = &grid->mg_levels[level];
    
    CUDA_CHECK(cudaFree(mg->d_r));
    CUDA_CHECK(cudaFree(mg->d_z));
    CUDA_CHECK(cudaFree(mg->d_d));
    CUDA_CHECK(cudaFree(mg->d_invD));
    
    CUDA_CHECK(cudaFree(mg->d_halo_send_left));
    CUDA_CHECK(cudaFree(mg->d_halo_send_right));
    CUDA_CHECK(cudaFree(mg->d_halo_recv_left));
    CUDA_CHECK(cudaFree(mg->d_halo_recv_right));
    
    CUDA_CHECK(cudaFreeHost(mg->h_halo_send_left));
    CUDA_CHECK(cudaFreeHost(mg->h_halo_send_right));
    CUDA_CHECK(cudaFreeHost(mg->h_halo_recv_left));
    CUDA_CHECK(cudaFreeHost(mg->h_halo_recv_right));
    
    if (mg->d_csr_row_ptr) CUDA_CHECK(cudaFree(mg->d_csr_row_ptr));
    if (mg->d_csr_col_ind) CUDA_CHECK(cudaFree(mg->d_csr_col_ind));
    if (mg->d_csr_val) CUDA_CHECK(cudaFree(mg->d_csr_val));
}

// ============================================================================
// Halo交换
// ============================================================================

void exchange_halo(MPICudaGrid *grid, CTYPE *d_field, int level) {
    MGLevel *mg = (level == 0) ? NULL : &grid->mg_levels[level];
    
    uint64_t halo_size = (level == 0) ? grid->halo_size : mg->halo_size;
    uint32_t wrapx = (level == 0) ? grid->wrapx : mg->wrapx;
    uint32_t wrapy = (level == 0) ? grid->wrapy : mg->wrapy;
    uint32_t wrapz = (level == 0) ? grid->wrapz : mg->wrapz;
    
    CTYPE *d_send_left = (level == 0) ? grid->d_halo_send_left : mg->d_halo_send_left;
    CTYPE *d_send_right = (level == 0) ? grid->d_halo_send_right : mg->d_halo_send_right;
    CTYPE *d_recv_left = (level == 0) ? grid->d_halo_recv_left : mg->d_halo_recv_left;
    CTYPE *d_recv_right = (level == 0) ? grid->d_halo_recv_right : mg->d_halo_recv_right;
    
    CTYPE *h_send_left = (level == 0) ? grid->h_halo_send_left : mg->h_halo_send_left;
    CTYPE *h_send_right = (level == 0) ? grid->h_halo_send_right : mg->h_halo_send_right;
    CTYPE *h_recv_left = (level == 0) ? grid->h_halo_recv_left : mg->h_halo_recv_left;
    CTYPE *h_recv_right = (level == 0) ? grid->h_halo_recv_right : mg->h_halo_recv_right;
    
    // 打包halo数据到发送缓冲区
    cuda_pack_halo(d_field, d_send_left, d_send_right,
                   wrapx, wrapy, wrapz,
                   grid->left_rank >= 0, grid->right_rank >= 0,
                   grid->stream);
    
    // 等待打包完成
    CUDA_CHECK(cudaStreamSynchronize(grid->stream));
    
    // 复制到主机
    if (grid->left_rank >= 0) {
        CUDA_CHECK(cudaMemcpy(h_send_left, d_send_left, 
                              2 * halo_size * sizeof(CTYPE), cudaMemcpyDeviceToHost));
    }
    if (grid->right_rank >= 0) {
        CUDA_CHECK(cudaMemcpy(h_send_right, d_send_right,
                              2 * halo_size * sizeof(CTYPE), cudaMemcpyDeviceToHost));
    }
    
    // MPI通信
    MPI_Request requests[4];
    int nreq = 0;
    
    // 发送到左邻居，从右邻居接收
    if (grid->left_rank >= 0) {
        MPI_Isend(h_send_left, 2 * halo_size, MPI_FLOAT, 
                  grid->left_rank, TAG_HALO_RIGHT, MPI_COMM_WORLD, &requests[nreq++]);
        MPI_Irecv(h_recv_left, 2 * halo_size, MPI_FLOAT,
                  grid->left_rank, TAG_HALO_LEFT, MPI_COMM_WORLD, &requests[nreq++]);
    }
    
    // 发送到右邻居，从左邻居接收
    if (grid->right_rank >= 0) {
        MPI_Isend(h_send_right, 2 * halo_size, MPI_FLOAT,
                  grid->right_rank, TAG_HALO_LEFT, MPI_COMM_WORLD, &requests[nreq++]);
        MPI_Irecv(h_recv_right, 2 * halo_size, MPI_FLOAT,
                  grid->right_rank, TAG_HALO_RIGHT, MPI_COMM_WORLD, &requests[nreq++]);
    }
    
    // 等待MPI通信完成
    if (nreq > 0) {
        MPI_Waitall(nreq, requests, MPI_STATUSES_IGNORE);
    }
    
    // 复制到设备
    if (grid->left_rank >= 0) {
        CUDA_CHECK(cudaMemcpy(d_recv_left, h_recv_left,
                              2 * halo_size * sizeof(CTYPE), cudaMemcpyHostToDevice));
    }
    if (grid->right_rank >= 0) {
        CUDA_CHECK(cudaMemcpy(d_recv_right, h_recv_right,
                              2 * halo_size * sizeof(CTYPE), cudaMemcpyHostToDevice));
    }
    
    // 解包halo数据
    cuda_unpack_halo(d_field, d_recv_left, d_recv_right,
                     wrapx, wrapy, wrapz,
                     grid->left_rank >= 0, grid->right_rank >= 0,
                     grid->stream);
    
    CUDA_CHECK(cudaStreamSynchronize(grid->stream));
}

// ============================================================================
// 全局归约
// ============================================================================

double mpi_reduce_sum(MPICudaGrid *grid, double local_val) {
    double global_val;
    MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return global_val;
}

double mpi_reduce_max(MPICudaGrid *grid, double local_val) {
    double global_val;
    MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return global_val;
}

// ============================================================================
// 粗网格求解
// ============================================================================

void init_coarse_solver(MPICudaGrid *grid, CoarseSolver *solver, int level) {
    // 只在rank 0上初始化
    // 实际实现需要收集所有进程的粗网格数据
    
    if (grid->rank == 0) {
        printf("[LAPACK] Initializing coarse solver for level %d\n", level);
    }
    
    // 简化实现：假设粗网格足够小，可以在单个进程上求解
    // 完整实现需要MPI收集和分发
    
    solver->nrows = 0;
    solver->nnz = 0;
    solver->h_csr_row_ptr = NULL;
    solver->h_csr_col_ind = NULL;
    solver->h_csr_val = NULL;
    solver->h_b = NULL;
    solver->h_x = NULL;
}

void solve_coarse_grid(MPICudaGrid *grid, CoarseSolver *solver, int level) {
    // 简化实现：使用LAPACK在CPU上求解
    // 完整实现需要：
    // 1. MPI_Gather收集所有进程的残差
    // 2. 在rank 0上求解
    // 3. MPI_Scatter分发解
    
    if (solver->nrows == 0) return;
    
    int n = solver->nrows;
    
    // 分配稠密矩阵
    double *A = (double*)calloc(n * n, sizeof(double));
    
    // CSR转稠密
    for (int row = 0; row < n; row++) {
        for (int idx = solver->h_csr_row_ptr[row]; idx < solver->h_csr_row_ptr[row + 1]; idx++) {
            int col = solver->h_csr_col_ind[idx];
            double val = solver->h_csr_val[idx];
            A[col * n + row] = val;
            if (row != col) {
                A[row * n + col] = val;
            }
        }
    }
    
    // 复制rhs到解向量
    memcpy(solver->h_x, solver->h_b, n * sizeof(double));
    
    // LAPACK Cholesky分解和求解
    char uplo = 'L';
    int info;
    int nrhs = 1;
    
    dpotrf_(&uplo, &n, A, &n, &info);
    if (info != 0) {
        fprintf(stderr, "[LAPACK] dpotrf failed with info = %d\n", info);
    }
    
    dpotrs_(&uplo, &n, &nrhs, A, &n, solver->h_x, &n, &info);
    if (info != 0) {
        fprintf(stderr, "[LAPACK] dpotrs failed with info = %d\n", info);
    }
    
    free(A);
}

void free_coarse_solver(CoarseSolver *solver) {
    if (solver->h_csr_row_ptr) free(solver->h_csr_row_ptr);
    if (solver->h_csr_col_ind) free(solver->h_csr_col_ind);
    if (solver->h_csr_val) free(solver->h_csr_val);
    if (solver->h_b) free(solver->h_b);
    if (solver->h_x) free(solver->h_x);
}

// ============================================================================
// 工具函数
// ============================================================================

void print_grid_info(MPICudaGrid *grid) {
    for (int r = 0; r < grid->nprocs; r++) {
        if (grid->rank == r) {
            printf("Rank %d: local_nelx=%u, global_offset=%u, ndof=%lu\n",
                   grid->rank, grid->local_nelx, grid->global_x_offset,
                   (unsigned long)grid->local_ndof);
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
}
