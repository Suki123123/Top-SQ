/**
 * V-cycle多重网格预条件器实现
 * 使用cuSOLVER在最粗网格层进行直接求解
 */

#include "../include/mpi_cuda_grid.h"
#include "../include/cuda_kernels.h"
#include <cusolverDn.h>
#include <stdio.h>
#include <stdlib.h>

// cuSOLVER句柄（全局）
static cusolverDnHandle_t g_cusolverH = NULL;
static int *g_devIpiv = NULL;
static int *g_devInfo = NULL;
static double *g_d_work = NULL;
static int g_lwork = 0;
static double *g_d_A = NULL;  // 稠密矩阵
static double *g_d_b = NULL;  // 右端项
static int g_coarse_ndof = 0;

// 初始化cuSOLVER
extern "C" void init_cusolver_coarse(int ndof) {
    if (g_cusolverH != NULL) return;  // 已初始化
    
    cusolverDnCreate(&g_cusolverH);
    
    g_coarse_ndof = ndof;
    
    // 分配设备内存
    cudaMalloc(&g_devIpiv, ndof * sizeof(int));
    cudaMalloc(&g_devInfo, sizeof(int));
    cudaMalloc(&g_d_A, ndof * ndof * sizeof(double));
    cudaMalloc(&g_d_b, ndof * sizeof(double));
    
    // 查询工作空间大小
    cusolverDnDgetrf_bufferSize(g_cusolverH, ndof, ndof, g_d_A, ndof, &g_lwork);
    cudaMalloc(&g_d_work, g_lwork * sizeof(double));
    
    printf("[cuSOLVER] Initialized for coarse grid: %d DOFs\n", ndof);
}

// 释放cuSOLVER资源
extern "C" void free_cusolver_coarse() {
    if (g_cusolverH == NULL) return;
    
    cudaFree(g_devIpiv);
    cudaFree(g_devInfo);
    cudaFree(g_d_A);
    cudaFree(g_d_b);
    cudaFree(g_d_work);
    cusolverDnDestroy(g_cusolverH);
    
    g_cusolverH = NULL;
    printf("[cuSOLVER] Freed coarse solver resources\n");
}

// 组装粗网格稠密矩阵的核函数
__global__ void kernel_assemble_coarse_matrix(
    const DTYPE *x, double *A, const MTYPE *ke,
    uint32_t nelx, uint32_t nely, uint32_t nelz,
    uint32_t wrapx, uint32_t wrapy, uint32_t wrapz,
    uint32_t ndof_per_dim,  // (nelx+1) * (nely+1) * (nelz+1)
    MTYPE E0, MTYPE Emin) {
    
    // 每个线程处理一个单元
    uint32_t ei = blockIdx.x * blockDim.x + threadIdx.x + 1;
    uint32_t ej = blockIdx.y * blockDim.y + threadIdx.y + 1;
    uint32_t ek = blockIdx.z * blockDim.z + threadIdx.z + 1;
    
    if (ei > nelx || ej > nely || ek > nelz) return;
    
    uint64_t elem_idx = ei * (wrapy - 1) * (wrapz - 1) + ek * (wrapy - 1) + ej;
    DTYPE rho = x[elem_idx];
    MTYPE scale = Emin + rho * rho * rho * (E0 - Emin);
    
    // 节点偏移（与getEdof_halo一致）
    int node_offsets[8][3] = {
        {0, 1, 0},   // 节点0
        {1, 1, 0},   // 节点1
        {1, 0, 0},   // 节点2
        {0, 0, 0},   // 节点3
        {0, 1, 1},   // 节点4
        {1, 1, 1},   // 节点5
        {1, 0, 1},   // 节点6
        {0, 0, 1}    // 节点7
    };
    
    // 计算全局自由度索引（不包含halo）
    int edof[24];
    for (int n = 0; n < 8; n++) {
        int ni = (ei - 1) + node_offsets[n][0];
        int nj = (ej - 1) + node_offsets[n][1];
        int nk = (ek - 1) + node_offsets[n][2];
        
        int node_idx = ni * (nely + 1) * (nelz + 1) + nk * (nely + 1) + nj;
        edof[3 * n + 0] = 3 * node_idx + 0;
        edof[3 * n + 1] = 3 * node_idx + 1;
        edof[3 * n + 2] = 3 * node_idx + 2;
    }
    
    // 组装到全局矩阵
    int total_dof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1);
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 24; j++) {
            int row = edof[i];
            int col = edof[j];
            if (row < total_dof && col < total_dof) {
                atomicAdd(&A[row * total_dof + col], scale * ke[i * 24 + j]);
            }
        }
    }
}

// 应用边界条件到稠密矩阵
__global__ void kernel_apply_bc_to_matrix(
    double *A, int total_dof,
    uint32_t nely, uint32_t nelz) {
    
    // 固定x=0处的所有节点
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (j > nely || k > nelz) return;
    
    int node_idx = 0 * (nely + 1) * (nelz + 1) + k * (nely + 1) + j;
    
    for (int d = 0; d < 3; d++) {
        int dof = 3 * node_idx + d;
        
        // 清零该行和该列
        for (int i = 0; i < total_dof; i++) {
            A[dof * total_dof + i] = 0.0;
            A[i * total_dof + dof] = 0.0;
        }
        // 对角线设为1
        A[dof * total_dof + dof] = 1.0;
    }
}

// 组装并求解粗网格系统
extern "C" void solve_coarse_direct(
    MPICudaGrid *grid, int level,
    const DTYPE *d_x, const MTYPE *d_ke,
    const CTYPE *d_rhs, CTYPE *d_sol,
    MTYPE E0, MTYPE Emin) {
    
    MGLevel *mg = &grid->mg_levels[level];
    
    uint32_t nelx = mg->nelx;
    uint32_t nely = mg->nely;
    uint32_t nelz = mg->nelz;
    
    int total_dof = 3 * (nelx + 1) * (nely + 1) * (nelz + 1);
    
    // 初始化cuSOLVER（如果需要）
    if (g_cusolverH == NULL || g_coarse_ndof != total_dof) {
        if (g_cusolverH != NULL) free_cusolver_coarse();
        init_cusolver_coarse(total_dof);
    }
    
    // 清零矩阵
    cudaMemset(g_d_A, 0, total_dof * total_dof * sizeof(double));
    
    // 组装矩阵
    dim3 block(4, 4, 4);
    dim3 grid_dim((nelx + block.x - 1) / block.x,
                  (nely + block.y - 1) / block.y,
                  (nelz + block.z - 1) / block.z);
    
    kernel_assemble_coarse_matrix<<<grid_dim, block, 0, grid->stream>>>(
        d_x, g_d_A, d_ke,
        nelx, nely, nelz,
        mg->wrapx, mg->wrapy, mg->wrapz,
        (nelx + 1) * (nely + 1) * (nelz + 1),
        E0, Emin);
    
    // 应用边界条件
    dim3 bc_block(16, 16);
    dim3 bc_grid((nely + 1 + bc_block.x - 1) / bc_block.x,
                 (nelz + 1 + bc_block.y - 1) / bc_block.y);
    
    kernel_apply_bc_to_matrix<<<bc_grid, bc_block, 0, grid->stream>>>(
        g_d_A, total_dof, nely, nelz);
    
    // 复制右端项（从halo格式转换为紧凑格式）
    // 简化：直接使用halo格式的数据
    double *h_b = (double*)malloc(total_dof * sizeof(double));
    double *h_x = (double*)malloc(total_dof * sizeof(double));
    CTYPE *h_rhs = (CTYPE*)malloc(mg->ndof * sizeof(CTYPE));
    
    cudaMemcpy(h_rhs, d_rhs, mg->ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost);
    
    // 转换索引
    for (int i = 0; i < (int)(nelx + 1); i++) {
        for (int k = 0; k < (int)(nelz + 1); k++) {
            for (int j = 0; j < (int)(nely + 1); j++) {
                int compact_idx = i * (nely + 1) * (nelz + 1) + k * (nely + 1) + j;
                uint64_t halo_idx = (i + 1) * mg->wrapy * mg->wrapz + (k + 1) * mg->wrapy + (j + 1);
                
                for (int d = 0; d < 3; d++) {
                    h_b[3 * compact_idx + d] = h_rhs[3 * halo_idx + d];
                }
            }
        }
    }
    
    // 复制到设备
    cudaMemcpy(g_d_b, h_b, total_dof * sizeof(double), cudaMemcpyHostToDevice);
    
    // LU分解
    cusolverDnDgetrf(g_cusolverH, total_dof, total_dof, g_d_A, total_dof,
                     g_d_work, g_devIpiv, g_devInfo);
    
    // 求解
    cusolverDnDgetrs(g_cusolverH, CUBLAS_OP_N, total_dof, 1, g_d_A, total_dof,
                     g_devIpiv, g_d_b, total_dof, g_devInfo);
    
    // 复制解回主机
    cudaMemcpy(h_x, g_d_b, total_dof * sizeof(double), cudaMemcpyDeviceToHost);
    
    // 转换回halo格式
    CTYPE *h_sol = (CTYPE*)calloc(mg->ndof, sizeof(CTYPE));
    
    for (int i = 0; i < (int)(nelx + 1); i++) {
        for (int k = 0; k < (int)(nelz + 1); k++) {
            for (int j = 0; j < (int)(nely + 1); j++) {
                int compact_idx = i * (nely + 1) * (nelz + 1) + k * (nely + 1) + j;
                uint64_t halo_idx = (i + 1) * mg->wrapy * mg->wrapz + (k + 1) * mg->wrapy + (j + 1);
                
                for (int d = 0; d < 3; d++) {
                    h_sol[3 * halo_idx + d] = (CTYPE)h_x[3 * compact_idx + d];
                }
            }
        }
    }
    
    cudaMemcpy(d_sol, h_sol, mg->ndof * sizeof(CTYPE), cudaMemcpyHostToDevice);
    
    free(h_b);
    free(h_x);
    free(h_rhs);
    free(h_sol);
}
