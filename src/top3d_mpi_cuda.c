/**
 * MPI + CUDA 多GPU拓扑优化主程序
 * 
 * 用法: mpirun -np <nprocs> ./top3d_mpi <nelx> <nely> <nelz> <volfrac> <rmin> <max_iter> <num_levels>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include "../include/mpi_cuda_grid.h"
#include "../include/cuda_kernels.h"
#include "../include/local_matrix.h"

// 前向声明
void run_topology_optimization(MPICudaGrid *grid, DTYPE volfrac, DTYPE rmin, 
                                int max_iter, int verbose);
void apply_boundary_conditions(MPICudaGrid *grid, CTYPE *d_vec);
void apply_boundary_conditions_stencil(MPICudaGrid *grid, CTYPE *d_out, const CTYPE *d_in);
void apply_density_filter_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_in, DTYPE *h_out);
void apply_density_filter_gradient_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_v);

// cuSOLVER粗网格求解器（在vcycle_precond.cu中实现）
extern void init_cusolver_coarse(int ndof);
extern void free_cusolver_coarse(void);
extern void solve_coarse_direct(MPICudaGrid *grid, int level,
                                const DTYPE *d_x, const MTYPE *d_ke,
                                const CTYPE *d_rhs, CTYPE *d_sol,
                                MTYPE E0, MTYPE Emin);

int main(int argc, char **argv) {
    if (argc < 8) {
        printf("Usage: mpirun -np <nprocs> %s <nelx> <nely> <nelz> <volfrac> <rmin> <max_iter> <num_levels>\n", argv[0]);
        return 1;
    }
    
    uint32_t nelx = atoi(argv[1]);
    uint32_t nely = atoi(argv[2]);
    uint32_t nelz = atoi(argv[3]);
    DTYPE volfrac = atof(argv[4]);
    DTYPE rmin = atof(argv[5]);
    int max_iter = atoi(argv[6]);
    int num_levels = atoi(argv[7]);
    int verbose = (argc > 8) ? atoi(argv[8]) : 1;
    
    // 初始化MPI+CUDA网格
    MPICudaGrid grid;
    mpi_cuda_init(&grid, argc, argv, nelx, nely, nelz, num_levels);
    
    // 运行拓扑优化
    run_topology_optimization(&grid, volfrac, rmin, max_iter, verbose);
    
    // 清理cuSOLVER
    free_cusolver_coarse();
    
    // 清理
    mpi_cuda_finalize(&grid);
    
    return 0;
}

void run_topology_optimization(MPICudaGrid *grid, DTYPE volfrac, DTYPE rmin, 
                                int max_iter, int verbose) {
    
    double start_time = MPI_Wtime();
    
    // 材料参数
    MTYPE E0 = 1.0;
    MTYPE Emin = 1e-6;
    MTYPE nu = 0.3;
    
    // 分配主机内存用于初始化
    uint64_t nelem = grid->local_nelem;
    uint64_t ndof = grid->local_ndof;
    
    DTYPE *h_x = (DTYPE*)malloc(nelem * sizeof(DTYPE));
    DTYPE *h_xtmp = (DTYPE*)malloc(nelem * sizeof(DTYPE));
    CTYPE *h_f = (CTYPE*)calloc(ndof, sizeof(CTYPE));
    
    // 初始化密度场（只在有效区域）
    for (uint64_t i = 0; i < nelem; i++) {
        h_x[i] = 0.0f;
        h_xtmp[i] = 0.0f;
    }
    
    // 只在有效单元区域设置初始密度
    for (uint32_t i = 1; i <= grid->local_nelx; i++) {
        for (uint32_t k = 1; k <= grid->nelz; k++) {
            for (uint32_t j = 1; j <= grid->nely; j++) {
                uint64_t idx = i * (grid->wrapy - 1) * (grid->wrapz - 1) + 
                               k * (grid->wrapy - 1) + j;
                h_x[idx] = volfrac;
                h_xtmp[idx] = volfrac;
            }
        }
    }
    
    // 设置载荷（只在最后一个进程的右边界）
    // 注意：载荷应该在x=nelx处（节点坐标），与原始代码一致
    if (grid->right_rank < 0) {
        // 在x=nelx处施加载荷（节点坐标）
        uint32_t i = grid->local_nelx;  // 与原始代码一致：i = nelx
        uint32_t k = 1;  // 只在k=1处
        for (uint32_t j = 1; j <= grid->nely + 1; j++) {
            uint64_t nidx = i * grid->wrapy * grid->wrapz + k * grid->wrapy + j;
            h_f[3 * nidx + 2] = -1.0f;  // z方向载荷
        }
        // 边界节点载荷减半
        uint64_t nidx1 = i * grid->wrapy * grid->wrapz + k * grid->wrapy + 1;
        uint64_t nidx2 = i * grid->wrapy * grid->wrapz + k * grid->wrapy + (grid->nely + 1);
        h_f[3 * nidx1 + 2] = -0.5f;
        h_f[3 * nidx2 + 2] = -0.5f;
    }
    
    // 复制到设备
    CUDA_CHECK(cudaMemcpy(grid->d_x, h_x, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(grid->d_f, h_f, ndof * sizeof(CTYPE), cudaMemcpyHostToDevice));
    
    // 初始化dv为1（只在有效区域）
    DTYPE *h_dv = (DTYPE*)calloc(nelem, sizeof(DTYPE));
    for (uint32_t i = 1; i <= grid->local_nelx; i++) {
        for (uint32_t k = 1; k <= grid->nelz; k++) {
            for (uint32_t j = 1; j <= grid->nely; j++) {
                uint64_t idx = i * (grid->wrapy - 1) * (grid->wrapz - 1) + 
                               k * (grid->wrapy - 1) + j;
                h_dv[idx] = 1.0f;
            }
        }
    }
    
    // 应用密度滤波梯度到dv
    apply_density_filter_gradient_mpi(grid, rmin, h_dv);
    CUDA_CHECK(cudaMemcpy(grid->d_dv, h_dv, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
    
    // 计算单元刚度矩阵（使用local_matrix.c中的函数）
    MTYPE *h_ke = (MTYPE*)calloc(24 * 24, sizeof(MTYPE));
    getKEsubspace(h_ke, nu, 0);  // level 0 = 单个单元
    
    if (grid->rank == 0 && verbose) {
        printf("Element stiffness matrix computed (nu=%.2f)\n", nu);
        printf("KE[0][0]=%.6f, KE[0][3]=%.6f, KE[11][11]=%.6f\n", 
               h_ke[0], h_ke[3], h_ke[11*24+11]);
        
        // 打印更多KE元素用于调试
        printf("KE diagonal: ");
        for (int i = 0; i < 8; i++) {
            printf("%.4f ", h_ke[i*3*24 + i*3]);
        }
        printf("\n");
        
        // 打印KE矩阵的第一行
        printf("KE row 0: ");
        for (int j = 0; j < 24; j++) {
            printf("%.4f ", h_ke[j]);
        }
        printf("\n");
        
        // 打印KE矩阵的第3行（z方向）
        printf("KE row 2: ");
        for (int j = 0; j < 24; j++) {
            printf("%.4f ", h_ke[2*24 + j]);
        }
        printf("\n");
    }
    CUDA_CHECK(cudaMemcpy(grid->d_ke, h_ke, 24 * 24 * sizeof(MTYPE), cudaMemcpyHostToDevice));
    
    // 分配设备端标量
    double *d_compliance, *d_volume, *d_rnorm, *d_rho;
    CUDA_CHECK(cudaMalloc(&d_compliance, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_volume, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rnorm, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rho, sizeof(double)));
    
    // 优化参数
    DTYPE move = 0.2f;
    int nswp = 50;  // 增加Jacobi平滑次数来补偿没有多重网格
    CTYPE cg_tol = 1e-4f;
    int cg_max_iter = 200;
    CTYPE omega = 0.6f;
    
    DTYPE change = 1.0f;
    int loop = 0;
    
    if (grid->rank == 0 && verbose) {
        printf("\nStarting topology optimization...\n");
        printf("Grid: %u x %u x %u, volfrac: %.2f, rmin: %.1f\n",
               grid->local_nelx * grid->nprocs, grid->nely, grid->nelz, volfrac, rmin);
    }
    
    // 主优化循环
    while (change > 1e-2f && loop < max_iter) {
        loop++;
        
        // 调试：在第一次迭代时打印一些诊断信息
        if (loop == 1 && grid->rank == 0 && verbose) {
            // 打印载荷向量的范数
            double local_fnorm;
            cuda_norm2(grid->d_f, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_fnorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            printf("DEBUG: ||f|| = %.6e\n", sqrt(local_fnorm));
            
            // 打印密度场的范数
            DTYPE *h_x_debug = (DTYPE*)malloc(nelem * sizeof(DTYPE));
            CUDA_CHECK(cudaMemcpy(h_x_debug, grid->d_x, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
            double x_sum = 0.0;
            for (uint64_t i = 0; i < nelem; i++) {
                x_sum += h_x_debug[i];
            }
            printf("DEBUG: sum(x) = %.6e, expected = %.6e\n", x_sum, 
                   (double)grid->local_nelx * grid->nely * grid->nelz * volfrac);
            
            // 测试stencil算子：对载荷向量应用stencil算子
            CTYPE *d_test_out;
            CUDA_CHECK(cudaMalloc(&d_test_out, ndof * sizeof(CTYPE)));
            cuda_set_zero(d_test_out, ndof, grid->stream);
            
            cuda_apply_stencil(grid->d_x, grid->d_f, d_test_out, grid->d_ke,
                               grid->local_nelx, grid->nely, grid->nelz,
                               grid->wrapx, grid->wrapy, grid->wrapz,
                               E0, Emin, grid->stream);
            
            // 在应用边界条件之前检查输出
            CTYPE *h_test_out_before_bc = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_test_out_before_bc, d_test_out, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            
            uint32_t i_load_check = grid->local_nelx;
            uint32_t k_load_check = 1;
            uint32_t j_load_check = grid->nely / 2 + 1;
            uint64_t nidx_load_check = i_load_check * grid->wrapy * grid->wrapz + k_load_check * grid->wrapy + j_load_check;
            printf("DEBUG: Before BC, A*f at load point (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_load_check, j_load_check, k_load_check,
                   h_test_out_before_bc[3*nidx_load_check+0], 
                   h_test_out_before_bc[3*nidx_load_check+1], 
                   h_test_out_before_bc[3*nidx_load_check+2]);
            
            // 检查载荷位置周围的节点的A*f值
            printf("DEBUG: A*f around load point:\n");
            for (int di = -1; di <= 1; di++) {
                for (int dk = -1; dk <= 1; dk++) {
                    for (int dj = -1; dj <= 1; dj++) {
                        int ni = i_load_check + di;
                        int nk = k_load_check + dk;
                        int nj = j_load_check + dj;
                        
                        if (ni >= 1 && ni <= (int)grid->local_nelx + 1 &&
                            nj >= 1 && nj <= (int)grid->nely + 1 &&
                            nk >= 1 && nk <= (int)grid->nelz + 1) {
                            uint64_t nidx = ni * grid->wrapy * grid->wrapz + nk * grid->wrapy + nj;
                            printf("  Node (%d,%d,%d): A*f = (%.6e, %.6e, %.6e)\n",
                                   ni, nj, nk,
                                   h_test_out_before_bc[3*nidx+0],
                                   h_test_out_before_bc[3*nidx+1],
                                   h_test_out_before_bc[3*nidx+2]);
                        }
                    }
                }
            }
            
            // 测试：手动计算A*f在载荷位置的值
            printf("DEBUG: Manual calculation of A*f at load point:\n");
            
            // 载荷位置
            uint32_t i_center = grid->local_nelx;
            uint32_t j_center = grid->nely / 2 + 1;
            uint32_t k_center = 1;
            
            // 获取载荷向量
            CTYPE *h_f_manual = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_f_manual, grid->d_f, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            
            // 获取密度场
            DTYPE *h_x_manual = (DTYPE*)malloc(nelem * sizeof(DTYPE));
            CUDA_CHECK(cudaMemcpy(h_x_manual, grid->d_x, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
            
            // 手动计算A*f
            double out_x = 0.0, out_y = 0.0, out_z = 0.0;
            
            // 遍历所有27个相邻节点
            for (int node_di = -1; node_di <= 1; node_di++) {
                for (int node_dk = -1; node_dk <= 1; node_dk++) {
                    for (int node_dj = -1; node_dj <= 1; node_dj++) {
                        int ni = i_center + node_di;
                        int nj = j_center + node_dj;
                        int nk = k_center + node_dk;
                        
                        uint64_t neighbor_idx = ni * grid->wrapy * grid->wrapz + nk * grid->wrapy + nj;
                        CTYPE in_x = h_f_manual[3 * neighbor_idx + 0];
                        CTYPE in_y = h_f_manual[3 * neighbor_idx + 1];
                        CTYPE in_z = h_f_manual[3 * neighbor_idx + 2];
                        
                        if (fabs(in_z) > 1e-10) {
                            printf("  Neighbor (%d,%d,%d): f = (%.6e, %.6e, %.6e)\n",
                                   ni, nj, nk, in_x, in_y, in_z);
                        }
                        
                        // 遍历共享的单元
                        for (int elem_di = -1; elem_di <= 0; elem_di++) {
                            for (int elem_dk = -1; elem_dk <= 0; elem_dk++) {
                                for (int elem_dj = -1; elem_dj <= 0; elem_dj++) {
                                    int ei = i_center + elem_di;
                                    int ej = j_center + elem_dj;
                                    int ek = k_center + elem_dk;
                                    
                                    if (ei < 1 || ei > (int)grid->local_nelx || 
                                        ej < 1 || ej > (int)grid->nely || 
                                        ek < 1 || ek > (int)grid->nelz) continue;
                                    
                                    int recv_ox = -elem_di;
                                    int recv_oy = -elem_dj;
                                    int recv_oz = -elem_dk;
                                    
                                    int send_ox = node_di - elem_di;
                                    int send_oy = node_dj - elem_dj;
                                    int send_oz = node_dk - elem_dk;
                                    
                                    if (send_ox < 0 || send_ox > 1 ||
                                        send_oy < 0 || send_oy > 1 ||
                                        send_oz < 0 || send_oz > 1) continue;
                                    
                                    uint64_t elem_idx = ei * (grid->wrapy - 1) * (grid->wrapz - 1) + 
                                                        ek * (grid->wrapy - 1) + ej;
                                    DTYPE rho = h_x_manual[elem_idx];
                                    MTYPE scale = Emin + rho * rho * rho * (E0 - Emin);
                                    
                                    // 只打印有贡献的组合
                                    if (fabs(in_z) > 1e-10 && scale > 1e-10) {
                                        printf("    Element (%d,%d,%d): rho=%.6f, scale=%.6e\n",
                                               ei, ej, ek, rho, scale);
                                        printf("      recv_offset=(%d,%d,%d), send_offset=(%d,%d,%d)\n",
                                               recv_ox, recv_oy, recv_oz, send_ox, send_oy, send_oz);
                                        
                                        // 计算KE索引
                                        int localRecvIdx = (recv_oz == 0) ? 
                                            ((recv_oy == 1) ? ((recv_ox == 0) ? 0 : 1) : ((recv_ox == 0) ? 3 : 2)) :
                                            ((recv_oy == 1) ? ((recv_ox == 0) ? 4 : 5) : ((recv_ox == 0) ? 7 : 6));
                                        int localSendIdx = (send_oz == 0) ? 
                                            ((send_oy == 1) ? ((send_ox == 0) ? 0 : 1) : ((send_ox == 0) ? 3 : 2)) :
                                            ((send_oy == 1) ? ((send_ox == 0) ? 4 : 5) : ((send_ox == 0) ? 7 : 6));
                                        
                                        int recv_dof_base = localRecvIdx * 3;
                                        int send_dof_base = localSendIdx * 3;
                                        
                                        printf("      localRecvIdx=%d, localSendIdx=%d\n", localRecvIdx, localSendIdx);
                                        printf("      KE[%d][%d]=%.6f\n", recv_dof_base+2, send_dof_base+2, 
                                               h_ke[(recv_dof_base + 2) * 24 + send_dof_base + 2]);
                                        
                                        double contrib_z = scale * h_ke[(recv_dof_base + 2) * 24 + send_dof_base + 2] * in_z;
                                        printf("      Contribution to z: %.6e\n", contrib_z);
                                        out_z += contrib_z;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            
            printf("DEBUG: Manual A*f at load point: (%.6e, %.6e, %.6e)\n", out_x, out_y, out_z);
            
            free(h_f_manual);
            free(h_x_manual);
            
            free(h_test_out_before_bc);
            
            // 应用边界条件
            apply_boundary_conditions_stencil(grid, d_test_out, grid->d_f);
            
            double local_test_norm;
            cuda_norm2(d_test_out, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_test_norm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            printf("DEBUG: ||A*f|| = %.6e\n", sqrt(local_test_norm));
            
            // 打印一些具体的值
            CTYPE *h_test_out = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_test_out, d_test_out, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            
            // 打印载荷位置附近的输出值
            uint32_t i_load = grid->local_nelx;
            uint32_t k_load = 1;
            uint32_t j_load = grid->nely / 2 + 1;
            uint64_t nidx_load = i_load * grid->wrapy * grid->wrapz + k_load * grid->wrapy + j_load;
            printf("DEBUG: At load point (%u,%u,%u): A*f = (%.6e, %.6e, %.6e)\n",
                   i_load, j_load, k_load,
                   h_test_out[3*nidx_load+0], h_test_out[3*nidx_load+1], h_test_out[3*nidx_load+2]);
            
            // 打印载荷向量在载荷位置的值
            CTYPE *h_f_check = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_f_check, grid->d_f, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            printf("DEBUG: f at load point (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_load, j_load, k_load,
                   h_f_check[3*nidx_load+0], h_f_check[3*nidx_load+1], h_f_check[3*nidx_load+2]);
            
            // 打印载荷向量在所有载荷节点的值
            printf("DEBUG: Load vector non-zero entries:\n");
            int load_count = 0;
            for (uint64_t idx = 0; idx < ndof && load_count < 10; idx++) {
                if (fabs(h_f_check[idx]) > 1e-10) {
                    uint64_t nidx = idx / 3;
                    int dof = idx % 3;
                    uint32_t ni = nidx / (grid->wrapy * grid->wrapz);
                    uint32_t rem = nidx % (grid->wrapy * grid->wrapz);
                    uint32_t nk = rem / grid->wrapy;
                    uint32_t nj = rem % grid->wrapy;
                    printf("  f[%lu] (node %u,%u,%u, dof %d) = %.6e\n", 
                           idx, ni, nj, nk, dof, h_f_check[idx]);
                    load_count++;
                }
            }
            free(h_f_check);
            
            // 打印边界点的输出值
            uint32_t i_bc = 1;
            uint32_t k_bc = grid->nelz / 2 + 1;
            uint32_t j_bc = grid->nely / 2 + 1;
            uint64_t nidx_bc = i_bc * grid->wrapy * grid->wrapz + k_bc * grid->wrapy + j_bc;
            printf("DEBUG: At BC point (%u,%u,%u): A*f = (%.6e, %.6e, %.6e)\n",
                   i_bc, j_bc, k_bc,
                   h_test_out[3*nidx_bc+0], h_test_out[3*nidx_bc+1], h_test_out[3*nidx_bc+2]);
            
            // 测试：对单位向量应用stencil算子
            CTYPE *d_ones, *d_Aones;
            CUDA_CHECK(cudaMalloc(&d_ones, ndof * sizeof(CTYPE)));
            CUDA_CHECK(cudaMalloc(&d_Aones, ndof * sizeof(CTYPE)));
            
            // 设置单位向量（只在有效节点区域）
            CTYPE *h_ones = (CTYPE*)calloc(ndof, sizeof(CTYPE));
            for (uint32_t i = 1; i <= grid->local_nelx + 1; i++) {
                for (uint32_t k = 1; k <= grid->nelz + 1; k++) {
                    for (uint32_t j = 1; j <= grid->nely + 1; j++) {
                        uint64_t nidx = i * grid->wrapy * grid->wrapz + k * grid->wrapy + j;
                        h_ones[3*nidx+0] = 1.0f;
                        h_ones[3*nidx+1] = 1.0f;
                        h_ones[3*nidx+2] = 1.0f;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_ones, h_ones, ndof * sizeof(CTYPE), cudaMemcpyHostToDevice));
            
            cuda_set_zero(d_Aones, ndof, grid->stream);
            cuda_apply_stencil(grid->d_x, d_ones, d_Aones, grid->d_ke,
                               grid->local_nelx, grid->nely, grid->nelz,
                               grid->wrapx, grid->wrapy, grid->wrapz,
                               E0, Emin, grid->stream);
            
            // 应用边界条件
            apply_boundary_conditions_stencil(grid, d_Aones, d_ones);
            
            CTYPE *h_Aones = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_Aones, d_Aones, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            
            // 打印内部节点的A*ones值
            uint32_t i_int = grid->local_nelx / 2;
            uint32_t k_int = grid->nelz / 2 + 1;
            uint32_t j_int = grid->nely / 2 + 1;
            uint64_t nidx_int = i_int * grid->wrapy * grid->wrapz + k_int * grid->wrapy + j_int;
            printf("DEBUG: A*ones at interior (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_int, j_int, k_int,
                   h_Aones[3*nidx_int+0], h_Aones[3*nidx_int+1], h_Aones[3*nidx_int+2]);
            
            // 计算A*ones的范数
            double local_Aones_norm;
            cuda_norm2(d_Aones, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_Aones_norm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            printf("DEBUG: ||A*ones|| = %.6e\n", sqrt(local_Aones_norm));
            
            free(h_ones);
            free(h_Aones);
            CUDA_CHECK(cudaFree(d_ones));
            CUDA_CHECK(cudaFree(d_Aones));
            
            free(h_test_out);
            free(h_x_debug);
            CUDA_CHECK(cudaFree(d_test_out));
        }
        
        // 1. 求解状态方程 (简化版CG)
        // 初始化
        cuda_set_zero(grid->d_u, ndof, grid->stream);
        
        // 计算初始残差: r = f - A * u = f (因为u=0)
        cuda_copy(grid->d_f, grid->d_r, ndof, grid->stream);
        
        // 注意：不需要在这里应用边界条件到r，因为边界条件会在矩阵-向量乘法后应用
        
        // 组装对角线逆
        cuda_assemble_inv_diagonal(grid->d_x, grid->d_invD, grid->d_ke,
                                   grid->local_nelx, grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz,
                                   E0, Emin, grid->stream);
        
        // 设置边界条件的对角线逆为1
        if (grid->left_rank < 0) {
            cuda_set_boundary_inv_diagonal(grid->d_invD,
                                           grid->nely, grid->nelz,
                                           grid->wrapx, grid->wrapy, grid->wrapz,
                                           grid->stream);
        }
        
        // 调试：打印对角线逆的一些值
        if (loop == 1 && grid->rank == 0 && verbose) {
            MTYPE *h_invD = (MTYPE*)malloc(ndof * sizeof(MTYPE));
            CUDA_CHECK(cudaMemcpy(h_invD, grid->d_invD, ndof * sizeof(MTYPE), cudaMemcpyDeviceToHost));
            
            // 打印内部节点的对角线逆
            uint32_t i_int = grid->local_nelx / 2;
            uint32_t k_int = grid->nelz / 2 + 1;
            uint32_t j_int = grid->nely / 2 + 1;
            uint64_t nidx_int = i_int * grid->wrapy * grid->wrapz + k_int * grid->wrapy + j_int;
            printf("DEBUG: invD at interior (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_int, j_int, k_int,
                   h_invD[3*nidx_int+0], h_invD[3*nidx_int+1], h_invD[3*nidx_int+2]);
            
            // 打印边界节点的对角线逆
            uint32_t i_bc = 1;
            uint32_t k_bc = grid->nelz / 2 + 1;
            uint32_t j_bc = grid->nely / 2 + 1;
            uint64_t nidx_bc = i_bc * grid->wrapy * grid->wrapz + k_bc * grid->wrapy + j_bc;
            printf("DEBUG: invD at BC (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_bc, j_bc, k_bc,
                   h_invD[3*nidx_bc+0], h_invD[3*nidx_bc+1], h_invD[3*nidx_bc+2]);
            
            // 计算预期的对角线值
            // 对于内部节点，它属于8个单元，每个单元贡献 scale * KE[diag]
            // scale = Emin + rho^3 * (E0 - Emin) ≈ 0.001728
            // KE[diag] ≈ 0.2339
            // 所以 diag ≈ 8 * 0.001728 * 0.2339 ≈ 0.00323
            // invD ≈ 1 / 0.00323 ≈ 309
            printf("DEBUG: Expected invD for interior node: %.6e\n", 1.0 / (8 * 0.001728 * 0.2339));
            
            free(h_invD);
        }
        
        // CG迭代
        double rho_old = 0.0;
        double bnorm = 0.0;
        
        // 计算初始残差范数
        cuda_norm2(grid->d_r, d_rnorm, ndof, grid->stream);
        CUDA_CHECK(cudaStreamSynchronize(grid->stream));
        double local_bnorm;
        CUDA_CHECK(cudaMemcpy(&local_bnorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
        bnorm = sqrt(mpi_reduce_sum(grid, local_bnorm));
        
        if (bnorm < 1e-12) bnorm = 1.0;  // 避免除零
        
        int cg_iter;
        double relres = 1.0;
        
        for (cg_iter = 0; cg_iter < cg_max_iter && relres > cg_tol; cg_iter++) {
            // 预条件（Jacobi平滑）
            cuda_set_zero(grid->d_z, ndof, grid->stream);
            for (int s = 0; s < nswp; s++) {
                // Jacobi平滑: z = z + omega * invD * (r - A*z)
                // 1. d = A * z
                cuda_apply_stencil(grid->d_x, grid->d_z, grid->d_d, grid->d_ke,
                                   grid->local_nelx, grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz,
                                   E0, Emin, grid->stream);
                
                // 2. 应用边界条件: d[idx] = z[idx] 对于固定自由度
                apply_boundary_conditions_stencil(grid, grid->d_d, grid->d_z);
                
                // 3. z = z + omega * invD * (r - d)
                cuda_jacobi_update(grid->d_invD, grid->d_r, grid->d_d, grid->d_z,
                                   omega, ndof, grid->stream);
                
                // 4. Halo交换（注意：不需要在这里应用边界条件到z，因为边界条件已经在矩阵-向量乘法中处理了）
                exchange_halo(grid, grid->d_z, 0);
            }
            
            // 调试：在第一次CG迭代时打印一些信息
            if (loop == 1 && cg_iter == 0 && grid->rank == 0 && verbose) {
                double local_znorm;
                cuda_norm2(grid->d_z, d_rnorm, ndof, grid->stream);
                CUDA_CHECK(cudaStreamSynchronize(grid->stream));
                CUDA_CHECK(cudaMemcpy(&local_znorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
                printf("DEBUG CG iter 0: ||z|| = %.6e\n", sqrt(local_znorm));
            }
            
            // rho = r^T * z
            cuda_dot(grid->d_r, grid->d_z, d_rho, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_rho;
            CUDA_CHECK(cudaMemcpy(&local_rho, d_rho, sizeof(double), cudaMemcpyDeviceToHost));
            double rho = mpi_reduce_sum(grid, local_rho);
            
            // beta
            CTYPE beta = (cg_iter == 0) ? 0.0f : (CTYPE)(rho / rho_old);
            
            // p = z + beta * p
            cuda_p_equals_z_plus_beta_p(grid->d_p, grid->d_z, beta, ndof, grid->stream);
            
            // Halo交换（不需要在这里应用边界条件，边界条件会在矩阵-向量乘法后应用）
            exchange_halo(grid, grid->d_p, 0);
            
            // q = A * p
            cuda_apply_stencil(grid->d_x, grid->d_p, grid->d_q, grid->d_ke,
                               grid->local_nelx, grid->nely, grid->nelz,
                               grid->wrapx, grid->wrapy, grid->wrapz,
                               E0, Emin, grid->stream);
            
            // 应用边界条件: q[idx] = p[idx] 对于固定自由度
            apply_boundary_conditions_stencil(grid, grid->d_q, grid->d_p);
            
            // dpr = p^T * q
            double local_dpr;
            cuda_dot(grid->d_p, grid->d_q, d_rho, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_dpr, d_rho, sizeof(double), cudaMemcpyDeviceToHost));
            double dpr = mpi_reduce_sum(grid, local_dpr);
            
            if (fabs(dpr) < 1e-30) break;  // 避免除零
            
            // alpha
            CTYPE alpha = (CTYPE)(rho / dpr);
            
            // u = u + alpha * p; r = r - alpha * q
            cuda_cg_update(grid->d_u, grid->d_r, grid->d_p, grid->d_q, alpha, ndof, grid->stream);
            
            // 计算残差范数
            cuda_norm2(grid->d_r, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_rnorm;
            CUDA_CHECK(cudaMemcpy(&local_rnorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            double rnorm = sqrt(mpi_reduce_sum(grid, local_rnorm));
            
            relres = rnorm / bnorm;
            rho_old = rho;
            
            // 调试：在第一次优化迭代的前几次CG迭代时打印信息
            if (loop == 1 && cg_iter < 5 && grid->rank == 0 && verbose) {
                printf("DEBUG CG iter %d: relres=%.6e, rho=%.6e, alpha=%.6e, dpr=%.6e, rnorm=%.6e\n",
                       cg_iter, relres, rho, alpha, dpr, rnorm);
            }
        }
        
        // 调试：验证CG解的正确性
        if (loop == 1 && grid->rank == 0 && verbose) {
            // 计算 A*u
            CTYPE *d_Au;
            CUDA_CHECK(cudaMalloc(&d_Au, ndof * sizeof(CTYPE)));
            cuda_set_zero(d_Au, ndof, grid->stream);
            cuda_apply_stencil(grid->d_x, grid->d_u, d_Au, grid->d_ke,
                               grid->local_nelx, grid->nely, grid->nelz,
                               grid->wrapx, grid->wrapy, grid->wrapz,
                               E0, Emin, grid->stream);
            apply_boundary_conditions_stencil(grid, d_Au, grid->d_u);
            
            // 计算 ||A*u - f||
            cuda_axpy(-1.0f, grid->d_f, d_Au, ndof, grid->stream);
            double local_res_norm;
            cuda_norm2(d_Au, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_res_norm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            printf("DEBUG: ||A*u - f|| = %.6e\n", sqrt(local_res_norm));
            
            CUDA_CHECK(cudaFree(d_Au));
        }
        
        // 2. 计算柔度和灵敏度
        double local_compliance;
        cuda_compute_compliance_sensitivity(grid->d_x, grid->d_u, grid->d_dc, d_compliance,
                                            grid->d_ke, grid->local_nelx, grid->nely, grid->nelz,
                                            grid->wrapx, grid->wrapy, grid->wrapz,
                                            E0, Emin, grid->stream);
        CUDA_CHECK(cudaStreamSynchronize(grid->stream));
        CUDA_CHECK(cudaMemcpy(&local_compliance, d_compliance, sizeof(double), cudaMemcpyDeviceToHost));
        double compliance = mpi_reduce_sum(grid, local_compliance);
        
        // 调试：在第一次迭代时打印位移场信息
        if (loop == 1 && grid->rank == 0 && verbose) {
            // 打印位移场的范数
            double local_unorm;
            cuda_norm2(grid->d_u, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_unorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            printf("DEBUG: ||u|| = %.6e\n", sqrt(local_unorm));
            
            // 打印载荷位置的位移
            STYPE *h_u = (STYPE*)malloc(ndof * sizeof(STYPE));
            CUDA_CHECK(cudaMemcpy(h_u, grid->d_u, ndof * sizeof(STYPE), cudaMemcpyDeviceToHost));
            
            // 检查NaN值和极大值
            int nan_count = 0;
            int inf_count = 0;
            double max_abs = 0.0;
            for (uint64_t i = 0; i < ndof; i++) {
                if (isnan(h_u[i])) nan_count++;
                if (isinf(h_u[i])) inf_count++;
                if (fabs(h_u[i]) > max_abs) max_abs = fabs(h_u[i]);
            }
            printf("DEBUG: NaN count in u: %d, Inf count: %d, max|u|: %.6e\n", nan_count, inf_count, max_abs);
            
            // 手动计算||u||
            double manual_unorm = 0.0;
            for (uint64_t i = 0; i < ndof; i++) {
                manual_unorm += (double)h_u[i] * (double)h_u[i];
            }
            printf("DEBUG: ||u|| (manual) = %.6e\n", sqrt(manual_unorm));
            
            uint32_t i_load = grid->local_nelx;
            uint32_t k_load = 1;
            uint32_t j_load = grid->nely / 2 + 1;
            uint64_t nidx_load = i_load * grid->wrapy * grid->wrapz + k_load * grid->wrapy + j_load;
            printf("DEBUG: u at load point (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_load, j_load, k_load,
                   h_u[3*nidx_load+0], h_u[3*nidx_load+1], h_u[3*nidx_load+2]);
            
            // 打印边界点的位移
            uint32_t i_bc = 1;
            uint32_t k_bc = grid->nelz / 2 + 1;
            uint32_t j_bc = grid->nely / 2 + 1;
            uint64_t nidx_bc = i_bc * grid->wrapy * grid->wrapz + k_bc * grid->wrapy + j_bc;
            printf("DEBUG: u at BC point (%u,%u,%u): (%.6e, %.6e, %.6e)\n",
                   i_bc, j_bc, k_bc,
                   h_u[3*nidx_bc+0], h_u[3*nidx_bc+1], h_u[3*nidx_bc+2]);
            
            // 计算 f^T * u
            double fTu = 0.0;
            CTYPE *h_f_debug = (CTYPE*)malloc(ndof * sizeof(CTYPE));
            CUDA_CHECK(cudaMemcpy(h_f_debug, grid->d_f, ndof * sizeof(CTYPE), cudaMemcpyDeviceToHost));
            for (uint64_t i = 0; i < ndof; i++) {
                if (!isnan(h_f_debug[i]) && !isnan(h_u[i])) {
                    fTu += h_f_debug[i] * h_u[i];
                }
            }
            printf("DEBUG: f^T * u = %.6e (should equal compliance)\n", fTu);
            printf("DEBUG: compliance = %.6e\n", compliance);
            
            free(h_u);
            free(h_f_debug);
        }
        
        // 3. 密度更新（OC方法）
        // 先将灵敏度复制到主机进行滤波
        DTYPE *h_dc = (DTYPE*)malloc(nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(h_dc, grid->d_dc, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
        
        // 应用密度滤波梯度
        apply_density_filter_gradient_mpi(grid, rmin, h_dc);
        CUDA_CHECK(cudaMemcpy(grid->d_dc, h_dc, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
        
        // 二分法求拉格朗日乘子
        DTYPE l1 = 0.0f, l2 = 1e9f;
        double vol = 0.0;
        uint64_t local_valid_nelem = (uint64_t)grid->local_nelx * grid->nely * grid->nelz;
        uint64_t total_nelem = (uint64_t)mpi_reduce_sum(grid, (double)local_valid_nelem);
        
        while ((l2 - l1) / (l1 + l2) > 1e-3f) {
            DTYPE lmid = 0.5f * (l1 + l2);
            
            cuda_oc_update(grid->d_x, grid->d_xnew, grid->d_dc, grid->d_dv,
                           lmid, move, grid->local_nelx, grid->nely, grid->nelz,
                           grid->wrapx, grid->wrapy, grid->wrapz, grid->stream);
            
            // 计算体积
            cuda_compute_volume(grid->d_xnew, d_volume,
                                grid->local_nelx, grid->nely, grid->nelz,
                                grid->wrapx, grid->wrapy, grid->wrapz, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_vol;
            CUDA_CHECK(cudaMemcpy(&local_vol, d_volume, sizeof(double), cudaMemcpyDeviceToHost));
            vol = mpi_reduce_sum(grid, local_vol) / total_nelem;
            
            if (vol > volfrac) {
                l1 = lmid;
            } else {
                l2 = lmid;
            }
        }
        
        // 将xnew复制到主机进行滤波
        DTYPE *h_xnew = (DTYPE*)malloc(nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(h_xtmp, grid->d_xnew, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
        
        // 应用密度滤波
        apply_density_filter_mpi(grid, rmin, h_xtmp, h_xnew);
        
        // 计算变化量
        CUDA_CHECK(cudaMemcpy(h_x, grid->d_x, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
        
        double local_change = 0.0;
        for (uint32_t i = 1; i <= grid->local_nelx; i++) {
            for (uint32_t k = 1; k <= grid->nelz; k++) {
                for (uint32_t j = 1; j <= grid->nely; j++) {
                    uint64_t idx = i * (grid->wrapy - 1) * (grid->wrapz - 1) + 
                                   k * (grid->wrapy - 1) + j;
                    double diff = fabs(h_xnew[idx] - h_x[idx]);
                    if (diff > local_change) local_change = diff;
                }
            }
        }
        change = (DTYPE)mpi_reduce_max(grid, local_change);
        
        // 更新密度（复制滤波后的结果）
        memcpy(h_x, h_xnew, nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(grid->d_x, h_x, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
        
        free(h_xnew);
        free(h_dc);
        
        // 输出
        if (grid->rank == 0 && verbose) {
            printf("It.:%4d Obj.:%.3e Vol.:%.3f ch.:%.2f relres:%.2e iters:%4d time:%.1f\n",
                   loop, compliance, vol, change, relres, cg_iter, MPI_Wtime() - start_time);
        }
    }
    
    // 输出最终结果
    if (grid->rank == 0) {
        printf("\n# Iterations | Objective | Volume | Wall time\n");
        printf("%12d   %.3e   %.3f   %.1f\n",
               loop, 0.0, volfrac, MPI_Wtime() - start_time);
    }
    
    // 清理
    free(h_x);
    free(h_xtmp);
    free(h_f);
    free(h_dv);
    free(h_ke);
    CUDA_CHECK(cudaFree(d_compliance));
    CUDA_CHECK(cudaFree(d_volume));
    CUDA_CHECK(cudaFree(d_rnorm));
    CUDA_CHECK(cudaFree(d_rho));
}

// 应用边界条件（固定x=0处的所有自由度）
void apply_boundary_conditions(MPICudaGrid *grid, CTYPE *d_vec) {
    // 只有第一个进程需要处理边界条件
    if (grid->left_rank >= 0) return;
    
    // 使用CUDA核函数处理边界条件
    // 注意：这里d_vec既是输入也是输出，所以out[idx] = in[idx]实际上不改变值
    // 但在矩阵-向量乘法后调用时，这会将固定自由度的输出设置为输入值
    cuda_apply_boundary_conditions(d_vec, d_vec,
                                   grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz,
                                   grid->stream);
}

// 应用边界条件到矩阵-向量乘法结果
void apply_boundary_conditions_stencil(MPICudaGrid *grid, CTYPE *d_out, const CTYPE *d_in) {
    // 只有第一个进程需要处理边界条件
    if (grid->left_rank >= 0) return;
    
    cuda_apply_boundary_conditions(d_out, d_in,
                                   grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz,
                                   grid->stream);
}

// MPI版本的密度滤波
void apply_density_filter_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_in, DTYPE *h_out) {
    uint32_t nelx = grid->local_nelx;
    uint32_t nely = grid->nely;
    uint32_t nelz = grid->nelz;
    uint32_t elWrapy = grid->wrapy - 1;
    uint32_t elWrapz = grid->wrapz - 1;
    
    int ceil_rmin = (int)ceil(rmin);
    
    // 简化实现：只处理本地数据，不考虑跨进程的滤波
    // 完整实现需要MPI通信来获取邻居进程的数据
    
    for (uint32_t i1 = 1; i1 <= nelx; i1++) {
        for (uint32_t k1 = 1; k1 <= nelz; k1++) {
            for (uint32_t j1 = 1; j1 <= nely; j1++) {
                uint64_t e1 = i1 * elWrapy * elWrapz + k1 * elWrapy + j1;
                
                h_out[e1] = 0.0f;
                DTYPE unityScale = 0.0f;
                
                uint32_t i2max = (i1 + ceil_rmin + 1 <= nelx + 1) ? i1 + ceil_rmin + 1 : nelx + 1;
                uint32_t i2min = (i1 > ceil_rmin) ? i1 - ceil_rmin + 1 : 1;
                
                for (uint32_t i2 = i2min; i2 < i2max; i2++) {
                    uint32_t k2max = (k1 + ceil_rmin + 1 <= nelz + 1) ? k1 + ceil_rmin + 1 : nelz + 1;
                    uint32_t k2min = (k1 > ceil_rmin) ? k1 - ceil_rmin + 1 : 1;
                    
                    for (uint32_t k2 = k2min; k2 < k2max; k2++) {
                        uint32_t j2max = (j1 + ceil_rmin + 1 <= nely + 1) ? j1 + ceil_rmin + 1 : nely + 1;
                        uint32_t j2min = (j1 > ceil_rmin) ? j1 - ceil_rmin + 1 : 1;
                        
                        for (uint32_t j2 = j2min; j2 < j2max; j2++) {
                            uint64_t e2 = i2 * elWrapy * elWrapz + k2 * elWrapy + j2;
                            
                            DTYPE dist = sqrt((float)((i1-i2)*(i1-i2) + (j1-j2)*(j1-j2) + (k1-k2)*(k1-k2)));
                            DTYPE filterWeight = (rmin - dist > 0.0f) ? rmin - dist : 0.0f;
                            
                            h_out[e1] += filterWeight * h_in[e2];
                            unityScale += filterWeight;
                        }
                    }
                }
                
                if (unityScale > 0.0f) {
                    h_out[e1] /= unityScale;
                }
            }
        }
    }
}

// MPI版本的密度滤波梯度
void apply_density_filter_gradient_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_v) {
    uint32_t nelx = grid->local_nelx;
    uint32_t nely = grid->nely;
    uint32_t nelz = grid->nelz;
    uint32_t elWrapy = grid->wrapy - 1;
    uint32_t elWrapz = grid->wrapz - 1;
    uint64_t nelem = grid->local_nelem;
    
    int ceil_rmin = (int)ceil(rmin);
    
    DTYPE *tmp = (DTYPE*)calloc(nelem, sizeof(DTYPE));
    
    // 第一步：v / Hs
    for (uint32_t i1 = 1; i1 <= nelx; i1++) {
        for (uint32_t k1 = 1; k1 <= nelz; k1++) {
            for (uint32_t j1 = 1; j1 <= nely; j1++) {
                uint64_t e1 = i1 * elWrapy * elWrapz + k1 * elWrapy + j1;
                
                DTYPE unityScale = 0.0f;
                
                uint32_t i2max = (i1 + ceil_rmin + 1 <= nelx + 1) ? i1 + ceil_rmin + 1 : nelx + 1;
                uint32_t i2min = (i1 > ceil_rmin) ? i1 - ceil_rmin + 1 : 1;
                
                for (uint32_t i2 = i2min; i2 < i2max; i2++) {
                    uint32_t k2max = (k1 + ceil_rmin + 1 <= nelz + 1) ? k1 + ceil_rmin + 1 : nelz + 1;
                    uint32_t k2min = (k1 > ceil_rmin) ? k1 - ceil_rmin + 1 : 1;
                    
                    for (uint32_t k2 = k2min; k2 < k2max; k2++) {
                        uint32_t j2max = (j1 + ceil_rmin + 1 <= nely + 1) ? j1 + ceil_rmin + 1 : nely + 1;
                        uint32_t j2min = (j1 > ceil_rmin) ? j1 - ceil_rmin + 1 : 1;
                        
                        for (uint32_t j2 = j2min; j2 < j2max; j2++) {
                            DTYPE dist = sqrt((float)((i1-i2)*(i1-i2) + (j1-j2)*(j1-j2) + (k1-k2)*(k1-k2)));
                            DTYPE filterWeight = (rmin - dist > 0.0f) ? rmin - dist : 0.0f;
                            unityScale += filterWeight;
                        }
                    }
                }
                
                if (unityScale > 0.0f) {
                    tmp[e1] = h_v[e1] / unityScale;
                }
            }
        }
    }
    
    // 第二步：H * tmp
    for (uint32_t i1 = 1; i1 <= nelx; i1++) {
        for (uint32_t k1 = 1; k1 <= nelz; k1++) {
            for (uint32_t j1 = 1; j1 <= nely; j1++) {
                uint64_t e1 = i1 * elWrapy * elWrapz + k1 * elWrapy + j1;
                
                h_v[e1] = 0.0f;
                
                uint32_t i2max = (i1 + ceil_rmin + 1 <= nelx + 1) ? i1 + ceil_rmin + 1 : nelx + 1;
                uint32_t i2min = (i1 > ceil_rmin) ? i1 - ceil_rmin + 1 : 1;
                
                for (uint32_t i2 = i2min; i2 < i2max; i2++) {
                    uint32_t k2max = (k1 + ceil_rmin + 1 <= nelz + 1) ? k1 + ceil_rmin + 1 : nelz + 1;
                    uint32_t k2min = (k1 > ceil_rmin) ? k1 - ceil_rmin + 1 : 1;
                    
                    for (uint32_t k2 = k2min; k2 < k2max; k2++) {
                        uint32_t j2max = (j1 + ceil_rmin + 1 <= nely + 1) ? j1 + ceil_rmin + 1 : nely + 1;
                        uint32_t j2min = (j1 > ceil_rmin) ? j1 - ceil_rmin + 1 : 1;
                        
                        for (uint32_t j2 = j2min; j2 < j2max; j2++) {
                            uint64_t e2 = i2 * elWrapy * elWrapz + k2 * elWrapy + j2;
                            
                            DTYPE dist = sqrt((float)((i1-i2)*(i1-i2) + (j1-j2)*(j1-j2) + (k1-k2)*(k1-k2)));
                            DTYPE filterWeight = (rmin - dist > 0.0f) ? rmin - dist : 0.0f;
                            
                            h_v[e1] += filterWeight * tmp[e2];
                        }
                    }
                }
            }
        }
    }
    
    free(tmp);
}
