/**
 * MPI + CUDA 多GPU拓扑优化主程序 (V2 - 带V-cycle预条件器)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include "../include/mpi_cuda_grid.h"
#include "../include/cuda_kernels.h"
#include "../include/local_matrix.h"

// cuSOLVER粗网格求解器
extern void init_cusolver_coarse(int ndof);
extern void free_cusolver_coarse(void);
extern void solve_coarse_direct(MPICudaGrid *grid, int level,
                                const DTYPE *d_x, const MTYPE *d_ke,
                                const CTYPE *d_rhs, CTYPE *d_sol,
                                MTYPE E0, MTYPE Emin);

// 全局材料参数
static MTYPE g_E0 = 1.0;
static MTYPE g_Emin = 1e-6;

// 前向声明
void apply_boundary_conditions_stencil(MPICudaGrid *grid, CTYPE *d_out, const CTYPE *d_in);
void apply_density_filter_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_in, DTYPE *h_out);
void apply_density_filter_gradient_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_v);

// V-cycle预条件器
void vcycle_preconditioner(MPICudaGrid *grid, int num_levels, int nswp, CTYPE omega) {
    // 下行：从细网格到粗网格
    for (int l = 0; l < num_levels; l++) {
        MGLevel *mg = &grid->mg_levels[l];
        uint64_t ndof = (l == 0) ? grid->local_ndof : mg->ndof;
        CTYPE *d_r = (l == 0) ? grid->d_r : mg->d_r;
        CTYPE *d_z = (l == 0) ? grid->d_z : mg->d_z;
        CTYPE *d_d = (l == 0) ? grid->d_d : mg->d_d;
        MTYPE *d_invD = (l == 0) ? grid->d_invD : mg->d_invD;
        
        uint32_t nelx = (l == 0) ? grid->local_nelx : mg->nelx;
        uint32_t nely = (l == 0) ? grid->nely : mg->nely;
        uint32_t nelz = (l == 0) ? grid->nelz : mg->nelz;
        uint32_t wrapx = (l == 0) ? grid->wrapx : mg->wrapx;
        uint32_t wrapy = (l == 0) ? grid->wrapy : mg->wrapy;
        uint32_t wrapz = (l == 0) ? grid->wrapz : mg->wrapz;
        
        // 初始化z=0
        cuda_set_zero(d_z, ndof, grid->stream);
        
        if (l < num_levels - 1) {
            // 非最粗层：Jacobi平滑
            for (int s = 0; s < nswp; s++) {
                cuda_apply_stencil(grid->d_x, d_z, d_d, grid->d_ke,
                                   nelx, nely, nelz, wrapx, wrapy, wrapz,
                                   g_E0, g_Emin, grid->stream);
                
                if (l == 0 && grid->left_rank < 0) {
                    cuda_apply_boundary_conditions(d_d, d_z, nely, nelz,
                                                   wrapx, wrapy, wrapz, grid->stream);
                }
                
                cuda_jacobi_update(d_invD, d_r, d_d, d_z, omega, ndof, grid->stream);
                exchange_halo(grid, d_z, l);
            }
            
            // 计算残差: d = A*z
            cuda_apply_stencil(grid->d_x, d_z, d_d, grid->d_ke,
                               nelx, nely, nelz, wrapx, wrapy, wrapz,
                               g_E0, g_Emin, grid->stream);
            
            if (l == 0 && grid->left_rank < 0) {
                cuda_apply_boundary_conditions(d_d, d_z, nely, nelz,
                                               wrapx, wrapy, wrapz, grid->stream);
            }
            
            // d = r - d (残差)
            cuda_axpy(-1.0f, d_r, d_d, ndof, grid->stream);
            cuda_scale(-1.0f, d_d, ndof, grid->stream);
            
            // 限制到粗网格
            MGLevel *mg_coarse = &grid->mg_levels[l + 1];
            cuda_restrict(d_d, mg_coarse->d_r,
                          nelx, nely, nelz, wrapx, wrapy, wrapz,
                          mg_coarse->wrapx, mg_coarse->wrapy, mg_coarse->wrapz,
                          grid->stream);
        } else {
            // 最粗层：直接求解或更多Jacobi迭代
            // 使用cuSOLVER直接求解
            solve_coarse_direct(grid, l, grid->d_x, grid->d_ke,
                                d_r, d_z, g_E0, g_Emin);
        }
    }
    
    // 上行：从粗网格到细网格
    for (int l = num_levels - 2; l >= 0; l--) {
        MGLevel *mg = &grid->mg_levels[l];
        MGLevel *mg_coarse = &grid->mg_levels[l + 1];
        
        uint64_t ndof = (l == 0) ? grid->local_ndof : mg->ndof;
        CTYPE *d_r = (l == 0) ? grid->d_r : mg->d_r;
        CTYPE *d_z = (l == 0) ? grid->d_z : mg->d_z;
        CTYPE *d_d = (l == 0) ? grid->d_d : mg->d_d;
        MTYPE *d_invD = (l == 0) ? grid->d_invD : mg->d_invD;
        
        uint32_t nelx = (l == 0) ? grid->local_nelx : mg->nelx;
        uint32_t nely = (l == 0) ? grid->nely : mg->nely;
        uint32_t nelz = (l == 0) ? grid->nelz : mg->nelz;
        uint32_t wrapx = (l == 0) ? grid->wrapx : mg->wrapx;
        uint32_t wrapy = (l == 0) ? grid->wrapy : mg->wrapy;
        uint32_t wrapz = (l == 0) ? grid->wrapz : mg->wrapz;
        
        // 延拓粗网格解到细网格
        cuda_prolongate(mg_coarse->d_z, d_z,
                        nelx, nely, nelz, wrapx, wrapy, wrapz,
                        mg_coarse->wrapx, mg_coarse->wrapy, mg_coarse->wrapz,
                        grid->stream);
        
        // 后平滑
        for (int s = 0; s < nswp; s++) {
            cuda_apply_stencil(grid->d_x, d_z, d_d, grid->d_ke,
                               nelx, nely, nelz, wrapx, wrapy, wrapz,
                               g_E0, g_Emin, grid->stream);
            
            if (l == 0 && grid->left_rank < 0) {
                cuda_apply_boundary_conditions(d_d, d_z, nely, nelz,
                                               wrapx, wrapy, wrapz, grid->stream);
            }
            
            cuda_jacobi_update(d_invD, d_r, d_d, d_z, omega, ndof, grid->stream);
            exchange_halo(grid, d_z, l);
        }
    }
}

void run_topology_optimization(MPICudaGrid *grid, DTYPE volfrac, DTYPE rmin, 
                                int max_iter, int verbose) {
    double start_time = MPI_Wtime();
    
    MTYPE nu = 0.3;
    
    uint64_t nelem = grid->local_nelem;
    uint64_t ndof = grid->local_ndof;
    
    // 分配主机内存
    DTYPE *h_x = (DTYPE*)malloc(nelem * sizeof(DTYPE));
    DTYPE *h_xtmp = (DTYPE*)malloc(nelem * sizeof(DTYPE));
    CTYPE *h_f = (CTYPE*)calloc(ndof, sizeof(CTYPE));
    
    // 初始化密度场
    for (uint64_t i = 0; i < nelem; i++) {
        h_x[i] = 0.0f;
        h_xtmp[i] = 0.0f;
    }
    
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
    
    // 设置载荷
    if (grid->right_rank < 0) {
        uint32_t i = grid->local_nelx;
        uint32_t k = 1;
        for (uint32_t j = 1; j <= grid->nely + 1; j++) {
            uint64_t nidx = i * grid->wrapy * grid->wrapz + k * grid->wrapy + j;
            h_f[3 * nidx + 2] = -1.0f;
        }
        uint64_t nidx1 = i * grid->wrapy * grid->wrapz + k * grid->wrapy + 1;
        uint64_t nidx2 = i * grid->wrapy * grid->wrapz + k * grid->wrapy + (grid->nely + 1);
        h_f[3 * nidx1 + 2] = -0.5f;
        h_f[3 * nidx2 + 2] = -0.5f;
    }
    
    CUDA_CHECK(cudaMemcpy(grid->d_x, h_x, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(grid->d_f, h_f, ndof * sizeof(CTYPE), cudaMemcpyHostToDevice));
    
    // 初始化dv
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
    apply_density_filter_gradient_mpi(grid, rmin, h_dv);
    CUDA_CHECK(cudaMemcpy(grid->d_dv, h_dv, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
    
    // 计算单元刚度矩阵
    MTYPE *h_ke = (MTYPE*)calloc(24 * 24, sizeof(MTYPE));
    getKEsubspace(h_ke, nu, 0);
    CUDA_CHECK(cudaMemcpy(grid->d_ke, h_ke, 24 * 24 * sizeof(MTYPE), cudaMemcpyHostToDevice));
    
    if (grid->rank == 0 && verbose) {
        printf("Element stiffness matrix computed (nu=%.2f)\n", nu);
    }
    
    // 分配标量
    double *d_compliance, *d_volume, *d_rnorm, *d_rho;
    CUDA_CHECK(cudaMalloc(&d_compliance, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_volume, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rnorm, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_rho, sizeof(double)));
    
    // 优化参数
    DTYPE move = 0.2f;
    int nswp = 5;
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
    
    while (change > 1e-2f && loop < max_iter) {
        loop++;
        
        // 1. 求解状态方程
        cuda_set_zero(grid->d_u, ndof, grid->stream);
        cuda_copy(grid->d_f, grid->d_r, ndof, grid->stream);
        
        // 组装对角线逆
        cuda_assemble_inv_diagonal(grid->d_x, grid->d_invD, grid->d_ke,
                                   grid->local_nelx, grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz,
                                   g_E0, g_Emin, grid->stream);
        
        if (grid->left_rank < 0) {
            cuda_set_boundary_inv_diagonal(grid->d_invD, grid->nely, grid->nelz,
                                           grid->wrapx, grid->wrapy, grid->wrapz,
                                           grid->stream);
        }
        
        // CG迭代
        double rho_old = 0.0;
        double bnorm = 0.0;
        
        cuda_norm2(grid->d_r, d_rnorm, ndof, grid->stream);
        CUDA_CHECK(cudaStreamSynchronize(grid->stream));
        double local_bnorm;
        CUDA_CHECK(cudaMemcpy(&local_bnorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
        bnorm = sqrt(mpi_reduce_sum(grid, local_bnorm));
        
        if (bnorm < 1e-12) bnorm = 1.0;
        
        int cg_iter;
        double relres = 1.0;
        
        for (cg_iter = 0; cg_iter < cg_max_iter && relres > cg_tol; cg_iter++) {
            // V-cycle预条件
            vcycle_preconditioner(grid, grid->num_levels, nswp, omega);
            
            // rho = r^T * z
            cuda_dot(grid->d_r, grid->d_z, d_rho, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_rho;
            CUDA_CHECK(cudaMemcpy(&local_rho, d_rho, sizeof(double), cudaMemcpyDeviceToHost));
            double rho = mpi_reduce_sum(grid, local_rho);
            
            CTYPE beta = (cg_iter == 0) ? 0.0f : (CTYPE)(rho / rho_old);
            
            cuda_p_equals_z_plus_beta_p(grid->d_p, grid->d_z, beta, ndof, grid->stream);
            exchange_halo(grid, grid->d_p, 0);
            
            // q = A * p
            cuda_apply_stencil(grid->d_x, grid->d_p, grid->d_q, grid->d_ke,
                               grid->local_nelx, grid->nely, grid->nelz,
                               grid->wrapx, grid->wrapy, grid->wrapz,
                               g_E0, g_Emin, grid->stream);
            
            apply_boundary_conditions_stencil(grid, grid->d_q, grid->d_p);
            
            // dpr = p^T * q
            double local_dpr;
            cuda_dot(grid->d_p, grid->d_q, d_rho, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            CUDA_CHECK(cudaMemcpy(&local_dpr, d_rho, sizeof(double), cudaMemcpyDeviceToHost));
            double dpr = mpi_reduce_sum(grid, local_dpr);
            
            if (fabs(dpr) < 1e-30) break;
            
            CTYPE alpha = (CTYPE)(rho / dpr);
            
            cuda_cg_update(grid->d_u, grid->d_r, grid->d_p, grid->d_q, alpha, ndof, grid->stream);
            
            cuda_norm2(grid->d_r, d_rnorm, ndof, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_rnorm;
            CUDA_CHECK(cudaMemcpy(&local_rnorm, d_rnorm, sizeof(double), cudaMemcpyDeviceToHost));
            double rnorm = sqrt(mpi_reduce_sum(grid, local_rnorm));
            
            relres = rnorm / bnorm;
            rho_old = rho;
        }
        
        // 2. 计算柔度和灵敏度
        double local_compliance;
        cuda_compute_compliance_sensitivity(grid->d_x, grid->d_u, grid->d_dc, d_compliance,
                                            grid->d_ke, grid->local_nelx, grid->nely, grid->nelz,
                                            grid->wrapx, grid->wrapy, grid->wrapz,
                                            g_E0, g_Emin, grid->stream);
        CUDA_CHECK(cudaStreamSynchronize(grid->stream));
        CUDA_CHECK(cudaMemcpy(&local_compliance, d_compliance, sizeof(double), cudaMemcpyDeviceToHost));
        double compliance = mpi_reduce_sum(grid, local_compliance);
        
        // 3. 密度更新
        DTYPE *h_dc = (DTYPE*)malloc(nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(h_dc, grid->d_dc, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
        apply_density_filter_gradient_mpi(grid, rmin, h_dc);
        CUDA_CHECK(cudaMemcpy(grid->d_dc, h_dc, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
        
        DTYPE l1 = 0.0f, l2 = 1e9f;
        double vol = 0.0;
        uint64_t local_valid_nelem = (uint64_t)grid->local_nelx * grid->nely * grid->nelz;
        uint64_t total_nelem = (uint64_t)mpi_reduce_sum(grid, (double)local_valid_nelem);
        
        while ((l2 - l1) / (l1 + l2) > 1e-3f) {
            DTYPE lmid = 0.5f * (l1 + l2);
            
            cuda_oc_update(grid->d_x, grid->d_xnew, grid->d_dc, grid->d_dv,
                           lmid, move, grid->local_nelx, grid->nely, grid->nelz,
                           grid->wrapx, grid->wrapy, grid->wrapz, grid->stream);
            
            cuda_compute_volume(grid->d_xnew, d_volume,
                                grid->local_nelx, grid->nely, grid->nelz,
                                grid->wrapx, grid->wrapy, grid->wrapz, grid->stream);
            CUDA_CHECK(cudaStreamSynchronize(grid->stream));
            double local_vol;
            CUDA_CHECK(cudaMemcpy(&local_vol, d_volume, sizeof(double), cudaMemcpyDeviceToHost));
            vol = mpi_reduce_sum(grid, local_vol) / total_nelem;
            
            if (vol > volfrac) l1 = lmid;
            else l2 = lmid;
        }
        
        DTYPE *h_xnew = (DTYPE*)malloc(nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(h_xtmp, grid->d_xnew, nelem * sizeof(DTYPE), cudaMemcpyDeviceToHost));
        apply_density_filter_mpi(grid, rmin, h_xtmp, h_xnew);
        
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
        
        memcpy(h_x, h_xnew, nelem * sizeof(DTYPE));
        CUDA_CHECK(cudaMemcpy(grid->d_x, h_x, nelem * sizeof(DTYPE), cudaMemcpyHostToDevice));
        
        free(h_xnew);
        free(h_dc);
        
        if (grid->rank == 0 && verbose) {
            printf("It.:%4d Obj.:%.3e Vol.:%.3f ch.:%.2f relres:%.2e iters:%4d time:%.1f\n",
                   loop, compliance, vol, change, relres, cg_iter, MPI_Wtime() - start_time);
        }
    }
    
    if (grid->rank == 0) {
        printf("\n# Iterations | Objective | Volume | Wall time\n");
        printf("%12d   %.3e   %.3f   %.1f\n",
               loop, 0.0, volfrac, MPI_Wtime() - start_time);
    }
    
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

void apply_boundary_conditions_stencil(MPICudaGrid *grid, CTYPE *d_out, const CTYPE *d_in) {
    if (grid->left_rank >= 0) return;
    cuda_apply_boundary_conditions(d_out, d_in, grid->nely, grid->nelz,
                                   grid->wrapx, grid->wrapy, grid->wrapz, grid->stream);
}


void apply_density_filter_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_in, DTYPE *h_out) {
    uint32_t nelx = grid->local_nelx;
    uint32_t nely = grid->nely;
    uint32_t nelz = grid->nelz;
    uint32_t elWrapy = grid->wrapy - 1;
    uint32_t elWrapz = grid->wrapz - 1;
    
    int ceil_rmin = (int)ceil(rmin);
    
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
                
                if (unityScale > 0.0f) h_out[e1] /= unityScale;
            }
        }
    }
}

void apply_density_filter_gradient_mpi(MPICudaGrid *grid, DTYPE rmin, DTYPE *h_v) {
    uint32_t nelx = grid->local_nelx;
    uint32_t nely = grid->nely;
    uint32_t nelz = grid->nelz;
    uint32_t elWrapy = grid->wrapy - 1;
    uint32_t elWrapz = grid->wrapz - 1;
    uint64_t nelem = grid->local_nelem;
    
    int ceil_rmin = (int)ceil(rmin);
    
    DTYPE *tmp = (DTYPE*)calloc(nelem, sizeof(DTYPE));
    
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
                
                if (unityScale > 0.0f) tmp[e1] = h_v[e1] / unityScale;
            }
        }
    }
    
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
    
    MPICudaGrid grid;
    mpi_cuda_init(&grid, argc, argv, nelx, nely, nelz, num_levels);
    
    run_topology_optimization(&grid, volfrac, rmin, max_iter, verbose);
    
    free_cusolver_coarse();
    mpi_cuda_finalize(&grid);
    
    return 0;
}
