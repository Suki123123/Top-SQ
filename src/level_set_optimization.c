/**
 * @file level_set_optimization.c
 * @brief 参数化水平集拓扑优化主程序
 */

#include "../include/stencil_optimization.h"
#include "../include/stencil_grid_utility.h"
#include "../include/stencil_methods.h"
#include "../include/stencil_solvers.h"
#include "../include/gpu_grid.h"
#include "../include/gpu_methods.h"
#include "../include/level_set.h"

#include <omp.h>

/**
 * @brief 参数化水平集拓扑优化主函数
 */
void top3d_level_set(const uint_fast32_t nelx, const uint_fast32_t nely,
                     const uint_fast32_t nelz, const DTYPE volfrac, 
                     const uint_fast32_t nl, const float cgtol,
                     const uint_fast32_t verbose,
                     const uint_fast32_t write_result,
                     const uint_fast32_t max_iterations) {

    printf("=== Parameterized Level Set Topology Optimization ===\n");
    printf("Grid: %lu x %lu x %lu, Target volume: %.2f%%\n", 
           nelx, nely, nelz, volfrac * 100);

    // 初始化网格上下文
    struct gridContext gridContext;
    gridContext.E0 = 1;
    gridContext.Emin = 1e-6;
    gridContext.nu = 0.3;
    gridContext.nelx = nelx;
    gridContext.nely = nely;
    gridContext.nelz = nelz;
    gridContext.penal = 3;
    gridContext.elementSizeX = 0.5;
    gridContext.elementSizeY = 0.5;
    gridContext.elementSizeZ = 0.5;

    const int allocate = 1;
    setupGC(&gridContext, nl, allocate);

    const uint_fast64_t nelem = (gridContext.wrapx - 1) *
                                (gridContext.wrapy - 1) * 
                                (gridContext.wrapz - 1);

    // 分配状态场
    CTYPE *F;
    STYPE *U;
    allocateZeroPaddedStateField(gridContext, 0, &F);
    allocateZeroPaddedStateField_STYPE(gridContext, 0, &U);

    // 设置载荷（悬臂梁）
    #pragma omp parallel for
    for (int j = 1; j < gridContext.nely + 2; j++) {
        const int i = gridContext.nelx;
        const int k = 1;
        const uint_fast32_t nidx =
            i * gridContext.wrapy * gridContext.wrapz + 
            gridContext.wrapy * k + j;
        F[3 * nidx + 2] = -1.0;
    }
    F[3 * (gridContext.nelx * gridContext.wrapy * gridContext.wrapz +
           gridContext.wrapy + 1) + 2] = -0.5;
    F[3 * (gridContext.nelx * gridContext.wrapy * gridContext.wrapz +
           gridContext.wrapy + (gridContext.nely + 1)) + 2] = -0.5;

    // 分配设计变量数组
    DTYPE *x = malloc(sizeof(DTYPE) * nelem);      // 等效密度
    DTYPE *phi = malloc(sizeof(DTYPE) * nelem);    // 水平集函数
    DTYPE *dc = malloc(sizeof(DTYPE) * nelem);     // 柔度敏度
    DTYPE *dv = malloc(sizeof(DTYPE) * nelem);     // 体积敏度（单元级）
    DTYPE *xtmp = malloc(sizeof(DTYPE) * nelem);
    DTYPE *xnew = malloc(sizeof(DTYPE) * nelem);

    // 初始化水平集
    LevelSetConfig ls_config = get_default_ls_config();
    ls_config.rbf_spacing = 4;
    ls_config.rbf_radius = 6.0;
    ls_config.beta_init = 1.0;
    ls_config.beta_max = 64.0;
    
    LevelSetData ls_data;
    init_level_set_data(&ls_data, nelx, nely, nelz, &ls_config);
    
    printf("[LevelSet] RBF grid: %d x %d x %d = %d control points\n",
           ls_data.num_rbf_x, ls_data.num_rbf_y, ls_data.num_rbf_z,
           ls_data.num_rbf_total);

    // 分配RBF敏度数组
    DTYPE *dalpha = malloc(sizeof(DTYPE) * ls_data.num_rbf_total);
    DTYPE *dvalpha = malloc(sizeof(DTYPE) * ls_data.num_rbf_total);

    // 初始化alpha使体积接近目标
    DTYPE beta = ls_config.beta_init;
    initialize_alpha_for_volume(&ls_data, &gridContext, phi, x, volfrac, beta);

    // 初始化dv为1（用于兼容现有代码）
    #pragma omp parallel for
    for (uint_fast64_t i = 0; i < nelem; i++) {
        dv[i] = 1.0;
        xtmp[i] = x[i];
        xnew[i] = x[i];
    }

    // 分配求解器内存
    solver_ptrs solverData;
    allocateSolverData(gridContext, nl, &solverData);
    #ifdef USE_CHOLMOD
    initializeCholmod(gridContext, nl - 1, &solverData.bottomSolver,
                      solverData.coarseMatrices[nl - 1]);
    #endif

    // 初始化GPU
    if (verbose > 0) {
        printf("OpenMP enabled with %d threads and %d devices.\n",
               omp_get_max_threads(), omp_get_num_devices());
    }

    const int num_devices = omp_get_num_devices();
    gpuGrid gpu_grid = init_gpu_grid(&gridContext, nl, num_devices,
                                     x, xtmp, xnew, dv, dc, F, U, &solverData);
    target_enter_data(&gpu_grid, nl);

    // 优化循环
    const double start_wtime = omp_get_wtime();
    double cpu_time = 0.0;
    unsigned int loop = 0;
    float change = 1.0;
    DTYPE c = 0.0;
    DTYPE vol = 0.0;
    
    // MMA参数
    DTYPE move = 0.2;             // 移动限制
    
    // Beta延续参数
    int beta_update_interval = max_iterations / ls_config.continuation_steps;
    if (beta_update_interval < 5) beta_update_interval = 5;

    printf("\n--- Starting optimization loop ---\n");

    while ((change > 1e-3) && (loop < max_iterations)) {
        loop++;

        // 1. 从alpha计算phi和密度x
        double time = omp_get_wtime();
        compute_phi_from_alpha(&ls_data, &gridContext, phi);
        compute_density_from_phi(phi, x, &gridContext, beta);
        
        // 复制到xtmp用于GPU
        #pragma omp parallel for
        for (uint_fast64_t i = 0; i < nelem; i++) {
            xtmp[i] = x[i];
        }
        cpu_time += omp_get_wtime() - time;

        // 2. 求解有限元
        int cgiter;
        float cgres;
        const int nswp = 5;
        
        time = omp_get_wtime();
        solveStateMG_halo(&gpu_grid, gridContext, x, nswp, nl, cgtol, 
                          &solverData, &cgiter, &cgres, F, U, verbose, &cpu_time);
        if (verbose == 2) {
            printf("\tFEM solve took %.2lf seconds\n", omp_get_wtime() - time);
        }

        // 3. 计算柔度和敏度
        time = omp_get_wtime();
        getComplianceAndSensetivity_halo_gpu(&gpu_grid, &c);
        
        #pragma omp parallel num_threads(gpu_grid.num_targets)
        {
            gpuNode *node = &(gpu_grid.targets[omp_get_thread_num()]);
            UPDATE_X_FROM(node, dc)
        }
        if (verbose == 2) {
            printf("\tSensitivity took %.2lf seconds\n", omp_get_wtime() - time);
        }

        // 4. 计算RBF系数的敏度（链式法则）
        time = omp_get_wtime();
        compute_alpha_sensitivity(&ls_data, &gridContext, phi, dc, dalpha, beta);
        compute_volume_sensitivity(&ls_data, &gridContext, phi, dvalpha, beta);
        cpu_time += omp_get_wtime() - time;

        // 5. 计算当前体积
        vol = compute_volume_fraction(x, &gridContext);

        // 6. 投影梯度下降更新alpha
        time = omp_get_wtime();
        DTYPE alpha_change;
        projected_gradient_update_alpha(&ls_data, dalpha, dvalpha, volfrac, vol, move, &alpha_change);
        change = alpha_change;
        cpu_time += omp_get_wtime() - time;

        // 7. 更新GPU数据
        #pragma omp parallel num_threads(gpu_grid.num_targets)
        {
            gpuNode *node = &(gpu_grid.targets[omp_get_thread_num()]);
            UPDATE_X_TO(node, x)
        }

        // 8. Beta延续
        if (loop % beta_update_interval == 0 && beta < ls_config.beta_max) {
            beta = MIN(beta * 2.0, ls_config.beta_max);
            printf("[LevelSet] Beta updated to %.1f\n", beta);
        }

        // 输出
        if (verbose > 0) {
            printf("It.:%4i Obj.:%6.3e Vol.:%6.3f ch.:%5.3f beta:%5.1f "
                   "relres:%4.2e iters:%4i time:%6.3f\n",
                   loop, c, vol, change, beta, cgres, cgiter, 
                   omp_get_wtime() - start_wtime);
        }
    }

    // 输出结果
    printf("\n=== Optimization Complete ===\n");
    printf("# Iterations | Domain size | Objective | Volume | Wall time | "
           "RBF points | Beta\n");
    printf("%12d   %11lu   %9.3e   %6.3f   %9.3f   %10d   %5.1f\n",
           loop, nelx*nely*nelz, c, vol, omp_get_wtime() - start_wtime,
           ls_data.num_rbf_total, beta);

    // 清理GPU
    target_exit_data(&gpu_grid, nl);
    free_gpu_grid(&gpu_grid);

    // 保存结果
    if (write_result) {
        char name1[60];
        snprintf(name1, 60, "out_ls_%lu_%lu_%lu.vtu", nelx, nely, nelz);
        writeDensityVtkFile(nelx, nely, nelz, x, name1);
        printf("Saved result to file %s.\n", name1);
    }

    // 释放内存
    free_level_set_data(&ls_data);
    free(dalpha);
    free(dvalpha);
    free(x);
    free(phi);
    free(dc);
    free(dv);
    free(xtmp);
    free(xnew);
    free(F);
    free(U);
    freeSolverData(&solverData, nl);
    freeGC(&gridContext, nl);
}
