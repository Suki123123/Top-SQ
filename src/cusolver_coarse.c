/**
 * @file cusolver_coarse.c
 * @brief cuSOLVER粗网格求解器实现
 * 
 * 使用cuSOLVER的Host版本API进行稀疏Cholesky分解
 * 这样可以与OpenMP target offloading代码共存
 */

#include "../include/cusolver_coarse.h"

#ifdef USE_CUSOLVER

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// 初始化
// ============================================================================

void initCuSolverCoarse(CuSolverCoarseData *solver, 
                        int nrows, int nnz,
                        const int *h_csrRowPtr,
                        const int *h_csrColInd)
{
    printf("[cuSOLVER] Initializing coarse solver: %d rows, %d nnz\n", nrows, nnz);
    
    solver->nrows = nrows;
    solver->nnz = nnz;
    solver->reorder = 1;  // 1 = symrcm (对称逆Cuthill-McKee排序)
    solver->singularity = -1;
    
    // 创建cuSOLVER句柄
    CUSOLVER_CHECK(cusolverSpCreate(&solver->cusolverHandle));
    
    // 创建矩阵描述符
    CUSPARSE_CHECK(cusparseCreateMatDescr(&solver->descrA));
    CUSPARSE_CHECK(cusparseSetMatType(solver->descrA, CUSPARSE_MATRIX_TYPE_SYMMETRIC));
    CUSPARSE_CHECK(cusparseSetMatIndexBase(solver->descrA, CUSPARSE_INDEX_BASE_ZERO));
    CUSPARSE_CHECK(cusparseSetMatFillMode(solver->descrA, CUSPARSE_FILL_MODE_LOWER));
    CUSPARSE_CHECK(cusparseSetMatDiagType(solver->descrA, CUSPARSE_DIAG_TYPE_NON_UNIT));
    
    // 分配主机内存
    solver->h_csrRowPtr = (int*)malloc((nrows + 1) * sizeof(int));
    solver->h_csrColInd = (int*)malloc(nnz * sizeof(int));
    solver->h_csrVal = (double*)malloc(nnz * sizeof(double));
    solver->h_b = (double*)malloc(nrows * sizeof(double));
    solver->h_x = (double*)malloc(nrows * sizeof(double));
    
    // 复制稀疏模式
    memcpy(solver->h_csrRowPtr, h_csrRowPtr, (nrows + 1) * sizeof(int));
    memcpy(solver->h_csrColInd, h_csrColInd, nnz * sizeof(int));
    
    printf("[cuSOLVER] Initialization complete\n");
}

// ============================================================================
// 清理
// ============================================================================

void freeCuSolverCoarse(CuSolverCoarseData *solver)
{
    printf("[cuSOLVER] Freeing coarse solver resources\n");
    
    // 释放主机内存
    if (solver->h_csrRowPtr) free(solver->h_csrRowPtr);
    if (solver->h_csrColInd) free(solver->h_csrColInd);
    if (solver->h_csrVal) free(solver->h_csrVal);
    if (solver->h_b) free(solver->h_b);
    if (solver->h_x) free(solver->h_x);
    
    // 销毁描述符和句柄
    if (solver->descrA) cusparseDestroyMatDescr(solver->descrA);
    if (solver->cusolverHandle) cusolverSpDestroy(solver->cusolverHandle);
}

// ============================================================================
// 更新矩阵数值
// ============================================================================

void updateCuSolverCoarseValues(CuSolverCoarseData *solver,
                                const double *h_csrVal)
{
    memcpy(solver->h_csrVal, h_csrVal, solver->nnz * sizeof(double));
}

// ============================================================================
// 求解
// ============================================================================

void solveCuSolverCoarse(CuSolverCoarseData *solver,
                         const double *h_b,
                         double *h_x)
{
    // 复制右端项
    memcpy(solver->h_b, h_b, solver->nrows * sizeof(double));
    
    // 使用cusolverSpDcsrlsvcholHost求解
    // 这个函数在主机端执行，但使用GPU加速的算法
    CUSOLVER_CHECK(cusolverSpDcsrlsvcholHost(
        solver->cusolverHandle,
        solver->nrows,
        solver->nnz,
        solver->descrA,
        solver->h_csrVal,
        solver->h_csrRowPtr,
        solver->h_csrColInd,
        solver->h_b,
        1e-14,  // 容差
        solver->reorder,
        solver->h_x,
        &solver->singularity
    ));
    
    if (solver->singularity >= 0) {
        fprintf(stderr, "[cuSOLVER] Warning: Matrix is singular at row %d\n", 
                solver->singularity);
    }
    
    // 复制解
    memcpy(h_x, solver->h_x, solver->nrows * sizeof(double));
}

#endif // USE_CUSOLVER
