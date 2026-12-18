#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>
#include "qwen4_abi.h"

#define Q4_SPEC_TABLE_CAP 1024u

enum {
    Q4_SPEC_QGEMM_BATCH_K         = 1u,
    Q4_SPEC_QGEMM_BATCH_K8        = 2u,
    Q4_SPEC_QGEMM_SIMD8X8         = 3u,
    Q4_SPEC_QGEMM_STEEL32X64      = 4u,
    Q4_SPEC_MOE_UNIQUE_GU         = 5u,
    Q4_SPEC_MOE_UNIQUE_GU_K8      = 6u,
    Q4_SPEC_MOE_UNIQUE_GU_SIMD8X8 = 7u,
    Q4_SPEC_MOE_UNIQUE_DOWN       = 8u,
    Q4_SPEC_MOE_UNIQUE_DOWN_K8    = 9u,
    Q4_SPEC_MOE_UNIQUE_DOWN_8X8   = 10u,
    Q4_SPEC_MOE_PF_GU_SMALL       = 11u,
    Q4_SPEC_MOE_PF_GU_SIMD8X8     = 12u,
    Q4_SPEC_MOE_PF_DOWN_SMALL     = 13u,
    Q4_SPEC_MOE_PF_DOWN_SIMD8X8   = 14u,
    Q4_SPEC_MOE_MACRO_GU          = 15u,
    Q4_SPEC_MOE_MACRO_DOWN        = 16u,
    Q4_SPEC_HC_DOWN_SILU          = 17u,
    Q4_SPEC_HC_DOWN_SILU_SIMD8X8  = 18u,
    Q4_SPEC_HC_UP_COLLAPSE        = 19u,
    Q4_SPEC_HC_UP_COLLAPSE_8X8    = 20u,
    Q4_SPEC_SHEXP_GU_FUSED        = 21u,
    Q4_SPEC_SHEXP_GU_SIMD8X8      = 22u,
    Q4_SPEC_SHEXP_DOWN_GATED      = 23u,
    Q4_SPEC_SHEXP_DOWN_SIMD8X8    = 24u,
    Q4_SPEC_QGEMM_TILE_M8_R8      = 25u,
    Q4_SPEC_QGEMM_TILE_M8_R16     = 26u,
    Q4_SPEC_QGEMM_TILE_M16_128    = 27u,
    Q4_SPEC_QGEMM_TILE_M16_256    = 28u,
};

typedef struct {
    uint64_t key;
    id<MTLComputePipelineState> pso;
} Q4PsoSpecEntry;

typedef struct {
    id<MTLDevice>                device;
    id<MTLCommandQueue>          queue;
    id<MTLLibrary>               library;
    id<MTLCommandBuffer>         active_cmd;
    id<MTLComputeCommandEncoder> active_enc;
    id<MTLCommandBuffer>         inflight_cmd;
    dispatch_semaphore_t         inflight_sem; // signalled by addCompletedHandler (0 CPU polling!)
    int                          in_concurrent_group;

    id<MTLComputePipelineState> pso_qgemm;
    id<MTLComputePipelineState> pso_gpu_router_invert;
    id<MTLComputePipelineState> pso_moe_unique_gate_up;
    id<MTLComputePipelineState> pso_moe_unique_down;
    id<MTLComputePipelineState> pso_gdn_rec;
    id<MTLComputePipelineState> pso_gdn_norm_gate;
    id<MTLComputePipelineState> pso_qsa_rope_kv;
    id<MTLComputePipelineState> pso_qsa_idx_pool_b4;
    id<MTLComputePipelineState> pso_qsa_indexer;
    id<MTLComputePipelineState> pso_fa4_qsa;
    id<MTLComputePipelineState> pso_fa4_qsa_gqa8;
    id<MTLComputePipelineState> pso_ple_gate_norm;
    id<MTLComputePipelineState> pso_ple_conv_ring;
    id<MTLComputePipelineState> pso_mtp_eh_prep;
    id<MTLComputePipelineState> pso_mtp_argmax;
    id<MTLComputePipelineState> pso_full_argmax;
    id<MTLComputePipelineState> pso_hc_combine;
    id<MTLComputePipelineState> pso_gdn_conv1d;
    id<MTLComputePipelineState> pso_gdn_l2_prep;
    id<MTLComputePipelineState> pso_copy_vec4;

    // Phase B2 Mega-Fusion PSOs
    id<MTLComputePipelineState> pso_hc_combine_snap_norm;
    id<MTLComputePipelineState> pso_hc_down_silu;
    id<MTLComputePipelineState> pso_hc_up_collapse;
    id<MTLComputePipelineState> pso_shexp_gu_fused;
    id<MTLComputePipelineState> pso_shexp_down_gated;

    // Phase B4 Hardware `simdgroup_matrix<half, 8, 8>` & VGPR-Split K8 + Phase B5 1-Pass CSR B=64 MoE PSOs
    id<MTLComputePipelineState> pso_qgemm_k8;
    id<MTLComputePipelineState> pso_qgemm_tile_m8_r8;
    id<MTLComputePipelineState> pso_qgemm_tile_m8_r16;
    id<MTLComputePipelineState> pso_qgemm_tile_m16_128;
    id<MTLComputePipelineState> pso_qgemm_tile_m16_256;
    id<MTLComputePipelineState> pso_qgemm_simd8x8;
    id<MTLComputePipelineState> pso_moe_unique_gate_up_k8;
    id<MTLComputePipelineState> pso_moe_unique_down_k8;
    id<MTLComputePipelineState> pso_gpu_router_b64;
    id<MTLComputePipelineState> pso_moe_prefill_gu_small_b64;
    id<MTLComputePipelineState> pso_moe_prefill_gu_simd8x8_b64;
    id<MTLComputePipelineState> pso_moe_prefill_down_small_b64;
    id<MTLComputePipelineState> pso_moe_prefill_down_simd8x8_b64;
    id<MTLComputePipelineState> pso_moe_gu_simd8x8;
    id<MTLComputePipelineState> pso_moe_down_simd8x8;

    // Phase C: Macro-Batch (`B <= 1024`) Double-Buffered Prefill MoE & Fused simd8x8 HC/ShExp PSOs
    id<MTLComputePipelineState> pso_moe_macro_gu;
    id<MTLComputePipelineState> pso_moe_macro_down;
    id<MTLComputePipelineState> pso_moe_macro_reduce;
    id<MTLComputePipelineState> pso_hc_down_silu_simd8x8;
    id<MTLComputePipelineState> pso_hc_up_collapse_simd8x8;
    id<MTLComputePipelineState> pso_shexp_gu_simd8x8;
    id<MTLComputePipelineState> pso_shexp_down_simd8x8;
    id<MTLComputePipelineState> pso_moe_macro_prep_x_half;
    id<MTLComputePipelineState> pso_gdn_rec_prefill;
    id<MTLComputePipelineState> pso_gdn_wy_prep;
    id<MTLComputePipelineState> pso_gdn_wy_scan;
    id<MTLComputePipelineState> pso_qsa_idx_score_simd8x8;

    // Phase C9/C12b: Steel `32x64` & `64x128 Q8_0` QGEMM + `float4 -> half4` Converter + Turbo `FP16` Accumulator PSOs
    id<MTLComputePipelineState> pso_convert_f32_to_half4;
    id<MTLComputePipelineState> pso_qgemm_steel_64x128_q8_0;
    id<MTLComputePipelineState> pso_qgemm_steel32x64;
    id<MTLComputePipelineState> pso_qgemm_steel32x64_fp16;
    id<MTLComputePipelineState> pso_moe_macro_gu_fp16;
    id<MTLComputePipelineState> pso_moe_macro_down_fp16;

    // Phase C11 (Pillar B): Full-Fidelity DFlash2 Metal GPU Block-8 Drafter PSOs
    id<MTLComputePipelineState> pso_hc_stream_mean;
    id<MTLComputePipelineState> pso_dflash2_rmsnorm;
    id<MTLComputePipelineState> pso_dflash2_conv_2tap;
    id<MTLComputePipelineState> pso_dflash2_inject_kv;
    id<MTLComputePipelineState> pso_dflash2_draft_qk;
    id<MTLComputePipelineState> pso_dflash2_swa_gqa;
    id<MTLComputePipelineState> pso_dflash2_silu_mul;
    id<MTLComputePipelineState> pso_dflash2_add_residual;
    id<MTLComputePipelineState> pso_dflash2_topk16;

    // Opt-in runtime toggle (`QWEN4_GDN_WY=1`) cached once at init (default uses faster rec_prefill)
    bool force_wy_prefill;

    // Unified Open-Addressing Function-Constant Specialization Cache (model-driven prewarm + O(1) lazy miss)
    Q4PsoSpecEntry spec_table[Q4_SPEC_TABLE_CAP];
} Qwen4MetalCtx;

typedef struct {
    id<MTLBuffer> buf;
} Qwen4MetalBuf;

static id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name) {
    MTLFunctionConstantValues * emptyFcv = [[MTLFunctionConstantValues alloc] init];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:emptyFcv error:&err];
    if (!fn) {
        NSLog(@"[Qwen4Metal] Missing Metal kernel function %@: %@", name, err);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        NSLog(@"[Qwen4Metal] Failed creating PSO for %@: %@", name, err);
        return nil;
    }
    return pso;
}

static id<MTLComputePipelineState> load_pso_fc1(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name, uint32_t fc0) {
    MTLFunctionConstantValues * fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static id<MTLComputePipelineState> load_pso_fc2(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name, uint32_t fc0, uint32_t fc1) {
    MTLFunctionConstantValues * fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
    [fcv setConstantValue:&fc1 type:MTLDataTypeUInt atIndex:1];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static id<MTLComputePipelineState> load_pso_fp16(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name, bool fp16_acc) {
    MTLFunctionConstantValues * fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&fp16_acc type:MTLDataTypeBool atIndex:2];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static id<MTLComputePipelineState> load_pso_fc1_fp16(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name, uint32_t fc0, bool fp16_acc) {
    MTLFunctionConstantValues * fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
    [fcv setConstantValue:&fp16_acc type:MTLDataTypeBool atIndex:2];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static id<MTLComputePipelineState> load_pso_fc2_fp16(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name, uint32_t fc0, uint32_t fc1, bool fp16_acc) {
    MTLFunctionConstantValues * fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&fc0 type:MTLDataTypeUInt atIndex:0];
    [fcv setConstantValue:&fc1 type:MTLDataTypeUInt atIndex:1];
    [fcv setConstantValue:&fp16_acc type:MTLDataTypeBool atIndex:2];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) return nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

void qwen4_metal_free(Qwen4MetalCtx * ctx);

Qwen4MetalCtx * qwen4_metal_init(const char * metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;

        NSString * pathStr = [NSString stringWithUTF8String:metallib_path];
        NSURL * url = [NSURL fileURLWithPath:pathStr];
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            NSLog(@"[Qwen4Metal] Failed loading metallib at %@: %@", pathStr, err);
            return NULL;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) return NULL;

        Qwen4MetalCtx * ctx = (Qwen4MetalCtx *)calloc(1, sizeof(Qwen4MetalCtx));
        ctx->device  = dev;
        ctx->queue   = q;
        ctx->library = lib;
        ctx->inflight_sem = dispatch_semaphore_create(0);
        const char * wy_env = getenv("QWEN4_GDN_WY");
        ctx->force_wy_prefill = (wy_env && wy_env[0] == '1');

        ctx->pso_qgemm              = load_pso(dev, lib, @"qwen4_qgemm_batch_k");
        ctx->pso_gpu_router_invert  = load_pso(dev, lib, @"qwen4_gpu_router_invert");
        ctx->pso_moe_unique_gate_up = load_pso(dev, lib, @"qwen4_moe_unique_gate_up_silu");
        ctx->pso_moe_unique_down    = load_pso(dev, lib, @"qwen4_moe_unique_down_accum");
        ctx->pso_gdn_rec            = load_pso(dev, lib, @"qwen4_gdn_recurrence_4096");
        ctx->pso_gdn_norm_gate      = load_pso(dev, lib, @"qwen4_gdn_rmsnorm_gate");
        ctx->pso_qsa_rope_kv        = load_pso(dev, lib, @"qwen4_qsa_rope_kv_write");
        ctx->pso_qsa_idx_pool_b4    = load_pso(dev, lib, @"qwen4_qsa_idx_pool_b4");
        ctx->pso_qsa_indexer        = load_pso(dev, lib, @"qwen4_qsa_indexer_select");
        ctx->pso_fa4_qsa            = load_pso(dev, lib, @"qwen4_fa4_qsa_gqa");
        ctx->pso_fa4_qsa_gqa8       = load_pso(dev, lib, @"qwen4_fa4_qsa_gqa8");
        ctx->pso_ple_gate_norm      = load_pso(dev, lib, @"qwen4_ple_gate_norm");
        ctx->pso_ple_conv_ring      = load_pso(dev, lib, @"qwen4_ple_dilated_conv_ring");
        ctx->pso_mtp_eh_prep        = load_pso(dev, lib, @"qwen4_mtp_eh_prep_gpu");
        ctx->pso_mtp_argmax         = load_pso(dev, lib, @"qwen4_mtp_argmax_and_advance");
        ctx->pso_full_argmax        = load_pso(dev, lib, @"qwen4_full_argmax_batch");
        ctx->pso_hc_combine         = load_pso(dev, lib, @"qwen4_hc_combine");
        ctx->pso_gdn_conv1d         = load_pso(dev, lib, @"qwen4_gdn_conv1d_silu");
        ctx->pso_gdn_l2_prep        = load_pso(dev, lib, @"qwen4_gdn_l2_gates_prep");
        ctx->pso_copy_vec4          = load_pso(dev, lib, @"qwen4_copy_vec4");
        ctx->pso_hc_combine_snap_norm = load_pso(dev, lib, @"qwen4_hc_combine_snap_norm_fused");
        ctx->pso_hc_down_silu       = load_pso(dev, lib, @"qwen4_hc_down_silu_split_fused");
        ctx->pso_hc_up_collapse     = load_pso(dev, lib, @"qwen4_hc_up_collapse_fused");
        ctx->pso_shexp_gu_fused     = load_pso(dev, lib, @"qwen4_shexp_gate_up_silu_fused");
        ctx->pso_shexp_down_gated   = load_pso(dev, lib, @"qwen4_shexp_down_gated");
        ctx->pso_qgemm_k8              = load_pso(dev, lib, @"qwen4_qgemm_batch_k8");
        ctx->pso_qgemm_tile_m8_r8      = load_pso(dev, lib, @"qwen4_qgemm_tile_m8_r8_fp32");
        ctx->pso_qgemm_tile_m8_r16     = load_pso(dev, lib, @"qwen4_qgemm_tile_m8_r16_fp32");
        ctx->pso_qgemm_tile_m16_128    = load_pso(dev, lib, @"qwen4_qgemm_tile_m16_128");
        ctx->pso_qgemm_tile_m16_256    = load_pso(dev, lib, @"qwen4_qgemm_tile_m16_256");
        ctx->pso_qgemm_simd8x8         = load_pso(dev, lib, @"qwen4_qgemm_simd8x8");
        ctx->pso_moe_unique_gate_up_k8 = load_pso(dev, lib, @"qwen4_moe_unique_gate_up_silu_k8");
        ctx->pso_moe_unique_down_k8    = load_pso(dev, lib, @"qwen4_moe_unique_down_accum_k8");
        ctx->pso_gpu_router_b64             = load_pso(dev, lib, @"qwen4_gpu_router_invert_b64");
        ctx->pso_moe_prefill_gu_small_b64   = load_pso(dev, lib, @"qwen4_moe_prefill_gate_up_small_b64");
        ctx->pso_moe_prefill_gu_simd8x8_b64 = load_pso(dev, lib, @"qwen4_moe_prefill_gate_up_simd8x8_b64");
        ctx->pso_moe_prefill_down_small_b64 = load_pso(dev, lib, @"qwen4_moe_prefill_down_small_b64");
        ctx->pso_moe_prefill_down_simd8x8_b64 = load_pso(dev, lib, @"qwen4_moe_prefill_down_simd8x8_b64");
        ctx->pso_moe_gu_simd8x8             = load_pso(dev, lib, @"qwen4_moe_unique_gate_up_simd8x8");
        ctx->pso_moe_down_simd8x8           = load_pso(dev, lib, @"qwen4_moe_unique_down_simd8x8");
        ctx->pso_moe_macro_gu               = load_pso(dev, lib, @"qwen4_moe_macro_gate_up_simd8x8");
        ctx->pso_moe_macro_down             = load_pso(dev, lib, @"qwen4_moe_macro_down_simd8x8");
        ctx->pso_moe_macro_reduce           = load_pso(dev, lib, @"qwen4_moe_macro_reduce_pairs");
        ctx->pso_hc_down_silu_simd8x8       = load_pso(dev, lib, @"qwen4_hc_down_silu_split_simd8x8");
        ctx->pso_hc_up_collapse_simd8x8     = load_pso(dev, lib, @"qwen4_hc_up_collapse_simd8x8");
        ctx->pso_shexp_gu_simd8x8           = load_pso(dev, lib, @"qwen4_shexp_gate_up_silu_simd8x8");
        ctx->pso_shexp_down_simd8x8         = load_pso(dev, lib, @"qwen4_shexp_down_gated_simd8x8");
        ctx->pso_moe_macro_prep_x_half      = load_pso(dev, lib, @"qwen4_moe_macro_prep_x_half");
        ctx->pso_gdn_rec_prefill            = load_pso(dev, lib, @"qwen4_gdn_recurrence_prefill");
        ctx->pso_gdn_wy_prep                = load_pso(dev, lib, @"qwen4_gdn_wy_prep_c32");
        ctx->pso_gdn_wy_scan                = load_pso(dev, lib, @"qwen4_gdn_wy_scan_out_c32");
        ctx->pso_qsa_idx_score_simd8x8      = load_pso(dev, lib, @"qwen4_qsa_idx_score_simd8x8");
        ctx->pso_convert_f32_to_half4       = load_pso(dev, lib, @"qwen4_convert_f32_to_half4");
        ctx->pso_qgemm_steel_64x128_q8_0    = load_pso(dev, lib, @"qwen4_qgemm_steel_64x128_q8_0");
        ctx->pso_qgemm_steel32x64           = load_pso_fp16(dev, lib, @"qwen4_qgemm_steel_32x64", false);
        ctx->pso_qgemm_steel32x64_fp16      = load_pso_fp16(dev, lib, @"qwen4_qgemm_steel_32x64", true);
        ctx->pso_moe_macro_gu_fp16          = load_pso_fp16(dev, lib, @"qwen4_moe_macro_gate_up_simd8x8", true);
        ctx->pso_moe_macro_down_fp16        = load_pso_fp16(dev, lib, @"qwen4_moe_macro_down_simd8x8", true);
        ctx->pso_hc_stream_mean             = load_pso(dev, lib, @"qwen4_hc_stream_mean");
        ctx->pso_dflash2_rmsnorm            = load_pso(dev, lib, @"qwen4_dflash2_rmsnorm");
        ctx->pso_dflash2_conv_2tap          = load_pso(dev, lib, @"qwen4_dflash2_conv_2tap");
        ctx->pso_dflash2_inject_kv          = load_pso(dev, lib, @"qwen4_dflash2_inject_kv");
        ctx->pso_dflash2_draft_qk           = load_pso(dev, lib, @"qwen4_dflash2_draft_qk_norm_rope");
        ctx->pso_dflash2_swa_gqa            = load_pso(dev, lib, @"qwen4_dflash2_swa_gqa");
        ctx->pso_dflash2_silu_mul           = load_pso(dev, lib, @"qwen4_dflash2_silu_mul");
        ctx->pso_dflash2_add_residual       = load_pso(dev, lib, @"qwen4_dflash2_add_residual");
        ctx->pso_dflash2_topk16             = load_pso(dev, lib, @"qwen4_dflash2_topk16");

        if (!ctx->pso_qgemm || !ctx->pso_qgemm_k8 ||
            !ctx->pso_gpu_router_invert || !ctx->pso_moe_unique_gate_up || !ctx->pso_moe_unique_down ||
            !ctx->pso_moe_unique_gate_up_k8 || !ctx->pso_moe_unique_down_k8 ||
            !ctx->pso_gpu_router_b64 || !ctx->pso_moe_prefill_gu_small_b64 || !ctx->pso_moe_prefill_gu_simd8x8_b64 ||
            !ctx->pso_moe_prefill_down_small_b64 || !ctx->pso_moe_prefill_down_simd8x8_b64 ||
            !ctx->pso_gdn_rec || !ctx->pso_gdn_rec_prefill || !ctx->pso_gdn_wy_prep || !ctx->pso_gdn_wy_scan || !ctx->pso_gdn_norm_gate || !ctx->pso_qsa_rope_kv ||
            !ctx->pso_qsa_idx_pool_b4 || !ctx->pso_qsa_indexer || !ctx->pso_qsa_idx_score_simd8x8 || !ctx->pso_fa4_qsa || !ctx->pso_fa4_qsa_gqa8 ||
            !ctx->pso_ple_gate_norm ||
            !ctx->pso_ple_conv_ring || !ctx->pso_mtp_eh_prep || !ctx->pso_mtp_argmax ||
            !ctx->pso_full_argmax || !ctx->pso_hc_combine ||
            !ctx->pso_gdn_conv1d || !ctx->pso_gdn_l2_prep || !ctx->pso_copy_vec4 ||
            !ctx->pso_hc_combine_snap_norm || !ctx->pso_hc_down_silu ||
            !ctx->pso_hc_up_collapse || !ctx->pso_shexp_gu_fused || !ctx->pso_shexp_down_gated ||
            !ctx->pso_qgemm_simd8x8 || !ctx->pso_qgemm_tile_m8_r8 || !ctx->pso_qgemm_tile_m8_r16 ||
            !ctx->pso_qgemm_tile_m16_128 || !ctx->pso_qgemm_tile_m16_256 || !ctx->pso_moe_gu_simd8x8 || !ctx->pso_moe_down_simd8x8 ||
            !ctx->pso_moe_macro_gu || !ctx->pso_moe_macro_down || !ctx->pso_moe_macro_reduce ||
            !ctx->pso_hc_down_silu_simd8x8 || !ctx->pso_hc_up_collapse_simd8x8 ||
            !ctx->pso_shexp_gu_simd8x8 || !ctx->pso_shexp_down_simd8x8 || !ctx->pso_moe_macro_prep_x_half ||
            !ctx->pso_convert_f32_to_half4 || !ctx->pso_qgemm_steel_64x128_q8_0 || !ctx->pso_qgemm_steel32x64 || !ctx->pso_qgemm_steel32x64_fp16 ||
            !ctx->pso_moe_macro_gu_fp16 || !ctx->pso_moe_macro_down_fp16 ||
            !ctx->pso_hc_stream_mean || !ctx->pso_dflash2_rmsnorm || !ctx->pso_dflash2_conv_2tap ||
            !ctx->pso_dflash2_inject_kv || !ctx->pso_dflash2_draft_qk || !ctx->pso_dflash2_swa_gqa ||
            !ctx->pso_dflash2_silu_mul || !ctx->pso_dflash2_add_residual || !ctx->pso_dflash2_topk16) {
            qwen4_metal_free(ctx);
            return NULL;
        }
        return ctx;
    }
}

void qwen4_metal_free(Qwen4MetalCtx * ctx) {
    if (!ctx) return;
    @autoreleasepool {
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        if (ctx->inflight_cmd) {
            [ctx->inflight_cmd waitUntilCompleted];
            ctx->inflight_cmd = nil;
        }
        ctx->active_cmd = nil;
        for (uint32_t i = 0; i < Q4_SPEC_TABLE_CAP; ++i) {
            ctx->spec_table[i].pso = nil;
        }
        ctx->pso_hc_down_silu_simd8x8 = nil;
        ctx->pso_hc_up_collapse_simd8x8 = nil;
        ctx->pso_shexp_gu_simd8x8 = nil;
        ctx->pso_shexp_down_simd8x8 = nil;
        ctx->pso_moe_macro_prep_x_half = nil;
        ctx->pso_convert_f32_to_half4 = nil;
        ctx->pso_qgemm_steel_64x128_q8_0 = nil;
        ctx->pso_qgemm_steel32x64 = nil;
        ctx->pso_qgemm_steel32x64_fp16 = nil;
        ctx->pso_moe_macro_gu = nil;
        ctx->pso_moe_macro_gu_fp16 = nil;
        ctx->pso_moe_macro_down = nil;
        ctx->pso_moe_macro_down_fp16 = nil;
        ctx->pso_moe_macro_reduce = nil;
        ctx->pso_hc_stream_mean = nil;
        ctx->pso_dflash2_rmsnorm = nil;
        ctx->pso_dflash2_conv_2tap = nil;
        ctx->pso_dflash2_inject_kv = nil;
        ctx->pso_dflash2_draft_qk = nil;
        ctx->pso_dflash2_swa_gqa = nil;
        ctx->pso_dflash2_silu_mul = nil;
        ctx->pso_dflash2_add_residual = nil;
        ctx->pso_dflash2_topk16 = nil;
        ctx->pso_qgemm_k8 = nil;
        ctx->pso_qgemm_tile_m8_r8 = nil;
        ctx->pso_qgemm_tile_m8_r16 = nil;
        ctx->pso_qgemm_tile_m16_128 = nil;
        ctx->pso_qgemm_tile_m16_256 = nil;
        ctx->pso_qgemm_simd8x8 = nil;
        ctx->pso_moe_unique_gate_up_k8 = nil;
        ctx->pso_moe_unique_down_k8 = nil;
        ctx->pso_gpu_router_b64 = nil;
        ctx->pso_moe_prefill_gu_small_b64 = nil;
        ctx->pso_moe_prefill_gu_simd8x8_b64 = nil;
        ctx->pso_moe_prefill_down_small_b64 = nil;
        ctx->pso_moe_prefill_down_simd8x8_b64 = nil;
        ctx->pso_moe_gu_simd8x8 = nil;
        ctx->pso_moe_down_simd8x8 = nil;
        ctx->pso_hc_combine_snap_norm = nil;
        ctx->pso_hc_down_silu = nil;
        ctx->pso_hc_up_collapse = nil;
        ctx->pso_shexp_gu_fused = nil;
        ctx->pso_shexp_down_gated = nil;
        ctx->pso_qgemm = nil;
        ctx->pso_gpu_router_invert = nil;
        ctx->pso_moe_unique_gate_up = nil;
        ctx->pso_moe_unique_down = nil;
        ctx->pso_gdn_rec = nil;
        ctx->pso_gdn_rec_prefill = nil;
        ctx->pso_gdn_wy_prep = nil;
        ctx->pso_gdn_wy_scan = nil;
        ctx->pso_gdn_norm_gate = nil;
        ctx->pso_qsa_rope_kv = nil;
        ctx->pso_qsa_idx_pool_b4 = nil;
        ctx->pso_qsa_indexer = nil;
        ctx->pso_qsa_idx_score_simd8x8 = nil;
        ctx->pso_fa4_qsa = nil;
        ctx->pso_fa4_qsa_gqa8 = nil;
        ctx->pso_ple_gate_norm = nil;
        ctx->pso_ple_conv_ring = nil;
        ctx->pso_mtp_eh_prep = nil;
        ctx->pso_mtp_argmax = nil;
        ctx->pso_full_argmax = nil;
        ctx->pso_hc_combine = nil;
        ctx->pso_gdn_conv1d = nil;
        ctx->pso_gdn_l2_prep = nil;
        ctx->pso_copy_vec4 = nil;
        ctx->library = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

void qwen4_metal_device_info(
    Qwen4MetalCtx * ctx,
    char * name_out,
    size_t name_cap,
    uint64_t * max_buf_out,
    uint64_t * rec_ws_out
) {
    @autoreleasepool {
        const char * s = [[ctx->device name] UTF8String];
        if (s && name_cap > 0) {
            strncpy(name_out, s, name_cap - 1);
            name_out[name_cap - 1] = '\0';
        }
        *max_buf_out = (uint64_t)[ctx->device maxBufferLength];
        *rec_ws_out  = (uint64_t)[ctx->device recommendedMaxWorkingSetSize];
    }
}

Qwen4MetalBuf * qwen4_metal_buf_nocopy(Qwen4MetalCtx * ctx, void * aligned_ptr, size_t aligned_len) {
    @autoreleasepool {
        id<MTLBuffer> b = [ctx->device newBufferWithBytesNoCopy:aligned_ptr
                                                         length:(NSUInteger)aligned_len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (!b) {
            NSLog(@"[Qwen4Metal] newBufferWithBytesNoCopy failed (ptr=%p, len=%zu)", aligned_ptr, aligned_len);
            return NULL;
        }
        Qwen4MetalBuf * wrap = (Qwen4MetalBuf *)calloc(1, sizeof(Qwen4MetalBuf));
        wrap->buf = b;
        return wrap;
    }
}

void qwen4_metal_buf_free(Qwen4MetalBuf * b) {
    if (!b) return;
    @autoreleasepool {
        b->buf = nil;
        free(b);
    }
}

uint32_t qwen4_metal_buf_set_purgeable(Qwen4MetalBuf * b, uint32_t state) {
    if (!b || !b->buf) return 1u;
    @autoreleasepool {
        MTLPurgeableState req = MTLPurgeableStateKeepCurrent;
        switch (state) {
            case 2u: req = MTLPurgeableStateNonVolatile; break;
            case 3u: req = MTLPurgeableStateVolatile; break;
            case 4u: req = MTLPurgeableStateEmpty; break;
            default: req = MTLPurgeableStateKeepCurrent; break;
        }
        MTLPurgeableState prev = [b->buf setPurgeableState:req];
        return (uint32_t)prev;
    }
}

static inline id<MTLComputeCommandEncoder> ensure_encoder(Qwen4MetalCtx * ctx) {
    if (!ctx->active_cmd) {
        ctx->active_cmd = [ctx->queue commandBufferWithUnretainedReferences];
    }
    if (!ctx->active_enc) {
        ctx->active_enc = [ctx->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ctx->in_concurrent_group = 0;
    }
    return ctx->active_enc;
}

static inline void maybe_barrier(Qwen4MetalCtx * ctx, id<MTLComputeCommandEncoder> enc) {
    if (!ctx->in_concurrent_group) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void qwen4_metal_begin_concurrent(Qwen4MetalCtx * ctx) {
    (void)ensure_encoder(ctx);
    ctx->in_concurrent_group = 1;
}

void qwen4_metal_end_concurrent(Qwen4MetalCtx * ctx) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    ctx->in_concurrent_group = 0;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void qwen4_metal_begin_batch(Qwen4MetalCtx * ctx) {
    @autoreleasepool {
        (void)ensure_encoder(ctx);
    }
}

// Non-blocking GPU submission: starts 14-core Metal GPU immediately so CPU + NVMe workers can preload in parallel!
void qwen4_metal_submit_async(Qwen4MetalCtx * ctx) {
    @autoreleasepool {
        if (ctx->inflight_cmd) {
            [ctx->inflight_cmd waitUntilCompleted];
            ctx->inflight_cmd = nil;
        }
        if (!ctx->active_cmd) return;
        if (ctx->active_enc) {
            [ctx->active_enc endEncoding];
            ctx->active_enc = nil;
        }
        id<MTLCommandBuffer> cmd = ctx->active_cmd;
        ctx->active_cmd = nil;
        [cmd commit];
        ctx->inflight_cmd = cmd;
    }
}

double qwen4_metal_wait_inflight(Qwen4MetalCtx * ctx) {
    @autoreleasepool {
        if (!ctx->inflight_cmd) return 0.0;
        id<MTLCommandBuffer> cmd = ctx->inflight_cmd;
        ctx->inflight_cmd = nil;
        // Direct kernel wait without Obj-C completion block allocation or GCD queue bounce (saves ~80 hops/pass).
        [cmd waitUntilCompleted];
        if ([cmd status] == MTLCommandBufferStatusError) {
            NSLog(@"[Qwen4Metal] FATAL GPU CommandBuffer error: %@", [cmd error]);
        }
        CFTimeInterval gpu_s = [cmd GPUEndTime] - [cmd GPUStartTime];
        return (gpu_s > 0.0) ? (double)gpu_s * 1000.0 : 0.0;
    }
}

double qwen4_metal_commit_and_wait(Qwen4MetalCtx * ctx) {
    qwen4_metal_submit_async(ctx);
    return qwen4_metal_wait_inflight(ctx);
}

static inline uint64_t q4_spec_key(uint32_t kernel_id, uint32_t flags, uint32_t t0, uint32_t t1) {
    return ((uint64_t)(kernel_id & 0xFFu) << 40)
         | ((uint64_t)(flags & 0xFFu) << 32)
         | ((uint64_t)(t0 & 0xFFFFu) << 16)
         | (uint64_t)(t1 & 0xFFFFu);
}

static id<MTLComputePipelineState> q4_compile_spec_pso(
    Qwen4MetalCtx * ctx,
    uint32_t kernel_id,
    uint32_t flags,
    uint32_t t0,
    uint32_t t1
) {
    const bool fp16_acc = ((flags & 1u) != 0u);
    switch (kernel_id) {
        case Q4_SPEC_QGEMM_BATCH_K:         return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_batch_k", t0);
        case Q4_SPEC_QGEMM_BATCH_K8:        return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_batch_k8", t0);
        case Q4_SPEC_QGEMM_TILE_M8_R8:      return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_tile_m8_r8_fp32", t0);
        case Q4_SPEC_QGEMM_TILE_M8_R16:     return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_tile_m8_r16_fp32", t0);
        case Q4_SPEC_QGEMM_TILE_M16_128:    return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_tile_m16_128", t0);
        case Q4_SPEC_QGEMM_TILE_M16_256:    return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_tile_m16_256", t0);
        case Q4_SPEC_QGEMM_SIMD8X8:         return load_pso_fc1(ctx->device, ctx->library, @"qwen4_qgemm_simd8x8", t0);
        case Q4_SPEC_QGEMM_STEEL32X64:      return load_pso_fc1_fp16(ctx->device, ctx->library, @"qwen4_qgemm_steel_32x64", t0, fp16_acc);
        case Q4_SPEC_MOE_UNIQUE_GU:         return load_pso_fc2(ctx->device, ctx->library, @"qwen4_moe_unique_gate_up_silu", t0, t1);
        case Q4_SPEC_MOE_UNIQUE_GU_K8:      return load_pso_fc2(ctx->device, ctx->library, @"qwen4_moe_unique_gate_up_silu_k8", t0, t1);
        case Q4_SPEC_MOE_UNIQUE_GU_SIMD8X8: return load_pso_fc2(ctx->device, ctx->library, @"qwen4_moe_unique_gate_up_simd8x8", t0, t1);
        case Q4_SPEC_MOE_UNIQUE_DOWN:       return load_pso_fc1(ctx->device, ctx->library, @"qwen4_moe_unique_down_accum", t0);
        case Q4_SPEC_MOE_UNIQUE_DOWN_K8:    return load_pso_fc1(ctx->device, ctx->library, @"qwen4_moe_unique_down_accum_k8", t0);
        case Q4_SPEC_MOE_UNIQUE_DOWN_8X8:   return load_pso_fc1(ctx->device, ctx->library, @"qwen4_moe_unique_down_simd8x8", t0);
        case Q4_SPEC_MOE_PF_GU_SMALL:       return load_pso_fc2(ctx->device, ctx->library, @"qwen4_moe_prefill_gate_up_small_b64", t0, t1);
        case Q4_SPEC_MOE_PF_GU_SIMD8X8:     return load_pso_fc2(ctx->device, ctx->library, @"qwen4_moe_prefill_gate_up_simd8x8_b64", t0, t1);
        case Q4_SPEC_MOE_PF_DOWN_SMALL:     return load_pso_fc1(ctx->device, ctx->library, @"qwen4_moe_prefill_down_small_b64", t0);
        case Q4_SPEC_MOE_PF_DOWN_SIMD8X8:   return load_pso_fc1(ctx->device, ctx->library, @"qwen4_moe_prefill_down_simd8x8_b64", t0);
        case Q4_SPEC_MOE_MACRO_GU:          return load_pso_fc2_fp16(ctx->device, ctx->library, @"qwen4_moe_macro_gate_up_simd8x8", t0, t1, fp16_acc);
        case Q4_SPEC_MOE_MACRO_DOWN:        return load_pso_fc1_fp16(ctx->device, ctx->library, @"qwen4_moe_macro_down_simd8x8", t0, fp16_acc);
        case Q4_SPEC_HC_DOWN_SILU:          return load_pso_fc1(ctx->device, ctx->library, @"qwen4_hc_down_silu_split_fused", t0);
        case Q4_SPEC_HC_DOWN_SILU_SIMD8X8:  return load_pso_fc1(ctx->device, ctx->library, @"qwen4_hc_down_silu_split_simd8x8", t0);
        case Q4_SPEC_HC_UP_COLLAPSE:        return load_pso_fc1(ctx->device, ctx->library, @"qwen4_hc_up_collapse_fused", t0);
        case Q4_SPEC_HC_UP_COLLAPSE_8X8:    return load_pso_fc1(ctx->device, ctx->library, @"qwen4_hc_up_collapse_simd8x8", t0);
        case Q4_SPEC_SHEXP_GU_FUSED:        return load_pso_fc2(ctx->device, ctx->library, @"qwen4_shexp_gate_up_silu_fused", t0, t1);
        case Q4_SPEC_SHEXP_GU_SIMD8X8:      return load_pso_fc2(ctx->device, ctx->library, @"qwen4_shexp_gate_up_silu_simd8x8", t0, t1);
        case Q4_SPEC_SHEXP_DOWN_GATED:      return load_pso_fc1(ctx->device, ctx->library, @"qwen4_shexp_down_gated", t0);
        case Q4_SPEC_SHEXP_DOWN_SIMD8X8:    return load_pso_fc1(ctx->device, ctx->library, @"qwen4_shexp_down_gated_simd8x8", t0);
        default: return nil;
    }
}

static inline id<MTLComputePipelineState> q4_fallback_spec_pso(Qwen4MetalCtx * ctx, uint32_t kernel_id, uint32_t flags) {
    const bool fp16_acc = ((flags & 1u) != 0u);
    switch (kernel_id) {
        case Q4_SPEC_QGEMM_BATCH_K:         return ctx->pso_qgemm;
        case Q4_SPEC_QGEMM_BATCH_K8:        return ctx->pso_qgemm_k8;
        case Q4_SPEC_QGEMM_TILE_M8_R8:      return ctx->pso_qgemm_tile_m8_r8;
        case Q4_SPEC_QGEMM_TILE_M8_R16:     return ctx->pso_qgemm_tile_m8_r16;
        case Q4_SPEC_QGEMM_TILE_M16_128:    return ctx->pso_qgemm_tile_m16_128;
        case Q4_SPEC_QGEMM_TILE_M16_256:    return ctx->pso_qgemm_tile_m16_256;
        case Q4_SPEC_QGEMM_SIMD8X8:         return ctx->pso_qgemm_simd8x8;
        case Q4_SPEC_QGEMM_STEEL32X64:      return fp16_acc ? ctx->pso_qgemm_steel32x64_fp16 : ctx->pso_qgemm_steel32x64;
        case Q4_SPEC_MOE_UNIQUE_GU:         return ctx->pso_moe_unique_gate_up;
        case Q4_SPEC_MOE_UNIQUE_GU_K8:      return ctx->pso_moe_unique_gate_up_k8;
        case Q4_SPEC_MOE_UNIQUE_GU_SIMD8X8: return ctx->pso_moe_gu_simd8x8;
        case Q4_SPEC_MOE_UNIQUE_DOWN:       return ctx->pso_moe_unique_down;
        case Q4_SPEC_MOE_UNIQUE_DOWN_K8:    return ctx->pso_moe_unique_down_k8;
        case Q4_SPEC_MOE_UNIQUE_DOWN_8X8:   return ctx->pso_moe_down_simd8x8;
        case Q4_SPEC_MOE_PF_GU_SMALL:       return ctx->pso_moe_prefill_gu_small_b64;
        case Q4_SPEC_MOE_PF_GU_SIMD8X8:     return ctx->pso_moe_prefill_gu_simd8x8_b64;
        case Q4_SPEC_MOE_PF_DOWN_SMALL:     return ctx->pso_moe_prefill_down_small_b64;
        case Q4_SPEC_MOE_PF_DOWN_SIMD8X8:   return ctx->pso_moe_prefill_down_simd8x8_b64;
        case Q4_SPEC_MOE_MACRO_GU:          return fp16_acc ? ctx->pso_moe_macro_gu_fp16 : ctx->pso_moe_macro_gu;
        case Q4_SPEC_MOE_MACRO_DOWN:        return fp16_acc ? ctx->pso_moe_macro_down_fp16 : ctx->pso_moe_macro_down;
        case Q4_SPEC_HC_DOWN_SILU:          return ctx->pso_hc_down_silu;
        case Q4_SPEC_HC_DOWN_SILU_SIMD8X8:  return ctx->pso_hc_down_silu_simd8x8;
        case Q4_SPEC_HC_UP_COLLAPSE:        return ctx->pso_hc_up_collapse;
        case Q4_SPEC_HC_UP_COLLAPSE_8X8:    return ctx->pso_hc_up_collapse_simd8x8;
        case Q4_SPEC_SHEXP_GU_FUSED:        return ctx->pso_shexp_gu_fused;
        case Q4_SPEC_SHEXP_GU_SIMD8X8:      return ctx->pso_shexp_gu_simd8x8;
        case Q4_SPEC_SHEXP_DOWN_GATED:      return ctx->pso_shexp_down_gated;
        case Q4_SPEC_SHEXP_DOWN_SIMD8X8:    return ctx->pso_shexp_down_simd8x8;
        default: return nil;
    }
}

static inline id<MTLComputePipelineState> get_spec_pso(
    Qwen4MetalCtx * ctx,
    uint32_t kernel_id,
    uint32_t t0,
    uint32_t t1,
    bool fp16_acc
) {
    const uint32_t flags = fp16_acc ? 1u : 0u;
    const uint64_t key = q4_spec_key(kernel_id, flags, t0, t1);
    uint32_t idx = (uint32_t)((key * 0x9E3779B97F4A7C15ULL) >> 54) & (Q4_SPEC_TABLE_CAP - 1u);
    uint32_t empty_idx = Q4_SPEC_TABLE_CAP;
    for (uint32_t step = 0; step < Q4_SPEC_TABLE_CAP; ++step) {
        uint64_t slot_key = ctx->spec_table[idx].key;
        if (slot_key == key) {
            return ctx->spec_table[idx].pso;
        }
        if (slot_key == 0ULL) {
            empty_idx = idx;
            break;
        }
        idx = (idx + 1u) & (Q4_SPEC_TABLE_CAP - 1u);
    }
    id<MTLComputePipelineState> cached = nil;
    @autoreleasepool {
        id<MTLComputePipelineState> pso = q4_compile_spec_pso(ctx, kernel_id, flags, t0, t1);
        if (pso && empty_idx < Q4_SPEC_TABLE_CAP) {
            ctx->spec_table[empty_idx].key = key;
            ctx->spec_table[empty_idx].pso = pso;
            cached = pso;
        }
    }
    return cached ? cached : q4_fallback_spec_pso(ctx, kernel_id, flags);
}

void qwen4_metal_encode_convert_f32_to_half4(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len
) {
    const struct ConvertHalfParams * cp = (const struct ConvertHalfParams *)params_ptr;
    if (cp->n_vec4 == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_convert_f32_to_half4];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((cp->n_vec4 + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_qgemm(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_out
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct QGemmParams * hdr = (const struct QGemmParams *)params_ptr;
    if (hdr->n_batch >= 33u && n_out >= 32u && (hdr->n_in & 255u) == 0u) {
        bool turbo_fp16 = ((hdr->accumulate & 4u) != 0u);
        uint32_t tok_tile = (hdr->n_batch >= 65u) ? 128u : 64u;
        uint32_t tg_y = (hdr->n_batch + tok_tile - 1u) / tok_tile;
        if (hdr->ggml_type == 8u && !turbo_fp16 && n_out >= 64u && (n_out & 63u) == 0u && ctx->pso_qgemm_steel_64x128_q8_0) {
            [enc setComputePipelineState:ctx->pso_qgemm_steel_64x128_q8_0];
            [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
            [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
            [enc setBytes:params_ptr       length:params_len atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_out / 64u, tg_y, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            maybe_barrier(ctx, enc);
            return;
        }
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_QGEMM_STEEL32X64, hdr->ggml_type, 0u, turbo_fp16);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tg_x = (n_out + 31u) / 32u;
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    // Dual-Tile SRAM (`12,800 B` -> `2` TGs/core, `4` barriers/sb, 100%-active SGs) for `M = 9..16`:
    // `1.38x–1.54x` faster than `qwen4_qgemm_simd8x8` (eliminates 75% idle token lanes & half the barriers)!
    if (hdr->n_batch >= 9u && hdr->n_batch <= 16u && n_out >= 16u && (hdr->n_in & 255u) == 0u) {
        const bool use_256 = (n_out < 4096u && hdr->n_in >= 4096u);
        id<MTLComputePipelineState> pso = get_spec_pso(
            ctx,
            use_256 ? Q4_SPEC_QGEMM_TILE_M16_256 : Q4_SPEC_QGEMM_TILE_M16_128,
            hdr->ggml_type,
            0u,
            false
        );
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tg_x = (n_out + 15u) / 16u;
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(use_256 ? 256 : 128, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    if (hdr->n_batch >= 9u && n_out >= 1u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_QGEMM_SIMD8X8, hdr->ggml_type, 0u, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tg_x = (n_out + 15u) / 16u;
        uint32_t tg_y = (hdr->n_batch + 63u) / 64u;
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, tg_y, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    // Pure-FP32 Hardware `simdgroup_matrix<float, 8, 8>` + Threadgroup SRAM Tile (`8,320 B` single-buffer, `0` live W regs):
    // - `M = 5..8` (all dense shapes `>= 64`): `R=16` for `n_out >= 8192` (`3.0x–5.5x`), `R=8` for `n_out < 8192` (`2.8x–5.3x`)!
    // - `M = 4` (`64 <= n_out < 8192`): `R=8` (`1.05x–1.30x` faster than scalar `NR0 = 1`)!
    // - Zero FP16 quantization error (`cos = 1.0000000`, `err ~ 1e-6`) across ALL GGML types!
    if ((hdr->n_in & 255u) == 0u &&
        ((hdr->n_batch >= 5u && hdr->n_batch <= 8u && n_out >= 64u) ||
         (hdr->n_batch == 4u && n_out >= 64u && n_out < 8192u))) {
        const bool use_r16 = (n_out >= 8192u);
        id<MTLComputePipelineState> pso = get_spec_pso(
            ctx,
            use_r16 ? Q4_SPEC_QGEMM_TILE_M8_R16 : Q4_SPEC_QGEMM_TILE_M8_R8,
            hdr->ggml_type,
            0u,
            false
        );
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tg_x = use_r16 ? ((n_out + 15u) / 16u) : ((n_out + 7u) / 8u);
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    if (hdr->n_batch >= 5u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_QGEMM_BATCH_K8, hdr->ggml_type, 0u, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tg_x = (n_out >= 8192u) ? ((n_out + 7u) / 8u) : ((n_out + 3u) / 4u);
        [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_QGEMM_BATCH_K, hdr->ggml_type, 0u, false);
    [enc setComputePipelineState:pso];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    uint32_t tg_x = (n_out >= 12288u)
        ? ((n_out + 15u) / 16u)
        : ((n_out >= 8192u) ? ((n_out + 7u) / 8u) : ((n_out + 3u) / 4u));
    [enc dispatchThreadgroups:MTLSizeMake(tg_x, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_unique_moe_exec_only(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * expert_buf,
    Qwen4MetalBuf * act_buf,
    const void    * moe_params_ptr,
    size_t          moe_params_len,
    uint32_t        hidden_size,
    uint32_t        inter_size,
    uint32_t        max_unique_tasks
);

void qwen4_metal_encode_gpu_routed_moe(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * expert_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * offset_table_buf,
    const void    * router_params_ptr,
    size_t          router_params_len,
    const void    * moe_params_ptr,
    size_t          moe_params_len,
    uint32_t        hidden_size,
    uint32_t        inter_size
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_gpu_router_invert];
    [enc setBuffer:act_buf->buf          offset:0 atIndex:0];
    [enc setBuffer:offset_table_buf->buf offset:0 atIndex:1];
    [enc setBytes:router_params_ptr      length:router_params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    {
        id<MTLResource> res = act_buf->buf;
        [enc memoryBarrierWithResources:&res count:1];
    }

    const struct UniqueMoeLayerParams * mp = (const struct UniqueMoeLayerParams *)moe_params_ptr;
    uint32_t eff_max_tasks = mp->n_batch * 8u;
    if (eff_max_tasks < 16u) eff_max_tasks = 16u;
    if (eff_max_tasks > 64u) eff_max_tasks = 64u;

    qwen4_metal_encode_unique_moe_exec_only(
        ctx,
        expert_buf,
        act_buf,
        moe_params_ptr,
        moe_params_len,
        hidden_size,
        inter_size,
        eff_max_tasks
    );
}

void qwen4_metal_encode_gpu_router_only(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * offset_table_buf,
    const void    * router_params_ptr,
    size_t          router_params_len
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_gpu_router_invert];
    [enc setBuffer:act_buf->buf          offset:0 atIndex:0];
    [enc setBuffer:offset_table_buf->buf offset:0 atIndex:1];
    [enc setBytes:router_params_ptr      length:router_params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_gpu_router_b64(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * offset_table_buf,
    const void    * router_params_ptr,
    size_t          router_params_len
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_gpu_router_b64];
    [enc setBuffer:act_buf->buf          offset:0 atIndex:0];
    [enc setBuffer:offset_table_buf->buf offset:0 atIndex:1];
    [enc setBytes:router_params_ptr      length:router_params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_prefill_moe_b64(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * expert_buf,
    Qwen4MetalBuf * act_buf,
    const void    * moe_params_ptr,
    size_t          moe_params_len,
    uint32_t        hidden_size,
    uint32_t        inter_size
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct PrefillMoeB64Params * mp = (const struct PrefillMoeB64Params *)moe_params_ptr;

    // 1) Gate+Up+SiLU: run Bucket-S (`cnt <= 8`, 0-SRAM) & Bucket-L (`cnt >= 9`, hardware `simd8x8`) CONCURRENTLY via indirect dispatch!
    (void)inter_size;
    id<MTLComputePipelineState> gu_sm_pso = get_spec_pso(ctx, Q4_SPEC_MOE_PF_GU_SMALL, mp->gate_type, mp->up_type, false);
    [enc setComputePipelineState:gu_sm_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:act_buf->buf
                           indirectBufferOffset:(NSUInteger)(mp->counts_byte_offset + 16u)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    id<MTLComputePipelineState> gu_lg_pso = get_spec_pso(ctx, Q4_SPEC_MOE_PF_GU_SIMD8X8, mp->gate_type, mp->up_type, false);
    [enc setComputePipelineState:gu_lg_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:act_buf->buf
                           indirectBufferOffset:(NSUInteger)(mp->counts_byte_offset + 32u)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    {
        id<MTLResource> res = act_buf->buf;
        [enc memoryBarrierWithResources:&res count:1];
    }

    // 2) Down + Accumulate: Bucket-S (`cnt <= 8`) then Bucket-L (`cnt >= 9`, hardware `simd8x8`), ZERO atomics!
    id<MTLComputePipelineState> dn_sm_pso = get_spec_pso(ctx, Q4_SPEC_MOE_PF_DOWN_SMALL, mp->down_type, 0u, false);
    [enc setComputePipelineState:dn_sm_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    {
        id<MTLResource> res = act_buf->buf;
        [enc memoryBarrierWithResources:&res count:1];
    }

    id<MTLComputePipelineState> dn_lg_pso = get_spec_pso(ctx, Q4_SPEC_MOE_PF_DOWN_SIMD8X8, mp->down_type, 0u, false);
    [enc setComputePipelineState:dn_lg_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

static inline NSUInteger iq_lut_sram_bytes(uint32_t w_type) {
    switch (w_type) {
        case 16u: return 2176u; // IQ2_XXS: 256*8 + 128
        case 17u: return 4224u; // IQ2_XS:  512*8 + 128
        case 18u: return 1152u; // IQ3_XXS: 256*4 + 128
        case 21u: return 2048u; // IQ3_S:   512*4
        case 22u: return 8192u; // IQ2_S:   1024*8
        case 19u:
        case 29u: return 8192u; // IQ1_S/M: 2048*4
        default:  return 16u;
    }
}

static inline NSUInteger macro_iq_lut_sram_bytes(uint32_t w_type) {
    // Only stage <= 2 KiB LUTs so `14,336 B + LUT <= 16,384 B` (keeps `2` TGs/core on ALL 40 layers!)
    if (w_type == 21u) return 2048u; // IQ3_S
    if (w_type == 18u) return 1152u; // IQ3_XXS
    return 16u;
}

void qwen4_metal_encode_unique_moe_exec_only(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * expert_buf,
    Qwen4MetalBuf * act_buf,
    const void    * moe_params_ptr,
    size_t          moe_params_len,
    uint32_t        hidden_size,
    uint32_t        inter_size,
    uint32_t        max_unique_tasks
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct UniqueMoeLayerParams * mp = (const struct UniqueMoeLayerParams *)moe_params_ptr;
    (void)inter_size;
    (void)max_unique_tasks;

    const NSUInteger gu_lut_bytes = iq_lut_sram_bytes(mp->gate_type);
    const NSUInteger dn_lut_bytes = iq_lut_sram_bytes(mp->down_type);

    if (mp->n_batch <= 4u) {
        id<MTLComputePipelineState> gu_pso = get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_GU, mp->gate_type, mp->up_type, false);
        [enc setComputePipelineState:gu_pso];
        [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
        [enc setThreadgroupMemoryLength:gu_lut_bytes atIndex:0];
        [enc dispatchThreadgroupsWithIndirectBuffer:act_buf->buf
                               indirectBufferOffset:(NSUInteger)(mp->unique_count_byte_offset + 16u)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        {
            id<MTLResource> res = act_buf->buf;
            [enc memoryBarrierWithResources:&res count:1];
        }

        id<MTLComputePipelineState> dn_pso = get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_DOWN, mp->down_type, 0u, false);
        [enc setComputePipelineState:dn_pso];
        [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
        [enc setThreadgroupMemoryLength:dn_lut_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }

    id<MTLComputePipelineState> gu_pso = get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_GU_K8, mp->gate_type, mp->up_type, false);
    [enc setComputePipelineState:gu_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc setThreadgroupMemoryLength:gu_lut_bytes atIndex:0];
    [enc dispatchThreadgroupsWithIndirectBuffer:act_buf->buf
                           indirectBufferOffset:(NSUInteger)(mp->unique_count_byte_offset + 16u)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    {
        id<MTLResource> res = act_buf->buf;
        [enc memoryBarrierWithResources:&res count:1];
    }

    id<MTLComputePipelineState> dn_pso = get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_DOWN_K8, mp->down_type, 0u, false);
    [enc setComputePipelineState:dn_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:moe_params_ptr   length:moe_params_len atIndex:2];
    [enc setThreadgroupMemoryLength:dn_lut_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_macro_moe(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * expert_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len
) {
    const struct MacroMoeParams * mp = (const struct MacroMoeParams *)params_ptr;
    if (mp->num_active_experts == 0u || mp->n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const bool x_direct_half = ((mp->flags & 1u) != 0u);
    const bool turbo_fp16    = ((mp->flags & 2u) != 0u);

    // 0) Pre-convert `cur_2048` FP32 -> `half4` transiently inside `pair_out_half` unless caller already placed `half4` at `x_byte_offset`!
    if (!x_direct_half) {
        [enc setComputePipelineState:ctx->pso_moe_macro_prep_x_half];
        [enc setBuffer:act_buf->buf offset:0 atIndex:0];
        [enc setBytes:params_ptr    length:params_len atIndex:1];
        uint32_t total_x4 = mp->n_batch * (mp->hidden_size >> 2);
        [enc dispatchThreadgroups:MTLSizeMake((total_x4 + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    // 1) Gate + Up + SiLU (`half` intermediate) — 128-tok shared-decode `simd8x8` + 2-TG/core Occupancy-Safe SRAM IQ-LUT!
    id<MTLComputePipelineState> gu_pso = get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_GU, mp->gate_type, mp->up_type, turbo_fp16);
    const size_t gu_lut_bytes = macro_iq_lut_sram_bytes(mp->gate_type);
    [enc setComputePipelineState:gu_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc setThreadgroupMemoryLength:gu_lut_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((mp->inter_size + 15u) / 16u, mp->num_active_experts, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2) Down (`half` weighted pair outputs) — 128-tok shared-decode `32x64` + 2-TG/core Occupancy-Safe SRAM IQ-LUT!
    id<MTLComputePipelineState> dn_pso = get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_DOWN, mp->down_type, 0u, turbo_fp16);
    const size_t dn_lut_bytes = macro_iq_lut_sram_bytes(mp->down_type);
    [enc setComputePipelineState:dn_pso];
    [enc setBuffer:expert_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc setThreadgroupMemoryLength:dn_lut_bytes atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((mp->hidden_size + 31u) / 32u, mp->num_active_experts, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 3) Vectorized `half4` -> `float4` coalesced zero-atomic FP32 reduce into `ffn_out`
    [enc setComputePipelineState:ctx->pso_moe_macro_reduce];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    uint32_t h4 = mp->hidden_size >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((h4 + 127u) / 128u, mp->n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_prewarm_quant_specs(
    Qwen4MetalCtx  * ctx,
    const uint32_t * single_types,
    uint32_t         n_single,
    const uint32_t * moe_pairs,
    uint32_t         n_moe_pairs,
    const uint32_t * shexp_pairs,
    uint32_t         n_shexp_pairs,
    uint32_t         enable_turbo_fp16
) {
    if (!ctx) return;
    const bool turbo = (enable_turbo_fp16 != 0u);
    @autoreleasepool {
        if (single_types) {
            for (uint32_t i = 0; i < n_single; ++i) {
                uint32_t gt = single_types[i];
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_BATCH_K, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_BATCH_K8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_TILE_M8_R8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_TILE_M8_R16, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_TILE_M16_128, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_TILE_M16_256, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_SIMD8X8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_STEEL32X64, gt, 0u, false);
                if (turbo) {
                    (void)get_spec_pso(ctx, Q4_SPEC_QGEMM_STEEL32X64, gt, 0u, true);
                }
                (void)get_spec_pso(ctx, Q4_SPEC_HC_DOWN_SILU, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_HC_DOWN_SILU_SIMD8X8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_HC_UP_COLLAPSE, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_HC_UP_COLLAPSE_8X8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_SHEXP_DOWN_GATED, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_SHEXP_DOWN_SIMD8X8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_DOWN, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_DOWN_K8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_PF_DOWN_SMALL, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_PF_DOWN_SIMD8X8, gt, 0u, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_DOWN, gt, 0u, false);
                if (turbo) {
                    (void)get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_DOWN, gt, 0u, true);
                }
            }
        }
        if (moe_pairs) {
            for (uint32_t i = 0; i < n_moe_pairs; ++i) {
                uint32_t gt = moe_pairs[i * 2u + 0u];
                uint32_t ut = moe_pairs[i * 2u + 1u];
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_GU, gt, ut, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_UNIQUE_GU_K8, gt, ut, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_PF_GU_SMALL, gt, ut, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_PF_GU_SIMD8X8, gt, ut, false);
                (void)get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_GU, gt, ut, false);
                if (turbo) {
                    (void)get_spec_pso(ctx, Q4_SPEC_MOE_MACRO_GU, gt, ut, true);
                }
            }
        }
        if (shexp_pairs) {
            for (uint32_t i = 0; i < n_shexp_pairs; ++i) {
                uint32_t gt = shexp_pairs[i * 2u + 0u];
                uint32_t ut = shexp_pairs[i * 2u + 1u];
                (void)get_spec_pso(ctx, Q4_SPEC_SHEXP_GU_FUSED, gt, ut, false);
                (void)get_spec_pso(ctx, Q4_SPEC_SHEXP_GU_SIMD8X8, gt, ut, false);
            }
        }
    }
}

void qwen4_metal_encode_hc_combine_snap_norm(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_hc_combine_snap_norm];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_hc_down_silu_split(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        ggml_type,
    uint32_t        has_inject
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct HcDownSiluSplitParams * v = (const struct HcDownSiluSplitParams *)params_ptr;
    uint32_t n_out = ((has_inject & 1u) != 0u) ? 260u : 256u;
    if (v->n_batch >= 17u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_HC_DOWN_SILU_SIMD8X8, ggml_type, 0u, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tok_tile = (v->n_batch >= 65u) ? 128u : 64u;
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 31u) / 32u, (v->n_batch + tok_tile - 1u) / tok_tile, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_HC_DOWN_SILU, ggml_type, 0u, false);
    [enc setComputePipelineState:pso];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_hc_up_collapse(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        ggml_type
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct HcUpCollapseParams * v = (const struct HcUpCollapseParams *)params_ptr;
    if (v->n_batch >= 17u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_HC_UP_COLLAPSE_8X8, ggml_type, 0u, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        uint32_t tok_tile = (v->n_batch >= 65u) ? 128u : 64u;
        [enc dispatchThreadgroups:MTLSizeMake(2048u / 16u, (v->n_batch + tok_tile - 1u) / tok_tile, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_HC_UP_COLLAPSE, ggml_type, 0u, false);
    [enc setComputePipelineState:pso];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(2048u / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_shexp_gate_up_silu_fused(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        gate_type,
    uint32_t        up_type,
    uint32_t        inter_size
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct ShexpGateUpSiluParams * v = (const struct ShexpGateUpSiluParams *)params_ptr;
    const uint32_t eff_inter = inter_size & 0xFFFFu;
    if (v->n_batch >= 17u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_SHEXP_GU_SIMD8X8, gate_type, up_type, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((eff_inter + 15u) / 16u, (v->n_batch + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_SHEXP_GU_FUSED, gate_type, up_type, false);
    [enc setComputePipelineState:pso];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((eff_inter + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_shexp_down_gated(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        down_type,
    uint32_t        hidden_size
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct ShexpDownGatedParams * v = (const struct ShexpDownGatedParams *)params_ptr;
    if (v->n_batch >= 17u) {
        id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_SHEXP_DOWN_SIMD8X8, down_type, 0u, false);
        [enc setComputePipelineState:pso];
        [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
        [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
        [enc setBytes:params_ptr       length:params_len atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 31u) / 32u, (v->n_batch + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    id<MTLComputePipelineState> pso = get_spec_pso(ctx, Q4_SPEC_SHEXP_DOWN_GATED, down_type, 0u, false);
    [enc setComputePipelineState:pso];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((hidden_size + 7u) / 8u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_hc_combine(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_hc_combine];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(512 / 128, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_gdn_conv_prep(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    size_t          conv_ring_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);

    [enc setComputePipelineState:ctx->pso_gdn_conv1d];
    [enc setBuffer:weight_buf->buf  offset:0             atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0             atIndex:1];
    [enc setBuffer:context_buf->buf offset:conv_ring_off atIndex:2];
    [enc setBytes:params_ptr        length:params_len    atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(8192 / 128, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx->pso_gdn_l2_prep];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32 / 4, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_gdn_recurrence(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    size_t          s_ring_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);

    const struct GdnParams * gp = (const struct GdnParams *)params_ptr;
    const uint32_t parent_packed = (gp && params_len >= sizeof(struct GdnParams)) ? gp->parent_packed : 0u;
    const uint32_t wy_w_off = (gp && params_len >= sizeof(struct GdnParams)) ? gp->wy_w_byte_offset : 0u;
    const uint32_t wy_force = (gp && params_len >= sizeof(struct GdnParams)) ? gp->pad0 : 0u;
    if (n_batch >= 32u && parent_packed == 0xFFFFFFFEu && wy_w_off != 0u && (wy_force != 0u || ctx->force_wy_prefill)) {
        const uint32_t n_chunks = (n_batch + 31u) / 32u;
        id<MTLResource> act_res = act_buf->buf;

        [enc setComputePipelineState:ctx->pso_gdn_wy_prep];
        [enc setBuffer:act_buf->buf offset:0 atIndex:0];
        [enc setBytes:params_ptr    length:params_len atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(n_chunks, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithResources:&act_res count:1];

        [enc setComputePipelineState:ctx->pso_gdn_wy_scan];
        [enc setBuffer:act_buf->buf     offset:0          atIndex:0];
        [enc setBuffer:context_buf->buf offset:s_ring_off atIndex:1];
        [enc setBytes:params_ptr        length:params_len atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithResources:&act_res count:1];
    } else if (n_batch >= 17u && parent_packed == 0xFFFFFFFEu) {
        [enc setComputePipelineState:ctx->pso_gdn_rec_prefill];
        [enc setBuffer:act_buf->buf     offset:0          atIndex:0];
        [enc setBuffer:context_buf->buf offset:s_ring_off atIndex:1];
        [enc setBytes:params_ptr        length:params_len atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    } else {
        [enc setComputePipelineState:ctx->pso_gdn_rec];
        [enc setBuffer:act_buf->buf     offset:0          atIndex:0];
        [enc setBuffer:context_buf->buf offset:s_ring_off atIndex:1];
        [enc setBytes:params_ptr        length:params_len atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(128 / 4, 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    [enc setComputePipelineState:ctx->pso_gdn_norm_gate];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32 / 4, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_qsa_gpu_prep(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    size_t          k_layer_off,
    size_t          v_layer_off,
    size_t          idx_raw_k_off,
    size_t          idx_pool_k_off,
    size_t          iir_state_off,
    size_t          page_table_off,
    size_t          cold_page_table_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    const struct QsaGpuPrepParams * qp = (const struct QsaGpuPrepParams *)params_ptr;
    const bool is_cb_mode = (params_len >= sizeof(struct QsaGpuPrepParams)) && ((qp->flags & 64u) != 0u);

    [enc setComputePipelineState:ctx->pso_qsa_rope_kv];
    [enc setBuffer:weight_buf->buf  offset:0              atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0              atIndex:1];
    [enc setBuffer:context_buf->buf offset:k_layer_off    atIndex:2];
    [enc setBuffer:context_buf->buf offset:v_layer_off    atIndex:3];
    [enc setBuffer:context_buf->buf offset:idx_raw_k_off  atIndex:4];
    [enc setBuffer:context_buf->buf offset:page_table_off atIndex:5];
    [enc setBytes:params_ptr        length:params_len     atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(is_cb_mode ? 18 : 19, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (is_cb_mode) {
        // Continuous Batching direct-phys mode: CPU already populated `qsa_sel_idx` & `qsa_sel_cnt`
        // once for all 10 QSA layers — skip Block-4 pooling & Indexer completely!
        maybe_barrier(ctx, enc);
        return;
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // C4: Race-free Block-4 Lightning Indexer pooling pass before parallel `qwen4_qsa_indexer_select`!
    [enc setComputePipelineState:ctx->pso_qsa_idx_pool_b4];
    [enc setBuffer:weight_buf->buf  offset:0              atIndex:0];
    [enc setBuffer:context_buf->buf offset:idx_raw_k_off  atIndex:1];
    [enc setBuffer:context_buf->buf offset:idx_pool_k_off atIndex:2];
    [enc setBytes:params_ptr        length:params_len     atIndex:3];
    [enc setBuffer:act_buf->buf     offset:0              atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Phase C8: When context exceeds Top-K dense window (`> 2,048` tok) and `n_batch >= 17`,
    // pre-score all `(n_batch x n_blocks)` via `32x32` hardware `simdgroup_matrix<half, 8, 8>` (32x less `idx_pool_k` DRAM!)
    uint8_t local_params[160];
    const void * idx_params_ptr = params_ptr;
    if (n_batch >= 17u && params_len >= 128u && params_len <= sizeof(local_params)) {
        uint32_t start_pos = 0u, flags = 0u, max_log_raw = 0u;
        memcpy(&start_pos,   ((const uint8_t *)params_ptr) + 84u,  4u);
        memcpy(&flags,       ((const uint8_t *)params_ptr) + 96u,  4u);
        memcpy(&max_log_raw, ((const uint8_t *)params_ptr) + 112u, 4u);
        const bool is_tree = (flags & 1u) != 0u;
        const bool is_mtp  = (flags & 2u) != 0u;
        const uint32_t max_log_blks = max_log_raw & 0xFFFFFu;
        const uint32_t tk_raw = max_log_raw >> 20;
        const uint32_t top_k_blks = (tk_raw > 0u) ? tk_raw : 512u;
        const uint32_t max_n_blks = ((start_pos + n_batch) >> 2 < max_log_blks)
            ? ((start_pos + n_batch) >> 2)
            : max_log_blks;
        if (!is_tree && !is_mtp && max_n_blks > top_k_blks) {
            [enc setComputePipelineState:ctx->pso_qsa_idx_score_simd8x8];
            [enc setBuffer:weight_buf->buf  offset:0              atIndex:0];
            [enc setBuffer:act_buf->buf     offset:0              atIndex:1];
            [enc setBuffer:context_buf->buf offset:idx_pool_k_off atIndex:2];
            [enc setBuffer:context_buf->buf offset:iir_state_off  atIndex:3];
            [enc setBytes:params_ptr        length:params_len     atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((max_n_blks + 31u) / 32u, (n_batch + 31u) / 32u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            memcpy(local_params, params_ptr, params_len);
            uint32_t flags_pre = flags | 32u;
            memcpy(local_params + 96u, &flags_pre, 4u);
            idx_params_ptr = local_params;
        }
    }

    [enc setComputePipelineState:ctx->pso_qsa_indexer];
    [enc setBuffer:weight_buf->buf  offset:0                   atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0                   atIndex:1];
    [enc setBuffer:context_buf->buf offset:idx_raw_k_off       atIndex:2];
    [enc setBuffer:context_buf->buf offset:idx_pool_k_off      atIndex:3];
    [enc setBuffer:context_buf->buf offset:iir_state_off       atIndex:4];
    [enc setBuffer:context_buf->buf offset:page_table_off      atIndex:5];
    [enc setBytes:idx_params_ptr    length:params_len          atIndex:6];
    [enc setBuffer:context_buf->buf offset:cold_page_table_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_qsa_kv_write_only(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    size_t          k_layer_off,
    size_t          v_layer_off,
    size_t          idx_raw_k_off,
    size_t          page_table_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_qsa_rope_kv];
    [enc setBuffer:weight_buf->buf  offset:0              atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0              atIndex:1];
    [enc setBuffer:context_buf->buf offset:k_layer_off    atIndex:2];
    [enc setBuffer:context_buf->buf offset:v_layer_off    atIndex:3];
    [enc setBuffer:context_buf->buf offset:idx_raw_k_off  atIndex:4];
    [enc setBuffer:context_buf->buf offset:page_table_off atIndex:5];
    [enc setBytes:params_ptr        length:params_len     atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(2, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_fa4_qsa(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    Qwen4MetalBuf * cold_kv_buf,
    size_t          k_layer_off,
    size_t          v_layer_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    if (n_batch >= 16u && ctx->pso_fa4_qsa_gqa8) {
        [enc setComputePipelineState:ctx->pso_fa4_qsa_gqa8];
        [enc setBuffer:act_buf->buf     offset:0           atIndex:0];
        [enc setBuffer:context_buf->buf offset:k_layer_off atIndex:1];
        [enc setBuffer:context_buf->buf offset:v_layer_off atIndex:2];
        [enc setBytes:params_ptr        length:params_len  atIndex:3];
        [enc setBuffer:cold_kv_buf->buf offset:0           atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(2, n_batch, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        maybe_barrier(ctx, enc);
        return;
    }
    [enc setComputePipelineState:ctx->pso_fa4_qsa];
    [enc setBuffer:act_buf->buf     offset:0           atIndex:0];
    [enc setBuffer:context_buf->buf offset:k_layer_off atIndex:1];
    [enc setBuffer:context_buf->buf offset:v_layer_off atIndex:2];
    [enc setBytes:params_ptr        length:params_len  atIndex:3];
    [enc setBuffer:cold_kv_buf->buf offset:0           atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(16, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_ple_gpu(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * context_buf,
    size_t          ple_ring_off,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);

    [enc setComputePipelineState:ctx->pso_ple_gate_norm];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:ctx->pso_ple_conv_ring];
    [enc setBuffer:weight_buf->buf  offset:0            atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0            atIndex:1];
    [enc setBuffer:context_buf->buf offset:ple_ring_off atIndex:2];
    [enc setBytes:params_ptr        length:params_len   atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(8192 / 128, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_mtp_eh_prep(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_mtp_eh_prep];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_mtp_argmax(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_mtp_argmax];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_full_argmax(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_full_argmax];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_copy_vec4(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_vec4
) {
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_copy_vec4];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((n_vec4 + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_macos_hw_profile(
    uint64_t * sys_total_out,
    uint32_t * p_cores_out,
    uint32_t * e_cores_out,
    uint32_t * logical_cpus_out
) {
    uint64_t mem_total = 0;
    size_t sz = sizeof(mem_total);
    if (sysctlbyname("hw.memsize", &mem_total, &sz, NULL, 0) != 0) {
        mem_total = (uint64_t)[[NSProcessInfo processInfo] physicalMemory];
    }
    uint32_t p_cores = 0;
    sz = sizeof(p_cores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &p_cores, &sz, NULL, 0) != 0) {
        p_cores = 0;
    }
    uint32_t e_cores = 0;
    sz = sizeof(e_cores);
    if (sysctlbyname("hw.perflevel1.physicalcpu", &e_cores, &sz, NULL, 0) != 0) {
        e_cores = 0;
    }
    uint32_t logical = 0;
    sz = sizeof(logical);
    if (sysctlbyname("hw.logicalcpu", &logical, &sz, NULL, 0) != 0 || logical == 0) {
        logical = (uint32_t)[[NSProcessInfo processInfo] processorCount];
    }
    if (p_cores == 0) {
        p_cores = (logical >= 8) ? (logical / 2) : ((logical >= 4) ? 4 : logical);
    }
    if (sys_total_out)    *sys_total_out    = mem_total;
    if (p_cores_out)      *p_cores_out      = p_cores;
    if (e_cores_out)      *e_cores_out      = e_cores;
    if (logical_cpus_out) *logical_cpus_out = logical;
}

void qwen4_macos_memory_snapshot(
    Qwen4MetalCtx * ctx,
    uint64_t * phys_footprint_out,
    uint64_t * resident_rss_out,
    uint64_t * metal_allocated_out,
    uint64_t * sys_avail_out,
    uint64_t * sys_total_out,
    uint64_t * wired_out,
    uint64_t * compressor_out,
    uint64_t * swap_used_out
) {
    @autoreleasepool {
        task_vm_info_data_t vm_info;
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
            if (phys_footprint_out) *phys_footprint_out = (uint64_t)vm_info.phys_footprint;
            if (resident_rss_out)   *resident_rss_out   = (uint64_t)vm_info.resident_size;
        } else {
            if (phys_footprint_out) *phys_footprint_out = 0;
            if (resident_rss_out)   *resident_rss_out   = 0;
        }
        if (metal_allocated_out) {
            *metal_allocated_out = (ctx && ctx->device) ? (uint64_t)[ctx->device currentAllocatedSize] : 0;
        }
        if (sys_total_out) {
            *sys_total_out = (uint64_t)[[NSProcessInfo processInfo] physicalMemory];
        }
        mach_port_t host = mach_host_self();
        vm_size_t page_sz = 16384;
        host_page_size(host, &page_sz);
        vm_statistics64_data_t vm_stat;
        mach_msg_type_number_t host_cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &host_cnt) == KERN_SUCCESS) {
            uint64_t avail_pages = (uint64_t)vm_stat.free_count
                                 + (uint64_t)vm_stat.inactive_count;
            if (sys_avail_out)  *sys_avail_out  = avail_pages * (uint64_t)page_sz;
            if (wired_out)      *wired_out      = (uint64_t)vm_stat.wire_count * (uint64_t)page_sz;
            if (compressor_out) *compressor_out = (uint64_t)vm_stat.compressor_page_count * (uint64_t)page_sz;
        } else {
            if (sys_avail_out)  *sys_avail_out  = 0;
            if (wired_out)      *wired_out      = 0;
            if (compressor_out) *compressor_out = 0;
        }
        mach_port_deallocate(mach_task_self(), host);

        if (swap_used_out) {
            struct xsw_usage xsw;
            size_t xsw_sz = sizeof(xsw);
            if (sysctlbyname("vm.swapusage", &xsw, &xsw_sz, NULL, 0) == 0) {
                *swap_used_out = (uint64_t)xsw.xsu_used;
            } else {
                *swap_used_out = 0;
            }
        }
    }
}

void qwen4_metal_encode_hc_stream_mean(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * dst_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_tok_copy
) {
    if (n_tok_copy == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_hc_stream_mean];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBuffer:dst_buf->buf offset:0 atIndex:1];
    [enc setBytes:params_ptr    length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(4, n_tok_copy, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_rmsnorm(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_rmsnorm];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_conv_2tap(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_conv_2tap];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(16, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_inject_kv(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * kv_ring_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_inject_kv];
    [enc setBuffer:weight_buf->buf  offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf     offset:0 atIndex:1];
    [enc setBuffer:kv_ring_buf->buf offset:0 atIndex:2];
    [enc setBytes:params_ptr        length:params_len atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(2, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_draft_qk(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * weight_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_draft_qk];
    [enc setBuffer:weight_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf    offset:0 atIndex:1];
    [enc setBytes:params_ptr       length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(18, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_swa_gqa(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    Qwen4MetalBuf * kv_ring_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_swa_gqa];
    [enc setBuffer:act_buf->buf     offset:0 atIndex:0];
    [enc setBuffer:kv_ring_buf->buf offset:0 atIndex:1];
    [enc setBytes:params_ptr        length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(16, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_silu_mul(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        stride_floats,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_silu_mul];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    uint32_t s4 = stride_floats >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((s4 + 127u) / 128u, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_add_residual(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        stride_floats,
    uint32_t        n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_add_residual];
    [enc setBuffer:act_buf->buf offset:0 atIndex:0];
    [enc setBytes:params_ptr    length:params_len atIndex:1];
    uint32_t s4 = stride_floats >> 2;
    [enc dispatchThreadgroups:MTLSizeMake((s4 + 127u) / 128u, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    maybe_barrier(ctx, enc);
}

void qwen4_metal_encode_dflash2_topk16(
    Qwen4MetalCtx * ctx,
    Qwen4MetalBuf * core_buf,
    Qwen4MetalBuf * act_buf,
    const void    * params_ptr,
    size_t          params_len,
    uint32_t        n_rows
) {
    if (n_rows == 0u) return;
    id<MTLComputeCommandEncoder> enc = ensure_encoder(ctx);
    [enc setComputePipelineState:ctx->pso_dflash2_topk16];
    [enc setBuffer:core_buf->buf offset:0 atIndex:0];
    [enc setBuffer:act_buf->buf  offset:0 atIndex:1];
    [enc setBytes:params_ptr     length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, n_rows, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    maybe_barrier(ctx, enc);
}

void * qwen4_metal_raw_device(void * ctx_ptr) {
    Qwen4MetalCtx * ctx = (Qwen4MetalCtx *)ctx_ptr;
    return ctx ? (__bridge void *)ctx->device : NULL;
}

void * qwen4_metal_raw_queue(void * ctx_ptr) {
    Qwen4MetalCtx * ctx = (Qwen4MetalCtx *)ctx_ptr;
    return ctx ? (__bridge void *)ctx->queue : NULL;
}

void * qwen4_metal_raw_buf(void * buf_ptr) {
    Qwen4MetalBuf * b = (Qwen4MetalBuf *)buf_ptr;
    return b ? (__bridge void *)b->buf : NULL;
}

void * qwen4_metal_ensure_active_encoder(void * ctx_ptr) {
    Qwen4MetalCtx * ctx = (Qwen4MetalCtx *)ctx_ptr;
    if (!ctx) return NULL;
    return (__bridge void *)ensure_encoder(ctx);
}

void qwen4_metal_barrier_active_encoder(void * ctx_ptr) {
    Qwen4MetalCtx * ctx = (Qwen4MetalCtx *)ctx_ptr;
    if (!ctx || !ctx->active_enc) return;
    maybe_barrier(ctx, ctx->active_enc);
}
