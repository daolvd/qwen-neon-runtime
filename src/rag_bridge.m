#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdlib.h>

// Shared Metal handles exported by `src/metal_bridge.m` so Qwen3.5 RAG kernels execute
// directly inside the SAME Metal CommandBuffer as `qwen4_qgemm` and `qwen4_gdn_*`!
extern void * qwen4_metal_raw_device(void * ctx);
extern void * qwen4_metal_raw_buf(void * buf_wrap);
extern void * qwen4_metal_ensure_active_encoder(void * ctx);
extern void   qwen4_metal_barrier_active_encoder(void * ctx);

typedef struct {
    id<MTLDevice>               device;
    id<MTLLibrary>              library;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_swiglu_mul;
    id<MTLComputePipelineState> pso_residual_add;
    id<MTLComputePipelineState> pso_mul_elemwise;
    id<MTLComputePipelineState> pso_pack_pair;
    id<MTLComputePipelineState> pso_gqa_rope_prep;
    id<MTLComputePipelineState> pso_gqa_causal_attn;
} Qwen35RagMetalCtx;

static id<MTLComputePipelineState> load_rag_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name) {
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        NSLog(@"[Qwen35Rag] Missing Metal kernel %@!", name);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        NSLog(@"[Qwen35Rag] Failed creating PSO for %@: %@", name, err);
        return nil;
    }
    return pso;
}

Qwen35RagMetalCtx * qwen35_rag_metal_init(void * base_ctx, const char * metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)qwen4_metal_raw_device(base_ctx);
        if (!dev || !metallib_path) return NULL;
        NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path]];
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            NSLog(@"[Qwen35Rag] Failed loading metallib %s: %@", metallib_path, err);
            return NULL;
        }
        Qwen35RagMetalCtx * r = (Qwen35RagMetalCtx *)calloc(1, sizeof(Qwen35RagMetalCtx));
        r->device              = dev;
        r->library             = lib;
        r->pso_rmsnorm         = load_rag_pso(dev, lib, @"qwen35_rmsnorm");
        r->pso_swiglu_mul      = load_rag_pso(dev, lib, @"qwen35_swiglu_mul");
        r->pso_residual_add    = load_rag_pso(dev, lib, @"qwen35_residual_add");
        r->pso_mul_elemwise    = load_rag_pso(dev, lib, @"qwen35_mul_elemwise");
        r->pso_pack_pair       = load_rag_pso(dev, lib, @"qwen35_pack_pair");
        r->pso_gqa_rope_prep   = load_rag_pso(dev, lib, @"qwen35_gqa_rope_prep");
        r->pso_gqa_causal_attn = load_rag_pso(dev, lib, @"qwen35_gqa_causal_gated_attn");
        if (!r->pso_rmsnorm || !r->pso_swiglu_mul || !r->pso_residual_add || !r->pso_mul_elemwise
            || !r->pso_pack_pair || !r->pso_gqa_rope_prep || !r->pso_gqa_causal_attn) {
            free(r);
            return NULL;
        }
        return r;
    }
}

void qwen35_rag_metal_free(Qwen35RagMetalCtx * r) {
    if (!r) return;
    @autoreleasepool {
        r->pso_rmsnorm         = nil;
        r->pso_swiglu_mul      = nil;
        r->pso_residual_add    = nil;
        r->pso_mul_elemwise    = nil;
        r->pso_pack_pair       = nil;
        r->pso_gqa_rope_prep   = nil;
        r->pso_gqa_causal_attn = nil;
        r->library             = nil;
        r->device              = nil;
        free(r);
    }
}

void qwen35_rag_encode_rmsnorm(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * w_buf,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            n_batch
) {
    if (n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(w_buf);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_rmsnorm];
    [enc setBuffer:wb offset:0 atIndex:0];
    [enc setBuffer:ab offset:0 atIndex:1];
    [enc setBytes:params_ptr length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_batch, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_swiglu_mul(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            count
) {
    if (count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_swiglu_mul];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    uint32_t tg = (count + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_residual_add(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            count
) {
    if (count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_residual_add];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    uint32_t tg = (count + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_mul_elemwise(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            count
) {
    if (count == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_mul_elemwise];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    uint32_t tg = (count + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_pack_pair(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            total_dim,
    uint32_t            n_batch
) {
    if (total_dim == 0u || n_batch == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_pack_pair];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    uint32_t gx = (total_dim + 63u) / 64u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_gqa_rope_prep(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * w_buf,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            total_heads,
    uint32_t            n_batch,
    uint32_t            head_dim
) {
    if (total_heads == 0u || n_batch == 0u || head_dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(w_buf);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_gqa_rope_prep];
    [enc setBuffer:wb offset:0 atIndex:0];
    [enc setBuffer:ab offset:0 atIndex:1];
    [enc setBytes:params_ptr length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(total_heads, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}

void qwen35_rag_encode_gqa_causal_attn(
    Qwen35RagMetalCtx * r,
    void              * base_ctx,
    void              * act_buf,
    const void        * params_ptr,
    size_t              params_len,
    uint32_t            n_q_heads,
    uint32_t            n_batch,
    uint32_t            head_dim
) {
    if (n_q_heads == 0u || n_batch == 0u || head_dim == 0u) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)qwen4_metal_ensure_active_encoder(base_ctx);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf);
    [enc setComputePipelineState:r->pso_gqa_causal_attn];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_q_heads, n_batch, 1)
        threadsPerThreadgroup:MTLSizeMake(head_dim, 1, 1)];
    qwen4_metal_barrier_active_encoder(base_ctx);
}
