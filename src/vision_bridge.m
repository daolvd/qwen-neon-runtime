#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <ImageIO/ImageIO.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Vision/Vision.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Opaque handle accessors provided by `src/metal_bridge.m`
extern void * qwen4_metal_raw_device(void * ctx);
extern void * qwen4_metal_raw_queue(void * ctx);
extern void * qwen4_metal_raw_buf(void * buf_wrap);

typedef struct {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              library;
    id<MTLComputePipelineState> pso_vit_gemm;
    id<MTLComputePipelineState> pso_vit_ln;
    id<MTLComputePipelineState> pso_vit_rope2d;
    id<MTLComputePipelineState> pso_vit_attn;
    id<MTLCommandBuffer>         active_cmd;
    id<MTLComputeCommandEncoder> active_enc;
    id<MTLCommandBuffer>         inflight_cmd;
    dispatch_semaphore_t         inflight_sem;
} Qwen4VisionMetalCtx;

static id<MTLComputePipelineState> load_vit_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString * name) {
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        NSLog(@"[Qwen4Vision] Missing Metal kernel %@!", name);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        NSLog(@"[Qwen4Vision] Failed creating PSO for %@: %@", name, err);
        return nil;
    }
    return pso;
}

Qwen4VisionMetalCtx * qwen4_vision_metal_init(void * base_ctx, const char * metallib_path) {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)qwen4_metal_raw_device(base_ctx);
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)qwen4_metal_raw_queue(base_ctx);
        if (!dev || !queue) return NULL;

        NSString * pathStr = [NSString stringWithUTF8String:metallib_path];
        NSURL * url = [NSURL fileURLWithPath:pathStr];
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) {
            NSLog(@"[Qwen4Vision] Failed loading metallib %@: %@", pathStr, err);
            return NULL;
        }

        Qwen4VisionMetalCtx * v = (Qwen4VisionMetalCtx *)calloc(1, sizeof(Qwen4VisionMetalCtx));
        v->device       = dev;
        v->queue        = queue;
        v->library      = lib;
        v->inflight_sem = dispatch_semaphore_create(0);
        v->pso_vit_gemm = load_vit_pso(dev, lib, @"qwen4_vit_gemm_f16");
        v->pso_vit_ln   = load_vit_pso(dev, lib, @"qwen4_vit_layernorm_f32_to_f16");
        v->pso_vit_rope2d = load_vit_pso(dev, lib, @"qwen4_vit_rope_2d_qkv");
        v->pso_vit_attn = load_vit_pso(dev, lib, @"qwen4_vit_flash_attn_bidir_hd72");

        if (!v->pso_vit_gemm || !v->pso_vit_ln || !v->pso_vit_rope2d || !v->pso_vit_attn) {
            free(v);
            return NULL;
        }
        return v;
    }
}

void qwen4_vision_metal_free(Qwen4VisionMetalCtx * v) {
    if (!v) return;
    @autoreleasepool {
        if (v->inflight_cmd) {
            dispatch_semaphore_wait(v->inflight_sem, DISPATCH_TIME_FOREVER);
            v->inflight_cmd = nil;
        }
        if (v->active_enc) {
            [v->active_enc endEncoding];
            v->active_enc = nil;
        }
        v->active_cmd     = nil;
        v->inflight_sem   = nil;
        v->pso_vit_gemm   = nil;
        v->pso_vit_ln     = nil;
        v->pso_vit_rope2d = nil;
        v->pso_vit_attn   = nil;
        v->library        = nil;
        v->queue          = nil;
        v->device         = nil;
        free(v);
    }
}

static inline id<MTLComputeCommandEncoder> vit_ensure_enc(Qwen4VisionMetalCtx * v) {
    if (!v->active_cmd) {
        v->active_cmd = [v->queue commandBuffer];
    }
    if (!v->active_enc) {
        v->active_enc = [v->active_cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    return v->active_enc;
}

void qwen4_vision_begin_batch(Qwen4VisionMetalCtx * v) {
    @autoreleasepool {
        (void)vit_ensure_enc(v);
    }
}

void qwen4_vision_submit_async(Qwen4VisionMetalCtx * v) {
    @autoreleasepool {
        if (v->inflight_cmd) {
            dispatch_semaphore_wait(v->inflight_sem, DISPATCH_TIME_FOREVER);
            v->inflight_cmd = nil;
        }
        if (!v->active_cmd) return;
        if (v->active_enc) {
            [v->active_enc endEncoding];
            v->active_enc = nil;
        }
        id<MTLCommandBuffer> cmd = v->active_cmd;
        v->active_cmd = nil;
        dispatch_semaphore_t sem = v->inflight_sem;
        [cmd addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull cb) {
            (void)cb;
            dispatch_semaphore_signal(sem);
        }];
        [cmd commit];
        v->inflight_cmd = cmd;
    }
}

double qwen4_vision_wait_inflight(Qwen4VisionMetalCtx * v) {
    @autoreleasepool {
        if (!v->inflight_cmd) return 0.0;
        id<MTLCommandBuffer> cmd = v->inflight_cmd;
        v->inflight_cmd = nil;
        dispatch_semaphore_wait(v->inflight_sem, DISPATCH_TIME_FOREVER);
        if ([cmd status] == MTLCommandBufferStatusError) {
            NSLog(@"[Qwen4Vision] GPU CommandBuffer error: %@", [cmd error]);
        }
        CFTimeInterval gpu_s = [cmd GPUEndTime] - [cmd GPUStartTime];
        return (gpu_s > 0.0) ? (double)gpu_s * 1000.0 : 0.0;
    }
}

double qwen4_vision_commit_and_wait(Qwen4VisionMetalCtx * v) {
    qwen4_vision_submit_async(v);
    return qwen4_vision_wait_inflight(v);
}

void qwen4_vision_encode_gemm(
    Qwen4VisionMetalCtx * v,
    void * weight_buf_wrap,
    void * act_buf_wrap,
    const void * params_ptr,
    size_t params_len,
    uint32_t m_rows,
    uint32_t n_out
) {
    id<MTLComputeCommandEncoder> enc = vit_ensure_enc(v);
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(weight_buf_wrap);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf_wrap);
    [enc setComputePipelineState:v->pso_vit_gemm];
    [enc setBuffer:wb offset:0 atIndex:0];
    [enc setBuffer:ab offset:0 atIndex:1];
    [enc setBytes:params_ptr length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n_out + 63u) / 64u, (m_rows + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void qwen4_vision_encode_layernorm(
    Qwen4VisionMetalCtx * v,
    void * weight_buf_wrap,
    void * act_buf_wrap,
    const void * params_ptr,
    size_t params_len,
    uint32_t n_rows
) {
    id<MTLComputeCommandEncoder> enc = vit_ensure_enc(v);
    id<MTLBuffer> wb = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(weight_buf_wrap);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf_wrap);
    [enc setComputePipelineState:v->pso_vit_ln];
    [enc setBuffer:wb offset:0 atIndex:0];
    [enc setBuffer:ab offset:0 atIndex:1];
    [enc setBytes:params_ptr length:params_len atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void qwen4_vision_encode_rope2d(
    Qwen4VisionMetalCtx * v,
    void * act_buf_wrap,
    const void * params_ptr,
    size_t params_len,
    uint32_t n_patches,
    uint32_t num_heads
) {
    id<MTLComputeCommandEncoder> enc = vit_ensure_enc(v);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf_wrap);
    [enc setComputePipelineState:v->pso_vit_rope2d];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(n_patches, num_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void qwen4_vision_encode_flash_attn(
    Qwen4VisionMetalCtx * v,
    void * act_buf_wrap,
    const void * params_ptr,
    size_t params_len,
    uint32_t n_patches,
    uint32_t num_heads
) {
    id<MTLComputeCommandEncoder> enc = vit_ensure_enc(v);
    id<MTLBuffer> ab = (__bridge id<MTLBuffer>)qwen4_metal_raw_buf(act_buf_wrap);
    [enc setComputePipelineState:v->pso_vit_attn];
    [enc setBuffer:ab offset:0 atIndex:0];
    [enc setBytes:params_ptr length:params_len atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((n_patches + 31u) / 32u, num_heads, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

// ============================================================================
// Native macOS ImageIO + CoreGraphics Zero-Dependency Image Decoder & Resizer
// Supports PNG, JPEG, WebP, HEIC, TIFF, GIF, BMP natively in sRGB!
// ============================================================================
int32_t qwen4_imageio_probe_size(const uint8_t * data, size_t len, uint32_t * out_w, uint32_t * out_h) {
    @autoreleasepool {
        if (!data || len == 0 || !out_w || !out_h) return -1;
        CFDataRef cfData = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cfData) return -2;
        CGImageSourceRef src = CGImageSourceCreateWithData(cfData, NULL);
        CFRelease(cfData);
        if (!src) return -3;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return -4;
        *out_w = (uint32_t)CGImageGetWidth(img);
        *out_h = (uint32_t)CGImageGetHeight(img);
        CGImageRelease(img);
        return 0;
    }
}

int32_t qwen4_imageio_decode_resize_rgba(
    const uint8_t * data,
    size_t len,
    uint32_t dst_w,
    uint32_t dst_h,
    uint8_t * out_rgba
) {
    @autoreleasepool {
        if (!data || len == 0 || dst_w == 0 || dst_h == 0 || !out_rgba) return -1;
        CFDataRef cfData = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault, data, (CFIndex)len, kCFAllocatorNull);
        if (!cfData) return -2;
        CGImageSourceRef src = CGImageSourceCreateWithData(cfData, NULL);
        CFRelease(cfData);
        if (!src) return -3;
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return -4;

        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        memset(out_rgba, 0, (size_t)dst_w * (size_t)dst_h * 4u);
        CGContextRef ctx = CGBitmapContextCreate(
            out_rgba,
            dst_w,
            dst_h,
            8,
            (size_t)dst_w * 4u,
            cs,
            (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big)
        );
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(img);
            return -5;
        }
        // Fill opaque white background first for transparent PNGs so premultiplied alpha composites cleanly
        CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(ctx, CGRectMake(0, 0, dst_w, dst_h));
        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextDrawImage(ctx, CGRectMake(0, 0, dst_w, dst_h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        return 0;
    }
}

// ============================================================================
// Native macOS Vision.framework ANE OCR (`VNRecognizeTextRequest`)
// Zero external crates, full-res EXIF-aware PNG/JPG/WebP/HEIC/TIFF/BMP support!
// ============================================================================
typedef struct {
    float    x;
    float    y;
    float    w;
    float    h;
    float    confidence;
    uint32_t text_off;
    uint32_t text_len;
    uint32_t pad0;
} Qwen4OcrBox;

typedef struct {
    Qwen4OcrBox * boxes;
    uint32_t      box_count;
    uint32_t      utf8_len;
    char *        utf8_buf;
} Qwen4OcrOutput;

void qwen4_macos_ocr_free(Qwen4OcrOutput * out) {
    if (!out) return;
    if (out->boxes) {
        free(out->boxes);
        out->boxes = NULL;
    }
    if (out->utf8_buf) {
        free(out->utf8_buf);
        out->utf8_buf = NULL;
    }
    out->box_count = 0;
    out->utf8_len = 0;
}

int32_t qwen4_macos_ocr_recognize_bytes(
    const uint8_t * data,
    size_t len,
    const char * languages_csv,
    int32_t fast_level,
    int32_t use_lang_correction,
    Qwen4OcrOutput * out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(Qwen4OcrOutput));
    if (!data || len == 0) return -2;

    @autoreleasepool {
        NSData * nsData = [NSData dataWithBytesNoCopy:(void *)data length:len freeWhenDone:NO];
        if (!nsData) return -3;

        VNImageRequestHandler * handler = [[VNImageRequestHandler alloc] initWithData:nsData options:@{}];
        if (!handler) return -4;

        VNRecognizeTextRequest * req = [[VNRecognizeTextRequest alloc] init];
        req.recognitionLevel = fast_level ? VNRequestTextRecognitionLevelFast : VNRequestTextRecognitionLevelAccurate;
        req.usesLanguageCorrection = (use_lang_correction != 0) ? YES : NO;
        // Avoid macOS Vision.framework ANE/Espresso XPC semaphore deadlock in headless CLI/server
        // processes holding multi-GiB Metal NoCopy arenas; ARM64 Accelerate/NEON OCR stays
        // 100% in-process, deterministic (~200-400 ms), and uses 0 B Metal VRAM!
        req.usesCPUOnly = YES;

        if (@available(macOS 13.0, *)) {
            req.automaticallyDetectsLanguage = YES;
        }

        if (languages_csv && languages_csv[0] != '\0') {
            NSString * csv = [NSString stringWithUTF8String:languages_csv];
            if (csv) {
                NSArray<NSString *> * rawParts = [csv componentsSeparatedByString:@","];
                NSMutableArray<NSString *> * langs = [NSMutableArray arrayWithCapacity:rawParts.count];
                for (NSString * part in rawParts) {
                    NSString * trimmed = [part stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                    if (trimmed.length > 0) {
                        [langs addObject:trimmed];
                    }
                }
                if (langs.count > 0) {
                    req.recognitionLanguages = langs;
                }
            }
        }

        NSError * err = nil;
        BOOL ok = [handler performRequests:@[req] error:&err];
        if (!ok) {
            NSLog(@"[Qwen4Vision] Vision.framework OCR failed: %@", err);
            return -5;
        }

        NSArray<VNRecognizedTextObservation *> * results = req.results;
        if (!results || results.count == 0) {
            return 0;
        }

        // First pass: count valid observations & total UTF-8 byte length
        uint32_t validCount = 0;
        size_t totalUtf8 = 0;
        for (VNRecognizedTextObservation * obs in results) {
            NSArray<VNRecognizedText *> * cands = [obs topCandidates:1];
            if (!cands || cands.count == 0) continue;
            NSString * str = cands[0].string;
            if (!str || str.length == 0) continue;
            const char * utf8 = [str UTF8String];
            if (!utf8) continue;
            size_t slen = strlen(utf8);
            if (slen == 0) continue;
            validCount++;
            totalUtf8 += slen;
        }

        if (validCount == 0 || totalUtf8 == 0) {
            return 0;
        }

        Qwen4OcrBox * boxes = (Qwen4OcrBox *)calloc(validCount, sizeof(Qwen4OcrBox));
        char * utf8Buf = (char *)malloc(totalUtf8 + 1);
        if (!boxes || !utf8Buf) {
            free(boxes);
            free(utf8Buf);
            return -6;
        }

        uint32_t idx = 0;
        uint32_t cursor = 0;
        for (VNRecognizedTextObservation * obs in results) {
            NSArray<VNRecognizedText *> * cands = [obs topCandidates:1];
            if (!cands || cands.count == 0) continue;
            VNRecognizedText * top = cands[0];
            NSString * str = top.string;
            if (!str || str.length == 0) continue;
            const char * utf8 = [str UTF8String];
            if (!utf8) continue;
            size_t slen = strlen(utf8);
            if (slen == 0) continue;
            if (idx >= validCount || (size_t)cursor + slen > totalUtf8) break;

            CGRect bb = obs.boundingBox;
            float topY = (float)(1.0 - (bb.origin.y + bb.size.height));
            if (topY < 0.0f) topY = 0.0f;
            if (topY > 1.0f) topY = 1.0f;

            boxes[idx].x = (float)bb.origin.x;
            boxes[idx].y = topY;
            boxes[idx].w = (float)bb.size.width;
            boxes[idx].h = (float)bb.size.height;
            boxes[idx].confidence = top.confidence;
            boxes[idx].text_off = cursor;
            boxes[idx].text_len = (uint32_t)slen;
            boxes[idx].pad0 = 0;

            memcpy(utf8Buf + cursor, utf8, slen);
            cursor += (uint32_t)slen;
            idx++;
        }
        utf8Buf[cursor] = '\0';

        out->boxes = boxes;
        out->box_count = idx;
        out->utf8_buf = utf8Buf;
        out->utf8_len = cursor;
        return 0;
    }
}
