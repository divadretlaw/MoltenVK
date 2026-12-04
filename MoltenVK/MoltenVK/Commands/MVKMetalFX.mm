/*
 * MVKMetalFX.mm
 *
 * Copyright (c) 2015-2026 The Brenwill Workshop Ltd. (http://www.brenwill.com)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *     http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "MVKMetalFX.h"
#include "MVKCmdTransfer.h"
#include "MVKCommandBuffer.h"
#include "MVKCommandPool.h"
#include "MVKDevice.h"
#include "MVKImage.h"
#include "MVKFoundation.h"
#include "MVKLogging.h"

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>

#include <mutex>
#include <atomic>
#include <unordered_map>
#include <string>
#include <cmath>
#include <cstdlib>

using namespace std;

static bool mvkEnvBool(const char* name) {
	const char* v = getenv(name);
	return v && v[0] == '1' && v[1] == '\0';
}

bool mvkMFXIsEnabled() {
	static bool enabled = mvkEnvBool("MVK_MFX");
	return enabled;
}

bool mvkMFXSpoofNVIDIA() {
	static bool enabled = mvkEnvBool("MVK_SPOOF_NVIDIA");
	return enabled;
}

bool mvkMFXLogEnabled() {
	static bool enabled = mvkEnvBool("MVK_MFX_LOG");
	return enabled;
}

static int mvkMFXDepthReversedOverride() {
	static int val = []() {
		const char* v = getenv("MVK_MFX_DEPTH_REVERSED");
		if (!v || !v[0]) { return -2; }
		if (v[0] == '-' && v[1] == '1' && v[2] == '\0') { return -1; }
		if (v[0] == '0' && v[1] == '\0') { return 0; }
		if (v[0] == '1' && v[1] == '\0') { return 1; }
		return -2;
	}();
	return val;
}

// Unconditional one-line banner, deliberately not gated on MVK_MFX_LOG: it is
// used to prove that a run actually loaded this build and saw MVK_MFX. Without
// it, a stock MoltenVK silently ignores MVK_MFX and the absence of diagnostics
// is indistinguishable from "the game never called EvaluateFeature".
void mvkMFXLogBuildActive() {
	static std::atomic<bool> logged{false};
	if (logged.exchange(true)) { return; }
	if (!mvkMFXIsEnabled()) { return; }
	fprintf(stderr, "[mvk-mfx] MetalFX build active (MVK_MFX=1, spoof=%d, log=%d)\n",
			mvkMFXSpoofNVIDIA() ? 1 : 0, mvkMFXLogEnabled() ? 1 : 0);
	fflush(stderr);
}

static void mvkMFXLog(const char* fmt, ...) {
	if (!mvkMFXLogEnabled()) { return; }
	va_list args;
	va_start(args, fmt);
	fprintf(stderr, "[mvk-mfx] ");
	vfprintf(stderr, fmt, args);
	fprintf(stderr, "\n");
	va_end(args);
}

// Emits a diagnostic at most once per process for the given bit. Failure paths
// run every frame, so logging them unconditionally would bury the useful lines.
static void mvkMFXLogOnce(uint32_t bit, const char* fmt, ...) {
	static std::atomic<uint32_t> loggedOnce{0};
	uint32_t mask = 1u << bit;
	if (loggedOnce.fetch_or(mask) & mask) { return; }
	if (!mvkMFXLogEnabled()) { return; }
	va_list args;
	va_start(args, fmt);
	fprintf(stderr, "[mvk-mfx] ");
	vfprintf(stderr, fmt, args);
	fprintf(stderr, "\n");
	va_end(args);
}

#pragma mark -
#pragma mark MVKMetalFXScalerCache

struct MVKMetalFXScalerKey {
	// The dimensions of the actual Metal textures, NOT the (possibly smaller)
	// render sub-rect advertised by NGX. MetalFX requires the textures it is
	// handed to match the descriptor dimensions.
	uint32_t inW, inH, outW, outH;
	uint32_t colorFmt, depthFmt, motionFmt, outFmt;
	// True when the render sub-rect is smaller than the input texture; the
	// scaler then uses inputContentWidth/Height instead of being recreated.
	uint32_t dynamic;
	// Descriptor-only NGX motion vector flags (MVLowRes / MVJittered).
	uint32_t mvFlags;
	bool operator==(const MVKMetalFXScalerKey& o) const {
		return inW == o.inW && inH == o.inH && outW == o.outW && outH == o.outH &&
			   colorFmt == o.colorFmt && depthFmt == o.depthFmt &&
			   motionFmt == o.motionFmt && outFmt == o.outFmt &&
			   dynamic == o.dynamic && mvFlags == o.mvFlags;
	}
};

struct MVKMetalFXScalerKeyHash {
	size_t operator()(const MVKMetalFXScalerKey& k) const {
		size_t h = k.inW;
		h = h * 1315423911u ^ k.inH;
		h = h * 1315423911u ^ k.outW;
		h = h * 1315423911u ^ k.outH;
		h = h * 1315423911u ^ k.colorFmt;
		h = h * 1315423911u ^ k.depthFmt;
		h = h * 1315423911u ^ k.motionFmt;
		h = h * 1315423911u ^ k.outFmt;
		h = h * 1315423911u ^ k.dynamic;
		h = h * 1315423911u ^ k.mvFlags;
		return h;
	}
};

struct MVKMetalFXScalerCache {
	mutex lock;
	unordered_map<MVKMetalFXScalerKey, id<MTLFXTemporalScaler>, MVKMetalFXScalerKeyHash> scalers;
	id<MTLFXTemporalScaler> lastScaler = nil;
	// MetalFX encoders are not placed in app order relative to MoltenVK's
	// encoders, so a fence is used to bracket each upscale.
	id<MTLFence> fence = nil;
	// Usage warnings are emitted once per texture role, not per frame.
	uint32_t loggedUsage = 0;
	// Total number of upscales, used to limit per-frame diagnostics.
	uint64_t encodeCount = 0;

	~MVKMetalFXScalerCache() {
		for (auto& kv : scalers) { [kv.second release]; }
		scalers.clear();
		[fence release];
	}
};

// Lazy creation of the cache pointer itself is shared between all devices, so
// two command buffers recording in parallel cannot create two caches.
static mutex sCacheInitLock;

static MVKMetalFXScalerCache* mvkMFXEnsureCache(MVKDevice* dev) {
	if (!dev) { return nullptr; }
	lock_guard<mutex> guard(sCacheInitLock);
	auto* cache = dev->getMetalFXScalerCache();
	if (cache) { return cache; }
	cache = new MVKMetalFXScalerCache();
	dev->setMetalFXScalerCache(cache);
	return cache;
}

void mvkMFXDestroyCache(MVKDevice* dev) {
	if (!dev) { return; }
	lock_guard<mutex> guard(sCacheInitLock);
	auto* cache = dev->getMetalFXScalerCache();
	if (cache) {
		dev->setMetalFXScalerCache(nullptr);
		delete cache;
	}
}

#pragma mark -
#pragma mark Encode

// NGX feature flags (NVSDK_NGX_DLSS_Feature_Flags_*).
static const uint32_t kMVKMFXFlagMVLowRes      = 1u << 1;
static const uint32_t kMVKMFXFlagMVJittered    = 1u << 2;
static const uint32_t kMVKMFXFlagDepthInverted = 1u << 3;

static Class mvkMFXDescriptorClass() {
	static Class cls = NSClassFromString(@"MTLFXTemporalScalerDescriptor");
	return cls;
}

static id<MTLTexture> mvkMFXGetTexture(MVKImage* img) {
	return img ? img->getMTLTexture() : nil;
}

// MetalFX requires single-sample, non-array 2D textures for every role.
static bool mvkMFXIsUsableTexture(id<MTLTexture> tex) {
	if (!tex) { return true; }
	return tex.textureType == MTLTextureType2D && tex.sampleCount == 1 && tex.arrayLength == 1;
}

static bool mvkMFXUsageOK(MVKMetalFXScalerCache* cache, id<MTLTexture> tex,
						  MTLTextureUsage need, const char* role, uint32_t roleBit) {
	if (!tex || need == MTLTextureUsageUnknown) { return true; }
	if ((tex.usage & need) == need) { return true; }
	if (cache && !(cache->loggedUsage & roleBit)) {
		cache->loggedUsage |= roleBit;
		mvkMFXLog("%s texture usage 0x%lx lacks required 0x%lx, skipping MetalFX",
				  role, (unsigned long)tex.usage, (unsigned long)need);
	}
	return false;
}

// From the reference MetalFX integration: keep dynamic-resolution content
// within the range the device supports for the output size.
static uint32_t mvkMFXClampContentDim(uint32_t content, uint32_t inputMax,
									  uint32_t outputDim, float minScale, float maxScale) {
	uint32_t lo = 1;
	uint32_t hi = inputMax;
	if (maxScale > 0.0f) {
		uint32_t minDim = (uint32_t)ceilf((float)outputDim / maxScale);
		if (minDim > lo) { lo = minDim; }
	}
	if (minScale > 0.0f) {
		uint32_t maxDim = (uint32_t)floorf((float)outputDim / minScale);
		if (maxDim < hi) { hi = maxDim; }
	}
	if (lo > hi) { return inputMax; }
	if (content < lo) { return lo; }
	if (content > hi) { return hi; }
	return content;
}

bool mvkMFXEncodeTemporalScale(MVKCommandEncoder* cmdEncoder, const MVKMetalFXScaleInfo& info) {
	if (!mvkMFXIsEnabled() || !cmdEncoder) { return false; }
	if (@available(macOS 13.0, *)) {
		@autoreleasepool {
			MVKDevice* mvkDev = cmdEncoder->getDevice();
			id<MTLDevice> mtlDev = cmdEncoder->getMTLDevice();
			id<MTLCommandBuffer> mtlCmdBuf = cmdEncoder->getMTLCommandBuffer();
			if (!mtlDev || !mtlCmdBuf) { return false; }

			MVKImage* colorImg = (MVKImage*)info.color;
			MVKImage* outImg = (MVKImage*)info.output;
			MVKImage* depthImg = info.depth ? (MVKImage*)info.depth : nullptr;
			MVKImage* motionImg = info.motion ? (MVKImage*)info.motion : nullptr;

			// MetalFX takes a single plane texture; multi-plane images (D/S,
			// YCbCr) would bind the wrong plane and produce garbage.
			if ((colorImg && colorImg->getPlaneCount() != 1) ||
				(outImg && outImg->getPlaneCount() != 1) ||
				(depthImg && depthImg->getPlaneCount() != 1) ||
				(motionImg && motionImg->getPlaneCount() != 1)) {
				mvkMFXLogOnce(0, "multi-plane image passed to MetalFX, skipping");
				return false;
			}

			id<MTLTexture> colorTex = mvkMFXGetTexture(colorImg);
			id<MTLTexture> outTex = mvkMFXGetTexture(outImg);
			id<MTLTexture> depthTex = mvkMFXGetTexture(depthImg);
			id<MTLTexture> motionTex = mvkMFXGetTexture(motionImg);
			// MetalFX temporal scaling needs all four inputs. Missing depth or
			// motion would make the scaler reproject against nothing.
			if (!colorTex || !outTex || !depthTex || !motionTex) {
				mvkMFXLogOnce(1, "missing required textures color=%p depth=%p motion=%p out=%p",
							  colorTex, depthTex, motionTex, outTex);
				return false;
			}
			if (!mvkMFXIsUsableTexture(colorTex) || !mvkMFXIsUsableTexture(outTex) ||
				!mvkMFXIsUsableTexture(depthTex) || !mvkMFXIsUsableTexture(motionTex)) {
				mvkMFXLogOnce(2, "unsupported texture type/sample/array count, skipping MetalFX");
				return false;
			}

			// The descriptor must match the actual textures. NGX's inWidth /
			// inHeight describe the (possibly smaller) render sub-rect, which
			// is input content, not the texture extent.
			const uint32_t inW = (uint32_t)colorTex.width;
			const uint32_t inH = (uint32_t)colorTex.height;
			const uint32_t outW = (uint32_t)outTex.width;
			const uint32_t outH = (uint32_t)outTex.height;

			if ((info.outWidth && info.outWidth != outW) || (info.outHeight && info.outHeight != outH)) {
				mvkMFXLogOnce(7, "requested output %ux%u differs from output texture %ux%u",
							  info.outWidth, info.outHeight, outW, outH);
			}

			uint32_t contentW = info.inWidth ? info.inWidth : inW;
			uint32_t contentH = info.inHeight ? info.inHeight : inH;
			if (contentW > inW) { contentW = inW; }
			if (contentH > inH) { contentH = inH; }
			const bool dynamic = (contentW != inW) || (contentH != inH);

			const uint32_t mvFlags = info.flags & (kMVKMFXFlagMVLowRes | kMVKMFXFlagMVJittered);
			// NGX MVLowRes is set when MVs are at render (input) resolution;
			// without it they are output resolution. Only switch to
			// output-resolution MVs when the motion texture actually is
			// output-sized, otherwise MetalFX samples past its end.
			const bool mvAtOutput = (mvFlags & kMVKMFXFlagMVLowRes) == 0 && outW != inW &&
									motionTex && motionTex.width >= outW;
			// Descriptor-only flags: jittered MVs, plus the resolved MV resolution.
			// The resolved bit must be keyed because it changes scaler creation.
			const uint32_t mvKey = (mvFlags & kMVKMFXFlagMVJittered) | (mvAtOutput ? (1u << 5) : 0u);

			MVKMetalFXScalerKey key = {};
			key.inW = inW;
			key.inH = inH;
			key.outW = outW;
			key.outH = outH;
			key.colorFmt = (uint32_t)colorTex.pixelFormat;
			key.depthFmt = depthTex ? (uint32_t)depthTex.pixelFormat : 0;
			key.motionFmt = motionTex ? (uint32_t)motionTex.pixelFormat : 0;
			key.outFmt = (uint32_t)outTex.pixelFormat;
			key.dynamic = dynamic ? 1u : 0u;
			key.mvFlags = mvKey;

			MVKMetalFXScalerCache* cache = mvkMFXEnsureCache(mvkDev);
			if (!cache) { return false; }

			// Serialize access to the scaler: the instance is mutated per frame
			// and must not be encoded by two command buffers at once.
			lock_guard<mutex> guard(cache->lock);

			id<MTLFXTemporalScaler> scaler = nil;
			bool fresh = false;
			auto it = cache->scalers.find(key);
			if (it != cache->scalers.end()) {
				scaler = it->second;
				// A nil entry records a creation failure for this key, so a
				// configuration MetalFX can never support is not retried every
				// frame (which is expensive and floods the log).
				if (!scaler) { return false; }
			} else {
				Class descCls = mvkMFXDescriptorClass();
				if (!descCls) { mvkMFXLogOnce(6, "MTLFXTemporalScalerDescriptor unavailable"); return false; }
				MTLFXTemporalScalerDescriptor* desc = (MTLFXTemporalScalerDescriptor*)[[descCls alloc] init];
				desc.inputWidth = inW;
				desc.inputHeight = inH;
				desc.outputWidth = outW;
				desc.outputHeight = outH;
				desc.colorTextureFormat = colorTex.pixelFormat;
				desc.depthTextureFormat = depthTex ? depthTex.pixelFormat : MTLPixelFormatInvalid;
				desc.motionTextureFormat = motionTex ? motionTex.pixelFormat : MTLPixelFormatInvalid;
				desc.outputTextureFormat = outTex.pixelFormat;
				desc.autoExposureEnabled = NO;
				if (dynamic) {
					desc.inputContentPropertiesEnabled = YES;
					if (@available(macOS 14.0, *)) {
						desc.inputContentMinScale = [descCls supportedInputContentMinScaleForDevice: mtlDev];
						desc.inputContentMaxScale = [descCls supportedInputContentMaxScaleForDevice: mtlDev];
					}
				}
				if (@available(macOS 27.0, *)) {
					desc.outputResolutionMotionVectorsEnabled = mvAtOutput;
					desc.jitteredMotionVectorsEnabled = (mvFlags & kMVKMFXFlagMVJittered) != 0;
				}

				scaler = [desc newTemporalScalerWithDevice: mtlDev];
				[desc release];
				if (!scaler) {
					mvkMFXLogOnce(5, "failed to create temporal scaler %ux%u -> %ux%u color=%u depth=%u motion=%u out=%u dynamic=%d (not retried)",
								  inW, inH, outW, outH, key.colorFmt, key.depthFmt, key.motionFmt, key.outFmt, dynamic ? 1 : 0);
					cache->scalers[key] = nil;
					return false;
				}
				cache->scalers[key] = scaler;
				fresh = true;
				mvkMFXLog("created temporal scaler %ux%u -> %ux%u color=%u depth=%u motion=%u out=%u dynamic=%d mvflags=%u mvOut=%d",
						  inW, inH, outW, outH, key.colorFmt, key.depthFmt, key.motionFmt, key.outFmt,
						  dynamic ? 1 : 0, mvKey, mvAtOutput ? 1 : 0);
			}

			// Insufficient texture usage would make MetalFX read/write garbage;
			// skip instead of producing artifacts.
			if (!mvkMFXUsageOK(cache, colorTex, scaler.colorTextureUsage, "color", 1u << 0) ||
				!mvkMFXUsageOK(cache, depthTex, scaler.depthTextureUsage, "depth", 1u << 1) ||
				!mvkMFXUsageOK(cache, motionTex, scaler.motionTextureUsage, "motion", 1u << 2) ||
				!mvkMFXUsageOK(cache, outTex, scaler.outputTextureUsage, "output", 1u << 3)) {
				return false;
			}

			// Keep dynamic content inside the device-supported scale range.
			if (dynamic) {
				if (@available(macOS 14.0, *)) {
					Class descCls = mvkMFXDescriptorClass();
					float minScale = [descCls supportedInputContentMinScaleForDevice: mtlDev];
					float maxScale = [descCls supportedInputContentMaxScaleForDevice: mtlDev];
					uint32_t clampedW = mvkMFXClampContentDim(contentW, inW, outW, minScale, maxScale);
					uint32_t clampedH = mvkMFXClampContentDim(contentH, inH, outH, minScale, maxScale);
					if (clampedW != contentW || clampedH != contentH) {
						mvkMFXLog("clamped dynamic content %ux%u -> %ux%u (scale %.2f..%.2f)",
								  contentW, contentH, clampedW, clampedH, minScale, maxScale);
						contentW = clampedW;
						contentH = clampedH;
					}
				}
			}

			// MetalFX inserts its encoders out of order, so merely ending the
			// current encoder does not order the game's work against the scaler.
			// Bracket the upscale with a fence: signal it after all previous
			// work, let MetalFX wait on and re-signal it, then wait on it before
			// any later work. Without this the scaler races the frame it reads
			// and whatever consumes its output.
			if (!cache->fence) {
				cache->fence = [mtlDev newFence];
			}
			id<MTLComputeCommandEncoder> preEnc = nil;
			if (cache->fence) {
				preEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
				if (preEnc) { [preEnc updateFence: cache->fence]; }
			}
			cmdEncoder->endCurrentMetalEncoding();

			scaler.colorTexture = colorTex;
			scaler.depthTexture = depthTex;
			scaler.motionTexture = motionTex;
			scaler.outputTexture = outTex;
			scaler.inputContentWidth = contentW;
			scaler.inputContentHeight = contentH;
			scaler.jitterOffsetX = info.jitterX;
			scaler.jitterOffsetY = info.jitterY;
			scaler.motionVectorScaleX = info.mvScaleX;
			scaler.motionVectorScaleY = info.mvScaleY;
			bool reset = info.reset != 0 || fresh || (cache->lastScaler != scaler);
			scaler.reset = reset;
			int depthOverride = mvkMFXDepthReversedOverride();
			if (depthOverride == -2) {
				scaler.depthReversed = (info.flags & kMVKMFXFlagDepthInverted) != 0;
			} else {
				scaler.depthReversed = depthOverride > 0;
			}
			scaler.preExposure = info.preExposure > 0.0f ? info.preExposure : 1.0f;

			// MetalFX documents that the output texture must use private storage.
			// A shared/IOSurface-backed output still encodes but is a likely
			// source of artifacts, so surface it once.
			if (outTex.storageMode != MTLStorageModePrivate) {
				mvkMFXLogOnce(4, "output texture storage mode %lu is not private (MetalFX expects private)",
							  (unsigned long)outTex.storageMode);
			}

			cache->encodeCount++;
			if (cache->encodeCount <= 3 || cache->encodeCount % 600 == 0) {
				mvkMFXLog("temporal #%llu tex %ux%u -> %ux%u content %ux%u dynamic=%d "
						  "fmt c=%u d=%u m=%u o=%u mvflags=%u reset=%d depthRev=%d "
						  "jitter=(%.3f,%.3f) mvScale=(%.4f,%.4f) preExp=%.3f",
						  (unsigned long long)cache->encodeCount, inW, inH, outW, outH,
						  contentW, contentH, dynamic ? 1 : 0, key.colorFmt, key.depthFmt,
						  key.motionFmt, key.outFmt, mvFlags, reset ? 1 : 0,
						  scaler.depthReversed ? 1 : 0, info.jitterX, info.jitterY,
						  info.mvScaleX, info.mvScaleY,
						  info.preExposure > 0.0f ? info.preExposure : 1.0f);
			}

			scaler.fence = cache->fence;

			[scaler encodeToCommandBuffer: mtlCmdBuf];

			scaler.colorTexture = nil;
			scaler.depthTexture = nil;
			scaler.motionTexture = nil;
			scaler.outputTexture = nil;
			scaler.fence = nil;
			cache->lastScaler = scaler;

			if (cache->fence) {
				id<MTLComputeCommandEncoder> postEnc = cmdEncoder->getMTLComputeEncoder(kMVKCommandUseDispatch);
				if (postEnc) { [postEnc waitForFence: cache->fence]; }
				// End this encoder so a following MetalFX call cannot update
				// the same fence in the encoder that just waited on it.
				cmdEncoder->endCurrentMetalEncoding();
			} else {
				cmdEncoder->markMetalFXBarrier();
			}
			return true;
		}
	}
	mvkMFXLogOnce(3, "MetalFX temporal scaler unavailable on this OS");
	return false;
}

bool mvkMFXTryRecord(VkCommandBuffer commandBuffer,
					 VkPipelineLayout layout,
					 VkShaderStageFlags stageFlags,
					 uint32_t offset,
					 uint32_t size,
					 const void* pValues) {
	if (!mvkMFXIsEnabled()) { return false; }
	if ((uint64_t)(uintptr_t)layout != MVK_MFX_LAYOUT) { return false; }
	if (offset != 0 || size != sizeof(MVKMetalFXScaleInfo) || !pValues) { return false; }
	auto* info = (const MVKMetalFXScaleInfo*)pValues;
	if (info->magic != MVK_MFX_MAGIC || info->size != sizeof(MVKMetalFXScaleInfo)) { return false; }

	MVKCommandBuffer* cmdBuff = MVKCommandBuffer::getMVKCommandBuffer(commandBuffer);
	MVKCmdMetalFXScale* cmd = cmdBuff->getCommandPool()->_cmdMetalFXScalePool.acquireObject();
	VkResult rslt = cmd->setContent(cmdBuff, *info);
	if (rslt == VK_SUCCESS) {
		cmdBuff->addCommand(cmd);
	} else {
		cmdBuff->setConfigurationResult(rslt);
	}
	return true;
}
