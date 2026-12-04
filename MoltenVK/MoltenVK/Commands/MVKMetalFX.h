/*
 * MVKMetalFX.h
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

#pragma once

#include "MVKFoundation.h"

#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>

class MVKCommandBuffer;
class MVKCommandEncoder;
class MVKDevice;

#define MVK_MFX_LAYOUT 0x4D564B4D46583100ULL  // "MVKMFX1"
#define MVK_MFX_MAGIC  0x3158464DU             // "MFX1"

#pragma pack(push, 1)
typedef struct {
	uint32_t magic;
	uint32_t size;
	uint64_t color;
	uint64_t output;
	uint64_t depth;
	uint64_t motion;
	uint32_t inWidth;
	uint32_t inHeight;
	uint32_t outWidth;
	uint32_t outHeight;
	float    jitterX;
	float    jitterY;
	float    mvScaleX;
	float    mvScaleY;
	uint32_t reset;
	uint32_t flags;
	float    sharpness;
	float    preExposure;
} MVKMetalFXScaleInfo;
#pragma pack(pop)

static_assert(sizeof(MVKMetalFXScaleInfo) == 88, "MVKMetalFXScaleInfo must match ngxcore.c mfx_info");

// Returns true if the push constants were intercepted as a MetalFX upscale request.
bool mvkMFXTryRecord(VkCommandBuffer commandBuffer,
					 VkPipelineLayout layout,
					 VkShaderStageFlags stageFlags,
					 uint32_t offset,
					 uint32_t size,
					 const void* pValues);

bool mvkMFXIsEnabled();
bool mvkMFXSpoofNVIDIA();
bool mvkMFXLogEnabled();

// Emits one unconditional stderr line when MVK_MFX is enabled, so a run can
// prove which MoltenVK binary is actually loaded.
void mvkMFXLogBuildActive();

// Encodes a MetalFX temporal scale. Returns true if encoded.
bool mvkMFXEncodeTemporalScale(MVKCommandEncoder* cmdEncoder, const MVKMetalFXScaleInfo& info);
