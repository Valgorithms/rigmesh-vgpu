<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use Valgorithms\Rigmesh\Protocol\Dto\RemoteStreamFallbackSpec;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;

/**
 * Evaluates whether a graphics application must avoid user-space API/ICD hooking
 * (e.g., anti-cheat games like Brawlhalla) or raw remote framebuffer transfers that
 * miss real-time frame deadlines over LAN.
 */
final class RemoteStreamFallbackPlanner
{
    public function evaluate(
        string $applicationId,
        bool $antiCheatProtected,
        int $targetFps = 60,
        int $width = 1920,
        int $height = 1080,
        float $linkMbps = 1000.0,
        bool $localGpuContended = false,
        Provenance $provenance = Provenance::Measured,
    ): RemoteStreamFallbackSpec {
        $fps = max(1, $targetFps);
        $budgetMs = round(1000.0 / $fps, 2);

        if ($antiCheatProtected) {
            return new RemoteStreamFallbackSpec(
                applicationId: $applicationId,
                reason: 'Anti-cheat blocks unsigned user-space Vulkan/DirectX hooks; use remote-render + hardware-encoded stream instead of process injection.',
                antiCheatDetected: true,
                videoCodec: 'h265',
                targetFps: $fps,
                maxPipelineMs: $budgetMs,
                recommendedTransport: $linkMbps >= 500.0 ? 'udp-lan-encoded' : 'tcp-lan-encoded',
                localRenderPreferred: !$localGpuContended,
                provenance: $provenance,
            );
        }

        $rawTransferMs = self::estimateRawFrameTransferMs($width, $height, $linkMbps);
        if ($rawTransferMs > $budgetMs) {
            return new RemoteStreamFallbackSpec(
                applicationId: $applicationId,
                reason: sprintf(
                    'Raw %dx%d RGBA frame readback (~%.2f ms on %.0f Mbps link) exceeds %.2f ms budget at %d FPS; encoded streaming or local rendering is required.',
                    $width,
                    $height,
                    $rawTransferMs,
                    $linkMbps,
                    $budgetMs,
                    $fps,
                ),
                antiCheatDetected: false,
                videoCodec: 'h265',
                targetFps: $fps,
                maxPipelineMs: $budgetMs,
                recommendedTransport: $linkMbps >= 500.0 ? 'udp-lan-encoded' : 'tcp-lan-encoded',
                localRenderPreferred: !$localGpuContended,
                provenance: $provenance,
            );
        }

        return new RemoteStreamFallbackSpec(
            applicationId: $applicationId,
            reason: sprintf(
                'Raw %dx%d frame transfer (~%.2f ms) fits within %.2f ms budget; direct virtual GPU proxy is viable when beneficial.',
                $width,
                $height,
                $rawTransferMs,
                $budgetMs,
            ),
            antiCheatDetected: false,
            videoCodec: 'raw-rgba',
            targetFps: $fps,
            maxPipelineMs: $budgetMs,
            recommendedTransport: 'tcp-lan',
            localRenderPreferred: !$localGpuContended,
            provenance: $provenance,
        );
    }

    public static function estimateRawFrameTransferMs(int $width, int $height, float $linkMbps): float
    {
        if ($linkMbps <= 0.0) {
            return INF;
        }
        $bits = (float) ($width * $height * 4 * 8);
        $bitsPerMs = $linkMbps * 1000.0;

        return $bits / $bitsPerMs;
    }
}
