<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu\Tests;

use PHPUnit\Framework\TestCase;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\DeviceKind;
use Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Vgpu\PoolMember;
use Valgorithms\Rigmesh\Vgpu\VirtualGpuPool;

final class VgpuHostDomainTest extends TestCase
{
    public function testDescriptorDeduplicatesVramAcrossColocatedPeersButSumsMultiGpuOnSamePeer(): void
    {
        $gb = 1024 * 1024 * 1024;
        $pool = new VirtualGpuPool(
            poolId: 'pool-test',
            members: [
                new PoolMember(
                    backendKey: 'host-gpu0',
                    device: new DeviceInfo('GPU.0', DeviceKind::Dgpu, 'Host GPU 0', 'vulkan', memoryBytes: 12 * $gb, hostDomain: 'host-alpha'),
                    peerId: 'peer_host',
                    isLocal: true,
                ),
                new PoolMember(
                    backendKey: 'host-gpu1',
                    device: new DeviceInfo('GPU.1', DeviceKind::Dgpu, 'Host GPU 1', 'vulkan', memoryBytes: 8 * $gb, hostDomain: 'host-alpha'),
                    peerId: 'peer_host',
                    isLocal: true,
                ),
                new PoolMember(
                    backendKey: 'vm-gpup',
                    device: new DeviceInfo('GPU.0', DeviceKind::Dgpu, 'VM GPU-P', 'vulkan', memoryBytes: 12 * $gb, hostDomain: 'HOST-ALPHA'),
                    peerId: 'peer_vm',
                    isLocal: false,
                ),
                new PoolMember(
                    backendKey: 'beta-gpu0',
                    device: new DeviceInfo('GPU.0', DeviceKind::Dgpu, 'Remote GPU', 'vulkan', memoryBytes: 16 * $gb, hostDomain: 'host-beta'),
                    peerId: 'peer_beta',
                    isLocal: false,
                ),
            ],
            osEnv: OsEnvironment::Windows,
        );

        // host-alpha: max(peer_host=20GB, peer_vm=12GB) = 20GB; host-beta: 16GB => 36GB total (not 48GB).
        self::assertSame(36 * $gb, $pool->descriptor()->aggregatedMemoryBytes);

        $discovered = null;
        $pool->discover()->then(static function (array $list) use (&$discovered): void {
            $discovered = $list[0];
        });
        self::assertNotNull($discovered);
        self::assertSame(2, $discovered->metadata['distinct_host_domains']);
        self::assertSame(3, $discovered->metadata['colocated_member_count']);
    }

    public function testSubmitFrameBlocksFakeSameHostContentionSwitchButAllowsDirectSpeedup(): void
    {
        $pool = new VirtualGpuPool(
            members: [
                new PoolMember(
                    backendKey: 'local-host',
                    device: new DeviceInfo('GPU.0', DeviceKind::Dgpu, 'Host GPU', 'vulkan', memoryBytes: 12_000_000_000, hostDomain: 'host-alpha'),
                    peerId: 'peer_host',
                    isLocal: true,
                    executor: static fn (string $op, string $payload): string => 'host:' . $payload,
                ),
                new PoolMember(
                    backendKey: 'colocated-vm',
                    device: new DeviceInfo('GPU.0', DeviceKind::Dgpu, 'VM GPU-P', 'vulkan', memoryBytes: 12_000_000_000, hostDomain: 'host-alpha'),
                    peerId: 'peer_vm',
                    isLocal: false,
                    executor: static fn (string $op, string $payload): string => 'vm:' . $payload,
                ),
            ],
        );

        $session = $pool->openSession('app-test');
        $spec = new WorkloadSpec('render.frame', maxP95Ms: 25.0, maxMissRate: 0.05);

        $localContended = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            sampleCount: 10,
            computeP50Ms: 10.0,
            computeP95Ms: 12.0,
            hostGpuPercent: 90.0,
            localContentionGpuPercent: 90.0,
            provenance: Provenance::Measured,
        );
        $fakeRelief = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_vm',
            isRemote: true,
            sampleCount: 10,
            wireRttP50Ms: 1.0,
            wireRttP95Ms: 2.0,
            computeP50Ms: 10.0,
            computeP95Ms: 12.0,
            hostGpuPercent: 5.0,
            provenance: Provenance::Measured,
        );

        $res1 = $pool->submitFrame($session->sessionId, $spec, $localContended, ['colocated-vm' => $fakeRelief], 1.0, 'p1');
        self::assertSame('local-host', $res1['backend_key']);
        self::assertSame('does_not_benefit', $res1['verdict']);
        self::assertNull($res1['migration']);

        // Genuine latency improvement (e.g. slow local CPU -> fast co-located GPU) still switches.
        $slowLocal = new CandidateMetrics(
            targetDeviceId: 'CPU.0',
            sampleCount: 10,
            computeP50Ms: 18.0,
            computeP95Ms: 22.0,
            provenance: Provenance::Measured,
        );
        $fastSameHost = new CandidateMetrics(
            targetDeviceId: 'GPU.0',
            targetPeerId: 'peer_vm',
            isRemote: true,
            sampleCount: 10,
            wireRttP50Ms: 1.0,
            wireRttP95Ms: 2.0,
            computeP50Ms: 4.0,
            computeP95Ms: 5.0,
            provenance: Provenance::Measured,
        );
        $res2 = $pool->submitFrame($session->sessionId, $spec, $slowLocal, ['colocated-vm' => $fastSameHost], 2.0, 'p2');
        self::assertSame('colocated-vm', $res2['backend_key']);
        self::assertSame('benefits', $res2['verdict']);
        self::assertNotNull($res2['migration']);
    }
}
