<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu\Tests;

use PHPUnit\Framework\TestCase;
use React\EventLoop\StreamSelectLoop;
use React\Socket\ConnectionInterface;
use React\Socket\Connector;
use RuntimeException;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\DeviceKind;
use Valgorithms\Rigmesh\Protocol\Enum\GpuSchedulingMode;
use Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;
use Valgorithms\Rigmesh\Protocol\Framing\FrameCodec;
use Valgorithms\Rigmesh\Vgpu\IcdBridgeServer;
use Valgorithms\Rigmesh\Vgpu\PoolMember;
use Valgorithms\Rigmesh\Vgpu\RemoteStreamFallbackPlanner;
use Valgorithms\Rigmesh\Vgpu\VirtualGpuPool;

final class VgpuTest extends TestCase
{
    /**
     * @param array<string, list<string>> $log
     */
    private function makePool(array &$log, bool $remoteThrows = false): VirtualGpuPool
    {
        return new VirtualGpuPool(
            poolId: 'pool-test',
            displayName: 'Rigmesh Virtual Pooled GPU',
            members: [
                new PoolMember(
                    backendKey: 'local:dgpu.0',
                    device: new DeviceInfo('dgpu.0', DeviceKind::Dgpu, 'Local dGPU', 'vulkan', 'Generic', null, 8_589_934_592, Provenance::Simulated, OsEnvironment::LinuxNative),
                    peerId: null,
                    healthy: true,
                    weight: 2.0,
                    isLocal: true,
                    executor: static function (string $op, string $payload) use (&$log): string {
                        $log['local:dgpu.0'][] = $op;

                        return 'local:' . $payload;
                    },
                ),
                new PoolMember(
                    backendKey: 'peer-rig:dgpu.1',
                    device: new DeviceInfo('dgpu.1', DeviceKind::Dgpu, 'Peer Desktop GPU', 'vulkan', 'Generic', null, 12_884_901_888, Provenance::Simulated, OsEnvironment::Windows),
                    peerId: 'peer-rig',
                    healthy: true,
                    weight: 2.0,
                    isLocal: false,
                    executor: static function (string $op, string $payload) use (&$log, $remoteThrows): string {
                        $log['peer-rig:dgpu.1'][] = $op;
                        if ($remoteThrows && str_starts_with($op, 'task:')) {
                            throw new RuntimeException('Peer link dropped');
                        }

                        return 'peer-rig:' . $payload;
                    },
                ),
                new PoolMember(
                    backendKey: 'peer-phone:adreno.0',
                    device: new DeviceInfo('adreno.0', DeviceKind::Dgpu, 'Android Adreno GPU', 'android-vulkan', 'Qualcomm', null, 4_294_967_296, Provenance::Simulated, OsEnvironment::Android),
                    peerId: 'peer-phone',
                    healthy: true,
                    weight: 1.0,
                    isLocal: false,
                    executor: static function (string $op, string $payload) use (&$log): string {
                        $log['peer-phone:adreno.0'][] = $op;

                        return 'phone:' . $payload;
                    },
                ),
            ],
            osEnv: OsEnvironment::LinuxNative,
            provenance: Provenance::Simulated,
        );
    }

    public function testDiscoversSingleUnifiedVirtualGpuWithAggregatedMemory(): void
    {
        $log = [];
        $pool = $this->makePool($log);

        $devices = null;
        $pool->discover()->then(static function (array $batch) use (&$devices): void {
            $devices = $batch;
        });

        self::assertCount(1, $devices);
        self::assertSame(DeviceKind::VirtualPool, $devices[0]->kind);
        self::assertSame('Rigmesh Virtual Pooled GPU', $devices[0]->name);
        self::assertSame(25_769_803_776, $devices[0]->memoryBytes);
        self::assertSame(3, $devices[0]->metadata['member_count']);
    }

    public function testLiveFrameBoundarySwitchPreservesShadowResourcesWithoutRestart(): void
    {
        $log = [];
        $pool = $this->makePool($log);

        $session = $pool->openSession('demo-vulkan-app', false, 'sess-live');
        $pool->allocateResource($session->sessionId, 'vbo-0', 'buffer', 'vertex-bytes-v1');
        $pool->allocateResource($session->sessionId, 'tex-0', 'image', 'rgba-atlas-bytes');
        $pool->updateResource($session->sessionId, 'vbo-0', 'vertex-bytes-v2');

        $event = $pool->switchBackendLive($session->sessionId, 'peer-phone:adreno.0', 'thermal_relief');
        self::assertTrue($event->switchedWithoutRestart);
        self::assertSame('local:dgpu.0', $event->fromBackendKey);
        self::assertSame('peer-phone:adreno.0', $event->toBackendKey);
        self::assertContains('sync_resource:vbo-0', $log['peer-phone:adreno.0']);
        self::assertContains('sync_resource:tex-0', $log['peer-phone:adreno.0']);

        $after = $pool->session($session->sessionId);
        self::assertSame(1, $after->switchCount);
        self::assertSame(2, $after->shadowResourceCount);
        self::assertSame('peer-phone:adreno.0', $after->activeBackendKey);
        self::assertCount(2, $pool->shadowResources($session->sessionId));
    }

    public function testSubmitFrameAutoSwitchesOnBenefitAndFallsBackLocally(): void
    {
        $log = [];
        $pool = $this->makePool($log);
        $session = $pool->openSession('render-job', false, 'sess-auto');
        $pool->allocateResource($session->sessionId, 'buf-a', 'buffer', 'tensor');

        $spec = new WorkloadSpec('compute_frame', '1.0', 'tensor-f32', 'tensor-f32', maxP95Ms: 30.0, maxMissRate: 0.05);
        $local = new CandidateMetrics(
            targetDeviceId: 'dgpu.0',
            sampleCount: 10,
            computeP50Ms: 18.0,
            computeP95Ms: 20.0,
            provenance: Provenance::Simulated,
        );
        $fasterPeer = new CandidateMetrics(
            targetDeviceId: 'dgpu.1',
            targetPeerId: 'peer-rig',
            isRemote: true,
            sampleCount: 10,
            wireRttP50Ms: 1.5,
            wireRttP95Ms: 2.0,
            computeP50Ms: 6.0,
            computeP95Ms: 7.0,
            provenance: Provenance::Simulated,
        );

        $r1 = $pool->submitFrame($session->sessionId, $spec, $local, ['peer-rig:dgpu.1' => $fasterPeer], 1.0, 'f0');
        self::assertSame('peer-rig:dgpu.1', $r1['backend_key']);
        self::assertSame('peer-rig:f0', $r1['output']);
        self::assertNotNull($r1['migration']);
        self::assertTrue($r1['migration']->switchedWithoutRestart);

        $slowerPeer = new CandidateMetrics(
            targetDeviceId: 'dgpu.1',
            targetPeerId: 'peer-rig',
            isRemote: true,
            sampleCount: 10,
            wireRttP50Ms: 22.0,
            wireRttP95Ms: 28.0,
            computeP50Ms: 15.0,
            computeP95Ms: 18.0,
            provenance: Provenance::Simulated,
        );
        $r2 = $pool->submitFrame($session->sessionId, $spec, $local, ['peer-rig:dgpu.1' => $slowerPeer], 2.0, 'f1');
        self::assertSame('local:dgpu.0', $r2['backend_key']);
        self::assertSame('local:f1', $r2['output']);
    }

    public function testParallelMultiGpuBatchFansOutAndFallsBackOnPeerError(): void
    {
        $log = [];
        $pool = $this->makePool($log, remoteThrows: true);
        $pool->setSchedulingMode(GpuSchedulingMode::ParallelMultiGpu);
        $session = $pool->openSession('parallel-compute', false, 'sess-par');

        $tasks = [];
        for ($i = 0; $i < 5; $i++) {
            $tasks[] = ['id' => "t{$i}", 'payload' => "p{$i}"];
        }

        $results = $pool->dispatchParallelBatch($session->sessionId, $tasks);
        self::assertCount(5, $results);
        self::assertSame(['t0', 't1', 't2', 't3', 't4'], array_column($results, 'id'));

        $usedBackends = array_unique(array_column($results, 'backend_key'));
        self::assertContains('local:dgpu.0', $usedBackends);
        self::assertContains('peer-phone:adreno.0', $usedBackends);

        $fellBack = array_filter($results, static fn (array $r): bool => $r['fell_back']);
        self::assertNotEmpty($fellBack);
    }

    public function testAntiCheatAndRawFrameLatencyTriggerRemoteStreamFallback(): void
    {
        $planner = new RemoteStreamFallbackPlanner();

        $eac = $planner->evaluate('brawlhalla-pc', antiCheatProtected: true, targetFps: 60);
        self::assertTrue($eac->antiCheatDetected);
        self::assertSame('h265', $eac->videoCodec);
        self::assertTrue($eac->localRenderPreferred);

        $rawMiss = $planner->evaluate('open-vulkan-game', antiCheatProtected: false, targetFps: 60, width: 1920, height: 1080, linkMbps: 1000.0);
        self::assertFalse($rawMiss->antiCheatDetected);
        self::assertSame('h265', $rawMiss->videoCodec);
        self::assertStringContainsString('exceeds', $rawMiss->reason);

        $log = [];
        $pool = $this->makePool($log);
        $session = $pool->openSession('brawlhalla-pc', antiCheatProtected: true);
        self::assertTrue($session->antiCheatProtected);
        self::assertTrue($session->usingRemoteStreamFallback);
        self::assertTrue($pool->fallbackPlanForSession($session->sessionId)->antiCheatDetected);
    }

    public function testIcdBridgeServerHandlesAuthenticatedLoopbackRm01Commands(): void
    {
        $log = [];
        $pool = $this->makePool($log);
        $loop = new StreamSelectLoop();
        $codec = new FrameCodec();
        $token = 'test-bridge-token';

        $server = new IcdBridgeServer($pool, $token, $loop, $codec);
        $address = $server->listen('127.0.0.1:0');
        $connector = new Connector(['dns' => false, 'timeout' => 2.0], $loop);

        $replies = [];
        $timer = $loop->addTimer(2.0, static function () use ($server, $loop): void {
            $server->close();
            $loop->stop();
        });
        $connector->connect($address)->then(function (ConnectionInterface $conn) use ($codec, $token, $server, $loop, $timer, &$replies): void {
            $buf = '';
            $conn->on('data', function (string $chunk) use ($codec, $conn, $server, $loop, $timer, &$buf, &$replies): void {
                $buf .= $chunk;
                foreach ($codec->drain($buf) as $frame) {
                    $replies[] = $frame;
                }
                if (count($replies) === 4) {
                    $loop->cancelTimer($timer);
                    $conn->close();
                    $server->close();
                    $loop->stop();
                }
            });

            $conn->write($codec->encode(new Frame(['op' => 'pool_status', 'token' => 'wrong'])));
            $conn->write($codec->encode(new Frame(['op' => 'pool_status', 'token' => $token])));
            $conn->write($codec->encode(new Frame(['op' => 'open_session', 'token' => $token, 'session_id' => 'icd-1', 'application_id' => 'vk-test'])));
            $conn->write($codec->encode(new Frame(['op' => 'switch_backend', 'token' => $token, 'session_id' => 'icd-1', 'target_backend_key' => 'peer-phone:adreno.0', 'reason' => 'vk_test_switch'])));
        });

        $loop->run();

        self::assertCount(4, $replies);
        self::assertFalse($replies[0]->header['ok']);
        self::assertSame('unauthorized', $replies[0]->header['error']);
        self::assertTrue($replies[1]->header['ok']);
        self::assertSame('Rigmesh Virtual Pooled GPU', $replies[1]->header['pool']['display_name']);
        self::assertTrue($replies[2]->header['ok']);
        self::assertTrue($replies[3]->header['ok']);
        self::assertSame('peer-phone:adreno.0', $replies[3]->header['migration']['to_backend_key']);
        self::assertTrue($replies[3]->header['migration']['switched_without_restart']);
    }
}
