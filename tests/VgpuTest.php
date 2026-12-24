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

    public function testIcdBridgeServerSupportsIdempotentOpenSessionAndPollSwitch(): void
    {
        $log = [];
        $pool = $this->makePool($log);
        $loop = new StreamSelectLoop();
        $codec = new FrameCodec();
        $token = 'test-poll-token';

        $server = new IcdBridgeServer($pool, $token, $loop, $codec);
        $address = $server->listen('127.0.0.1:0');
        $connector = new Connector(['dns' => false, 'timeout' => 2.0], $loop);

        $replies = [];
        $timer = $loop->addTimer(2.0, static function () use ($server, $loop): void {
            $server->close();
            $loop->stop();
        });
        $connector->connect($address)->then(function (ConnectionInterface $conn) use ($codec, $token, $pool, $server, $loop, $timer, &$replies): void {
            $buf = '';
            $switched = false;
            $conn->on('data', function (string $chunk) use ($codec, $token, $pool, $conn, $server, $loop, $timer, &$buf, &$replies, &$switched): void {
                $buf .= $chunk;
                foreach ($codec->drain($buf) as $frame) {
                    $replies[] = $frame;
                }
                if (!$switched && count($replies) === 2) {
                    $switched = true;
                    $pool->switchBackendLive('icd-auto', 'peer-phone:adreno.0', 'coordinator_choice');
                    $conn->write($codec->encode(new Frame(['op' => 'poll_switch', 'token' => $token, 'session_id' => 'icd-auto'])));
                    $conn->write($codec->encode(new Frame(['op' => 'open_session', 'token' => $token, 'session_id' => 'icd-auto', 'application_id' => 'vk-app'])));
                }
                if (count($replies) === 4) {
                    $loop->cancelTimer($timer);
                    $conn->close();
                    $server->close();
                    $loop->stop();
                }
            });

            // poll_switch auto-opens session when absent
            $conn->write($codec->encode(new Frame(['op' => 'poll_switch', 'token' => $token, 'session_id' => 'icd-auto'])));
            // open_session is idempotent
            $conn->write($codec->encode(new Frame(['op' => 'open_session', 'token' => $token, 'session_id' => 'icd-auto', 'application_id' => 'vk-app'])));
        });

        $loop->run();

        self::assertCount(4, $replies);
        self::assertSame('local:dgpu.0', $replies[0]->header['active_backend_key']);
        self::assertSame(0, $replies[0]->header['switch_count']);
        self::assertSame('local:dgpu.0', $replies[1]->header['session']['active_backend_key']);
        self::assertSame('peer-phone:adreno.0', $replies[2]->header['active_backend_key']);
        self::assertSame(1, $replies[2]->header['switch_count']);
        self::assertSame('peer-phone:adreno.0', $replies[3]->header['session']['active_backend_key']);
        self::assertSame(1, $replies[3]->header['session']['switch_count']);
    }

    public function testRemotePeerExecutorDispatchesRm01AndFallsBackOnError(): void
    {
        $seen = [];
        $executor = new \Valgorithms\Rigmesh\Vgpu\RemotePeerExecutor(
            static function (Frame $frame) use (&$seen): Frame {
                $seen[] = $frame;
                if (($frame->header['op'] ?? '') === 'sync_resource') {
                    return new Frame(['ok' => true], 'synced');
                }
                if ($frame->payload === 'boom') {
                    return new Frame(['ok' => false, 'error' => 'guardrail_blocked', 'reason' => 'thermal_limit']);
                }

                return new Frame(['ok' => true], strtoupper($frame->payload));
            },
            defaultComputeMode: 'uppercase',
        );

        $pool = new VirtualGpuPool(
            poolId: 'pool-rm01',
            displayName: 'Rigmesh Virtual Pooled GPU',
            members: [
                new PoolMember(
                    backendKey: 'local:dgpu.0',
                    device: new DeviceInfo('dgpu.0', DeviceKind::Dgpu, 'Local dGPU', 'vulkan', 'Generic', null, 8_589_934_592, Provenance::Simulated, OsEnvironment::LinuxNative),
                    isLocal: true,
                    executor: static fn (string $op, string $p): string => 'local:' . $p,
                ),
                new PoolMember(
                    backendKey: 'peer-android:gpu.0',
                    device: new DeviceInfo('gpu.0', DeviceKind::Dgpu, 'Android GPU', 'android-vulkan', 'Qualcomm', null, 4_294_967_296, Provenance::Simulated, OsEnvironment::Android),
                    peerId: 'peer-android',
                    isLocal: false,
                    executor: $executor,
                ),
            ],
            osEnv: OsEnvironment::LinuxNative,
            provenance: Provenance::Simulated,
        );

        $sess = $pool->openSession('rm01-app', false, 'sess-rm01');
        $pool->allocateResource($sess->sessionId, 'buf-0', 'buffer', 'weights');
        $pool->switchBackendLive($sess->sessionId, 'peer-android:gpu.0', 'offload');

        $spec = new WorkloadSpec('compute_frame', '1.0', 'bytes', 'bytes', maxP95Ms: 50.0, maxMissRate: 0.05);
        $localM = new CandidateMetrics('dgpu.0', sampleCount: 5, computeP50Ms: 20.0, computeP95Ms: 22.0, provenance: Provenance::Simulated);
        $remoteM = new CandidateMetrics('gpu.0', 'peer-android', true, sampleCount: 5, wireRttP50Ms: 1.0, wireRttP95Ms: 1.5, computeP50Ms: 5.0, computeP95Ms: 6.0, provenance: Provenance::Simulated);

        $ok = $pool->submitFrame($sess->sessionId, $spec, $localM, ['peer-android:gpu.0' => $remoteM], 1.0, 'hello');
        self::assertSame('peer-android:gpu.0', $ok['backend_key']);
        self::assertSame('HELLO', $ok['output']);
        self::assertSame(2, $executor->callCount());
        self::assertSame('sync_resource', $seen[0]->header['op']);
        self::assertSame('buf-0', $seen[0]->header['handle_id']);
        self::assertSame('compute', $seen[1]->header['op']);
        self::assertSame('uppercase', $seen[1]->header['mode']);

        $fb = $pool->submitFrame($sess->sessionId, $spec, $localM, ['peer-android:gpu.0' => $remoteM], 2.0, 'boom');
        self::assertSame('local:dgpu.0', $fb['backend_key']);
        self::assertSame('local:boom', $fb['output']);
        self::assertSame('runtime_failure_instant_fallback', $fb['migration']?->reason);
    }

    public function testLiveNativeVulkanIcdPollsPhpBridgeForCoordinatorSwitch(): void
    {
        $buildDir = dirname(__DIR__) . '/native/vulkan_icd/build';
        $bin = $buildDir . '/test_icd_loader' . (PHP_OS_FAMILY === 'Windows' ? '.exe' : '');
        $manifest = $buildDir . '/rigmesh_vgpu_icd.json';
        if (!is_file($bin) || !is_file($manifest)) {
            self::markTestSkipped('Native Vulkan ICD build artifacts not found.');
        }

        $log = [];
        $pool = $this->makePool($log);
        $sess = $pool->openSession('vk-bridge-live', false, 'sess-bridge-live');
        $pool->switchBackendLive($sess->sessionId, 'peer-phone:adreno.0', 'coordinator_live_push');

        $loop = new StreamSelectLoop();
        $token = 'live-bridge-token';
        $server = new IcdBridgeServer($pool, $token, $loop);
        $addr = str_replace('tcp://', '', $server->listen('127.0.0.1:0'));

        $env = array_merge($_ENV, getenv() ?: [], [
            'VK_ICD_FILENAMES' => $manifest,
            'RIGMESH_VGPU_MEMORY_MB' => '12288',
            'RIGMESH_VGPU_BRIDGE_ADDR' => $addr,
            'RIGMESH_VGPU_TOKEN' => $token,
            'RIGMESH_VGPU_SESSION_ID' => 'sess-bridge-live',
        ]);

        $pipes = [];
        $proc = proc_open([$bin, '--bridge-poll'], [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, $buildDir, $env, ['bypass_shell' => true]);
        self::assertIsResource($proc);
        fclose($pipes[0]);

        $exitCode = -1;
        $timer = $loop->addPeriodicTimer(0.02, static function () use ($proc, &$exitCode, $server, $loop): void {
            $status = proc_get_status($proc);
            if (!$status['running']) {
                $exitCode = $status['exitcode'];
                $server->close();
                $loop->stop();
            }
        });
        $timeoutTimer = $loop->addTimer(5.0, static function () use ($proc, $timer, $server, $loop): void {
            $loop->cancelTimer($timer);
            proc_terminate($proc);
            $server->close();
            $loop->stop();
        });
        $loop->run();
        $loop->cancelTimer($timer);
        $loop->cancelTimer($timeoutTimer);

        $stdout = (string) stream_get_contents($pipes[1]);
        $stderr = (string) stream_get_contents($pipes[2]);
        fclose($pipes[1]);
        fclose($pipes[2]);
        $closeCode = proc_close($proc);
        $finalExit = $exitCode >= 0 ? $exitCode : $closeCode;

        self::assertSame(0, $finalExit, "test_icd_loader --bridge-poll failed: {$stderr}");
        self::assertStringContainsString('BRIDGE_POLL active=peer-phone:adreno.0 switches=1 frames=1 no_restart=1', $stdout);
    }
}
