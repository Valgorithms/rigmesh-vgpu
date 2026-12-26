<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu\Tests;

use InvalidArgumentException;
use PHPUnit\Framework\TestCase;
use React\EventLoop\StreamSelectLoop;
use React\Socket\ConnectionInterface;
use React\Socket\Connector;
use RuntimeException;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\DeviceKind;
use Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;
use Valgorithms\Rigmesh\Protocol\Framing\FrameCodec;
use Valgorithms\Rigmesh\Vgpu\AsyncCommandQueueBatcher;
use Valgorithms\Rigmesh\Vgpu\IcdBridgeServer;
use Valgorithms\Rigmesh\Vgpu\PoolMember;
use Valgorithms\Rigmesh\Vgpu\ShadowResourceRegistry;
use Valgorithms\Rigmesh\Vgpu\VirtualGpuPool;

final class VgpuComputeProxiesTest extends TestCase
{
    private function makeComputePool(?callable $localExec = null, ?callable $remoteExec = null): VirtualGpuPool
    {
        return new VirtualGpuPool(
            poolId: 'pool-compute',
            displayName: 'Rigmesh Virtual Pooled GPU',
            members: [
                new PoolMember(
                    backendKey: 'local:dgpu.0',
                    device: new DeviceInfo('dgpu.0', DeviceKind::Dgpu, 'Local dGPU', 'opencl', 'Generic', null, 8_589_934_592, Provenance::Simulated, OsEnvironment::Windows),
                    peerId: null,
                    healthy: true,
                    weight: 2.0,
                    isLocal: true,
                    executor: $localExec,
                ),
                new PoolMember(
                    backendKey: 'peer-rig:dgpu.1',
                    device: new DeviceInfo('dgpu.1', DeviceKind::Dgpu, 'Peer Compute GPU', 'cuda', 'Generic', null, 12_884_901_888, Provenance::Simulated, OsEnvironment::LinuxNative),
                    peerId: 'peer-rig',
                    healthy: true,
                    weight: 3.0,
                    isLocal: false,
                    executor: $remoteExec,
                ),
            ],
            osEnv: OsEnvironment::Windows,
            provenance: Provenance::Simulated,
        );
    }

    public function testShadowResourceRegistryUpdateRangeBoundsAndDirtyTracking(): void
    {
        $reg = new ShadowResourceRegistry();
        $res = $reg->allocate('s1', 'buf-0', 'buffer', '0123456789');
        self::assertSame(10, $res->bytes);
        self::assertTrue($res->dirty);

        $reg->markClean('s1');
        self::assertFalse($reg->get('s1', 'buf-0')?->dirty);

        $updated = $reg->updateRange('s1', 'buf-0', 3, 'ABCD');
        self::assertSame('012ABCD789', $updated->data);
        self::assertSame(10, $updated->bytes);
        self::assertSame(hash('sha256', '012ABCD789'), $updated->sha256);
        self::assertTrue($updated->dirty);

        // Boundary exact start and end writes
        $updated2 = $reg->updateRange('s1', 'buf-0', 0, 'XY');
        $updated3 = $reg->updateRange('s1', 'buf-0', 8, 'ZW');
        self::assertSame('XY2ABCD7ZW', $updated3->data);
        self::assertSame(10, $updated2->bytes);

        // Negative bounds tests
        $this->expectException(InvalidArgumentException::class);
        $reg->updateRange('s1', 'buf-0', 8, 'TOO_LONG');
    }

    public function testShadowResourceRegistryUpdateRangeRejectsNegativeOffset(): void
    {
        $reg = new ShadowResourceRegistry();
        $reg->allocate('s1', 'buf-0', 'buffer', 'abcd');

        $this->expectException(InvalidArgumentException::class);
        $reg->updateRange('s1', 'buf-0', -1, 'x');
    }

    public function testVirtualGpuPoolLifecycleHooksAndExecuteComputeBatch(): void
    {
        $events = [];
        $pool = $this->makeComputePool();
        $pool->onWorkloadLifecycle(static function (string $event, string $sessionId, string $appId) use (&$events): void {
            $events[] = [$event, $sessionId, $appId];
        });

        $sess = $pool->openSession('openmm-fah', false, 'sess-compute');
        $inputBytes = pack('V4', 1, 2, 3, 4);

        $res = $pool->executeComputeBatch(
            $sess->sessionId,
            [
                ['op' => 'allocate_buffer', 'handle_id' => 'b0', 'kind' => 'buffer', 'size' => 16],
                ['op' => 'allocate_buffer', 'handle_id' => 'b1', 'kind' => 'buffer', 'size' => 16],
                ['op' => 'write_buffer', 'handle_id' => 'b0', 'offset' => 0, 'size' => 16, 'payload_offset' => 0, 'payload_len' => 16],
                ['op' => 'copy_buffer', 'src_handle_id' => 'b0', 'handle_id' => 'b1', 'src_offset' => 0, 'dst_offset' => 0, 'size' => 16],
                ['op' => 'ndrange_kernel', 'kernel_id' => 'add100', 'handle_id' => 'b1', 'global_work_size' => [4, 1, 1]],
                ['op' => 'read_buffer', 'handle_id' => 'b1', 'offset' => 0, 'size' => 16],
            ],
            $inputBytes,
        );

        self::assertTrue($res['ok']);
        self::assertSame(6, $res['executed_count']);
        self::assertSame([1 => 101, 2 => 102, 3 => 103, 4 => 104], unpack('V4', $res['payload']));

        $pool->closeSession($sess->sessionId);
        self::assertCount(0, $pool->shadowResources($sess->sessionId));
        self::assertSame('start', $events[0][0]);
        self::assertSame('finish', $events[array_key_last($events)][0]);

        $this->expectException(InvalidArgumentException::class);
        $pool->session($sess->sessionId);
    }

    public function testExecuteComputeBatchReportsDeterministicMidBatchFailure(): void
    {
        $pool = $this->makeComputePool();
        $sess = $pool->openSession('cuda-app', false, 'sess-fail');
        $pool->allocateResource($sess->sessionId, 'buf-0', 'buffer', str_repeat("\0", 8));

        $res = $pool->executeComputeBatch(
            $sess->sessionId,
            [
                ['op' => 'write_buffer', 'handle_id' => 'buf-0', 'offset' => 0, 'size' => 4, 'payload_offset' => 0, 'payload_len' => 4],
                ['op' => 'write_buffer', 'handle_id' => 'buf-0', 'offset' => 4, 'size' => 4, 'payload_offset' => 4, 'payload_len' => 4],
                ['op' => 'ndrange_kernel', 'kernel_id' => 'fail', 'handle_id' => 'buf-0'],
                ['op' => 'fill_buffer', 'handle_id' => 'buf-0', 'offset' => 0, 'size' => 8, 'pattern' => 'Z'],
            ],
            'AAAABBBB',
        );

        self::assertFalse($res['ok']);
        self::assertSame(2, $res['failed_index']);
        self::assertSame(2, $res['completed_count']);
        // Commands 0 and 1 committed; command 3 (fill with 'Z') did NOT run
        self::assertSame('AAAABBBB', $pool->shadowResource($sess->sessionId, 'buf-0')->data);
    }

    public function testAsyncCommandQueueBatcherCoalescingAndAutoFlushThresholds(): void
    {
        $pool = $this->makeComputePool();
        $sess = $pool->openSession('cl-batch', false, 'sess-batch');
        $pool->allocateResource($sess->sessionId, 'b0', 'buffer', str_repeat("\0", 16));
        $pool->allocateResource($sess->sessionId, 'b1', 'buffer', str_repeat("\0", 16));

        $batcher = new AsyncCommandQueueBatcher(
            executor: $pool,
            sessionId: $sess->sessionId,
            queueId: 'q-async',
            proxyApi: 'opencl',
        );

        self::assertSame(256, AsyncCommandQueueBatcher::MAX_BATCH_COMMANDS);
        self::assertSame(8_388_608, AsyncCommandQueueBatcher::MAX_BATCH_BYTES);

        self::assertNull($batcher->enqueueWriteBuffer('b0', 0, pack('V4', 10, 20, 30, 40), false));
        self::assertNull($batcher->enqueueFillBuffer('b1', 0, 16, "\0"));
        self::assertNull($batcher->enqueueCopyBuffer('b0', 'b1', 0, 0, 16));
        self::assertNull($batcher->enqueueKernel('add100', [4, 1, 1], [1, 1, 1], ['handle_id' => 'b1']));
        self::assertSame(4, $batcher->pendingCount());

        // Blocking read triggers a single coalesced flush
        $readResult = $batcher->enqueueReadBuffer('b1', 0, 16, true);
        self::assertNotNull($readResult);
        self::assertTrue($readResult['ok']);
        self::assertSame([1 => 110, 2 => 120, 3 => 130, 4 => 140], unpack('V4', $readResult['payload']));

        $metrics = $batcher->metrics();
        self::assertSame(5, $metrics['queued_commands']);
        self::assertSame(1, $metrics['flushed_batches']);
        self::assertSame(1, $metrics['sync_stalls']);
        self::assertSame(0.8, $metrics['coalesced_ratio']);
        self::assertSame(0, $metrics['pending_commands']);

        // Test auto-flush on command threshold = 3
        $autoFlushes = 0;
        $thresholdBatcher = new AsyncCommandQueueBatcher(
            executor: static function (string $sid, string $qid, string $api, array $cmds, string $payload) use (&$autoFlushes): array {
                $autoFlushes++;

                return ['ok' => true, 'count' => count($cmds), 'bytes' => strlen($payload)];
            },
            sessionId: 's-thresh',
            maxBatchCommands: 3,
            maxBatchBytes: 64,
        );
        self::assertNull($thresholdBatcher->enqueueWriteBuffer('h', 0, '1234', false));
        self::assertNull($thresholdBatcher->enqueueWriteBuffer('h', 4, '5678', false));
        $flushed = $thresholdBatcher->enqueueWriteBuffer('h', 8, '9012', false);
        self::assertNotNull($flushed);
        self::assertSame(1, $autoFlushes);
        self::assertSame(3, $flushed['count']);

        // Test auto-flush on byte threshold = 64
        $byteFlushed = $thresholdBatcher->enqueueWriteBuffer('h', 0, str_repeat('X', 64), false);
        self::assertNotNull($byteFlushed);
        self::assertSame(2, $autoFlushes);
    }

    public function testIcdBridgeServerHandlesBinaryComputeBatchAndResourceOps(): void
    {
        $lifecycle = [];
        $pool = $this->makeComputePool();
        $pool->onWorkloadLifecycle(static function (string $ev, string $sid, string $app) use (&$lifecycle): void {
            $lifecycle[] = "{$ev}:{$sid}:{$app}";
        });

        $loop = new StreamSelectLoop();
        $codec = new FrameCodec();
        $token = 'compute-bridge-token';
        $server = new IcdBridgeServer($pool, $token, $loop, $codec);
        $address = $server->listen('127.0.0.1:0');
        $connector = new Connector(['dns' => false, 'timeout' => 3.0], $loop);

        $largeBinary = random_bytes(300_000); // > 256 KiB JSON header limit, packed in binary RM01 payload!
        $replies = [];
        $timer = $loop->addTimer(3.0, static function () use ($server, $loop): void {
            $server->close();
            $loop->stop();
        });

        $connector->connect($address)->then(function (ConnectionInterface $conn) use ($codec, $token, $server, $loop, $timer, $largeBinary, &$replies): void {
            $buf = '';
            $conn->on('data', function (string $chunk) use ($codec, $conn, $server, $loop, $timer, &$buf, &$replies): void {
                $buf .= $chunk;
                foreach ($codec->drain($buf) as $frame) {
                    $replies[] = $frame;
                }
                if (count($replies) === 8) {
                    $loop->cancelTimer($timer);
                    $conn->close();
                    $server->close();
                    $loop->stop();
                }
            });

            $conn->write($codec->encode(new Frame(['op' => 'open_session', 'token' => $token, 'session_id' => 's-cl', 'application_id' => 'fah-openmm'])));
            $conn->write($codec->encode(new Frame(['op' => 'allocate_resource', 'token' => $token, 'session_id' => 's-cl', 'handle_id' => 'weights', 'kind' => 'buffer', 'bytes' => 300_000])));
            $conn->write($codec->encode(new Frame(['op' => 'update_resource_range', 'token' => $token, 'session_id' => 's-cl', 'handle_id' => 'weights', 'offset' => 0], $largeBinary)));
            $conn->write($codec->encode(new Frame(['op' => 'read_resource', 'token' => $token, 'session_id' => 's-cl', 'handle_id' => 'weights', 'offset' => 1024, 'size' => 128])));

            $words = pack('V4', 5, 6, 7, 8);
            $conn->write($codec->encode(new Frame([
                'op' => 'submit_batch',
                'token' => $token,
                'session_id' => 's-cl',
                'queue_id' => 'cuda-s1',
                'proxy_api' => 'cuda',
                'commands' => [
                    ['op' => 'allocate_buffer', 'handle_id' => 'vec', 'kind' => 'buffer', 'size' => 16],
                    ['op' => 'htod', 'handle_id' => 'vec', 'offset' => 0, 'size' => 16, 'payload_offset' => 0, 'payload_len' => 16],
                    ['op' => 'launch_kernel', 'kernel_id' => 'add100', 'handle_id' => 'vec', 'global_work_size' => [4, 1, 1]],
                    ['op' => 'dtoh', 'handle_id' => 'vec', 'offset' => 0, 'size' => 16],
                ],
            ], $words)));

            $conn->write($codec->encode(new Frame([
                'op' => 'submit_batch',
                'token' => $token,
                'session_id' => 's-cl',
                'queue_id' => 'hip-s1',
                'proxy_api' => 'hip',
                'commands' => [
                    ['op' => 'launch_kernel', 'kernel_id' => 'vec_scale', 'handle_id' => 'vec', 'args' => ['scale' => 2.0]],
                    ['op' => 'launch_kernel', 'kernel_id' => 'boom', 'handle_id' => 'vec'],
                ],
            ])));

            $conn->write($codec->encode(new Frame(['op' => 'release_resource', 'token' => $token, 'session_id' => 's-cl', 'handle_id' => 'weights'])));
            $conn->write($codec->encode(new Frame(['op' => 'close_session', 'token' => $token, 'session_id' => 's-cl'])));
        });

        $loop->run();

        self::assertCount(8, $replies);
        self::assertTrue($replies[0]->header['ok']);
        self::assertTrue($replies[1]->header['ok']);
        self::assertSame(300_000, $replies[1]->header['resource']['bytes']);
        self::assertTrue($replies[2]->header['ok']);
        self::assertTrue($replies[3]->header['ok']);
        self::assertSame(substr($largeBinary, 1024, 128), $replies[3]->payload);

        self::assertTrue($replies[4]->header['ok']);
        self::assertSame('cuda', $replies[4]->header['proxy_api']);
        self::assertSame(1, $replies[4]->header['roundtrips']);
        self::assertSame([1 => 105, 2 => 106, 3 => 107, 4 => 108], unpack('V4', $replies[4]->payload));

        self::assertFalse($replies[5]->header['ok']);
        self::assertSame(1, $replies[5]->header['failed_index']);
        self::assertSame(1, $replies[5]->header['completed_count']);

        self::assertTrue($replies[6]->header['ok']);
        self::assertTrue($replies[6]->header['released']);
        self::assertTrue($replies[7]->header['ok']);
        self::assertTrue($replies[7]->header['closed']);
        self::assertContains('finish:s-cl:fah-openmm', $lifecycle);
    }

    public function testNativeOpenClCudaAndHipBridgeRoundtripsWhenBuilt(): void
    {
        $targets = [
            'opencl' => [
                'dir' => dirname(__DIR__) . '/native/opencl_icd/build',
                'bin' => 'test_opencl_icd',
                'marker' => 'OPENCL_BRIDGE_OK',
                'extra_env' => ['OCL_ICD_VENDORS' => dirname(__DIR__) . '/native/opencl_icd/build/icd_vendors'],
            ],
            'cuda' => [
                'dir' => dirname(__DIR__) . '/native/cuda_proxy/build',
                'bin' => 'test_cuda_proxy',
                'marker' => 'CUDA_BRIDGE_OK',
                'extra_env' => [],
            ],
            'hip' => [
                'dir' => dirname(__DIR__) . '/native/hip_proxy/build',
                'bin' => 'test_hip_proxy',
                'marker' => 'HIP_BRIDGE_OK',
                'extra_env' => [],
            ],
        ];

        $ext = PHP_OS_FAMILY === 'Windows' ? '.exe' : '';
        $ranAny = 0;

        foreach ($targets as $api => $cfg) {
            $binPath = $cfg['dir'] . '/' . $cfg['bin'] . $ext;
            $workDir = $cfg['dir'];
            if (!is_file($binPath)) {
                $releaseBin = $cfg['dir'] . '/Release/' . $cfg['bin'] . $ext;
                if (is_file($releaseBin)) {
                    $binPath = $releaseBin;
                    $workDir = $cfg['dir'] . '/Release';
                } else {
                    continue;
                }
            }
            $ranAny++;
            $pool = $this->makeComputePool();
            $loop = new StreamSelectLoop();
            $token = "native-{$api}-token";
            $server = new IcdBridgeServer($pool, $token, $loop);
            $addr = str_replace('tcp://', '', $server->listen('127.0.0.1:0'));

            $env = array_merge($_ENV, getenv() ?: [], $cfg['extra_env'], [
                'RIGMESH_VGPU_MEMORY_MB' => '12288',
                'RIGMESH_VGPU_BRIDGE_ADDR' => $addr,
                'RIGMESH_VGPU_TOKEN' => $token,
                'RIGMESH_VGPU_SESSION_ID' => "native-{$api}-sess",
            ]);

            $pipes = [];
            $proc = proc_open([$binPath, '--bridge-roundtrip'], [0 => ['pipe', 'r'], 1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, $workDir, $env, ['bypass_shell' => true]);
            self::assertIsResource($proc);
            fclose($pipes[0]);

            $exitCode = -1;
            $timer = $loop->addPeriodicTimer(0.02, static function () use ($proc, &$exitCode, $server, $loop): void {
                $st = proc_get_status($proc);
                if (!$st['running']) {
                    $exitCode = $st['exitcode'];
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

            self::assertSame(0, $finalExit, "{$api} bridge test failed: {$stderr}");
            self::assertStringContainsString($cfg['marker'], $stdout);
        }

        if ($ranAny === 0) {
            self::markTestSkipped('Native opencl_icd/cuda_proxy/hip_proxy build artifacts not found locally.');
        }
    }

    public function testExecuteComputeBatchRejectsNegativeFillBufferPayloadLen(): void
    {
        $pool = $this->makeComputePool();
        $sess = $pool->openSession('fill-neg', false, 'sess-fill-neg');
        $pool->allocateResource($sess->sessionId, 'b0', 'buffer', str_repeat('A', 16));

        $res = $pool->executeComputeBatch(
            $sess->sessionId,
            [
                ['op' => 'fill_buffer', 'handle_id' => 'b0', 'offset' => 0, 'size' => 16, 'payload_offset' => 0, 'payload_len' => -1],
            ],
            'XYZ',
        );

        self::assertFalse($res['ok']);
        self::assertSame(0, $res['failed_index']);
        self::assertSame(0, $res['completed_count']);
        self::assertSame(str_repeat('A', 16), $pool->shadowResource($sess->sessionId, 'b0')->data);
    }

    public function testSubmitFrameEmitsFinishLifecycleEventOnSuccessAndException(): void
    {
        $events = [];
        $pool = new VirtualGpuPool(
            poolId: 'pool-lc',
            displayName: 'Rigmesh Virtual Pooled GPU',
            members: [
                new PoolMember(
                    backendKey: 'local:dgpu.0',
                    device: new DeviceInfo('dgpu.0', DeviceKind::Dgpu, 'Local dGPU', 'vulkan', 'Generic', null, 8_589_934_592, Provenance::Simulated, OsEnvironment::Windows),
                    isLocal: true,
                    executor: static function (string $op, string $payload): string {
                        if ($payload === 'explode') {
                            throw new RuntimeException('gpu_fault');
                        }

                        return 'ok:' . $payload;
                    },
                ),
            ],
            osEnv: OsEnvironment::Windows,
            provenance: Provenance::Simulated,
        );
        $pool->onWorkloadLifecycle(static function (string $ev, string $sid, string $app) use (&$events): void {
            $events[] = "{$ev}:{$sid}:{$app}";
        });

        $sess = $pool->openSession('frame-app', false, 'sess-frame-lc');
        $spec = new WorkloadSpec('compute_frame', '1.0', 'bytes', 'bytes', maxP95Ms: 30.0, maxMissRate: 0.05);
        $localM = new CandidateMetrics('dgpu.0', sampleCount: 5, computeP50Ms: 5.0, computeP95Ms: 6.0, provenance: Provenance::Simulated);

        $pool->submitFrame($sess->sessionId, $spec, $localM, [], 1.0, 'good');
        self::assertSame(['start:sess-frame-lc:frame-app', 'start:sess-frame-lc:frame-app', 'finish:sess-frame-lc:frame-app'], $events);

        try {
            $pool->submitFrame($sess->sessionId, $spec, $localM, [], 2.0, 'explode');
            self::fail('Expected RuntimeException from submitFrame.');
        } catch (RuntimeException) {
            // Expected
        }
        self::assertSame([
            'start:sess-frame-lc:frame-app',
            'start:sess-frame-lc:frame-app',
            'finish:sess-frame-lc:frame-app',
            'start:sess-frame-lc:frame-app',
            'finish:sess-frame-lc:frame-app',
        ], $events);
    }

    public function testIcdBridgeServerDisconnectClosesOpenConnectionSessions(): void
    {
        $events = [];
        $pool = $this->makeComputePool();
        $pool->onWorkloadLifecycle(static function (string $ev, string $sid, string $app) use (&$events): void {
            $events[] = "{$ev}:{$sid}:{$app}";
        });

        $loop = new StreamSelectLoop();
        $codec = new FrameCodec();
        $token = 'disconnect-tok';
        $server = new IcdBridgeServer($pool, $token, $loop, $codec);
        $addr = $server->listen('127.0.0.1:0');
        $connector = new Connector(['dns' => false, 'timeout' => 2.0], $loop);

        $timer = $loop->addTimer(2.0, static function () use ($server, $loop): void {
            $server->close();
            $loop->stop();
        });

        $connector->connect($addr)->then(function (ConnectionInterface $conn) use ($codec, $token, $server, $loop, $timer): void {
            $buf = '';
            $conn->on('data', function (string $chunk) use ($codec, $conn, $server, $loop, $timer, &$buf): void {
                $buf .= $chunk;
                $frames = $codec->drain($buf);
                if ($frames !== []) {
                    // Abruptly close client TCP connection without sending close_session
                    $conn->close();
                    $loop->addTimer(0.05, static function () use ($server, $loop, $timer): void {
                        $loop->cancelTimer($timer);
                        $server->close();
                        $loop->stop();
                    });
                }
            });
            $conn->write($codec->encode(new Frame(['op' => 'open_session', 'token' => $token, 'session_id' => 'sess-drop', 'application_id' => 'opencl-crash'])));
        });

        $loop->run();

        self::assertSame(['start:sess-drop:opencl-crash', 'finish:sess-drop:opencl-crash'], $events);
        $this->expectException(InvalidArgumentException::class);
        $pool->session('sess-drop');
    }
}
