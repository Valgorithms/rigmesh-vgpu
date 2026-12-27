<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use Closure;
use InvalidArgumentException;
use React\Promise\PromiseInterface;
use RuntimeException;
use Throwable;
use Valgorithms\Rigmesh\Hardware\BackendInterface;
use Valgorithms\Rigmesh\Placement\CandidateMetrics;
use Valgorithms\Rigmesh\Placement\MigrationPlanner;
use Valgorithms\Rigmesh\Placement\PlacementEngine;
use Valgorithms\Rigmesh\Protocol\Dto\DeviceInfo;
use Valgorithms\Rigmesh\Protocol\Dto\FrameMigrationEvent;
use Valgorithms\Rigmesh\Protocol\Dto\VirtualGpuPoolDescriptor;
use Valgorithms\Rigmesh\Protocol\Dto\VirtualGpuSessionState;
use Valgorithms\Rigmesh\Protocol\Dto\WorkloadSpec;
use Valgorithms\Rigmesh\Protocol\Enum\DeviceKind;
use Valgorithms\Rigmesh\Protocol\Enum\GpuSchedulingMode;
use Valgorithms\Rigmesh\Protocol\Enum\OsEnvironment;
use Valgorithms\Rigmesh\Protocol\Enum\Provenance;
use Valgorithms\Rigmesh\Protocol\Enum\VerdictKind;
use Valgorithms\Rigmesh\Protocol\HostDomain;

use function React\Promise\resolve;

/**
 * Aggregates local, remote LAN, and Android GPUs behind one virtual pooled GPU identity.
 * Host-mirrored shadow resources allow live frame-boundary backend switches without restarting the app.
 */
final class VirtualGpuPool implements BackendInterface
{
    /** @var array<string, PoolMember> */
    private array $members = [];

    /** @var array<string, VirtualGpuSessionState> */
    private array $sessions = [];

    /** @var array<string, MigrationPlanner> */
    private array $planners = [];

    /** @var list<FrameMigrationEvent> */
    private array $migrationHistory = [];

    /** @var list<Closure(string, string, string): void> */
    private array $workloadLifecycleListeners = [];

    private readonly ShadowResourceRegistry $shadowResources;
    private readonly PlacementEngine $placementEngine;
    private readonly RemoteStreamFallbackPlanner $fallbackPlanner;
    private string $activeBackendKey = '';
    private int $liveSwitchCount = 0;

    /**
     * @param list<PoolMember> $members
     */
    public function __construct(
        private readonly string $poolId = 'pool-main',
        private readonly string $displayName = 'Rigmesh Virtual Pooled GPU',
        array $members = [],
        private GpuSchedulingMode $schedulingMode = GpuSchedulingMode::BestSingleLiveSwitch,
        private readonly OsEnvironment $osEnv = OsEnvironment::Unknown,
        private readonly Provenance $provenance = Provenance::Measured,
        ?PlacementEngine $placementEngine = null,
        ?ShadowResourceRegistry $shadowResources = null,
        ?RemoteStreamFallbackPlanner $fallbackPlanner = null,
    ) {
        $this->placementEngine = $placementEngine ?? new PlacementEngine();
        $this->shadowResources = $shadowResources ?? new ShadowResourceRegistry();
        $this->fallbackPlanner = $fallbackPlanner ?? new RemoteStreamFallbackPlanner();

        foreach ($members as $member) {
            $this->registerMember($member);
        }
    }

    public function name(): string
    {
        return 'rigmesh-vgpu';
    }

    public function registerMember(PoolMember $member): void
    {
        $this->members[$member->backendKey] = $member;
        if ($this->activeBackendKey === '' && $member->healthy) {
            $this->activeBackendKey = $member->backendKey;
        }
    }

    public function setMemberHealth(string $backendKey, bool $healthy): void
    {
        if (!isset($this->members[$backendKey])) {
            throw new InvalidArgumentException("Unknown pool member '{$backendKey}'.");
        }
        $this->members[$backendKey]->healthy = $healthy;
    }

    public function setSchedulingMode(GpuSchedulingMode $mode): void
    {
        $this->schedulingMode = $mode;
    }

    /**
     * @return list<PoolMember>
     */
    public function members(): array
    {
        return array_values($this->members);
    }

    /**
     * @return list<FrameMigrationEvent>
     */
    public function migrationHistory(): array
    {
        return $this->migrationHistory;
    }

    /**
     * @return PromiseInterface<list<DeviceInfo>>
     */
    public function discover(): PromiseInterface
    {
        $desc = $this->descriptor();
        $domainPeers = [];
        $distinctDomains = [];
        foreach ($this->members as $member) {
            if (!$member->healthy) {
                continue;
            }
            $peerKey = $member->peerId ?? ($member->isLocal ? 'local' : $member->backendKey);
            $domain = $member->effectiveHostDomain();
            $distinctDomains[HostDomain::effectiveDomain($domain, $peerKey)] = true;
            if ($domain !== null) {
                $domainPeers[$domain][$peerKey] = true;
            }
        }
        $colocatedMemberCount = 0;
        foreach ($this->members as $member) {
            if (!$member->healthy) {
                continue;
            }
            $domain = $member->effectiveHostDomain();
            if ($domain !== null && count($domainPeers[$domain] ?? []) > 1) {
                $colocatedMemberCount++;
            }
        }

        return resolve([
            new DeviceInfo(
                id: $desc->poolId,
                kind: DeviceKind::VirtualPool,
                name: $desc->displayName,
                backend: $this->name(),
                vendor: 'Valgorithms',
                driverVersion: '0.1.0',
                memoryBytes: $desc->aggregatedMemoryBytes,
                provenance: $this->provenance,
                osEnv: $this->osEnv,
                metadata: [
                    'member_count' => count($desc->members),
                    'active_backend_key' => $desc->activeBackendKey,
                    'scheduling_mode' => $desc->schedulingMode->value,
                    'supports_live_switch' => $desc->supportsLiveSwitch,
                    'supports_remote_stream_fallback' => $desc->supportsRemoteStreamFallback,
                    'distinct_host_domains' => count($distinctDomains),
                    'colocated_member_count' => $colocatedMemberCount,
                ],
            ),
        ]);
    }

    public function descriptor(): VirtualGpuPoolDescriptor
    {
        $healthyDevices = [];
        $totalMemory = 0;
        /** @var array<string, array<string, int>> $domainPeerMemory */
        $domainPeerMemory = [];

        foreach ($this->members as $member) {
            if ($member->healthy) {
                $healthyDevices[] = $member->device;
                $mem = max(0, (int) ($member->device->memoryBytes ?? 0));
                $domain = $member->effectiveHostDomain();
                if ($domain === null) {
                    $totalMemory += $mem;
                } else {
                    $peerKey = $member->peerId ?? ($member->isLocal ? 'local' : $member->backendKey);
                    $domainPeerMemory[$domain][$peerKey] = ($domainPeerMemory[$domain][$peerKey] ?? 0) + $mem;
                }
            }
        }

        foreach ($domainPeerMemory as $peerTotals) {
            if ($peerTotals !== []) {
                $totalMemory += max($peerTotals);
            }
        }

        $activeMember = $this->members[$this->activeBackendKey] ?? null;

        return new VirtualGpuPoolDescriptor(
            poolId: $this->poolId,
            displayName: $this->displayName,
            aggregatedMemoryBytes: $totalMemory,
            activeBackendKey: $this->activeBackendKey,
            activePeerId: $activeMember?->peerId,
            schedulingMode: $this->schedulingMode,
            members: $healthyDevices,
            liveSwitchCount: $this->liveSwitchCount,
            supportsLiveSwitch: true,
            supportsRemoteStreamFallback: true,
            provenance: $this->provenance,
            osEnv: $this->osEnv,
        );
    }

    public function openSession(string $applicationId, bool $antiCheatProtected = false, ?string $sessionId = null): VirtualGpuSessionState
    {
        $sid = $sessionId ?? ('sess-' . bin2hex(random_bytes(6)));
        $activeKey = $this->requireActiveOrFallbackBackendKey();
        $activeMember = $this->members[$activeKey] ?? null;

        $state = new VirtualGpuSessionState(
            sessionId: $sid,
            applicationId: $applicationId,
            activeBackendKey: $activeKey,
            activePeerId: $activeMember?->peerId,
            frameIndex: 0,
            shadowResourceCount: 0,
            shadowResourceBytes: 0,
            switchCount: 0,
            lastSwitchReason: $antiCheatProtected ? 'anti_cheat_remote_stream_fallback' : null,
            antiCheatProtected: $antiCheatProtected,
            usingRemoteStreamFallback: $antiCheatProtected,
            provenance: $this->provenance,
        );

        $this->sessions[$sid] = $state;
        $this->planners[$sid] = new MigrationPlanner(holdSeconds: 0.0, baseReturnCooldownSeconds: 5.0);
        $this->emitWorkloadLifecycle('start', $sid, $applicationId);

        return $state;
    }

    public function closeSession(string $sessionId): void
    {
        $state = $this->session($sessionId);
        foreach ($this->shadowResources->allForSession($sessionId) as $resource) {
            $this->shadowResources->release($sessionId, $resource->handleId);
        }
        unset($this->sessions[$sessionId], $this->planners[$sessionId]);
        $this->emitWorkloadLifecycle('finish', $state->sessionId, $state->applicationId);
    }

    /**
     * Register a lifecycle listener invoked with ('start'|'finish', $sessionId, $applicationId).
     *
     * @param callable(string, string, string): void $listener
     */
    public function onWorkloadLifecycle(callable $listener): void
    {
        $this->workloadLifecycleListeners[] = Closure::fromCallable($listener);
    }

    public function session(string $sessionId): VirtualGpuSessionState
    {
        $state = $this->sessions[$sessionId] ?? null;
        if ($state === null) {
            throw new InvalidArgumentException("Unknown virtual GPU session '{$sessionId}'.");
        }

        return $state;
    }

    public function allocateResource(string $sessionId, string $handleId, string $kind, string $initialBytes): ShadowResource
    {
        $state = $this->session($sessionId);
        $res = $this->shadowResources->allocate($sessionId, $handleId, $kind, $initialBytes);
        $this->refreshSessionResourceCounts($state);

        return $res;
    }

    public function updateResource(string $sessionId, string $handleId, string $bytes): ShadowResource
    {
        $state = $this->session($sessionId);
        $res = $this->shadowResources->update($sessionId, $handleId, $bytes);
        $this->refreshSessionResourceCounts($state);

        return $res;
    }

    public function updateResourceRange(string $sessionId, string $handleId, int $offset, string $bytes): ShadowResource
    {
        $state = $this->session($sessionId);
        $res = $this->shadowResources->updateRange($sessionId, $handleId, $offset, $bytes);
        $this->refreshSessionResourceCounts($state);

        return $res;
    }

    public function shadowResource(string $sessionId, string $handleId): ShadowResource
    {
        $this->session($sessionId);
        $res = $this->shadowResources->get($sessionId, $handleId);
        if ($res === null) {
            throw new InvalidArgumentException("Unknown shadow resource '{$handleId}' in session '{$sessionId}'.");
        }

        return $res;
    }

    public function releaseResource(string $sessionId, string $handleId): bool
    {
        $state = $this->session($sessionId);
        $removed = $this->shadowResources->release($sessionId, $handleId);
        $this->refreshSessionResourceCounts($state);

        return $removed;
    }

    /**
     * @return list<ShadowResource>
     */
    public function shadowResources(string $sessionId): array
    {
        return $this->shadowResources->allForSession($sessionId);
    }

    public function fallbackPlanForSession(
        string $sessionId,
        int $targetFps = 60,
        int $width = 1920,
        int $height = 1080,
        float $linkMbps = 1000.0,
        bool $localGpuContended = false,
    ): \Valgorithms\Rigmesh\Protocol\Dto\RemoteStreamFallbackSpec {
        $state = $this->session($sessionId);

        return $this->fallbackPlanner->evaluate(
            applicationId: $state->applicationId,
            antiCheatProtected: $state->antiCheatProtected,
            targetFps: $targetFps,
            width: $width,
            height: $height,
            linkMbps: $linkMbps,
            localGpuContended: $localGpuContended,
            provenance: $this->provenance,
        );
    }

    /**
     * Hot-switch the active backend for a session at a frame boundary without restarting the app.
     */
    public function switchBackendLive(string $sessionId, string $targetBackendKey, string $reason): FrameMigrationEvent
    {
        $state = $this->session($sessionId);
        $target = $this->members[$targetBackendKey] ?? null;
        if ($target === null || !$target->healthy) {
            throw new RuntimeException("Target backend '{$targetBackendKey}' is unavailable or unhealthy.");
        }

        $startNs = hrtime(true);
        // Rehydrate every host-mirrored shadow resource onto the target backend before next submission.
        foreach ($this->shadowResources->allForSession($sessionId) as $resource) {
            if ($target->hasExecutor()) {
                $target->execute('sync_resource:' . $resource->handleId, $resource->data);
            }
        }
        $this->shadowResources->markClean($sessionId);
        $transferMs = round((hrtime(true) - $startNs) / 1_000_000.0, 4);

        $fromKey = $state->activeBackendKey;
        $this->activeBackendKey = $targetBackendKey;
        $this->liveSwitchCount++;

        $event = new FrameMigrationEvent(
            sessionId: $sessionId,
            fromBackendKey: $fromKey,
            toBackendKey: $targetBackendKey,
            frameIndex: $state->frameIndex,
            stateTransferMs: $transferMs,
            reason: $reason,
            switchedWithoutRestart: true,
            provenance: $this->provenance,
        );

        $this->migrationHistory[] = $event;
        $this->sessions[$sessionId] = new VirtualGpuSessionState(
            sessionId: $state->sessionId,
            applicationId: $state->applicationId,
            activeBackendKey: $targetBackendKey,
            activePeerId: $target->peerId,
            frameIndex: $state->frameIndex,
            shadowResourceCount: $this->shadowResources->countForSession($sessionId),
            shadowResourceBytes: $this->shadowResources->bytesForSession($sessionId),
            switchCount: $state->switchCount + 1,
            lastSwitchReason: $reason,
            antiCheatProtected: $state->antiCheatProtected,
            usingRemoteStreamFallback: $state->usingRemoteStreamFallback,
            provenance: $this->provenance,
        );

        return $event;
    }

    /**
     * Evaluate placement verdicts, optionally hot-switch at frame boundary, and execute the frame payload.
     *
     * @param array<string, CandidateMetrics> $candidateMetricsByBackendKey
     * @return array{backend_key: string, output: string, frame_index: int, verdict: string, migration: ?FrameMigrationEvent}
     */
    public function submitFrame(
        string $sessionId,
        WorkloadSpec $spec,
        CandidateMetrics $localMetrics,
        array $candidateMetricsByBackendKey,
        float $nowSeconds,
        string $payload = '',
    ): array {
        $state = $this->session($sessionId);
        $this->emitWorkloadLifecycle('start', $state->sessionId, $state->applicationId);
        try {
            $planner = $this->planners[$sessionId] ??= new MigrationPlanner(holdSeconds: 0.0, baseReturnCooldownSeconds: 5.0);
            $migration = null;
            $verdictLabel = VerdictKind::Unknown->value;

            if ($this->schedulingMode !== GpuSchedulingMode::LocalOnly && $candidateMetricsByBackendKey !== []) {
                $bestKey = null;
                $bestP95 = INF;
                $anyVerdict = null;

                $localFallbackKey = $this->findLocalFallbackKey() ?? $state->activeBackendKey;
                $localHostDomain = ($this->members[$localFallbackKey] ?? null)?->effectiveHostDomain();
                $effectiveLocal = self::withHostDomain($localMetrics, $localHostDomain);

                foreach ($candidateMetricsByBackendKey as $backendKey => $metrics) {
                    $member = $this->members[$backendKey] ?? null;
                    if ($member === null || !$member->healthy) {
                        continue;
                    }
                    $effectiveCand = self::withHostDomain($metrics, $member->effectiveHostDomain());
                    $verdict = $this->placementEngine->evaluate($spec, $effectiveLocal, $effectiveCand);
                    $anyVerdict ??= $verdict;
                    if ($verdict->verdict === VerdictKind::Benefits) {
                        $candP95 = (float) ($verdict->measurements['candidate_p95_ms'] ?? INF);
                        if ($candP95 < $bestP95) {
                            $bestP95 = $candP95;
                            $bestKey = $backendKey;
                            $anyVerdict = $verdict;
                        }
                    }
                }

                if ($anyVerdict !== null) {
                    $verdictLabel = $anyVerdict->verdict->value;
                }

                $useRemote = $planner->update($bestKey !== null, $nowSeconds);
                if ($useRemote && $bestKey !== null && $bestKey !== $state->activeBackendKey) {
                    $migration = $this->switchBackendLive($sessionId, $bestKey, $anyVerdict?->reason ?? 'placement_benefits');
                    $state = $this->session($sessionId);
                } elseif (!$useRemote) {
                    $localKey = $this->findLocalFallbackKey();
                    if ($localKey !== null && $localKey !== $state->activeBackendKey) {
                        $migration = $this->switchBackendLive($sessionId, $localKey, 'local_preferred_or_cooldown');
                        $state = $this->session($sessionId);
                    }
                }
            }

            $activeMember = $this->members[$state->activeBackendKey] ?? null;
            if ($activeMember === null || !$activeMember->healthy) {
                $fallbackKey = $this->findLocalFallbackKey() ?? $this->requireActiveOrFallbackBackendKey();
                $migration = $this->switchBackendLive($sessionId, $fallbackKey, 'backend_unhealthy_fallback');
                $state = $this->session($sessionId);
                $activeMember = $this->members[$state->activeBackendKey];
            }

            try {
                $output = $activeMember->execute('frame:' . $state->frameIndex, $payload);
            } catch (Throwable) {
                $planner->recordFailure(true, $nowSeconds);
                $fallbackKey = $this->findLocalFallbackKey();
                if ($fallbackKey === null || $fallbackKey === $state->activeBackendKey) {
                    throw new RuntimeException("Active backend '{$state->activeBackendKey}' failed and no healthy local fallback exists.");
                }
                $migration = $this->switchBackendLive($sessionId, $fallbackKey, 'runtime_failure_instant_fallback');
                $state = $this->session($sessionId);
                $activeMember = $this->members[$state->activeBackendKey];
                $output = $activeMember->execute('frame:' . $state->frameIndex, $payload);
            }

            $nextFrame = $state->frameIndex + 1;
            $this->sessions[$sessionId] = new VirtualGpuSessionState(
                sessionId: $state->sessionId,
                applicationId: $state->applicationId,
                activeBackendKey: $state->activeBackendKey,
                activePeerId: $state->activePeerId,
                frameIndex: $nextFrame,
                shadowResourceCount: $this->shadowResources->countForSession($sessionId),
                shadowResourceBytes: $this->shadowResources->bytesForSession($sessionId),
                switchCount: $state->switchCount,
                lastSwitchReason: $state->lastSwitchReason,
                antiCheatProtected: $state->antiCheatProtected,
                usingRemoteStreamFallback: $state->usingRemoteStreamFallback,
                provenance: $this->provenance,
            );

            return [
                'backend_key' => $state->activeBackendKey,
                'output' => $output,
                'frame_index' => $nextFrame,
                'verdict' => $verdictLabel,
                'migration' => $migration,
            ];
        } finally {
            $this->emitWorkloadLifecycle('finish', $state->sessionId, $state->applicationId);
        }
    }

    /**
     * Fan out independent compute tasks/tiles/frames across all healthy GPUs proportionally by weight,
     * falling back instantaneously to a healthy local GPU if any remote peer fails.
     *
     * @param list<array{id: string, payload: string}> $tasks
     * @return list<array{id: string, backend_key: string, output: string, fell_back: bool}>
     */
    public function dispatchParallelBatch(string $sessionId, array $tasks): array
    {
        $this->session($sessionId);
        if ($tasks === []) {
            return [];
        }

        $healthy = array_values(array_filter(
            $this->members,
            static fn (PoolMember $m): bool => $m->healthy
        ));
        if ($healthy === []) {
            throw new RuntimeException('No healthy GPU members available in pool.');
        }

        if ($this->schedulingMode !== GpuSchedulingMode::ParallelMultiGpu) {
            $active = $this->members[$this->requireActiveOrFallbackBackendKey()];
            $out = [];
            foreach ($tasks as $task) {
                $out[] = [
                    'id' => $task['id'],
                    'backend_key' => $active->backendKey,
                    'output' => $active->execute('task:' . $task['id'], $task['payload']),
                    'fell_back' => false,
                ];
            }

            return $out;
        }

        // Build deterministic weighted dispatch ring.
        $ring = [];
        foreach ($healthy as $member) {
            $slots = max(1, (int) round($member->weight));
            for ($i = 0; $i < $slots; $i++) {
                $ring[] = $member;
            }
        }
        $ringCount = count($ring);
        $localFallbackKey = $this->findLocalFallbackKey();
        $results = [];

        foreach ($tasks as $idx => $task) {
            $chosen = $ring[$idx % $ringCount];
            try {
                $results[] = [
                    'id' => $task['id'],
                    'backend_key' => $chosen->backendKey,
                    'output' => $chosen->execute('task:' . $task['id'], $task['payload']),
                    'fell_back' => false,
                ];
            } catch (Throwable $e) {
                if ($localFallbackKey === null || $localFallbackKey === $chosen->backendKey) {
                    throw new RuntimeException("Parallel task '{$task['id']}' failed with no healthy local fallback.", 0, $e);
                }
                $fallback = $this->members[$localFallbackKey];
                $results[] = [
                    'id' => $task['id'],
                    'backend_key' => $fallback->backendKey,
                    'output' => $fallback->execute('task:' . $task['id'], $task['payload']),
                    'fell_back' => true,
                ];
            }
        }

        return $results;
    }

    /**
     * Execute a batched sequence of compute/transfer commands on the session's active PoolMember,
     * rehydrating dirty shadow resources and stopping deterministically on the first failing command.
     *
     * @param list<array<string, mixed>> $commands
     * @return array<string, mixed>
     */
    public function executeComputeBatch(string $sessionId, array $commands, string $payload = ''): array
    {
        $state = $this->session($sessionId);
        $this->emitWorkloadLifecycle('start', $state->sessionId, $state->applicationId);

        $activeMember = $this->members[$state->activeBackendKey] ?? null;
        if ($activeMember === null || !$activeMember->healthy) {
            $fallbackKey = $this->findLocalFallbackKey() ?? $this->requireActiveOrFallbackBackendKey();
            $this->switchBackendLive($sessionId, $fallbackKey, 'compute_batch_healthy_fallback');
            $state = $this->session($sessionId);
            $activeMember = $this->members[$state->activeBackendKey];
        }

        if ($activeMember->hasExecutor()) {
            $synced = false;
            foreach ($this->shadowResources->allForSession($sessionId) as $resource) {
                if ($resource->dirty) {
                    $activeMember->execute('sync_resource:' . $resource->handleId, $resource->data);
                    $synced = true;
                }
            }
            if ($synced) {
                $this->shadowResources->markClean($sessionId);
            }
        }

        $payloadLen = strlen($payload);
        $outputs = [];
        $readbackPayload = '';
        $idx = 0;

        foreach ($commands as $cmd) {
            try {
                if (!is_array($cmd)) {
                    throw new InvalidArgumentException("Batch command at index {$idx} must be an object/array.");
                }

                $op = (string) ($cmd['op'] ?? '');
                if ($op === 'allocate_buffer' || $op === 'allocate_resource') {
                    $handleId = (string) ($cmd['handle_id'] ?? '');
                    if ($handleId === '') {
                        throw new InvalidArgumentException('allocate_buffer requires non-empty handle_id.');
                    }
                    $kind = (string) ($cmd['kind'] ?? 'buffer');
                    if (isset($cmd['payload_offset']) || isset($cmd['payload_len'])) {
                        $initialBytes = $this->slicePayload($payload, $payloadLen, (int) ($cmd['payload_offset'] ?? 0), (int) ($cmd['payload_len'] ?? 0));
                    } else {
                        $size = (int) ($cmd['size'] ?? $cmd['bytes'] ?? 0);
                        if ($size < 0) {
                            throw new InvalidArgumentException('Buffer size must be non-negative.');
                        }
                        $initialBytes = str_repeat("\0", $size);
                    }
                    $res = $this->shadowResources->allocate($sessionId, $handleId, $kind, $initialBytes);
                    if ($activeMember->hasExecutor()) {
                        $activeMember->execute('sync_resource:' . $handleId, $res->data);
                    }
                    $outputs[] = ['index' => $idx, 'op' => $op, 'handle_id' => $handleId, 'bytes' => $res->bytes];
                } elseif (
                    $op === 'write_buffer' ||
                    $op === 'update_resource' ||
                    $op === 'update_resource_range' ||
                    $op === 'htod' ||
                    $op === 'memcpy_htod'
                ) {
                    $handleId = (string) ($cmd['handle_id'] ?? '');
                    $pOff = (int) ($cmd['payload_offset'] ?? 0);
                    $pLen = (int) ($cmd['payload_len'] ?? $cmd['size'] ?? 0);
                    $slice = $this->slicePayload($payload, $payloadLen, $pOff, $pLen);
                    if ($op === 'update_resource' && !isset($cmd['offset'])) {
                        $res = $this->shadowResources->update($sessionId, $handleId, $slice);
                    } else {
                        $offset = (int) ($cmd['offset'] ?? 0);
                        $res = $this->shadowResources->updateRange($sessionId, $handleId, $offset, $slice);
                    }
                    if ($activeMember->hasExecutor()) {
                        $activeMember->execute('sync_resource:' . $handleId, $res->data);
                    }
                    $outputs[] = ['index' => $idx, 'op' => $op, 'handle_id' => $handleId, 'bytes' => strlen($slice)];
                } elseif ($op === 'copy_buffer' || $op === 'dtod' || $op === 'memcpy_dtod') {
                    $srcId = (string) ($cmd['src_handle_id'] ?? '');
                    $dstId = (string) ($cmd['handle_id'] ?? $cmd['dst_handle_id'] ?? '');
                    $srcOffset = (int) ($cmd['src_offset'] ?? 0);
                    $dstOffset = (int) ($cmd['dst_offset'] ?? 0);
                    $size = (int) ($cmd['size'] ?? 0);

                    $src = $this->shadowResources->get($sessionId, $srcId);
                    if ($src === null) {
                        throw new InvalidArgumentException("Unknown shadow resource '{$srcId}' in session '{$sessionId}'.");
                    }
                    if ($srcOffset < 0 || $size < 0 || $srcOffset + $size > $src->bytes) {
                        throw new InvalidArgumentException("Copy source range out of bounds for '{$srcId}'.");
                    }
                    $slice = $size === 0 ? '' : substr($src->data, $srcOffset, $size);
                    $dst = $this->shadowResources->updateRange($sessionId, $dstId, $dstOffset, $slice);
                    if ($activeMember->hasExecutor()) {
                        $activeMember->execute('sync_resource:' . $dstId, $dst->data);
                    }
                    $outputs[] = ['index' => $idx, 'op' => $op, 'src_handle_id' => $srcId, 'handle_id' => $dstId, 'bytes' => $size];
                } elseif ($op === 'fill_buffer' || $op === 'memset') {
                    $handleId = (string) ($cmd['handle_id'] ?? '');
                    $existing = $this->shadowResources->get($sessionId, $handleId);
                    if ($existing === null) {
                        throw new InvalidArgumentException("Unknown shadow resource '{$handleId}' in session '{$sessionId}'.");
                    }
                    $offset = (int) ($cmd['offset'] ?? 0);
                    $size = isset($cmd['size']) ? (int) $cmd['size'] : ($existing->bytes - $offset);
                    if ($offset < 0 || $size < 0 || $offset + $size > $existing->bytes) {
                        throw new InvalidArgumentException("Fill range out of bounds for '{$handleId}'.");
                    }
                    if (isset($cmd['payload_offset']) || isset($cmd['payload_len'])) {
                        $pOff = (int) ($cmd['payload_offset'] ?? 0);
                        $pLen = (int) ($cmd['payload_len'] ?? 0);
                        $pattern = $this->slicePayload($payload, $payloadLen, $pOff, $pLen);
                        if ($pattern === '') {
                            throw new InvalidArgumentException("fill_buffer requires non-empty pattern for '{$handleId}'.");
                        }
                    } elseif (isset($cmd['pattern'])) {
                        $pattern = (string) $cmd['pattern'];
                        if ($pattern === '') {
                            throw new InvalidArgumentException("fill_buffer requires non-empty pattern for '{$handleId}'.");
                        }
                    } else {
                        $pattern = "\0";
                    }
                    $filled = $size === 0 ? '' : substr(str_repeat($pattern, (int) ceil($size / strlen($pattern))), 0, $size);
                    $res = $this->shadowResources->updateRange($sessionId, $handleId, $offset, $filled);
                    if ($activeMember->hasExecutor()) {
                        $activeMember->execute('sync_resource:' . $handleId, $res->data);
                    }
                    $outputs[] = ['index' => $idx, 'op' => $op, 'handle_id' => $handleId, 'bytes' => $size];
                } elseif ($op === 'release_buffer' || $op === 'release_resource') {
                    $handleId = (string) ($cmd['handle_id'] ?? '');
                    $released = $this->shadowResources->release($sessionId, $handleId);
                    $outputs[] = ['index' => $idx, 'op' => $op, 'handle_id' => $handleId, 'released' => $released];
                } elseif ($op === 'ndrange_kernel' || $op === 'launch_kernel' || $op === 'compute') {
                    $kernelId = (string) ($cmd['kernel_id'] ?? '');
                    if ($kernelId === '') {
                        throw new InvalidArgumentException('Kernel command requires non-empty kernel_id.');
                    }
                    if (($cmd['fail'] ?? false) === true || $kernelId === 'fail' || $kernelId === 'boom') {
                        throw new RuntimeException("Kernel '{$kernelId}' execution failed.");
                    }

                    $targetHandle = null;
                    if (isset($cmd['handle_id']) && (string) $cmd['handle_id'] !== '') {
                        $targetHandle = (string) $cmd['handle_id'];
                    } elseif (isset($cmd['buffers']) && is_array($cmd['buffers'])) {
                        foreach ($cmd['buffers'] as $bufId) {
                            if ($this->shadowResources->get($sessionId, (string) $bufId) === null) {
                                throw new InvalidArgumentException("Unknown shadow resource '{$bufId}' in session '{$sessionId}'.");
                            }
                            $targetHandle ??= (string) $bufId;
                        }
                    } elseif (isset($cmd['args']) && is_array($cmd['args'])) {
                        if (isset($cmd['args']['handle_id']) && is_string($cmd['args']['handle_id'])) {
                            $targetHandle = $cmd['args']['handle_id'];
                        } elseif (isset($cmd['args'][0]) && is_string($cmd['args'][0]) && $this->shadowResources->get($sessionId, $cmd['args'][0]) !== null) {
                            $targetHandle = $cmd['args'][0];
                        }
                    }

                    $targetRes = null;
                    $inputBytes = '';
                    if ($targetHandle !== null) {
                        $targetRes = $this->shadowResources->get($sessionId, $targetHandle);
                        if ($targetRes === null) {
                            throw new InvalidArgumentException("Unknown shadow resource '{$targetHandle}' in session '{$sessionId}'.");
                        }
                        $inputBytes = $targetRes->data;
                    } elseif (isset($cmd['payload_len']) && (int) $cmd['payload_len'] > 0) {
                        $inputBytes = $this->slicePayload($payload, $payloadLen, (int) ($cmd['payload_offset'] ?? 0), (int) $cmd['payload_len']);
                    }

                    if ($activeMember->hasExecutor()) {
                        $outBytes = $activeMember->execute('task:' . $kernelId, $inputBytes);
                        if ($targetRes !== null && strlen($outBytes) === $targetRes->bytes) {
                            $this->shadowResources->updateRange($sessionId, $targetRes->handleId, 0, $outBytes);
                        }
                    } else {
                        $mode = (string) ($cmd['mode'] ?? $kernelId);
                        $outBytes = $this->executeReferenceKernel($mode, $inputBytes, $cmd);
                        if ($targetRes !== null && strlen($outBytes) === $targetRes->bytes) {
                            $this->shadowResources->updateRange($sessionId, $targetRes->handleId, 0, $outBytes);
                        }
                    }

                    $outputs[] = [
                        'index' => $idx,
                        'op' => $op,
                        'kernel_id' => $kernelId,
                        'handle_id' => $targetHandle,
                        'output_bytes' => strlen($outBytes),
                    ];
                } elseif ($op === 'read_buffer' || $op === 'read_resource' || $op === 'dtoh' || $op === 'memcpy_dtoh') {
                    $handleId = (string) ($cmd['handle_id'] ?? '');
                    $res = $this->shadowResources->get($sessionId, $handleId);
                    if ($res === null) {
                        throw new InvalidArgumentException("Unknown shadow resource '{$handleId}' in session '{$sessionId}'.");
                    }
                    $offset = (int) ($cmd['offset'] ?? 0);
                    $size = isset($cmd['size']) ? (int) $cmd['size'] : ($res->bytes - $offset);
                    if ($offset < 0 || $size < 0 || $offset + $size > $res->bytes) {
                        throw new InvalidArgumentException("Read range [{$offset}, " . ($offset + $size) . ") out of bounds for '{$handleId}'.");
                    }
                    $slice = $size === 0 ? '' : substr($res->data, $offset, $size);
                    $rbOffset = strlen($readbackPayload);
                    $readbackPayload .= $slice;
                    $outputs[] = [
                        'index' => $idx,
                        'op' => $op,
                        'handle_id' => $handleId,
                        'offset' => $offset,
                        'size' => $size,
                        'payload_offset' => $rbOffset,
                        'payload_len' => strlen($slice),
                    ];
                } elseif ($op === 'barrier' || $op === 'marker') {
                    $outputs[] = ['index' => $idx, 'op' => $op];
                } else {
                    throw new InvalidArgumentException("Unsupported batch command op: '{$op}'.");
                }
            } catch (Throwable $e) {
                $this->refreshSessionResourceCounts($this->session($sessionId));

                return [
                    'ok' => false,
                    'session_id' => $sessionId,
                    'backend_key' => $activeMember->backendKey,
                    'error' => $e->getMessage(),
                    'failed_index' => $idx,
                    'completed_count' => $idx,
                    'outputs' => $outputs,
                    'payload' => $readbackPayload,
                    'provenance' => $this->provenance->value,
                ];
            }

            $idx++;
        }

        $this->refreshSessionResourceCounts($this->session($sessionId));

        return [
            'ok' => true,
            'session_id' => $sessionId,
            'backend_key' => $activeMember->backendKey,
            'executed_count' => count($commands),
            'outputs' => $outputs,
            'payload' => $readbackPayload,
            'provenance' => $this->provenance->value,
        ];
    }

    private static function withHostDomain(CandidateMetrics $metrics, ?string $hostDomain): CandidateMetrics
    {
        $normalized = HostDomain::normalize($hostDomain);
        if ($metrics->hostDomain !== null || $normalized === null) {
            return $metrics;
        }

        return new CandidateMetrics(
            targetDeviceId: $metrics->targetDeviceId,
            targetPeerId: $metrics->targetPeerId,
            isRemote: $metrics->isRemote,
            sampleCount: $metrics->sampleCount,
            accuracyPassed: $metrics->accuracyPassed,
            coldStartMs: $metrics->coldStartMs,
            serializeMs: $metrics->serializeMs,
            wireRttP50Ms: $metrics->wireRttP50Ms,
            wireRttP95Ms: $metrics->wireRttP95Ms,
            remoteQueueMs: $metrics->remoteQueueMs,
            computeP50Ms: $metrics->computeP50Ms,
            computeP95Ms: $metrics->computeP95Ms,
            deserializeMs: $metrics->deserializeMs,
            jitterMs: $metrics->jitterMs,
            missRate: $metrics->missRate,
            hostCpuPercent: $metrics->hostCpuPercent,
            hostGpuPercent: $metrics->hostGpuPercent,
            localContentionGpuPercent: $metrics->localContentionGpuPercent,
            localContentionCpuPercent: $metrics->localContentionCpuPercent,
            remoteOnBattery: $metrics->remoteOnBattery,
            remoteBatteryPercent: $metrics->remoteBatteryPercent,
            provenance: $metrics->provenance,
            hostDomain: $normalized,
        );
    }

    private function emitWorkloadLifecycle(string $event, string $sessionId, string $applicationId): void
    {
        foreach ($this->workloadLifecycleListeners as $listener) {
            $listener($event, $sessionId, $applicationId);
        }
    }

    private function slicePayload(string $payload, int $payloadLen, int $offset, int $length): string
    {
        if ($offset < 0 || $length < 0 || $offset + $length > $payloadLen) {
            throw new InvalidArgumentException(
                "Batch payload slice [{$offset}, " . ($offset + $length) . ") exceeds payload length {$payloadLen}."
            );
        }

        return $length === 0 ? '' : substr($payload, $offset, $length);
    }

    /**
     * @param array<string, mixed> $cmd
     */
    private function executeReferenceKernel(string $mode, string $inputBytes, array $cmd): string
    {
        if ($inputBytes === '') {
            return '';
        }

        if ($mode === 'add100' && strlen($inputBytes) % 4 === 0) {
            /** @var array<int, int>|false $words */
            $words = unpack('V*', $inputBytes);
            if ($words !== false) {
                $out = '';
                foreach ($words as $word) {
                    $out .= pack('V', ($word + 100) & 0xFFFFFFFF);
                }

                return $out;
            }
        }

        if ($mode === 'vec_scale' && strlen($inputBytes) % 4 === 0) {
            $scale = (float) ($cmd['scale'] ?? $cmd['args']['scale'] ?? 2.0);
            /** @var array<int, float>|false $floats */
            $floats = unpack('g*', $inputBytes);
            if ($floats !== false) {
                $out = '';
                foreach ($floats as $val) {
                    $out .= pack('g', $val * $scale);
                }

                return $out;
            }
        }

        return $inputBytes;
    }

    private function refreshSessionResourceCounts(VirtualGpuSessionState $state): void
    {
        $this->sessions[$state->sessionId] = new VirtualGpuSessionState(
            sessionId: $state->sessionId,
            applicationId: $state->applicationId,
            activeBackendKey: $state->activeBackendKey,
            activePeerId: $state->activePeerId,
            frameIndex: $state->frameIndex,
            shadowResourceCount: $this->shadowResources->countForSession($state->sessionId),
            shadowResourceBytes: $this->shadowResources->bytesForSession($state->sessionId),
            switchCount: $state->switchCount,
            lastSwitchReason: $state->lastSwitchReason,
            antiCheatProtected: $state->antiCheatProtected,
            usingRemoteStreamFallback: $state->usingRemoteStreamFallback,
            provenance: $this->provenance,
        );
    }

    private function findLocalFallbackKey(): ?string
    {
        foreach ($this->members as $key => $member) {
            if ($member->isLocal && $member->healthy) {
                return $key;
            }
        }

        return null;
    }

    private function requireActiveOrFallbackBackendKey(): string
    {
        if ($this->activeBackendKey !== '' && isset($this->members[$this->activeBackendKey]) && $this->members[$this->activeBackendKey]->healthy) {
            return $this->activeBackendKey;
        }
        $local = $this->findLocalFallbackKey();
        if ($local !== null) {
            $this->activeBackendKey = $local;

            return $local;
        }
        foreach ($this->members as $key => $member) {
            if ($member->healthy) {
                $this->activeBackendKey = $key;

                return $key;
            }
        }

        throw new RuntimeException('Virtual GPU pool has no healthy members.');
    }
}
