<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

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
                ],
            ),
        ]);
    }

    public function descriptor(): VirtualGpuPoolDescriptor
    {
        $healthyDevices = [];
        $totalMemory = 0;

        foreach ($this->members as $member) {
            if ($member->healthy) {
                $healthyDevices[] = $member->device;
                $totalMemory += max(0, (int) ($member->device->memoryBytes ?? 0));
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

        return $state;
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
        $planner = $this->planners[$sessionId] ??= new MigrationPlanner(holdSeconds: 0.0, baseReturnCooldownSeconds: 5.0);
        $migration = null;
        $verdictLabel = VerdictKind::Unknown->value;

        if ($this->schedulingMode !== GpuSchedulingMode::LocalOnly && $candidateMetricsByBackendKey !== []) {
            $bestKey = null;
            $bestP95 = INF;
            $anyVerdict = null;

            foreach ($candidateMetricsByBackendKey as $backendKey => $metrics) {
                $member = $this->members[$backendKey] ?? null;
                if ($member === null || !$member->healthy) {
                    continue;
                }
                $verdict = $this->placementEngine->evaluate($spec, $localMetrics, $metrics);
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
